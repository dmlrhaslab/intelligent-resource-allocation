"""
Eagle HPC Scheduling Environment
======================================
Clean separation of concerns:
  - Job scheduling : FCFS + conservative backfilling (environment)
  - Resource allocation : DRL PPO (agent)

Architecture:
  The agent is ONLY called when there is a real allocation decision to make.
  The environment determines WHICH job to allocate next:

    1. Does head job have eligible pools?
       YES → present head job to agent
    2. No. Is there a backfill candidate in queue[1:]?
       YES → present shortest eligible job that fits within shadow time
    3. No. Advance time to next event (no agent intervention)

  The agent decides WHICH pool to assign the presented job to.
  Action space: Discrete(4) - standard, large, huge, gpu
  (defer is removed - timing is handled by the environment)

Observation space (369 features total):
  [32 x 7]   pending queue window  - top jobs in FCFS order
  [16 x 7]   running jobs window   - jobs closest to completion
  [     8]   queue aggregate stats - mean/max walltime, nodes, gpu/small/large fractions
  [     4]   pool release times    - min remaining time per pool
  [     1]   backfill flag         - 1 if current job is a backfill candidate
  [     4]   eligible pools mask   - explicit feasibility bits for current job
  [     4]   mem fit ratio per pool - job mem_req / (nodes_req * pool_mem_gb)
  [    12]   cluster state         - free cores/nodes per pool, GPU util, queue pressure

Changes vs previous version:
  - JOB_FEATS reduced from 10 → 7 (removed user_freq, account_freq, partition_enc).
    These features introduced dataset-level leakage and trained the agent to
    discriminate by user identity rather than job characteristics.
  - _compute_shadow_time now correctly checks nodes, cores, memory AND GPU
    constraints when deciding if the head job can start after each completion.
  - Conservative backfill now enforces wallclock_req <= shadow_time (proper
    EASY/Conservative algorithm). Previously, backfill was unconstrained and
    could delay the FCFS head indefinitely.
  - run_time <= 0 and wallclock_req <= 0 jobs are discarded at arrival (data
    quality filter). Previously, zero-duration jobs completed instantly and
    gave free throughput bonuses.
  - Eligible pool mask (4 bits) added to the continuous observation vector so
    the critic can reason about feasibility without relying on the action mask.
  - Fixed typo: job["runtime"] → job["run_time"] in _advance_arrivals.
"""

import bisect
import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from typing import Dict, List, Optional, Tuple


# ── Cluster constants ─────────────────────────────────────────────────────────

# Physical specifications of each pool on the Eagle cluster (NREL).
# standard: general-purpose CPU nodes (largest pool)
# large:    high-memory CPU nodes (2x RAM per node)
# huge:     very high-memory CPU nodes (8x RAM per node)
# gpu:      GPU nodes with 2 GPUs each
POOL_SPECS: Dict[str, Dict] = {
    "standard": {"nodes": 1728, "cores_per_node": 36, "mem_gb": 96,  "gpus": 0},
    "large":    {"nodes": 288,  "cores_per_node": 36, "mem_gb": 192, "gpus": 0},
    "huge":     {"nodes": 48,   "cores_per_node": 36, "mem_gb": 768, "gpus": 0},
    "gpu":      {"nodes": 50,   "cores_per_node": 36, "mem_gb": 768, "gpus": 2},
}

POOL_NAMES  = list(POOL_SPECS.keys())           # ordered list of pool names
N_POOLS     = len(POOL_NAMES)                   # 4 pools
TOTAL_NODES = sum(s["nodes"] for s in POOL_SPECS.values())  # 2114 nodes total

# Agent action indices - one action per pool
ACTION_STANDARD = 0
ACTION_LARGE    = 1
ACTION_HUGE     = 2
ACTION_GPU      = 3
N_ACTIONS       = 4

ACTION_TO_POOL = {
    ACTION_STANDARD: "standard",
    ACTION_LARGE:    "large",
    ACTION_HUGE:     "huge",
    ACTION_GPU:      "gpu",
}

POOL_TO_ACTION = {v: k for k, v in ACTION_TO_POOL.items()}

# Normalisation constants - used to scale raw values into [0, 1] for the obs.
MAX_WALLTIME_S  = 86400.0 * 7    # 7-day max walltime
MAX_CORES       = 91296           # total cores across all pools
MAX_MEM_MB      = 768 * 1024      # max memory per node in MB (huge pool)
MAX_WAIT_REF_S  = 24 * 3600.0    # 24h reference for wait time normalisation
MAX_GPUS        = 128             # upper bound for GPU requests

# Hard episode timeout - if simulated time exceeds 14 days, terminate the
# episode. Prevents a single worker from blocking indefinitely when the
# sampled window contains many multi-day jobs that saturate the cluster.
EPISODE_TIMEOUT_S = 14 * 86400.0

# Observation space dimensions
JOB_FEATS          = 7    # features per pending job: nodes, cores, GPUs, mem, walltime, QoS, age
                           # (user_freq / account_freq / partition_enc removed - see module docstring)
RUN_FEATS          = 7    # features per running job in the running window
RUN_WINDOW         = 16   # number of running jobs shown in observation
QUEUE_AGG_FEATS    = 8    # aggregate queue statistics
POOL_RELEASE_FEATS = 4    # one min-remaining-time feature per pool
IS_BACKFILL_FEATS  = 1    # binary flag: is current job a backfill candidate?
ELIGIBLE_MASK_FEATS = 4   # explicit feasibility bits for the current job (one per pool)
MEM_FIT_FEATS       = 4   # memory fit features per each pool
CLUSTER_FEATS      = 12   # free cores/nodes per pool, GPU util, core util, queue, time

POOL_SCARCITY_WEIGHT = {
    "standard": 0.00,
    "large":    0.10,
    "huge":     0.40,
    "gpu":      0.35,
}


class EagleHPCEnv(gym.Env):
    """
    Eagle HPC scheduling environment.

    Implements a discrete event simulation of the Eagle HPC cluster.
    The environment handles job arrivals, FCFS ordering, conservative
    backfilling, and resource tracking. The agent's only role is to
    decide which pool to assign each schedulable job to.

    Key design decisions:
    - Jobs permanently infeasible (exceed any pool's max capacity) are
      discarded at arrival time, never entering the pending queue.
    - Jobs with run_time <= 0 or wallclock_req <= 0 are discarded at arrival
      (data quality filter).
    - Time advances are event-driven: the simulation jumps directly to
      the next job arrival or job completion, with no fixed time steps.
    - The pending queue and running list are kept sorted via bisect
      inserts, avoiding O(n log n) sorts on every step.
    - Conservative backfill enforces the shadow time constraint: a backfill
      candidate must complete before the FCFS head job could start.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()
        config = config or {}

        # Environment configuration
        self.window_size      = config.get("window_size", 32)        # pending queue obs window
        self.max_jobs_episode = config.get("max_jobs_episode", 2000) # episode length in jobs
        self.backfill_enabled = config.get("backfill_enabled", True) # enable conservative backfill
        self.eval_start_idx   = config.get("eval_start_idx", None)   # fixed start for evaluation

        # Reward weights - balance between competing objectives
        self.alpha    = config.get("alpha",    0.35)  # wait time penalty weight
        self.beta     = config.get("beta",     0.08)  # core waste penalty weight
        self.gamma    = config.get("gamma",    0.32)  # memory waste penalty weight
        self.delta    = config.get("delta",    0.20)  # GPU waste penalty weight
        self.eps      = config.get("eps",      0.40)   # throughput bonus per completed job
        self.eps_look = config.get("eps_look", 0.35)   # lookahead bonus for schedulable head

        # Load dataset - either from a Ray object store reference (training,
        # zero-copy shared across workers) or directly from a parquet file
        # (evaluation, single process).
        data_ref = config.get("data_ref", None)
        if data_ref is not None:
            import ray
            payload         = ray.get(data_ref)
            self._data      = payload["data"]       # float32 numpy array [n_jobs, n_cols]
            self._col_index = payload["col_index"]  # column name → index mapping
            self.n_jobs     = len(self._data)
        else:
            parquet_path = config.get("parquet_path")
            if parquet_path is None:
                raise ValueError("config must include 'parquet_path' or 'data_ref'")
            self._load_data(parquet_path)

        self._build_spaces()

        # Pre-compute pool capacity arrays - these never change during training.
        # Stored as numpy arrays for fast vectorised eligibility checks.
        self._pool_nodes_cap     = np.array([POOL_SPECS[p]["nodes"]
                                             for p in POOL_NAMES], dtype=np.int32)
        self._pool_cores_cap     = np.array([POOL_SPECS[p]["nodes"] * POOL_SPECS[p]["cores_per_node"]
                                             for p in POOL_NAMES], dtype=np.int32)
        self._pool_mem_gb_cap    = np.array([POOL_SPECS[p]["mem_gb"]
                                             for p in POOL_NAMES], dtype=np.float32)
        self._pool_gpus_cap      = np.array([POOL_SPECS[p]["gpus"]
                                             for p in POOL_NAMES], dtype=np.int32)
        # Total GPU slots per pool (nodes * gpus_per_node) - used for GPU eligibility checks
        self._pool_gpu_slots_cap = (self._pool_nodes_cap * self._pool_gpus_cap).astype(np.int32)

        self._pool_idx       = {name: i for i, name in enumerate(POOL_NAMES)}
        self._pool_max_cores = self._pool_cores_cap.astype(np.float32)
        self._max_gpu_slots  = float(POOL_SPECS["gpu"]["nodes"] * POOL_SPECS["gpu"]["gpus"])
        self._total_cores    = float(sum(s["nodes"] * s["cores_per_node"]
                                        for s in POOL_SPECS.values()))

        # Pre-allocate observation buffer - reused every step to avoid GC pressure.
        # Offsets mark the start of each section in the flat observation vector.
        self._obs_buf  = np.zeros(self._obs_dim, dtype=np.float32)
        self._jw_end   = self.window_size * JOB_FEATS                  # end of job window
        self._rw_end   = self._jw_end + RUN_WINDOW * RUN_FEATS         # end of running window
        self._agg_end  = self._rw_end + QUEUE_AGG_FEATS                # end of aggregate stats
        self._rel_end  = self._agg_end + POOL_RELEASE_FEATS            # end of release features
        self._bf_end   = self._rel_end + IS_BACKFILL_FEATS             # end of backfill flag
        self._elig_end = self._bf_end + ELIGIBLE_MASK_FEATS            # end of eligible mask
        self._mf_end   = self._elig_end + MEM_FIT_FEATS                # end of mem fit features

    # ── Initialisation ────────────────────────────────────────────────────────

    def _load_data(self, parquet_path: str):
        """
        Load and preprocess the workload dataset from a parquet file.

        Only job-intrinsic features are retained (nodes, cores, GPUs, memory,
        walltime, run_time, QoS, submit_time). User/account/partition features
        are intentionally excluded to prevent dataset-level leakage and to
        avoid training the agent to discriminate by user identity.

        The result is stored as a float32 numpy array for fast row-level
        access during simulation.
        """
        NEEDED_COLS = [
            "submit_time", "wallclock_req", "nodes_req", "processors_req",
            "gpus_req", "mem_req", "qos", "run_time",
        ]
        df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)
        df = df.sort_values("submit_time").reset_index(drop=True)

        # Encode QoS as ordinal: standby(0) < normal(1) < high(2)
        qos_order    = {"standby": 0, "normal": 1, "high": 2}
        df["qos_enc"] = df["qos"].map(qos_order).fillna(1).astype("float32")

        # Convert submit_time to seconds relative to the dataset start
        t0 = df["submit_time"].min()
        df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")

        df = df.drop(columns=["qos", "submit_time"])
        for col in ["wallclock_req", "nodes_req", "processors_req",
                    "gpus_req", "mem_req", "run_time"]:
            df[col] = df[col].astype("float32")

        self._col_index = {c: i for i, c in enumerate(df.columns)}
        self._data      = df.to_numpy(dtype="float32")
        self.n_jobs     = len(self._data)

    def _build_spaces(self):
        """
        Define the Gymnasium observation and action spaces.

        Observation: flat float32 vector of length obs_dim, clipped to [0, 1],
        plus an action_mask vector of length N_ACTIONS.

        Action: Discrete(4) - one integer index per pool.
        """
        self._obs_dim = (self.window_size * JOB_FEATS
                         + RUN_WINDOW * RUN_FEATS
                         + QUEUE_AGG_FEATS
                         + POOL_RELEASE_FEATS
                         + IS_BACKFILL_FEATS
                         + ELIGIBLE_MASK_FEATS
                         + MEM_FIT_FEATS
                         + CLUSTER_FEATS)

        # window_size=32: 32*7 + 16*7 + 8 + 4 + 1 + 4 + 4 + 12 = 224+112+29 = 369
        assert self._obs_dim == 369, (
            f"Expected obs_dim=369 (window_size=32), got {self._obs_dim}. "
            f"If window_size != 32, remove this assert or update the expected value."
        )

        self.observation_space = spaces.Dict({
            "obs":         spaces.Box(low=0.0, high=1.0,
                                      shape=(self._obs_dim,), dtype=np.float32),
            "action_mask": spaces.Box(low=0.0, high=1.0,
                                      shape=(N_ACTIONS,), dtype=np.float32),
        })
        self.action_space = spaces.Discrete(N_ACTIONS)

    # ── Reset ─────────────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        """
        Reset the environment to the start of a new episode.

        During training, a random window of max_jobs_episode consecutive jobs
        is selected from the dataset. During evaluation, eval_start_idx fixes
        the window so all methods are compared on identical job sequences.

        Initialises all cluster state, sorted queues, and metric accumulators.
        Returns the first observation after enqueueing all jobs that arrive at t=0.
        """
        super().reset(seed=seed)

        # Simulation clock and episode counters
        self.current_time   = 0.0  # seconds since first job in episode
        self.job_idx        = 0    # pointer into _episode_indices (next job to arrive)
        self.step_count     = 0
        self.jobs_started   = 0
        self.jobs_completed = 0

        # Pending queue: sorted by submit_sec via bisect for O(log n) insertion.
        # _pending_keys holds the sort keys (submit_sec); pending_jobs holds the dicts.
        self._pending_keys: List[float] = []
        self.pending_jobs:  List[Dict]  = []

        # Running list: sorted by remaining time via bisect.
        # _running_keys[0] is always the time until the next job completes - O(1) lookup.
        self._running_keys: List[float] = []
        self.running_jobs:  List[Dict]  = []

        # Episode-level metric accumulators
        self.total_wait_time  = 0.0
        self.total_turnaround = 0.0
        self.total_slowdown   = 0.0
        self.total_core_waste = 0.0
        self.total_mem_waste  = 0.0
        self.total_gpu_waste  = 0.0

        # Cluster state - Python dicts for readability, numpy arrays for fast vectorised ops
        self.pool_free_nodes: Dict[str, int] = {n: s["nodes"] for n, s in POOL_SPECS.items()}
        self.pool_free_cores: Dict[str, int] = {
            n: s["nodes"] * s["cores_per_node"] for n, s in POOL_SPECS.items()
        }
        self.free_gpu_slots: int = POOL_SPECS["gpu"]["nodes"] * POOL_SPECS["gpu"]["gpus"]

        # NumPy mirrors of pool_free_nodes and pool_free_cores.
        # Updated in sync with the dicts above; used in _eligible_pools_mask.
        self._pfn = np.array([self.pool_free_nodes[p] for p in POOL_NAMES], dtype=np.int32)
        self._pfc = np.array([self.pool_free_cores[p] for p in POOL_NAMES], dtype=np.int32)

        # Select episode window
        if self.eval_start_idx is not None:
            # Evaluation mode - fixed window for reproducibility
            start_idx = min(self.eval_start_idx, max(0, self.n_jobs - self.max_jobs_episode))
        else:
            # Training mode - sample random window of max_jobs_episode consecutive jobs
            max_start = max(0, self.n_jobs - self.max_jobs_episode)
            start_idx = int(self.np_random.integers(0, max_start + 1)) if max_start > 0 else 0
        end_idx = min(start_idx + self.max_jobs_episode, self.n_jobs)
        self._episode_indices = np.arange(start_idx, end_idx, dtype=np.int32)

        # Normalise submit times relative to the first job in the episode window
        ci = self._col_index
        first_submit = float(self._data[self._episode_indices[0], ci["submit_sec"]])
        self._episode_time_offset = first_submit

        # Pre-extract all submit times as a float64 array for fast comparison
        self._ep_submit_secs = (
            self._data[self._episode_indices, ci["submit_sec"]].astype(np.float64)
            - self._episode_time_offset
        )

        self._job_to_schedule: Optional[Dict] = None  # job currently presented to agent
        self._is_backfill: bool = False                # whether that job is a backfill candidate

        # Enqueue initial arrivals and find the first schedulable job
        self._advance_arrivals()
        self._determine_schedulable_job()
        return self._get_obs(), {}

    # ── Eligibility - single source of truth ─────────────────────────────────

    def _eligible_pools_mask(self, job: Dict,
                              against_capacity: bool = False) -> np.ndarray:
        """
        Compute a boolean mask of shape (N_POOLS,) indicating which pools
        can accept this job.

        Parameters
        ----------
        job : dict
            Job dictionary with nodes_req, cores_req, mem_req_mb, gpus_req.
        against_capacity : bool
            False (default): checks current free resources (_pfn, _pfc).
            True: checks pool maximum capacity - used by _is_permanently_infeasible
            to detect jobs that can never run regardless of cluster state.

        GPU rule:
            CPU jobs (gpus_req == 0) are eligible for ALL pools.
            GPU jobs (gpus_req > 0) require a pool with GPUs where
            nodes_req * gpus_per_node >= gpus_req.

        Physical capacity is always checked in addition to availability,
        making eligibility checks robust against infeasibility filter bypasses.
        """
        nodes  = job["nodes_req"]
        cores  = job["cores_req"]
        mem_gb = job["mem_req_mb"] / 1024.0
        gpus   = job["gpus_req"]

        avail_nodes = self._pool_nodes_cap if against_capacity else self._pfn
        avail_cores = self._pool_cores_cap if against_capacity else self._pfc

        # Nodes and cores must be available (current or max capacity)
        mask = (avail_nodes >= nodes) & (avail_cores >= cores)

        # Always enforce physical capacity - defence in depth against filter bypasses
        mask &= (self._pool_nodes_cap >= nodes) & (self._pool_cores_cap >= cores)

        # Memory: job's total memory must fit across all requested nodes
        if mem_gb > 0:
            mask &= (self._pool_mem_gb_cap * max(nodes, 1) >= mem_gb)

        # GPU constraint: only applied for jobs that request GPUs
        if gpus > 0:
            gpu_slots = (self._pool_gpu_slots_cap if against_capacity
                         else self._pfn * self._pool_gpus_cap)
            mask &= (self._pool_gpus_cap > 0) & (gpu_slots >= gpus)
        # gpus == 0: CPU job - any pool is eligible, including GPU nodes

        return mask

    def _is_permanently_infeasible(self, job: Dict) -> bool:
        """
        Return True if this job cannot be scheduled on any pool regardless
        of current cluster state.

        A job is permanently infeasible if its resource requirements exceed
        the maximum capacity of every pool (e.g. nodes_req > 1728 when standard
        pool is the largest, or gpus_req > 100 when GPU pool has 100 total slots).

        Infeasible jobs are discarded at arrival in _advance_arrivals, preventing
        them from becoming the FCFS head and blocking the scheduler indefinitely.
        Without this filter, a single impossible job forces the environment to
        simulate 14 days of events before timing out.
        """
        return not self._eligible_pools_mask(job, against_capacity=True).any()

    def _eligible_pools(self, job: Dict) -> List[str]:
        """Return list of pool names currently eligible for this job (for external use)."""
        mask = self._eligible_pools_mask(job)
        return [POOL_NAMES[i] for i in range(N_POOLS) if mask[i]]

    # ── Core mechanics ────────────────────────────────────────────────────────

    def _compute_shadow_time(self, head_job: Dict) -> float:
        """
        Estimate the earliest time at which the FCFS head job could start,
        assuming no new arrivals and running jobs complete in remaining-time order.

        Implements the standard EASY/Conservative shadow time computation:
        simulate future completions one by one, accumulating freed resources
        into a per-pool budget, and return the remaining time of the completion
        event that first makes the head job eligible.

        All four eligibility constraints are checked (nodes, cores, memory, GPUs)
        so that the shadow time is never underestimated for memory- or GPU-heavy
        jobs. The running list is already sorted by remaining time, so this is a
        single O(R) pass where R = len(running_jobs).

        Returns
        -------
        float
            Time delta (seconds from now) at which head_job could start.
            Returns float("inf") if head_job cannot start even after all
            running jobs complete (should not happen after infeasibility filter).
        """
        nodes  = head_job["nodes_req"]
        cores  = head_job["cores_req"]
        mem_gb = head_job["mem_req_mb"] / 1024.0
        gpus   = head_job["gpus_req"]

        # Accumulate freed resources pool-by-pool as simulated completions happen.
        # Start from current free resources; running_jobs is sorted by remaining time.
        sim_nodes = dict(self.pool_free_nodes)
        sim_cores = dict(self.pool_free_cores)
        sim_gpus  = self.free_gpu_slots  # total free GPU slots across cluster

        for job in self.running_jobs:
            pool = job["pool"]
            spec = POOL_SPECS[pool]

            sim_nodes[pool] += job["nodes_req"]
            sim_cores[pool] += job["nodes_req"] * spec["cores_per_node"]
            if spec["gpus"] > 0:
                sim_gpus += job["nodes_req"] * spec["gpus"]

            # Check if head_job can now fit in any pool
            for i, p in enumerate(POOL_NAMES):
                pspec = POOL_SPECS[p]

                # Nodes and cores
                if sim_nodes[p] < nodes or sim_cores[p] < cores:
                    continue
                # Physical capacity (defence in depth)
                if self._pool_nodes_cap[i] < nodes or self._pool_cores_cap[i] < cores:
                    continue
                # Memory
                if mem_gb > 0 and pspec["mem_gb"] * max(nodes, 1) < mem_gb:
                    continue
                # GPUs
                if gpus > 0:
                    if pspec["gpus"] == 0:
                        continue
                    if sim_nodes[p] * pspec["gpus"] < gpus:
                        continue

                # Head job fits in pool p after this completion event
                return job["remaining"]

        return float("inf")  # head job cannot start even after all completions

    def _advance_arrivals(self):
        """
        Enqueue all jobs whose submit time is <= current_time.

        Jobs are inserted into pending_jobs in FCFS order (sorted by submit_sec)
        using bisect for O(log n) insertion.

        Filtering (both filters are applied before the feasibility check):
        - Jobs with run_time <= 0 or wallclock_req <= 0 are discarded (data
          quality: zero-duration jobs would complete instantly, granting free
          throughput rewards without any real scheduling decision).
        - Permanently infeasible jobs (resource requirements exceed every pool's
          max capacity) are silently discarded and never enter the queue.
        """
        n_ep = len(self._episode_indices)
        while self.job_idx < n_ep:
            if self._ep_submit_secs[self.job_idx] <= self.current_time:
                global_idx = int(self._episode_indices[self.job_idx])
                job = self._row_to_job(global_idx)

                # Data quality filter: discard zero/negative duration jobs
                if job["run_time"] <= 0.0 or job["wallclock_req"] <= 0.0:
                    self.job_idx += 1
                    continue

                if not self._is_permanently_infeasible(job):
                    key = job["submit_sec"]
                    pos = bisect.bisect_right(self._pending_keys, key)
                    self._pending_keys.insert(pos, key)
                    self.pending_jobs.insert(pos, job)
                self.job_idx += 1
            else:
                break  # jobs are sorted by submit time - safe to stop here

    def _row_to_job(self, row_idx: int) -> Dict:
        """
        Convert a dataset row into a job dictionary.

        Only job-intrinsic fields are included. User/account/partition features
        have been removed to prevent dataset leakage and identity-based bias.

        submit_sec is made episode-relative (0 = first job's submit time)
        so that all time calculations within an episode are consistent.
        """
        ci  = self._col_index
        row = self._data[row_idx]
        return {
            "job_id":        row_idx,
            "submit_sec":    float(row[ci["submit_sec"]]) - self._episode_time_offset,
            "wallclock_req": float(row[ci["wallclock_req"]]),  # requested walltime (s)
            "run_time":      float(row[ci["run_time"]]),        # actual execution time (s)
            "nodes_req":     int(row[ci["nodes_req"]]),
            "cores_req":     int(row[ci["processors_req"]]),
            "gpus_req":      int(row[ci["gpus_req"]]),
            "mem_req_mb":    float(row[ci["mem_req"]]),
            "qos":           float(row[ci["qos_enc"]]),
            "age":           0.0,  # time spent waiting in queue (updated in _advance_time)
        }

    def _determine_schedulable_job(self) -> bool:
        """
        Find the next job to present to the agent using FCFS + conservative backfill.

        Algorithm:
        1. Try the FCFS head job - if it has an eligible pool, present it.
        2. If the head is blocked, compute the shadow time and scan queue[1:]
           for the shortest eligible job whose wallclock_req <= shadow_time.
           The scan result (including shadow_time) is cached and only
           invalidated when the cluster state changes (completion or arrival).
        3. If nothing is schedulable, advance simulation time to the next
           event and repeat.

        The backfill cache is the key performance optimisation: when the cluster
        is full and we are waiting for a job to complete, _advance_time is called
        repeatedly but the O(R) shadow_time computation and O(Q) backfill scan
        are only redone after each state-changing event.

        Returns True if a schedulable job was found, False if the episode ends
        (all jobs processed or 14-day timeout reached).
        """
        _last_completed = self.jobs_completed
        _last_arrived   = self.job_idx
        _backfill_cache: Optional[Dict] = None
        _cache_valid    = False

        while True:
            self._advance_arrivals()
            self._complete_jobs()

            # Episode complete: all jobs have arrived, been queued, and finished
            if (self.job_idx >= len(self._episode_indices)
                    and not self.pending_jobs
                    and not self.running_jobs):
                self._job_to_schedule = None
                return False

            # Invalidate backfill cache whenever cluster state changes
            if self.jobs_completed != _last_completed or self.job_idx != _last_arrived:
                _cache_valid    = False
                _last_completed = self.jobs_completed
                _last_arrived   = self.job_idx

            if self.pending_jobs:
                # 1. FCFS head - O(1) lookup since list is already sorted
                head = self.pending_jobs[0]
                if self._eligible_pools_mask(head).any():
                    self._job_to_schedule = head
                    self._is_backfill = False
                    return True

                # 2. Conservative backfill - only re-scan when state changed
                if self.backfill_enabled and len(self.pending_jobs) > 1:
                    if not _cache_valid:
                        # Compute shadow time: earliest moment head job could start.
                        # Backfill candidates must finish before this deadline.
                        shadow_time = self._compute_shadow_time(head)

                        best_job, best_wt = None, float("inf")
                        for job in self.pending_jobs[1:]:
                            # Conservative constraint: candidate must finish before
                            # the head job would have resources to start.
                            if job["wallclock_req"] > shadow_time:
                                continue
                            if (job["wallclock_req"] < best_wt
                                    and self._eligible_pools_mask(job).any()):
                                best_job = job
                                best_wt  = job["wallclock_req"]
                        _backfill_cache = best_job
                        _cache_valid    = True

                    if _backfill_cache is not None:
                        self._job_to_schedule = _backfill_cache
                        self._is_backfill = True
                        return True

            # 3. Nothing schedulable - advance to next event (arrival or completion)
            advanced = self._advance_time()
            if advanced == 0.0 and not self.running_jobs and not self.pending_jobs:
                self._job_to_schedule = None
                return False

            # Hard timeout - terminates pathological episodes without blocking workers
            if self.current_time >= EPISODE_TIMEOUT_S:
                self._job_to_schedule = None
                return False

            _cache_valid = False  # time advanced - running jobs may have completed

    def _advance_time(self) -> float:
        """
        Advance the simulation clock to the next event (arrival or completion).

        This is the core of the event-driven simulation. Rather than stepping
        through time at fixed intervals, the clock jumps directly to whichever
        event happens next:
        - Next job arrival:    from _ep_submit_secs[job_idx]
        - Next job completion: from _running_keys[0] (smallest remaining time)

        After advancing, pending job ages are incremented and running job
        remaining times are decremented. Remaining times are clamped to 0.0
        to prevent floating-point drift into negative values after many advances.

        The uniform subtraction of delta from all _running_keys preserves their
        relative sort order (subtracting a constant from all elements cannot
        change which is smallest), so no re-sort is needed.

        Returns the time delta elapsed (0.0 if no advance was possible).
        """
        n_ep = len(self._episode_indices)
        next_arrival    = (self._ep_submit_secs[self.job_idx]
                           if self.job_idx < n_ep else float("inf"))
        next_completion = self._running_keys[0] if self.running_jobs else float("inf")

        dt_arrival    = (next_arrival - self.current_time
                         if next_arrival > self.current_time else float("inf"))
        dt_completion = next_completion

        dt = min(dt_arrival, dt_completion)
        if dt == float("inf") or dt <= 0.0:
            return 0.0

        delta = dt
        self.current_time += delta

        if delta > 0.0:
            for j in self.pending_jobs:
                j["age"] += delta
            # Uniform subtraction preserves sort order - no re-sort needed.
            # Clamp to 0.0 to prevent floating-point drift into negative values.
            for i in range(len(self.running_jobs)):
                r = max(0.0, self.running_jobs[i]["remaining"] - delta)
                self.running_jobs[i]["remaining"] = r
                self._running_keys[i]             = r

        return delta

    def _assign_job(self, job: Dict, pool: str):
        """
        Assign a job to a pool and update cluster resource state.

        Removes the job from the pending queue, deducts its resource footprint
        from the chosen pool (whole nodes are allocated, not individual cores),
        and inserts it into the running list sorted by run_time.

        Waste metrics are computed here at assignment time:
        - core_waste: fraction of allocated cores not actually requested
        - mem_waste:  fraction of allocated memory not actually requested
        - gpu_waste:  fraction of allocated GPU slots not actually requested (GPU pool only)
        """
        job_id = job["job_id"]
        for i, j in enumerate(self.pending_jobs):
            if j["job_id"] == job_id:
                self.pending_jobs.pop(i)
                self._pending_keys.pop(i)
                break

        spec           = POOL_SPECS[pool]
        nodes_used     = job["nodes_req"]
        cores_consumed = nodes_used * spec["cores_per_node"]  # whole-node allocation

        # Deduct from both Python dicts (for readability) and numpy mirrors (for speed)
        self.pool_free_nodes[pool] -= nodes_used
        self.pool_free_cores[pool] -= cores_consumed
        pi = self._pool_idx[pool]
        self._pfn[pi] -= nodes_used
        self._pfc[pi] -= cores_consumed

        if spec["gpus"] > 0:
            self.free_gpu_slots -= nodes_used * spec["gpus"]

        self.jobs_started += 1

        # Waste = (allocated - requested) / allocated
        core_waste = (cores_consumed - job["cores_req"]) / max(cores_consumed, 1)
        mem_waste  = (
            max(0.0, spec["mem_gb"] * nodes_used - job["mem_req_mb"] / 1024.0)
            / (spec["mem_gb"] * nodes_used)
            if nodes_used > 0 else 0.0
        )
        gpu_waste = 0.0
        if spec["gpus"] > 0:
            allocated_gpus = nodes_used * spec["gpus"]
            gpu_waste = (allocated_gpus - job["gpus_req"]) / max(allocated_gpus, 1)

        running_job = {
            **job,
            "pool":       pool,
            "start_time": self.current_time,
            "remaining":  job["run_time"],  # decremented by _advance_time
            "core_waste": core_waste,
            "mem_waste":  mem_waste,
            "gpu_waste":  gpu_waste,
        }
        # Insert into running list sorted by remaining time - O(log n) via bisect
        key = job["run_time"]
        pos = bisect.bisect_right(self._running_keys, key)
        self._running_keys.insert(pos, key)
        self.running_jobs.insert(pos, running_job)

    def _complete_jobs(self) -> float:
        """
        Remove all jobs whose remaining time has reached zero.

        The threshold is 1e-6 rather than 0.0 to tolerate floating-point
        rounding errors after many _advance_time calls.

        Since running_jobs is sorted by remaining time, completed jobs are
        always at index 0 - each removal is O(1) for the key list pop.
        Resources are immediately restored to the pool.

        Returns the cumulative throughput reward (eps per completed job).
        """
        throughput_reward = 0.0
        while self.running_jobs and self._running_keys[0] <= 1e-6:
            job = self.running_jobs.pop(0)
            self._running_keys.pop(0)

            # Restore resources to the pool
            spec_r = POOL_SPECS[job["pool"]]
            self.pool_free_nodes[job["pool"]] += job["nodes_req"]
            self.pool_free_cores[job["pool"]] += job["nodes_req"] * spec_r["cores_per_node"]
            pi = self._pool_idx[job["pool"]]
            self._pfn[pi] += job["nodes_req"]
            self._pfc[pi] += job["nodes_req"] * spec_r["cores_per_node"]

            if spec_r["gpus"] > 0:
                self.free_gpu_slots += job["nodes_req"] * spec_r["gpus"]

            self.jobs_completed += 1

            # Accumulate episode metrics
            wait_time  = max(0.0, job["start_time"] - job["submit_sec"])
            turnaround = max(0.0, self.current_time - job["submit_sec"])
            slowdown   = turnaround / max(job["wallclock_req"], 1.0)

            self.total_wait_time  += wait_time
            self.total_turnaround += turnaround
            self.total_slowdown   += slowdown
            self.total_core_waste += job["core_waste"]
            self.total_mem_waste  += job["mem_waste"]
            self.total_gpu_waste  += job["gpu_waste"]

            throughput_reward += self.eps

        return throughput_reward

    def _lookahead_bonus(self) -> float:
        """
        Return a small bonus if the FCFS head job is schedulable after
        the current assignment frees or utilises resources.

        Encourages the agent to prefer assignments that unblock the queue
        head (improving fairness) over pure backfilling. Uses pending_jobs[0]
        which is always the FCFS head - O(1).
        """
        if not self.pending_jobs:
            return 0.0
        return self.eps_look if self._eligible_pools_mask(self.pending_jobs[0]).any() else 0.0

    # ── Observation ───────────────────────────────────────────────────────────

    def _get_obs(self) -> Dict:
        """
        Build the flat observation vector for the current simulation state.

        All values are normalised to [0, 1] and written into a pre-allocated
        buffer (self._obs_buf) to avoid per-step memory allocation.

        The observation has 7 sections (369 features total for window_size=32):

        1. Pending queue window (32 * 7 = 224 features):
           The job to schedule is placed first, followed by FCFS queue jobs.
           Each job: nodes, cores, GPUs, memory, walltime, QoS, age.
           (user_freq / account_freq / partition_enc removed)

        2. Running jobs window (16 * 7 = 112 features):
           The 16 running jobs with smallest remaining time (soonest to finish).
           Each job: remaining time, nodes, cores, one-hot pool indicator.

        3. Queue aggregate statistics (8 features):
           Mean/max walltime, mean/max nodes, GPU job fraction, small job
           fraction, large job fraction, queue length (all normalised).

        4. Pool release times (4 features):
           Minimum remaining time across all running jobs in each pool.

        5. Backfill flag (1 feature):
           1.0 if the current job is a backfill candidate, 0.0 if FCFS head.

        6. Eligible pool mask (4 features):
           Explicit feasibility bits for the current job (one per pool).
           Helps the critic reason about which actions are valid without
           depending solely on the action mask applied to the policy head.
        
        6.5 Memory fit features (4 features):
           For each pool, the fraction of the job's requested memory that would
           fit within that pool's total memory capacity (0.0 if job requests no memory).

        7. Cluster state (12 features):
           Free cores and free nodes per pool (8), GPU slot utilization (1),
           global core utilization (1), queue pressure (1), elapsed time (1).

        8. Action mask (N_ACTIONS features, returned separately in the dict):
           1.0 for valid pool assignments, 0.0 for invalid ones. Applied by
           the PPO policy to the action logits before sampling.
        """
        buf = self._obs_buf
        buf[:] = 0.0  # zero the pre-allocated buffer

        # ── 1. Pending queue window ────────────────────────────────────────────
        if self._job_to_schedule is not None:
            jts_id = self._job_to_schedule["job_id"]
            # Place the job-to-schedule first; fill remaining slots from FCFS queue.
            # The head job is almost always pending_jobs[0], but during backfill it
            # may be at a different index - hence the id-based exclusion.
            window = [self._job_to_schedule]
            for j in self.pending_jobs:
                if j["job_id"] != jts_id:
                    window.append(j)
                    if len(window) == self.window_size:
                        break
        else:
            window = self.pending_jobs[:self.window_size]

        off = 0
        for job in window:
            buf[off]   = job["nodes_req"]     / max(TOTAL_NODES, 1)
            buf[off+1] = job["cores_req"]     / max(MAX_CORES, 1)
            buf[off+2] = job["gpus_req"]      / max(MAX_GPUS, 1)
            buf[off+3] = job["mem_req_mb"]    / max(MAX_MEM_MB, 1)
            buf[off+4] = job["wallclock_req"] / MAX_WALLTIME_S
            buf[off+5] = job["qos"]           / 2.0
            buf[off+6] = min(job["age"] / MAX_WAIT_REF_S, 1.0)
            off += JOB_FEATS
        # Unused slots remain 0.0 (zero-padding for short queues)

        # ── 2. Running jobs window ─────────────────────────────────────────────
        # running_jobs is sorted by remaining time - first entries finish soonest
        off = self._jw_end
        for job in self.running_jobs[:RUN_WINDOW]:
            pool_base      = off + 3 + self._pool_idx[job["pool"]]
            buf[off]       = min(job["remaining"] / MAX_WALLTIME_S, 1.0)
            buf[off+1]     = job["nodes_req"] / max(TOTAL_NODES, 1)
            buf[off+2]     = job["cores_req"] / max(MAX_CORES, 1)
            buf[pool_base] = 1.0   # one-hot pool indicator (positions 3-6)
            off += RUN_FEATS

        # ── 3. Queue aggregate statistics ─────────────────────────────────────
        off = self._rw_end
        if self.pending_jobs:
            walltimes = np.fromiter((j["wallclock_req"] for j in self.pending_jobs),
                                    dtype=np.float32, count=len(self.pending_jobs))
            nodes_all = np.fromiter((j["nodes_req"] for j in self.pending_jobs),
                                    dtype=np.float32, count=len(self.pending_jobs))
            q_len   = len(self.pending_jobs)
            n_gpu   = sum(1 for j in self.pending_jobs if j["gpus_req"] > 0)
            n_small = sum(1 for j in self.pending_jobs if j["nodes_req"] <= 4)
            n_large = sum(1 for j in self.pending_jobs if j["nodes_req"] > 16)
            buf[off]   = min(float(walltimes.mean()) / MAX_WALLTIME_S, 1.0)
            buf[off+1] = min(float(walltimes.max())  / MAX_WALLTIME_S, 1.0)
            buf[off+2] = min(float(nodes_all.mean()) / TOTAL_NODES,    1.0)
            buf[off+3] = min(float(nodes_all.max())  / TOTAL_NODES,    1.0)
            buf[off+4] = min(n_gpu   / max(q_len, 1), 1.0)
            buf[off+5] = min(n_small / max(q_len, 1), 1.0)
            buf[off+6] = min(n_large / max(q_len, 1), 1.0)
            buf[off+7] = min(q_len   / 500.0,         1.0)

        # ── 4. Pool release times ──────────────────────────────────────────────
        # Single O(n) pass over running_jobs - avoids O(n * n_pools) nested loops
        off = self._agg_end
        pool_min_rem: Dict[str, float] = {}
        for j in self.running_jobs:
            p, r = j["pool"], j["remaining"]
            if p not in pool_min_rem or r < pool_min_rem[p]:
                pool_min_rem[p] = r
        for i, pool_name in enumerate(POOL_NAMES):
            if pool_name in pool_min_rem:
                buf[off + i] = min(pool_min_rem[pool_name] / MAX_WALLTIME_S, 1.0)

        # ── 5. Backfill flag ───────────────────────────────────────────────────
        buf[self._rel_end] = 1.0 if self._is_backfill else 0.0

        # ── 6. Eligible pool mask ──────────────────────────────────────────────
        # Explicit feasibility bits help the critic reason about action validity.
        # The action_mask enforces constraints on the policy head, but the critic
        # receives no such enforcement - providing these bits directly allows it
        # to correctly value states where some actions are infeasible.
        if self._job_to_schedule is not None:
            elig = self._eligible_pools_mask(self._job_to_schedule).astype(np.float32)
        else:
            elig = np.ones(N_ACTIONS, dtype=np.float32)
        buf[self._bf_end : self._elig_end] = elig

        # ── 6.5. Memory fit ratio per pool ────────────────────────────────────
        # mem_fit_ratio[p] = mem_req / (nodes_req * pool_mem_gb)
        # Encodes how well this job's memory demand matches each pool.
        # Values close to 1.0 mean the pool is a tight fit (efficient).
        # Values close to 0.0 mean massive overallocation (wasteful).
        # 0.0 also means the job doesn't fit (ineligible) - combined with
        # the eligible mask the critic can distinguish the two cases.
        off = self._elig_end
        if self._job_to_schedule is not None:
            j       = self._job_to_schedule
            mem_req_gb = j["mem_req_mb"] / 1024.0
            nodes   = max(j["nodes_req"], 1)
            for pi, pool_name in enumerate(POOL_NAMES):
                pool_mem_total = POOL_SPECS[pool_name]["mem_gb"] * nodes
                if pool_mem_total > 0 and mem_req_gb <= pool_mem_total:
                    buf[off + pi] = mem_req_gb / pool_mem_total
                else:
                    buf[off + pi] = 0.0   # doesn't fit or zero memory

        # ── 7. Cluster state ───────────────────────────────────────────────────
        off = self._mf_end                                    # ← era self._elig_end
        for i, (name, _) in enumerate(POOL_SPECS.items()):
            buf[off + i*2]     = self.pool_free_cores[name] / self._pool_max_cores[i]
            buf[off + i*2 + 1] = self.pool_free_nodes[name] / self._pool_nodes_cap[i]
        off2 = off + N_POOLS * 2
        buf[off2]   = self.free_gpu_slots / self._max_gpu_slots          # GPU utilization
        used_cores  = self._total_cores - sum(self.pool_free_cores.values())
        buf[off2+1] = used_cores / self._total_cores                     # global core utilization
        buf[off2+2] = min(len(self.pending_jobs) / 200.0, 1.0)          # queue pressure
        buf[off2+3] = min(self.current_time / (86400.0 * 30), 1.0)      # elapsed simulation time

        # ── 8. Action mask ─────────────────────────────────────────────────────
        if self._job_to_schedule is not None:
            mask = self._eligible_pools_mask(self._job_to_schedule).astype(np.float32)
            if mask.sum() == 0:
                mask = np.ones(N_ACTIONS, dtype=np.float32)  # fallback: allow all
        else:
            mask = np.ones(N_ACTIONS, dtype=np.float32)

        np.clip(buf, 0.0, 1.0, out=buf)  # in-place clip - avoids extra allocation
        return {"obs": buf.copy(), "action_mask": mask}

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self, action: int) -> Tuple:
        """
        Execute one scheduling decision and advance the simulation.

        The agent selects a pool (action 0-3). If valid, the job is assigned
        and a shaped reward is returned. If invalid, a -1.0 penalty applies.

        Reward components:
            r_wait  = -alpha * min(wait_time / 24h, 1.0)
            r_core  = -beta  * core_waste_fraction
            r_mem   = -gamma * mem_waste_fraction
            r_gpu   = -delta * gpu_waste_fraction
            r_look  = +eps_look if FCFS head is now schedulable
            r_thru  = +eps for each job that completes during time advance

        Final normalisation:
            reward = reward / 10.0   (helps critic convergence)
            reward = clip(reward, -8, 8)
        """
        reward = 0.0

        if self._job_to_schedule is not None:
            target_pool = ACTION_TO_POOL[action]
            mask        = self._eligible_pools_mask(self._job_to_schedule)

            if mask[self._pool_idx[target_pool]]:
                
                #head_job = self.pending_jobs[0] if self.pending_jobs else None
                #head_age = head_job["age"] if head_job else 0.0
                #r_wait = -self.alpha * min(head_age / MAX_WAIT_REF_S, 1.0)
                
                head_job = self.pending_jobs[0] if self.pending_jobs else None
                head_age = head_job["age"] if head_job else 0.0
                job_age  = self._job_to_schedule["age"]

                r_wait = -self.alpha * (
                    0.8 * min(head_age / MAX_WAIT_REF_S, 1.0) +
                    0.2 * min(job_age  / MAX_WAIT_REF_S, 1.0)
)
                
                self._assign_job(self._job_to_schedule, target_pool)

                self._job_to_schedule_pool = target_pool

                # Locate the newly assigned job in the running list for waste metrics
                running = self.running_jobs[
                    next(i for i, j in enumerate(self.running_jobs)
                         if j["job_id"] == self._job_to_schedule["job_id"])
                ]
                r_core  = -self.beta  * running["core_waste"]
                r_mem   = -self.gamma * running["mem_waste"]
                r_gpu   = -self.delta * running["gpu_waste"]
                r_look  = self._lookahead_bonus()

                occupancy  = 1.0 - (self.pool_free_nodes[target_pool] /
                        POOL_SPECS[target_pool]["nodes"])
                r_scarcity = -POOL_SCARCITY_WEIGHT[target_pool] * occupancy

                reward += r_wait + r_core + r_mem + r_gpu + r_look + r_scarcity
            else:
                reward -= 3.0  # invalid action penalty

        # Collect throughput bonuses from jobs completing during time advance
        reward += self._complete_jobs()

        # Normalise reward scale to help the critic learn and reduce gradient explosion
        reward = reward / 10.0
        reward = float(np.clip(reward, -8.0, 8.0))

        has_next    = self._determine_schedulable_job()
        max_reached = self.jobs_started >= self.max_jobs_episode
        timeout     = self.current_time >= EPISODE_TIMEOUT_S
        terminated  = (not has_next) or max_reached or timeout
        truncated   = False
        self.step_count += 1

        info = {
            "jobs_completed":    self.jobs_completed,
            "jobs_started":      self.jobs_started,
            "pending_jobs":      len(self.pending_jobs),
            "running_jobs":      len(self.running_jobs),
            "current_time_days": self.current_time / 86400.0,
            "pool_free_nodes":   dict(self.pool_free_nodes),
            "is_backfill":       self._is_backfill,
        }
        return self._get_obs(), reward, terminated, truncated, info

    # ── Metrics ───────────────────────────────────────────────────────────────

    def get_metrics(self) -> Dict:
        """
        Return episode-level scheduling performance metrics averaged over
        all completed jobs. Used for evaluation and baseline comparison.
        """
        n = max(self.jobs_completed, 1)
        return {
            "jobs_completed":     self.jobs_completed,
            "jobs_started":       self.jobs_started,
            "avg_wait_time_h":    self.total_wait_time  / n / 3600.0,
            "avg_turnaround_h":   self.total_turnaround / n / 3600.0,
            "avg_slowdown":       self.total_slowdown   / n,
            "avg_core_waste_pct": self.total_core_waste / n * 100.0,
            "avg_mem_waste_pct":  self.total_mem_waste  / n * 100.0,
            "avg_gpu_waste_pct":  self.total_gpu_waste  / n * 100.0,
        }

    def render(self, mode="human", last_action=None):
        if mode != "human":
            return

        ACTION_NAMES  = {0: "standard", 1: "large", 2: "huge", 3: "gpu"}
        bestfit_order = ["standard", "large", "huge", "gpu"]
        status = "BACKFILL" if self._is_backfill else "FCFS HEAD"

        print(f"\n{'='*100}")
        print(f"Simulation Time: {self.current_time/86400:7.2f} days  |  "
            f"Pending: {len(self.pending_jobs):4d}  |  "
            f"Running: {len(self.running_jobs):3d}  |  "
            f"Completed: {self.jobs_completed:6d}")
        print(f"{'='*100}")

        if self._job_to_schedule:
            j       = self._job_to_schedule
            eligible = self._eligible_pools(j)
            mem_req_gb = j['mem_req_mb'] / 1024.0

            print(f"→ {status} Job to schedule:")
            print(f"   Nodes: {j['nodes_req']:4d}  |  "
                f"Cores: {j['cores_req']:5d}  |  "
                f"GPUs: {j['gpus_req']:3d}  |  "
                f"Mem: {mem_req_gb:7.1f} GB  |  "
                f"Walltime: {j['wallclock_req']/3600:6.1f}h  |  "
                f"Age: {j['age']/3600:5.1f}h")
            print(f"   Eligible pools: {eligible}")

            if last_action is not None:
                chosen_pool = ACTION_NAMES.get(last_action, "???")
                is_valid    = chosen_pool in eligible
                optimal     = next((p for p in bestfit_order if p in eligible), None)

                decision_str = f"CHOSEN → {chosen_pool.upper()}"
                if not is_valid:
                    decision_str += "  ✗ INVALID (penalty -3.0)"
                elif optimal and chosen_pool != optimal:
                    decision_str += f"  ⚠ suboptimal (best-fit seria '{optimal}')"
                else:
                    decision_str += "  ✓ optimal (best-fit)"
                print(f"   {decision_str}")

                # Tabela com memória - o critério real de diferenciação
                print(f"\n   {'Pool':<10} {'Mem/node':>9} {'Mem req':>9} {'Mem waste':>10} "
                    f"{'Cores/node':>11} {'Core waste':>11} {'Free nodes':>11}")
                print(f"   {'-'*75}")
                for pool in ["standard", "large", "huge", "gpu"]:
                    spec           = POOL_SPECS[pool]
                    alloc_cores    = j['nodes_req'] * spec['cores_per_node']
                    alloc_mem_gb   = j['nodes_req'] * spec['mem_gb']
                    core_waste_pct = (alloc_cores  - j['cores_req'])  / max(alloc_cores,  1) * 100
                    mem_waste_pct  = (alloc_mem_gb - mem_req_gb)       / max(alloc_mem_gb, 1) * 100

                    if pool not in eligible:
                        status_str = "  (ineligible)"
                    elif pool == chosen_pool:
                        status_str = "  ◄ CHOSEN"
                    elif pool == optimal:
                        status_str = "  ← best-fit"
                    else:
                        status_str = ""

                    print(f"   {pool:<10} "
                        f"{spec['mem_gb']:>7.0f} GB  "
                        f"{mem_req_gb:>7.1f} GB  "
                        f"{mem_waste_pct:>9.1f}%  "
                        f"{spec['cores_per_node']:>10d}  "
                        f"{core_waste_pct:>10.1f}%  "
                        f"{self.pool_free_nodes[pool]:>10d}"
                        f"{status_str}")
        else:
            print(f"→ No job to schedule (advancing time)")

        print(f"\n{'='*100}")