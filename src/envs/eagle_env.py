"""
Eagle HPC Scheduling Environment
======================================
Clean separation of concerns:
  - Job scheduling : FCFS + easy backfilling
  - Resource allocation : DRL PPO (agent)

Architecture:
  The agent is only called when there is a real allocation decision to make.
  The environment determines which job to allocate next:

    1. Does head job have eligible pools?
       YES -> present head job to agent
    2. No. Is there a backfill candidate in queue[1:]?
       YES -> present shortest eligible job that fits within shadow time
    3. No. Advance time to next event (no agent intervention)

  The agent decides which pool to assign the presented job to, or whether
  to defer it until a better pool becomes available.

  Action space: Discrete(5)
    0 = standard
    1 = large
    2 = huge
    3 = gpu
    4 = defer  (dynamic delay: waits until best eligible pool releases a node)

Observation space (388 features total with window_size=32):
  [32 x 7]   pending queue window  - top jobs in FCFS order
  [16 x 8]   running jobs window   - jobs closest to completion
  [     8]   queue aggregate stats - mean/max walltime, nodes, gpu/small/large fractions
  [     4]   pool release times    - min remaining time per pool
  [     1]   backfill flag         - 1 if current job is a backfill candidate
  [     4]   eligible pools mask   - explicit feasibility bits for current job
  [     4]   mem fit ratio per pool - job mem_req / (nodes_req * pool_mem_gb)
  [     3]   defer features        - wait time norm, n_defers norm, defer cost
  [    12]   cluster state         - free cores/nodes per pool, GPU util, queue pressure

"""

import bisect
import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from typing import Dict, List, Optional, Tuple
from src.utils.envs_warmup import warmup_cluster, is_synthetic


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

# Agent action indices
ACTION_STANDARD = 0
ACTION_LARGE    = 1
ACTION_HUGE     = 2
ACTION_GPU      = 3
ACTION_DEFER    = 4
N_ACTIONS       = 5

ACTION_TO_POOL = {
    ACTION_STANDARD: "standard",
    ACTION_LARGE:    "large",
    ACTION_HUGE:     "huge",
    ACTION_GPU:      "gpu",
}

POOL_TO_ACTION = {v: k for k, v in ACTION_TO_POOL.items()}

# Maximum number of times a single job may be deferred before forced allocation.
MAX_DEFERS = 3

# Normalisation constants used to scale raw values into [0, 1] for observations.
MAX_WALLTIME_S  = 86400.0 * 7   # 7-day max walltime
MAX_CORES       = 91296          # total cores across all pools
MAX_MEM_MB      = 768 * 1024     # max memory per node in MB (huge/gpu pool)
MAX_WAIT_REF_S  = 24 * 3600.0   # 24h reference for wait time normalisation
MAX_GPUS        = 128            # upper bound for GPU requests

# Hard episode timeout: if simulated time exceeds EPISODE_TIMEOUT_S days, terminate the episode.
# Prevents a single worker from blocking indefinitely on pathological windows.
EPISODE_TIMEOUT_S = 45 * 86400.0

# Observation space dimensions
JOB_FEATS           = 7    # per pending job: nodes, cores, GPUs, mem, walltime, QoS, age
RUN_FEATS           = 8    # per running job: remaining, nodes, cores, one-hot pool (4 bits)
RUN_WINDOW          = 16   # number of running jobs shown (soonest to complete)
QUEUE_AGG_FEATS     = 8    # aggregate queue statistics
POOL_RELEASE_FEATS  = 4    # min remaining time per pool
IS_BACKFILL_FEATS   = 1    # 1 if current job is a backfill candidate
ELIGIBLE_MASK_FEATS = 4    # feasibility bits for the current job (one per pool)
MEM_FIT_FEATS       = 4    # mem_req / (nodes_req * pool_mem_gb) per pool
DEFER_FEATS         = 3    # wait_norm, n_defers_norm, defer_cost_norm
CLUSTER_FEATS       = 12   # free cores/nodes per pool, GPU util, core util, queue pressure, time

POOL_SCARCITY_WEIGHT = {
    "standard": 0.00,
    "large":    0.10,
    "huge":     0.40,
    "gpu":      0.35,
}


class EagleHPCEnv(gym.Env):
    """
    Eagle HPC scheduling environment.

    Implements a discrete-event simulation of the Eagle HPC cluster.
    The environment handles job arrivals, FCFS ordering, easy
    backfilling, and resource tracking. The agent decides which pool to
    assign each schedulable job to, or whether to defer it.

    Key design decisions:
    - Jobs permanently infeasible (exceed every pool's max capacity) are
      discarded at arrival, so they never block the scheduler.
    - Jobs with run_time <= 0 or wallclock_req <= 0 are discarded at arrival
      (data quality filter).
    - Time advances are event-driven: the clock jumps to the next arrival or
      completion event with no fixed step size.
    - The pending queue and running list are kept sorted via bisect inserts,
      avoiding O(n log n) re-sorts on every step.
    - Easy backfill enforces the shadow-time constraint: a candidate
      must complete before the FCFS head job could start.
    - Defer action: the agent may delay a job until the best-fit pool releases
      a node, with an anti-starvation guard (MAX_DEFERS, 50% walltime limit).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()
        config = config or {}

        self.window_size      = config.get("window_size",      32)
        self.max_jobs_episode = config.get("max_jobs_episode", 5000)
        self.backfill_enabled = config.get("backfill_enabled", True)
        self.eval_start_idx   = config.get("eval_start_idx",   None)

        # Reward weights
        self.alpha    = config.get("alpha",    0.50)  # wait time penalty
        self.beta     = config.get("beta",     0.05)  # core waste 
        self.gamma    = config.get("gamma",    0.50)  # memory waste penalty
        self.delta    = config.get("delta",    0.20)  # GPU waste penalty
        self.eps      = config.get("eps",      0.00)  # throughput bonus per completed job
        self.eps_look = config.get("eps_look", 0.20)  # lookahead bonus when head becomes schedulable

        self.warmup_node_utilization = config.get("warmup_node_utilization", 0.0)
        self.warmup_seed             = config.get("warmup_seed",             None)
        self.warmup_verbose          = config.get("warmup_verbose",          False)

        # Dataset loading: from Ray object store (training) or parquet file (evaluation).
        data_ref = config.get("data_ref", None)
        if data_ref is not None:
            import ray
            payload         = ray.get(data_ref)
            self._data      = payload["data"]
            self._col_index = payload["col_index"]
            self.n_jobs     = len(self._data)
        else:
            parquet_path = config.get("parquet_path")
            if parquet_path is None:
                raise ValueError("config must include 'parquet_path' or 'data_ref'")
            self._load_data(parquet_path)

        self._build_spaces()

        # Pre-compute pool capacity arrays (constant throughout training).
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

        # Pre-allocated observation buffer: reused every step to avoid GC pressure.
        self._obs_buf   = np.zeros(self._obs_dim, dtype=np.float32)
        self._jw_end    = self.window_size * JOB_FEATS
        self._rw_end    = self._jw_end    + RUN_WINDOW * RUN_FEATS
        self._agg_end   = self._rw_end    + QUEUE_AGG_FEATS
        self._rel_end   = self._agg_end   + POOL_RELEASE_FEATS
        self._bf_end    = self._rel_end   + IS_BACKFILL_FEATS
        self._elig_end  = self._bf_end    + ELIGIBLE_MASK_FEATS
        self._mf_end    = self._elig_end  + MEM_FIT_FEATS
        self._defer_end = self._mf_end    + DEFER_FEATS
        self._render_job      = None
        self._render_eligible = None
        self._render_pool_free_nodes = None

    # ── Initialisation ────────────────────────────────────────────────────────

    def _load_data(self, parquet_path: str):
        """
        Load and preprocess the workload dataset from a parquet file.

        Only job-intrinsic features are retained. User/account/partition fields
        are intentionally excluded to prevent dataset leakage and identity bias.
        The result is stored as a float32 numpy array for fast row-level access.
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

        Observation: flat float32 vector of length obs_dim clipped to [0, 1],
        plus an action_mask vector of length N_ACTIONS (5).
        Action: Discrete(5) - four pool indices plus defer.
        """
        self._obs_dim = (
            self.window_size * JOB_FEATS
            + RUN_WINDOW * RUN_FEATS
            + QUEUE_AGG_FEATS
            + POOL_RELEASE_FEATS
            + IS_BACKFILL_FEATS
            + ELIGIBLE_MASK_FEATS
            + MEM_FIT_FEATS
            + DEFER_FEATS
            + CLUSTER_FEATS
        )
        # window_size=32: 224 + 128 + 8 + 4 + 1 + 4 + 4 + 3 + 12 = 388

        self.observation_space = spaces.Dict({
            "obs":         spaces.Box(0.0, 1.0, (self._obs_dim,), dtype=np.float32),
            "action_mask": spaces.Box(0.0, 1.0, (N_ACTIONS,),    dtype=np.float32),
        })
        self.action_space = spaces.Discrete(N_ACTIONS)

    # ── Reset ─────────────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        """
        Reset the environment to the start of a new episode.

        During training a random window of max_jobs_episode consecutive jobs is
        selected. During evaluation eval_start_idx fixes the window for
        reproducibility. Returns the first observation after enqueueing all jobs
        that arrive at t=0.
        """
        super().reset(seed=seed)

        self.current_time   = 0.0
        self.job_idx        = 0
        self.step_count     = 0
        self.jobs_started   = 0
        self.jobs_completed = 0

        # Pending queue: sorted by submit_sec via bisect for O(log n) insertion.
        # _pending_keys holds the sort keys (submit_sec); pending_jobs holds the dicts.
        self._pending_keys: List[float] = []
        self.pending_jobs:  List[Dict]  = []
        self._running_keys: List[float] = []
        self.running_jobs:  List[Dict]  = []

        self.total_wait_time  = 0.0
        self.total_turnaround = 0.0
        self.total_slowdown   = 0.0
        self.total_core_waste = 0.0
        self.total_mem_waste  = 0.0
        self.total_gpu_waste  = 0.0
        self.total_defers     = 0
        self.action_counts        = np.zeros(N_ACTIONS, dtype=np.int64)
        self.defer_requested      = 0
        self.defer_executed       = 0
        self.defer_forced         = 0
        self.invalid_action_count = 0

        self._defer_wall_sum  = 0.0
        self._defer_nodes_sum = 0.0
        self._defer_mem_sum   = 0.0
        self._defer_n         = 0
        self._alloc_wall_sum  = 0.0
        self._alloc_nodes_sum = 0.0
        self._alloc_mem_sum   = 0.0
        self._alloc_n         = 0

        self._render_job             = None
        self._render_eligible        = None
        self._render_pool_free_nodes = None
        self._render_was_backfill = False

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
            start_idx = min(self.eval_start_idx, max(0, self.n_jobs - self.max_jobs_episode))
        else:
            max_start = max(0, self.n_jobs - self.max_jobs_episode)
            start_idx = int(self.np_random.integers(0, max_start + 1)) if max_start > 0 else 0
        end_idx = min(start_idx + self.max_jobs_episode, self.n_jobs)
        self._episode_indices = np.arange(start_idx, end_idx, dtype=np.int32)

        # Normalise submit times relative to the first job in the episode window
        ci = self._col_index
        first_submit = float(self._data[self._episode_indices[0], ci["submit_sec"]])
        self._episode_time_offset = first_submit
        self._ep_submit_secs = (
            self._data[self._episode_indices, ci["submit_sec"]].astype(np.float64)
            - self._episode_time_offset
        )

        self._job_to_schedule: Optional[Dict] = None
        self._is_backfill: bool = False

        if self.warmup_node_utilization:
            warmup_cluster(self, self.warmup_node_utilization,
                           seed=self.warmup_seed,
                           verbose=self.warmup_verbose)

        self._advance_arrivals()
        self._determine_schedulable_job()
        return self._get_obs(), {}

    # ── Eligibility - single source of truth ─────────────────────────────────

    def _eligible_pools_mask(self, job: Dict,
                              against_capacity: bool = False) -> np.ndarray:
        """
        Return a boolean mask of shape (N_POOLS,) indicating which pools can
        accept this job.

        Parameters
        ----------
        against_capacity : bool
            False (default): check current free resources.
            True: check pool maximum capacity, used by _is_permanently_infeasible.

        GPU rule: CPU jobs (gpus_req == 0) are eligible for all pools including
        the GPU pool. GPU jobs require a pool with sufficient GPU slots.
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

        return mask

    def _is_permanently_infeasible(self, job: Dict) -> bool:
        """
        Return True if this job can never run on any pool regardless of state.
        Infeasible jobs are silently discarded at arrival.
        """
        return not self._eligible_pools_mask(job, against_capacity=True).any()

    def _eligible_pools(self, job: Dict) -> List[str]:
        """Return pool names currently eligible for this job (for external use)."""
        mask = self._eligible_pools_mask(job)
        return [POOL_NAMES[i] for i in range(N_POOLS) if mask[i]]

    # -- Pool selection helpers ------------------------------------------------

    def _best_eligible_pool(self, job: Dict) -> Tuple[Optional[str], float]:
        """
        Return the pool with the lowest memory waste among all pools that are
        physically capable of running the job (regardless of current availability).
        Used to determine the target pool for a defer action.
        """
        mem_req_gb = job["mem_req_mb"] / 1024.0
        nodes      = max(job["nodes_req"], 1)
        mask       = self._eligible_pools_mask(job, against_capacity=True)

        best_pool, best_waste = None, float("inf")
        for i, pool in enumerate(POOL_NAMES):
            if not mask[i]:
                continue
            pool_mem = POOL_SPECS[pool]["mem_gb"] * nodes
            waste    = (pool_mem - mem_req_gb) / max(pool_mem, 1.0)
            if waste < best_waste:
                best_waste = waste
                best_pool  = pool

        return best_pool, best_waste

    def _next_release_time(self, pool: str) -> float:
        """
        Return the remaining time until the first job in the given pool
        completes. running_jobs is sorted by remaining time so the first
        match is the soonest completion. Falls back to 300 s if the pool
        has no running jobs.
        """
        for job in self.running_jobs:
            if job["pool"] == pool:
                return max(job["remaining"], 60.0)
        return 300.0

    # -- Core mechanics --------------------------------------------------------

    def _compute_shadow_time(self, head_job: Dict) -> float:
        """
        Estimate the earliest time at which the FCFS head job could start,
        assuming no new arrivals and running jobs complete in remaining-time order.

        Implements the standard EASY shadow-time algorithm:
        simulate future completions one by one, accumulating freed resources,
        and return the remaining time of the event that first makes the head
        job eligible. All four constraints (nodes, cores, memory, GPUs) are
        checked so the estimate is never underestimated.

        Returns float("inf") if the head job cannot start even after all
        running jobs complete (should not occur after the infeasibility filter).
        """
        nodes  = head_job["nodes_req"]
        cores  = head_job["cores_req"]
        mem_gb = head_job["mem_req_mb"] / 1024.0
        gpus   = head_job["gpus_req"]

        sim_nodes = dict(self.pool_free_nodes)
        sim_cores = dict(self.pool_free_cores)
        sim_gpus  = self.free_gpu_slots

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

        return float("inf")

    def _advance_arrivals(self):
        """
        Enqueue all jobs whose submit time is <= current_time, in FCFS order.

        Filters applied before the feasibility check:
        - Jobs with run_time <= 0 or wallclock_req <= 0 are discarded.
        - Permanently infeasible jobs are silently discarded.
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
                break

    def _row_to_job(self, row_idx: int) -> Dict:
        """
        Convert a dataset row into a job dictionary.
        submit_sec is made episode-relative (0 = first job's submit time).
        """
        ci  = self._col_index
        row = self._data[row_idx]
        return {
            "job_id":        row_idx,
            "submit_sec":    float(row[ci["submit_sec"]]) - self._episode_time_offset,
            "wallclock_req": float(row[ci["wallclock_req"]]),
            "run_time":      float(row[ci["run_time"]]),
            "nodes_req":     int(row[ci["nodes_req"]]),
            "cores_req":     int(row[ci["processors_req"]]),
            "gpus_req":      int(row[ci["gpus_req"]]),
            "mem_req_mb":    float(row[ci["mem_req"]]),
            "qos":           float(row[ci["qos_enc"]]),
            "age":           0.0,
            "n_defers":      0,
            "eligible_after": 0.0,
        }

    def _determine_schedulable_job(self) -> Tuple[bool, float]:
        """
        Find the next job to present to the agent using FCFS + easy backfill.

        Algorithm:
        1. Try the FCFS head job: if it has an eligible pool, present it.
        2. If blocked, compute the shadow time and scan queue[1:] for the
           shortest eligible job whose wallclock_req <= shadow_time.
           The result is cached and only invalidated on state changes.
        3. If nothing is schedulable, advance simulation time and repeat.

        has_next is True if a schedulable job was found, False when the episode
        ends (all jobs processed or 14-day timeout reached).
        """
        _last_completed = self.jobs_completed
        _last_arrived   = self.job_idx
        _backfill_cache: Optional[Dict] = None
        _cache_valid    = False
        throughput      = 0.0

        while True:
            self._advance_arrivals()
            throughput += self._complete_jobs()

            # Episode complete: all jobs have arrived, been queued, and finished
            if (self.job_idx >= len(self._episode_indices)
                    and not self.pending_jobs
                    and not self.running_jobs):
                self._job_to_schedule = None
                return False, throughput

            # Invalidate backfill cache whenever cluster state changes
            if self.jobs_completed != _last_completed or self.job_idx != _last_arrived:
                _cache_valid    = False
                _last_completed = self.jobs_completed
                _last_arrived   = self.job_idx

            if self.pending_jobs:
                # 1. FCFS head: O(1)
                head = self.pending_jobs[0]
                if (self.current_time >= head.get("eligible_after", 0.0)
                        and self._eligible_pools_mask(head).any()):
                    self._job_to_schedule = head
                    self._is_backfill = False
                    return True, throughput

                # 2. Easy backfill - only re-scan when state changed
                if self.backfill_enabled and len(self.pending_jobs) > 1:
                    if not _cache_valid:
                        # Compute shadow time: earliest moment head job could start.
                        # Backfill candidates must finish before this deadline.
                        shadow_time = self._compute_shadow_time(head)

                        best_job, best_wt = None, float("inf")
                        for job in self.pending_jobs[1:]:
                            if self.current_time < job.get("eligible_after", 0.0):
                                continue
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
                        return True, throughput

            # 3. Nothing schedulable - advance to next event (arrival or completion)
            advanced = self._advance_time()
            if advanced == 0.0 and not self.running_jobs and not self.pending_jobs:
                self._job_to_schedule = None
                return False, throughput

            # Hard timeout - terminates pathological episodes without blocking workers
            if self.current_time >= EPISODE_TIMEOUT_S:
                self._job_to_schedule = None
                return False, throughput

            _cache_valid = False

    def _advance_time(self) -> float:
        """
        Advance the simulation clock to the next event (arrival or completion).

        Uniform subtraction of delta from all _running_keys preserves sort order,
        so no re-sort is needed. Remaining times are clamped to 0.0 to prevent
        floating-point drift into negative values.

        Returns the elapsed time delta (0.0 if no advance was possible).
        """
        n_ep = len(self._episode_indices)
        next_arrival    = (self._ep_submit_secs[self.job_idx]
                           if self.job_idx < n_ep else float("inf"))
        next_completion = self._running_keys[0] if self.running_jobs else float("inf")

        dt_arrival    = (next_arrival - self.current_time
                         if next_arrival > self.current_time else float("inf"))
        dt_completion = next_completion

        dt = min(dt_arrival, dt_completion)

        if dt == float("inf") and self.pending_jobs:
            gates = [j["eligible_after"] - self.current_time
                     for j in self.pending_jobs
                     if j.get("eligible_after", 0.0) > self.current_time]
            if gates:
                dt = min(gates)

        if dt == float("inf") or dt <= 0.0:
            return 0.0

        self.current_time += dt
        if dt > 0.0:
            for j in self.pending_jobs:
                j["age"] += dt
            for i in range(len(self.running_jobs)):
                r = max(0.0, self.running_jobs[i]["remaining"] - dt)
                self.running_jobs[i]["remaining"] = r
                self._running_keys[i]             = r

        return dt

    def _assign_job(self, job: Dict, pool: str):
        """
        Assign a job to a pool and update cluster resource state.

        Removes the job from the pending queue, deducts whole-node resources
        from the chosen pool, and inserts it into the running list sorted by
        run_time. Computes mem_waste and gpu_waste at assignment time.
        Core waste is intentionally omitted: all Eagle nodes have identical
        cores-per-node (36), making it uninformative for pool selection.
        """
        job_id = job["job_id"]
        for i, j in enumerate(self.pending_jobs):
            if j["job_id"] == job_id:
                self.pending_jobs.pop(i)
                self._pending_keys.pop(i)
                break

        spec           = POOL_SPECS[pool]
        nodes_used     = job["nodes_req"]
        cores_consumed = nodes_used * spec["cores_per_node"]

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
            "remaining":  job["run_time"],
            "core_waste": core_waste,
            "mem_waste":  mem_waste,
            "gpu_waste":  gpu_waste,
        }
        key = job["run_time"]
        pos = bisect.bisect_right(self._running_keys, key)
        self._running_keys.insert(pos, key)
        self.running_jobs.insert(pos, running_job)

    def _complete_jobs(self) -> float:
        """
        Remove all jobs whose remaining time has reached zero (threshold 1e-6
        to tolerate floating-point rounding). Resources are immediately restored.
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
            
            if is_synthetic(job):
                continue

            self.jobs_completed += 1

            # Accumulate episode metrics
            wait_time  = max(0.0, job["start_time"] - job["submit_sec"])
            turnaround = max(0.0, self.current_time - job["submit_sec"])
            #slowdown   = turnaround / max(job["wallclock_req"], 1.0)
            slowdown = 1.0 + wait_time / max(job["run_time"], 10.0)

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
        Return eps_look if the FCFS head job is schedulable after the current
        assignment. A head job still inside its deferral gate does not count as
        unblocked, so the bonus is withheld.
        """
        if not self.pending_jobs:
            return 0.0
        head = self.pending_jobs[0]
        if self.current_time < head.get("eligible_after", 0.0):
            return 0.0
        return self.eps_look if self._eligible_pools_mask(head).any() else 0.0

    # -- Observation -----------------------------------------------------------

    def _get_obs(self) -> Dict:
        """
        Build the flat observation vector (388 features for window_size=32).

        All values are normalised to [0, 1] and written into a pre-allocated
        buffer to avoid per-step memory allocation.

        Sections:
          1. Pending queue window  (32 * 7 = 224): job-to-schedule first,
             then FCFS queue. Features: nodes, cores, GPUs, mem, walltime, QoS, age.
          2. Running jobs window   (16 * 8 = 128): soonest-to-finish jobs.
             Features: remaining, nodes, cores, one-hot pool (4 bits).
          3. Queue aggregate stats (8): mean/max walltime, mean/max nodes,
             GPU/small/large fractions, queue length.
          4. Pool release times    (4): min remaining time per pool.
          5. Backfill flag         (1): 1 if current job is a backfill candidate.
          6. Eligible pool mask    (4): feasibility bits per pool for the current job.
          6.5 Memory fit ratio     (4): mem_req / (nodes_req * pool_mem_gb) per pool.
          6.8 Defer features       (3): wait_norm, n_defers_norm, defer_cost_norm.
          7. Cluster state         (12): free cores/nodes per pool, GPU util,
             core util, queue pressure, elapsed time.
          8. Action mask           (N_ACTIONS=5): returned separately in the dict.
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

        # -- 2. Running jobs window -------------------------------------------
        off = self._jw_end
        for job in self.running_jobs[:RUN_WINDOW]:
            buf[off]       = min(job["remaining"] / MAX_WALLTIME_S, 1.0)
            buf[off+1]     = job["nodes_req"] / max(TOTAL_NODES, 1)
            buf[off+2]     = job["cores_req"] / max(MAX_CORES, 1)
            
            pool_id = self._pool_idx[job["pool"]]
            buf[off+3+pool_id] = 1.0
            buf[off+7]     = 1.0 # any pool is full
            off += RUN_FEATS

        # -- 3. Queue aggregate statistics ------------------------------------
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
            buf[off+7] = min(q_len   / 5000.0,         1.0)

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

        # -- 5. Backfill flag -------------------------------------------------
        buf[self._rel_end] = 1.0 if self._is_backfill else 0.0

        # -- 6. Eligible pool mask (N_POOLS = 4, not N_ACTIONS) ---------------
        # The action_mask enforces constraints on the policy head; these bits
        # allow the critic to reason about feasibility independently.
        if self._job_to_schedule is not None:
            elig = self._eligible_pools_mask(self._job_to_schedule).astype(np.float32)
        else:
            elig = np.ones(N_POOLS, dtype=np.float32)   # N_POOLS=4, not N_ACTIONS
        buf[self._bf_end : self._elig_end] = elig

        # -- 6.5. Memory fit ratio per pool -----------------------------------
        # Values close to 1.0 = tight fit (efficient); close to 0.0 = waste.
        off = self._elig_end
        if self._job_to_schedule is not None:
            j          = self._job_to_schedule
            mem_req_gb = j["mem_req_mb"] / 1024.0
            nodes      = max(j["nodes_req"], 1)
            for pi, pool_name in enumerate(POOL_NAMES):
                pool_mem_total = POOL_SPECS[pool_name]["mem_gb"] * nodes
                if pool_mem_total > 0 and mem_req_gb <= pool_mem_total:
                    buf[off + pi] = mem_req_gb / pool_mem_total
                # else: 0.0 (doesn't fit or zero memory request)

        # -- 6.8. Defer features ----------------------------------------------
        off = self._mf_end
        if self._job_to_schedule is not None:
            j = self._job_to_schedule
            buf[off]   = min(j["age"] / MAX_WAIT_REF_S, 1.0)
            buf[off+1] = min(j["n_defers"] / MAX_DEFERS, 1.0)
            buf[off+2] = min(
                (j["age"] / MAX_WAIT_REF_S) * (j["n_defers"] / max(MAX_DEFERS, 1)),
                1.0
            )
        # self._defer_end = self._mf_end + DEFER_FEATS

        # -- 7. Cluster state -------------------------------------------------
        off = self._defer_end
        for i, (name, _) in enumerate(POOL_SPECS.items()):
            buf[off + i*2]     = self.pool_free_cores[name] / self._pool_max_cores[i]
            buf[off + i*2 + 1] = self.pool_free_nodes[name] / self._pool_nodes_cap[i]
        off2 = off + N_POOLS * 2
        buf[off2]   = self.free_gpu_slots / self._max_gpu_slots
        used_cores  = self._total_cores - sum(self.pool_free_cores.values())
        buf[off2+1] = used_cores / self._total_cores
        buf[off2+2] = min(len(self.pending_jobs) / 200.0, 1.0)
        buf[off2+3] = min(self.current_time / (86400.0 * 30), 1.0)

        # -- 8. Action mask ---------------------------------------------------
        # Pool actions (0-3): derived from current eligibility.
        # Defer action (4): valid only when best-fit pool is full and
        #   anti-starvation conditions are not triggered.
        if self._job_to_schedule is not None:
            pool_mask = self._eligible_pools_mask(self._job_to_schedule).astype(np.float32)
            j = self._job_to_schedule
            best_pool, _ = self._best_eligible_pool(j)
            best_pool_full = (
                best_pool is not None
                and self.pool_free_nodes[best_pool] < j["nodes_req"]
            )
            no_pool_now = (pool_mask.sum() == 0)
            
            can_defer = float(
                no_pool_now
                or(
                    j["n_defers"] < MAX_DEFERS
                    and j["age"] < j["wallclock_req"] * 0.5
                    and best_pool_full
                )
            )
            mask = np.append(pool_mask, can_defer)   # shape (5,)
            if mask.sum() == 0:
                mask = np.ones(N_ACTIONS, dtype=np.float32)
        else:
            mask = np.ones(N_ACTIONS, dtype=np.float32)

        np.clip(buf, 0.0, 1.0, out=buf)  # in-place clip
        return {"obs": buf.copy(), "action_mask": mask.astype(np.float32)}

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self, action: int) -> Tuple:
        """
        Execute one scheduling decision and advance the simulation.

        Reward components:
        r_wait    = -alpha * weighted average of head and current job wait times
        r_waste   = -gamma * mem_waste  (dominant signal for pool selection)
                    -delta * gpu_waste  (only non-zero for GPU pool jobs)
                    -1.0 if CPU job assigned to GPU pool (scarcity protection)
        r_look    = +eps_look if FCFS head is schedulable after this assignment
        r_thru    = +eps per completed job during time advance
        r_defer   = -alpha * delay_norm  (defer only; waste gain is implicit
                    via lower r_waste when job eventually allocates to best pool)

        All scarcity and core waste terms removed: core waste is constant across
        pools (36 cores/node everywhere), and pool scarcity is already captured
        by mem_waste (smaller pools have higher mem_gb -> lower waste for
        high-memory jobs that actually need them).

        Final normalisation: reward / 10.0, clipped to [-8, 8].
        """
        reward = 0.0
        _agent_action = action 

        if self._job_to_schedule is not None:

            self._render_job             = dict(self._job_to_schedule)
            self._render_eligible        = self._eligible_pools(self._job_to_schedule)
            self._render_was_backfill    = self._is_backfill
            self._render_pool_free_nodes = dict(self.pool_free_nodes)
            self.action_counts[action] += 1

            # -- Defer action -------------------------------------------------
            if action == ACTION_DEFER:
                self.defer_requested += 1
                j           = self._job_to_schedule
                no_pool_now = not self._eligible_pools_mask(j).any()
                starvation  = (j["n_defers"] >= MAX_DEFERS or
                            j["age"] >= j["wallclock_req"] * 0.5)

                best_pool, _ = self._best_eligible_pool(j)
                best_pool_full = (best_pool is not None and
                                self.pool_free_nodes[best_pool] < j["nodes_req"])

                if starvation and not no_pool_now:
                    self.defer_forced += 1
                    # Defer not valid: fall through to allocation.
                    if (best_pool is not None and
                            self._eligible_pools_mask(j)[self._pool_idx[best_pool]]):
                        action = POOL_TO_ACTION[best_pool]
                    else:
                        action = int(np.argmax(self._eligible_pools_mask(j)))
                else: # Valid defer.
                    self.defer_executed += 1    
                    self._defer_wall_sum  += j["wallclock_req"]
                    self._defer_nodes_sum += j["nodes_req"]
                    self._defer_mem_sum   += j["mem_req_mb"] / 1024.0
                    self._defer_n         += 1

                    delay          = self._next_release_time(best_pool)
                    j["n_defers"] += 1
                    self.total_defers += 1
                    j["eligible_after"] = self.current_time + delay

                    r_defer = -self.alpha * min(delay / MAX_WAIT_REF_S, 1.0)
                    reward += r_defer

                    has_next, throughput = self._determine_schedulable_job()
                    reward += throughput

                    #reward = reward / 10.0
                    reward = float(np.clip(reward, -5.0, 5.0))
                    terminated = (not has_next or
                                self.jobs_started >= self.max_jobs_episode or
                                self.current_time >= EPISODE_TIMEOUT_S)
                    self.step_count += 1
                    info = {
                        "jobs_completed":    self.jobs_completed,
                        "jobs_started":      self.jobs_started,
                        "pending_jobs":      len(self.pending_jobs),
                        "running_jobs":      len(self.running_jobs),
                        "current_time_days": self.current_time / 86400.0,
                        "pool_free_nodes":   dict(self.pool_free_nodes),
                        "is_backfill":       self._is_backfill,
                        "deferred":          True,
                        "defer_delay_s":     delay,
                        "defer_pool":        best_pool,
                    }
                    return self._get_obs(), reward, terminated, False, info

            # -- Normal Pool allocation --------------------------------
            if action not in ACTION_TO_POOL:
                pool_mask = self._eligible_pools_mask(self._job_to_schedule)
                action    = int(np.argmax(pool_mask))

            target_pool = ACTION_TO_POOL[action]
            mask        = self._eligible_pools_mask(self._job_to_schedule)
            job_id      = self._job_to_schedule["job_id"]

            if mask[self._pool_idx[target_pool]]:
                
                if _agent_action != ACTION_DEFER:
                    _j = self._job_to_schedule
                    self._alloc_wall_sum  += _j["wallclock_req"]
                    self._alloc_nodes_sum += _j["nodes_req"]
                    self._alloc_mem_sum   += _j["mem_req_mb"] / 1024.0
                    self._alloc_n         += 1

                head_job = self.pending_jobs[0] if self.pending_jobs else None
                head_age = head_job["age"] if head_job else 0.0
                job_age  = self._job_to_schedule["age"]

                queue_len = len(self.pending_jobs)
                congestion_mult = 1.0 + min(queue_len / 2000.0, 1.5)

                r_wait = -self.alpha * (
                    0.8 * min(head_age / MAX_WAIT_REF_S, 1.0) +
                    0.2 * min(job_age  / MAX_WAIT_REF_S, 1.0)
                ) * congestion_mult

                self._assign_job(self._job_to_schedule, target_pool)

                running = next(
                    (j for j in self.running_jobs if j["job_id"] == job_id), None
                )
                if running is not None:
                    # Unified waste signal: memory is the dominant differentiator
                    # between pools. GPU waste only applies to GPU pool jobs.
                    # CPU jobs on GPU pool get a hard penalty to protect scarce
                    # GPU capacity regardless of mem_waste value.
                    r_waste = -self.gamma * running["mem_waste"]

                    if POOL_SPECS[target_pool]["gpus"] > 0:
                        if running["gpus_req"] > 0:
                            # GPU job on GPU pool: penalise unused GPU slots
                            r_waste -= self.delta * running["gpu_waste"]
                        else:
                            # CPU job on GPU pool: flat scarcity penalty
                            cpu_pool_available = any(
                                mask[self._pool_idx[p]] for p in ["standard", "large", "huge"]
                            )
                            if cpu_pool_available:
                                r_waste -= 0.5
                            else:
                                r_waste -= 0.3
                else:
                    r_waste = 0.0

                r_look = self._lookahead_bonus()

                reward += r_wait + r_waste + r_look
            else:
                reward -= 3.0  
                self.invalid_action_count += 1 

        has_next, throughput = self._determine_schedulable_job()
        reward += throughput
        # reward  = reward / 10.0
        reward  = float(np.clip(reward, -5.0, 5.0))

        terminated = (not has_next or
                    self.jobs_started >= self.max_jobs_episode or
                    self.current_time >= EPISODE_TIMEOUT_S)
        self.step_count += 1

        info = {
            "jobs_completed":    self.jobs_completed,
            "jobs_started":      self.jobs_started,
            "pending_jobs":      len(self.pending_jobs),
            "running_jobs":      len(self.running_jobs),
            "current_time_days": self.current_time / 86400.0,
            "pool_free_nodes":   dict(self.pool_free_nodes),
            "is_backfill":       self._is_backfill,
            "deferred":          False,
        }
        return self._get_obs(), reward, terminated, False, info

    # ── Metrics ───────────────────────────────────────────────────────────────

    def get_metrics(self) -> Dict:
        """
        Return episode-level scheduling performance metrics averaged over all
        completed jobs. Used for evaluation and baseline comparison.
        """
        n = max(self.jobs_completed, 1)
        n_decisions = max(int(self.action_counts.sum()), 1)
        return {
            "jobs_completed":     self.jobs_completed,
            "jobs_started":       self.jobs_started,
            "avg_wait_time_h":    self.total_wait_time  / n / 3600.0,
            "avg_turnaround_h":   self.total_turnaround / n / 3600.0,
            "avg_slowdown":       self.total_slowdown   / n,
            "avg_core_waste_pct": self.total_core_waste / n * 100.0,
            "avg_mem_waste_pct":  self.total_mem_waste  / n * 100.0,
            "avg_gpu_waste_pct":  self.total_gpu_waste  / n * 100.0,
            "avg_defers_per_job": self.total_defers / n,
            "total_defers":       self.total_defers,
            "mean_defer_walltime_h": (self._defer_wall_sum / self._defer_n / 3600.0) if self._defer_n else 0.0,
            "mean_alloc_walltime_h": (self._alloc_wall_sum / self._alloc_n / 3600.0) if self._alloc_n else 0.0,
            "mean_defer_nodes":      (self._defer_nodes_sum / self._defer_n) if self._defer_n else 0.0,
            "mean_alloc_nodes":      (self._alloc_nodes_sum / self._alloc_n) if self._alloc_n else 0.0,
            "mean_defer_mem_gb":     (self._defer_mem_sum / self._defer_n) if self._defer_n else 0.0,
            "mean_alloc_mem_gb":     (self._alloc_mem_sum / self._alloc_n) if self._alloc_n else 0.0,
            "n_defer_decisions":     self._defer_n,
            "n_alloc_decisions":     self._alloc_n,

            "action_counts": {i: int(c) for i, c in enumerate(self.action_counts)},

            "pct_action_standard": float(self.action_counts[ACTION_STANDARD]) / n_decisions * 100.0,
            "pct_action_large":    float(self.action_counts[ACTION_LARGE])    / n_decisions * 100.0,
            "pct_action_huge":     float(self.action_counts[ACTION_HUGE])     / n_decisions * 100.0,
            "pct_action_gpu":      float(self.action_counts[ACTION_GPU])      / n_decisions * 100.0,
            "pct_action_defer":    float(self.action_counts[ACTION_DEFER])    / n_decisions * 100.0,

            "defer_requested": self.defer_requested,
            "defer_executed":  self.defer_executed,
            "defer_forced":    self.defer_forced,

            "defer_request_rate":  self.defer_requested / n_decisions * 100.0,
            "defer_executed_rate": self.defer_executed  / n_decisions * 100.0,
            "defer_forced_rate":   self.defer_forced / max(self.defer_requested, 1) * 100.0,

            "invalid_action_count": self.invalid_action_count,
            "invalid_action_rate":  self.invalid_action_count / n_decisions,
        }

    def render(self, mode="human", last_action=None):
        if mode != "human":
            return

        ACTION_NAMES  = {0: "standard", 1: "large", 2: "huge", 3: "gpu", 4: "defer"}
        status = "BACKFILL" if self._render_was_backfill else "FCFS HEAD"

        print(f"\n{'='*100}")
        print(f"Simulation Time: {self.current_time/86400:7.2f} days  |  "
              f"Pending: {len(self.pending_jobs):4d}  |  "
              f"Running: {len(self.running_jobs):3d}  |  "
              f"Completed: {self.jobs_completed:6d}")
        print(f"{'='*100}")

        if self._render_job:
            j          = self._render_job
            eligible   = self._render_eligible
            mem_req_gb = j["mem_req_mb"] / 1024.0


            print(f"-> {status} Job to schedule:")
            print(f"   Nodes: {j['nodes_req']:4d}  |  "
                f"Cores: {j['cores_req']:5d}  |  "
                f"GPUs: {j['gpus_req']:3d}  |  "
                f"Mem: {mem_req_gb:7.1f} GB  |  "
                f"Walltime: {j['wallclock_req']/3600:6.1f}h  |  "
                f"Age: {j['age']/3600:5.1f}h  |  "
                f"Defers: {j['n_defers']}")
            print(f"   Eligible pools: {eligible}")

            if last_action is not None:
                chosen = ACTION_NAMES.get(last_action, "???")
                if last_action == ACTION_DEFER:
                    print(f"   CHOSEN -> DEFER")
                else:
                    is_valid = chosen in eligible

                    # Reference = eligible pool with the lowest memory waste.
                    # A fixed pool order here would simply reproduce FirstFit and
                    # label every FirstFit-like choice "optimal" by construction,
                    # which says nothing about decision quality.
                    ref_pool, ref_waste = None, float("inf")
                    for pool in eligible:
                        alloc = POOL_SPECS[pool]["mem_gb"] * max(j["nodes_req"], 1)
                        waste = (alloc - mem_req_gb) / max(alloc, 1)
                        if waste < ref_waste:
                            ref_waste, ref_pool = waste, pool

                    tag = ("  X INVALID (penalty -3.0)" if not is_valid
                           else ("  min mem waste" if chosen == ref_pool
                                 else f"  higher mem waste (min: '{ref_pool}')"))
                    print(f"   CHOSEN -> {chosen.upper()}{tag}")

                print(f"\n   {'Pool':<10} {'Mem/node':>9} {'Mem req':>9} "
                      f"{'Mem waste':>10} {'Free nodes':>11}")
                print(f"   {'-'*55}")
                for pool in ["standard", "large", "huge", "gpu"]:
                    spec         = POOL_SPECS[pool]
                    alloc_mem_gb = j["nodes_req"] * spec["mem_gb"]
                    mem_waste_pct = (
                        (alloc_mem_gb - mem_req_gb) / max(alloc_mem_gb, 1) * 100
                    )
                    tag = ("  (ineligible)" if pool not in eligible
                           else ("  CHOSEN" if pool == chosen else ""))
                    print(f"   {pool:<10} "
                          f"{spec['mem_gb']:>7.0f} GB  "
                          f"{mem_req_gb:>7.1f} GB  "
                          f"{mem_waste_pct:>9.1f}%  "
                          f"{self._render_pool_free_nodes[pool]:>10d}"
                          f"{tag}")
        else:
            print("-> No job to schedule (advancing time)")

        print(f"\n{'='*100}")