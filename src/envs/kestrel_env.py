"""
kestrel_env.py
==============
Kestrel HPC Scheduling Environment with Defer Action.

Adapted from EagleHPCEnv. Architecture and mechanics are identical;
what changes are the cluster constants (pools, node counts, memory,
GPU specs) and the dataset columns.

Kestrel hardware (NREL, 2023-2025):
  standard : 2240 nodes, 104 cores (Intel Xeon Sapphire Rapids), 256 GB RAM
  bigmem   :   64 nodes, 104 cores (Intel Xeon Sapphire Rapids), 1024 GB RAM
  gpu_384  :  108 nodes, 128 cores (AMD Genoa), 384 GB RAM,  4x H100 SXM GPUs
  gpu_768  :   24 nodes, 128 cores (AMD Genoa), 768 GB RAM,  4x H100 SXM GPUs
  gpu_1536 :   24 nodes, 128 cores (AMD Genoa), 1536 GB RAM, 4x H100 SXM GPUs

Pool strategy:
  - 5 pools model the exact hardware tiers.
  - CPU jobs (gpus_req == 0) are eligible for ALL pools including GPU pools.
    This enables the agent to learn to co-use GPU nodes for CPU jobs when
    CPU pools are saturated, but at a cost (GPU misuse penalty).
  - A GPU misuse penalty applies when a CPU job is assigned to a GPU pool
    while cheaper CPU pools still have capacity. The agent learns to prefer
    standard/bigmem without a hard exclusion rule.

Action space - Discrete(6):
  0 = standard
  1 = bigmem
  2 = gpu_384
  3 = gpu_768
  4 = gpu_1536
  5 = defer   (dynamic delay: waits until best-fit pool releases a node)

Defer action:
  - Agent may delay a job until the best-fit pool releases a node.
  - Anti-starvation guard: blocked after MAX_DEFERS attempts or when the
    job has waited more than 50% of its requested walltime.
  - Penalty is proportional to the introduced delay (r_defer = -alpha * delay_norm).
  - Waste gain is implicit: when the job eventually lands in the best pool
    it receives a lower r_waste, which PPO learns to associate with defer.

Key design notes:
  - Running jobs use absolute finish_time (current_time + run_time) rather
    than a decrementing remaining counter. _advance_time therefore skips
    directly to the next event without iterating over all running jobs.
    This is critical for Kestrel where jobs run for days.
  - _next_release_time computes remaining as (finish_time - current_time),
    consistent with the finish_time design.
  - _complete_jobs fires when finish_time <= current_time (not when
    remaining <= 1e-6 as in EagleHPCEnv).
  - qos_enc is already computed in preprocessing (no re-encoding needed).
  - mem_req is already in MB from preprocessing.

Changes vs previous kestrel_env.py:
  - Defer action added (action 5 / ACTION_DEFER).
  - MAX_DEFERS constant added.
  - DEFER_FEATS (3) added to observation space.
  - N_ACTIONS updated from 5 to 6.
  - _best_eligible_pool() helper added (determines defer target pool).
  - _next_release_time() helper added (adapted for finish_time design).
  - _row_to_job() now initialises n_defers = 0.
  - _get_obs(): defer features section added; action mask extended to (6,).
  - step(): defer branch added before pool allocation block.
  - Reward structure aligned with EagleHPCEnv:
      * wait penalty weighted 80/20 (head age / job age) - was unweighted.
      * r_core removed from reward (uninformative: all cores-per-node differ
        across pools, making core waste a pool fingerprint not a signal).
      * GPU misuse penalty value kept from original Kestrel (-0.55).
      * Scarcity penalty kept from original Kestrel.
  - _determine_schedulable_job(): eligible_after guard added for deferred jobs.
  - info dict now includes 'deferred' key on all return paths.
"""

import bisect
import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from typing import Dict, List, Optional, Tuple


# ── Cluster constants ─────────────────────────────────────────────────────────

POOL_SPECS: Dict[str, Dict] = {
    "standard": {"nodes": 2240, "cores_per_node": 104, "mem_gb":  256, "gpus": 0},
    "bigmem":   {"nodes":   64, "cores_per_node": 104, "mem_gb": 1024, "gpus": 0},
    "gpu_384":  {"nodes":  108, "cores_per_node": 128, "mem_gb":  384, "gpus": 4},
    "gpu_768":  {"nodes":   24, "cores_per_node": 128, "mem_gb":  768, "gpus": 4},
    "gpu_1536": {"nodes":   24, "cores_per_node": 128, "mem_gb": 1536, "gpus": 4},
}

POOL_NAMES  = list(POOL_SPECS.keys())
N_POOLS     = len(POOL_NAMES)   # 5
TOTAL_NODES = sum(s["nodes"] for s in POOL_SPECS.values())  # 2460

# GPU pools - used for misuse penalty logic
GPU_POOL_NAMES = {"gpu_384", "gpu_768", "gpu_1536"}
CPU_POOL_NAMES = {"standard", "bigmem"}

# Agent action indices
ACTION_STANDARD = 0
ACTION_BIGMEM   = 1
ACTION_GPU_384  = 2
ACTION_GPU_768  = 3
ACTION_GPU_1536 = 4
ACTION_DEFER    = 5   
N_ACTIONS       = 6

ACTION_TO_POOL: Dict[int, str] = {
    ACTION_STANDARD: "standard",
    ACTION_BIGMEM:   "bigmem",
    ACTION_GPU_384:  "gpu_384",
    ACTION_GPU_768:  "gpu_768",
    ACTION_GPU_1536: "gpu_1536",
}
POOL_TO_ACTION: Dict[str, int] = {v: k for k, v in ACTION_TO_POOL.items()}

# Maximum number of times a single job may be deferred before forced allocation.
MAX_DEFERS = 3

# Normalisation constants
MAX_WALLTIME_S = 86400.0 * 7
MAX_CORES      = TOTAL_NODES * 128
MAX_MEM_MB     = 1536 * 1024   # largest GPU pool: 1536 GB
MAX_WAIT_REF_S = 24 * 3600.0
MAX_GPUS       = (108 + 24 + 24) * 4   # 624 total H100 slots

EPISODE_TIMEOUT_S = 14 * 86400.0

# Observation space dimensions
JOB_FEATS           = 7    # per pending job: nodes, cores, GPUs, mem, walltime, QoS, age
RUN_FEATS           = 8    # per running job: remaining, nodes, cores, one-hot pool (5 bits truncated to 7)
RUN_WINDOW          = 16   # number of running jobs shown (soonest to complete)
QUEUE_AGG_FEATS     = 8    # aggregate queue statistics
POOL_RELEASE_FEATS  = N_POOLS   # 5: min remaining time per pool
IS_BACKFILL_FEATS   = 1    # 1 if current job is a backfill candidate
ELIGIBLE_MASK_FEATS = N_POOLS   # 5: feasibility bits for the current job
MEM_FIT_FEATS       = N_POOLS   # 5: mem_req / (nodes_req * pool_mem_gb) per pool
DEFER_FEATS         = 3    # wait_norm, n_defers_norm, defer_cost_norm
CLUSTER_FEATS       = N_POOLS * 2 + 5   # 15: free cores/nodes per pool + 5 global

# Scarcity penalty - GPU pools are most expensive/scarce
POOL_SCARCITY_WEIGHT: Dict[str, float] = {
    "standard": 0.00,
    "bigmem":   0.20,
    "gpu_384":  0.40,
    "gpu_768":  0.50,
    "gpu_1536": 0.60,
}

# GPU misuse penalty - applied when a CPU job is assigned to a GPU pool
# while standard or bigmem still has capacity.
GPU_MISUSE_PENALTY = 0.75


class KestrelHPCEnv(gym.Env):
    """
    Kestrel HPC scheduling environment with defer action.

    FCFS + conservative backfilling, event-driven time advance.
    Agent chooses a pool (actions 0-4) or defers (action 5) for each
    schedulable job.

    Running jobs use absolute finish_time (current_time + run_time) instead
    of a decrementing remaining counter. This means _advance_time skips
    directly to the next event without iterating over all running jobs -
    critical for Kestrel where jobs can run for days.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()
        config = config or {}

        self.window_size      = config.get("window_size", 32)
        self.max_jobs_episode = config.get("max_jobs_episode", 2000)
        self.backfill_enabled = config.get("backfill_enabled", True)
        self.eval_start_idx   = config.get("eval_start_idx", None)

        self.alpha    = config.get("alpha",    0.50)   # wait time penalty weight
        self.beta     = config.get("beta",     0.15)   # core waste (kept for API compat)
        self.gamma    = config.get("gamma",    0.25)   # memory waste penalty weight
        self.delta    = config.get("delta",    0.20)   # GPU waste penalty weight
        self.eps      = config.get("eps",      0.50)   # throughput bonus per completed job
        self.eps_look = config.get("eps_look", 0.15)   # lookahead bonus

        # Dataset loading: Ray object store (training) or parquet file (evaluation).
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
        self._pool_gpu_slots_cap = (self._pool_nodes_cap * self._pool_gpus_cap).astype(np.int32)

        self._pool_idx       = {name: i for i, name in enumerate(POOL_NAMES)}
        self._pool_max_cores = self._pool_cores_cap.astype(np.float32)
        self._max_gpu_slots  = float(sum(
            POOL_SPECS[p]["nodes"] * POOL_SPECS[p]["gpus"]
            for p in GPU_POOL_NAMES
        ))
        self._total_cores    = float(sum(s["nodes"] * s["cores_per_node"]
                                        for s in POOL_SPECS.values()))
        self._total_gpu_mem_gb = float(
            108 * 4 * 80.0 +   # gpu_384:  108 nodes × 4 GPUs × 80 GB HBM
             24 * 4 * 80.0 +   # gpu_768:   24 nodes × 4 GPUs × 80 GB HBM
             24 * 4 * 80.0     # gpu_1536:  24 nodes × 4 GPUs × 80 GB HBM
        )

        self._obs_buf  = np.zeros(self._obs_dim, dtype=np.float32)
        self._jw_end   = self.window_size * JOB_FEATS
        self._rw_end   = self._jw_end   + RUN_WINDOW * RUN_FEATS
        self._agg_end  = self._rw_end   + QUEUE_AGG_FEATS
        self._rel_end  = self._agg_end  + POOL_RELEASE_FEATS
        self._bf_end   = self._rel_end  + IS_BACKFILL_FEATS
        self._elig_end = self._bf_end   + ELIGIBLE_MASK_FEATS
        self._mf_end   = self._elig_end + MEM_FIT_FEATS
        self._def_end  = self._mf_end   + DEFER_FEATS

    # ── Data loading ──────────────────────────────────────────────────────────

    def _load_data(self, parquet_path: str):
        NEEDED_COLS = [
            "submit_time", "wallclock_req", "nodes_req", "processors_req",
            "gpus_req", "mem_req", "qos_enc", "run_time",
        ]
        df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)
        df = df.sort_values("submit_time").reset_index(drop=True)

        t0 = df["submit_time"].min()
        df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")
        df = df.drop(columns=["submit_time"])

        for col in ["wallclock_req", "nodes_req", "processors_req",
                    "gpus_req", "mem_req", "run_time", "qos_enc"]:
            df[col] = df[col].astype("float32")

        self._col_index = {c: i for i, c in enumerate(df.columns)}
        self._data      = df.to_numpy(dtype="float32")
        self.n_jobs     = len(self._data)

    def _build_spaces(self):
        self._obs_dim = (
            self.window_size * JOB_FEATS # 32 * 7
            + RUN_WINDOW * RUN_FEATS # 16 * 8
            + QUEUE_AGG_FEATS # 8
            + POOL_RELEASE_FEATS # 5
            + IS_BACKFILL_FEATS # 1
            + ELIGIBLE_MASK_FEATS # 5
            + MEM_FIT_FEATS # 5
            + DEFER_FEATS # 3
            + CLUSTER_FEATS # 15
        # = 224 + 128 + 8 + 5 + 1 + 5 + 5 + 3 + 15 = 394
        )

        self.observation_space = spaces.Dict({
            "obs":         spaces.Box(0.0, 1.0, (self._obs_dim,), dtype=np.float32),
            "action_mask": spaces.Box(0.0, 1.0, (N_ACTIONS,),    dtype=np.float32),
        })
        self.action_space = spaces.Discrete(N_ACTIONS)

    # ── Reset ─────────────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.current_time   = 0.0
        self.job_idx        = 0
        self.step_count     = 0
        self.jobs_started   = 0
        self.jobs_completed = 0

        self._pending_keys: List[float] = []
        self.pending_jobs:  List[Dict]  = []

        # Running list: sorted by finish_time (absolute) via bisect.
        self._running_keys: List[float] = []
        self.running_jobs:  List[Dict]  = []

        self.total_wait_time  = 0.0
        self.total_turnaround = 0.0
        self.total_slowdown   = 0.0
        self.total_core_waste = 0.0
        self.total_mem_waste  = 0.0
        self.total_gpu_waste  = 0.0
        self.total_defers     = 0

        self.pool_free_nodes: Dict[str, int] = {n: s["nodes"] for n, s in POOL_SPECS.items()}
        self.pool_free_cores: Dict[str, int] = {
            n: s["nodes"] * s["cores_per_node"] for n, s in POOL_SPECS.items()
        }
        self.free_gpu_slots: int = sum(
            POOL_SPECS[p]["nodes"] * POOL_SPECS[p]["gpus"]
            for p in GPU_POOL_NAMES
        )

        # NumPy mirrors - kept in sync with the dicts above; used in eligibility checks.
        self._pfn = np.array([self.pool_free_nodes[p] for p in POOL_NAMES], dtype=np.int32)
        self._pfc = np.array([self.pool_free_cores[p] for p in POOL_NAMES], dtype=np.int32)

        if self.eval_start_idx is not None:
            start_idx = min(self.eval_start_idx, max(0, self.n_jobs - self.max_jobs_episode))
        else:
            max_start = max(0, self.n_jobs - self.max_jobs_episode)
            start_idx = int(self.np_random.integers(0, max_start + 1)) if max_start > 0 else 0
        end_idx = min(start_idx + self.max_jobs_episode, self.n_jobs)
        self._episode_indices = np.arange(start_idx, end_idx, dtype=np.int32)

        ci = self._col_index
        first_submit = float(self._data[self._episode_indices[0], ci["submit_sec"]])
        self._episode_time_offset = first_submit
        self._ep_submit_secs = (
            self._data[self._episode_indices, ci["submit_sec"]].astype(np.float64)
            - self._episode_time_offset
        )

        self._job_to_schedule: Optional[Dict] = None
        self._is_backfill: bool = False

        self._advance_arrivals()
        self._determine_schedulable_job()
        return self._get_obs(), {}

    # ── Eligibility ───────────────────────────────────────────────────────────

    def _eligible_pools_mask(self, job: Dict,
                              against_capacity: bool = False) -> np.ndarray:
        """
        Return a boolean mask of shape (N_POOLS,) indicating which pools can
        accept this job.

        CPU jobs (gpus_req == 0):
          Eligible for ALL pools (including GPU pools). The agent learns to
          prefer CPU pools via the GPU misuse penalty in step().

        GPU jobs (gpus_req > 0):
          Only eligible for GPU pools with sufficient free GPU slots.
          Standard and bigmem are excluded (no GPU hardware).

        Parameters
        ----------
        against_capacity : bool
            False (default): check current free resources.
            True: check pool maximum capacity - used by _is_permanently_infeasible.
        """
        nodes  = job["nodes_req"]
        cores  = job["cores_req"]
        mem_gb = job["mem_req_mb"] / 1024.0
        gpus   = job["gpus_req"]

        avail_nodes = self._pool_nodes_cap if against_capacity else self._pfn
        avail_cores = self._pool_cores_cap if against_capacity else self._pfc

        # Node and core availability
        mask = (avail_nodes >= nodes) & (avail_cores >= cores)

        # Defence in depth: always enforce physical capacity ceiling
        mask &= (self._pool_nodes_cap >= nodes) & (self._pool_cores_cap >= cores)

        # Memory: total job memory must fit across all requested nodes
        if mem_gb > 0:
            mask &= (self._pool_mem_gb_cap * max(nodes, 1) >= mem_gb)

        # GPU constraint: only applied for jobs that request GPUs
        if gpus > 0:
            gpu_slots = (self._pool_gpu_slots_cap if against_capacity
                         else self._pfn * self._pool_gpus_cap)
            mask &= (self._pool_gpus_cap > 0) & (gpu_slots >= gpus)
        # CPU jobs: no GPU restriction - all pools meeting node/core/mem remain eligible

        return mask

    def _is_permanently_infeasible(self, job: Dict) -> bool:
        """Return True if this job can never run on any pool regardless of state."""
        return not self._eligible_pools_mask(job, against_capacity=True).any()

    def _eligible_pools(self, job: Dict) -> List[str]:
        """Return pool names currently eligible for this job (for external use / render)."""
        mask = self._eligible_pools_mask(job)
        return [POOL_NAMES[i] for i in range(N_POOLS) if mask[i]]

    # ── Pool selection helpers ────────────────────────────────────────────────

    def _best_eligible_pool(self, job: Dict) -> Tuple[Optional[str], float]:
        """
        Return the pool with the lowest memory waste among all pools that are
        physically capable of running the job (regardless of current availability).
        Used to determine the target pool for a defer action.

        Returns (pool_name, waste_fraction) or (None, inf) if nothing fits.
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
        Return the time until the earliest running job in the given pool completes.

        Running jobs are sorted by finish_time, so the first match is the soonest
        completion. remaining = finish_time - current_time (finish_time design).
        Falls back to 300 s if the pool has no running jobs.
        """
        for job in self.running_jobs:
            if job["pool"] == pool:
                remaining = max(job["finish_time"] - self.current_time, 0.0)
                return max(remaining, 60.0)
        return 300.0

    # ── Core mechanics ────────────────────────────────────────────────────────

    def _compute_shadow_time(self, head_job: Dict) -> float:
        """
        Estimate the earliest absolute time at which the FCFS head job could start,
        assuming no new arrivals and running jobs complete in finish_time order.

        Returns the absolute finish_time of the first completion event that makes
        the head job eligible (all four constraints: nodes, cores, memory, GPUs).
        Returns float("inf") if no running job can unblock it.
        """
        nodes  = head_job["nodes_req"]
        cores  = head_job["cores_req"]
        mem_gb = head_job["mem_req_mb"] / 1024.0
        gpus   = head_job["gpus_req"]

        sim_nodes = dict(self.pool_free_nodes)
        sim_cores = dict(self.pool_free_cores)
        sim_gpus  = self.free_gpu_slots

        # running_jobs is sorted by finish_time - simulate completions in order.
        for job in self.running_jobs:
            pool = job["pool"]
            spec = POOL_SPECS[pool]

            sim_nodes[pool] += job["nodes_req"]
            sim_cores[pool] += job["nodes_req"] * spec["cores_per_node"]
            if spec["gpus"] > 0:
                sim_gpus += job["nodes_req"] * spec["gpus"]

            for i, p in enumerate(POOL_NAMES):
                pspec = POOL_SPECS[p]
                if sim_nodes[p] < nodes or sim_cores[p] < cores:
                    continue
                if self._pool_nodes_cap[i] < nodes or self._pool_cores_cap[i] < cores:
                    continue
                if mem_gb > 0 and pspec["mem_gb"] * max(nodes, 1) < mem_gb:
                    continue
                if gpus > 0:
                    if pspec["gpus"] == 0:
                        continue
                    if sim_nodes[p] * pspec["gpus"] < gpus:
                        continue
                # Head job can start after this completion event.
                return job["finish_time"]

        return float("inf")

    def _advance_arrivals(self):
        n_ep = len(self._episode_indices)
        while self.job_idx < n_ep:
            if self._ep_submit_secs[self.job_idx] <= self.current_time:
                global_idx = int(self._episode_indices[self.job_idx])
                job        = self._row_to_job(global_idx)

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
        ci  = self._col_index
        row = self._data[row_idx]
        return {
            "job_id":         row_idx,
            "submit_sec":     float(row[ci["submit_sec"]]) - self._episode_time_offset,
            "wallclock_req":  float(row[ci["wallclock_req"]]),
            "run_time":       float(row[ci["run_time"]]),
            "nodes_req":      int(row[ci["nodes_req"]]),
            "cores_req":      int(row[ci["processors_req"]]),
            "gpus_req":       int(row[ci["gpus_req"]]),
            "mem_req_mb":     float(row[ci["mem_req"]]),
            "qos":            float(row[ci["qos_enc"]]),
            "age":            0.0,
            "n_defers":       0,
            "eligible_after": 0.0,
        }

    def _determine_schedulable_job(self) -> bool:
        """
        Find the next job to present to the agent using FCFS + conservative backfill.

        Algorithm:
        1. Try the FCFS head job: if it is past its eligible_after time and has
           an eligible pool, present it.
        2. If blocked, compute the shadow time and scan queue[1:] for the shortest
           eligible job whose wallclock_req fits within the shadow window.
           Result is cached and only invalidated on state changes.
        3. If nothing is schedulable, advance simulation time and repeat.

        Returns True if a schedulable job was found, False when the episode ends.
        """
        _last_completed = self.jobs_completed
        _last_arrived   = self.job_idx
        _backfill_cache: Optional[Dict] = None
        _cache_valid    = False

        while True:
            self._advance_arrivals()
            self._complete_jobs()

            if (self.job_idx >= len(self._episode_indices)
                    and not self.pending_jobs
                    and not self.running_jobs):
                self._job_to_schedule = None
                return False

            if self.current_time >= EPISODE_TIMEOUT_S:
                self._job_to_schedule = None
                return False

            state_changed = (self.jobs_completed != _last_completed
                             or self.job_idx != _last_arrived)
            if state_changed:
                _cache_valid    = False
                _backfill_cache = None
                _last_completed = self.jobs_completed
                _last_arrived   = self.job_idx

            if self.pending_jobs:
                head = self.pending_jobs[0]

                # Guard: deferred jobs must wait until eligible_after.
                if (self.current_time >= head.get("eligible_after", 0.0)
                        and self._eligible_pools_mask(head).any()):
                    self._job_to_schedule = head
                    self._is_backfill     = False
                    return True

                # Conservative backfill: scan queue[1:] for a short job that
                # will finish before the head job could start.
                if self.backfill_enabled and len(self.pending_jobs) > 1:
                    if not _cache_valid:
                        shadow_time     = self._compute_shadow_time(head)
                        _backfill_cache = None
                        best_wt         = float("inf")
                        for j in self.pending_jobs[1:]:
                            # Wallclock must fit within shadow window.
                            if self.current_time + j["wallclock_req"] > shadow_time:
                                continue
                            # Must be past its own eligible_after.
                            if self.current_time < j.get("eligible_after", 0.0):
                                continue
                            if (j["wallclock_req"] < best_wt
                                    and self._eligible_pools_mask(j).any()):
                                _backfill_cache = j
                                best_wt         = j["wallclock_req"]
                        _cache_valid = True

                    if _backfill_cache is not None:
                        self._job_to_schedule = _backfill_cache
                        self._is_backfill     = True
                        return True

                if not self.running_jobs and self.job_idx >= len(self._episode_indices):
                    self._job_to_schedule = None
                    return False

            self._advance_time()

    def _advance_time(self) -> float:
        """
        Jump directly to the next event (job completion or arrival).

        Running jobs use absolute finish_time, so no per-job decrement is needed.
        Only pending_jobs ages are updated.

        Returns the elapsed delta (0.0 if no advance was possible).
        """
        events = []
        if self.running_jobs:
            events.append(self._running_keys[0])   # earliest finish_time (sorted)
        if self.job_idx < len(self._episode_indices):
            events.append(self._ep_submit_secs[self.job_idx])
        if not events:
            self.current_time = EPISODE_TIMEOUT_S + 1.0
            return 0.0

        next_event        = min(events)
        delta             = max(0.0, next_event - self.current_time)
        self.current_time = next_event

        if delta > 0.0:
            for j in self.pending_jobs:
                j["age"] += delta

        return delta

    def _assign_job(self, job: Dict, pool: str):
        job_id = job["job_id"]
        for i, j in enumerate(self.pending_jobs):
            if j["job_id"] == job_id:
                self.pending_jobs.pop(i)
                self._pending_keys.pop(i)
                break

        spec           = POOL_SPECS[pool]
        nodes_used     = job["nodes_req"]
        cores_consumed = nodes_used * spec["cores_per_node"]

        self.pool_free_nodes[pool] -= nodes_used
        self.pool_free_cores[pool] -= cores_consumed
        pi = self._pool_idx[pool]
        self._pfn[pi] -= nodes_used
        self._pfc[pi] -= cores_consumed

        if spec["gpus"] > 0:
            self.free_gpu_slots -= nodes_used * spec["gpus"]

        self.jobs_started += 1

        core_waste = (cores_consumed - job["cores_req"]) / max(cores_consumed, 1)
        mem_waste  = (
            max(0.0, spec["mem_gb"] * nodes_used - job["mem_req_mb"] / 1024.0)
            / max(spec["mem_gb"] * nodes_used, 1)
            if nodes_used > 0 else 0.0
        )
        gpu_waste = 0.0
        if spec["gpus"] > 0:
            allocated_gpus = nodes_used * spec["gpus"]
            gpu_waste = (allocated_gpus - job["gpus_req"]) / max(allocated_gpus, 1)

        finish_time = self.current_time + job["run_time"]

        running_job = {
            **job,
            "pool":        pool,
            "start_time":  self.current_time,
            "finish_time": finish_time,
            "core_waste":  core_waste,
            "mem_waste":   mem_waste,
            "gpu_waste":   gpu_waste,
        }
        pos = bisect.bisect_right(self._running_keys, finish_time)
        self._running_keys.insert(pos, finish_time)
        self.running_jobs.insert(pos, running_job)

    def _complete_jobs(self) -> float:
        throughput_reward = 0.0
        while self.running_jobs and self._running_keys[0] <= self.current_time:
            job = self.running_jobs.pop(0)
            self._running_keys.pop(0)

            spec_r = POOL_SPECS[job["pool"]]
            self.pool_free_nodes[job["pool"]] += job["nodes_req"]
            self.pool_free_cores[job["pool"]] += job["nodes_req"] * spec_r["cores_per_node"]
            pi = self._pool_idx[job["pool"]]
            self._pfn[pi] += job["nodes_req"]
            self._pfc[pi] += job["nodes_req"] * spec_r["cores_per_node"]

            if spec_r["gpus"] > 0:
                self.free_gpu_slots += job["nodes_req"] * spec_r["gpus"]

            self.jobs_completed += 1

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
        Return eps_look if the FCFS head job is schedulable after the current
        assignment. Encourages the agent to unblock the queue head.
        """
        if not self.pending_jobs:
            return 0.0
        return self.eps_look if self._eligible_pools_mask(self.pending_jobs[0]).any() else 0.0

    # ── Observation ───────────────────────────────────────────────────────────

    def _get_obs(self) -> Dict:
        """
        Build the flat observation vector and action mask.

        Sections:
          1. Pending queue window  (window_size * 7): job-to-schedule first,
             then FCFS queue. Features: nodes, cores, GPUs, mem, walltime, QoS, age.
          2. Running jobs window   (16 * 7): soonest-to-finish jobs.
             Features: remaining, nodes, cores, one-hot pool (5 → 7 slots padded).
          3. Queue aggregate stats (8): mean/max walltime, nodes, fractions, length.
          4. Pool release times    (5): min remaining time per pool.
          5. Backfill flag         (1).
          6. Eligible pool mask    (5): feasibility bits per pool.
          7. Memory fit ratio      (5): mem_req / (nodes_req * pool_mem_gb) per pool.
          8. Defer features        (3): wait_norm, n_defers_norm, defer_cost_norm.
          9. Cluster state         (15): free cores/nodes per pool + 5 global features.
         10. Action mask           (6): returned separately in the dict.
        """
        buf = self._obs_buf
        buf[:] = 0.0

        # ── 1. Pending queue window ────────────────────────────────────────────
        if self._job_to_schedule is not None:
            jts_id = self._job_to_schedule["job_id"]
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

        # ── 2. Running jobs window ─────────────────────────────────────────────
        off = self._jw_end
        for job in self.running_jobs[:RUN_WINDOW]:
            remaining  = max(0.0, job["finish_time"] - self.current_time)
            #pool_base  = off + 3 + self._pool_idx[job["pool"]]
            buf[off]   = min(remaining / MAX_WALLTIME_S, 1.0)
            buf[off+1] = job["nodes_req"] / max(TOTAL_NODES, 1)
            buf[off+2] = job["cores_req"] / max(MAX_CORES, 1)
            
            pool_id = self._pool_idx[job["pool"]]
            buf[off+3+pool_id] = 1.0
            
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
            buf[off+7] = min(q_len   / 5000.0,         1.0)

        # ── 4. Pool release times ──────────────────────────────────────────────
        off = self._agg_end
        pool_min_ft: Dict[str, float] = {}
        for job in self.running_jobs:
            p  = job["pool"]
            ft = job["finish_time"]
            if p not in pool_min_ft or ft < pool_min_ft[p]:
                pool_min_ft[p] = ft
        for i, pool_name in enumerate(POOL_NAMES):
            if pool_name in pool_min_ft:
                remaining = max(0.0, pool_min_ft[pool_name] - self.current_time)
                buf[off + i] = min(remaining / MAX_WALLTIME_S, 1.0)

        # ── 5. Backfill flag ───────────────────────────────────────────────────
        buf[self._rel_end] = 1.0 if self._is_backfill else 0.0

        # ── 6. Eligible pool mask ──────────────────────────────────────────────
        if self._job_to_schedule is not None:
            elig = self._eligible_pools_mask(self._job_to_schedule).astype(np.float32)
        else:
            elig = np.ones(N_POOLS, dtype=np.float32)
        buf[self._bf_end : self._elig_end] = elig

        # ── 7. Memory fit ratio per pool ──────────────────────────────────────
        off = self._elig_end
        if self._job_to_schedule is not None:
            j          = self._job_to_schedule
            mem_req_gb = j["mem_req_mb"] / 1024.0
            nodes      = max(j["nodes_req"], 1)
            for pi, pool_name in enumerate(POOL_NAMES):
                pool_mem_total = POOL_SPECS[pool_name]["mem_gb"] * nodes
                if pool_mem_total > 0 and mem_req_gb <= pool_mem_total:
                    buf[off + pi] = mem_req_gb / pool_mem_total
                # else: 0.0 - doesn't fit or zero memory request

        # ── 8. Defer features ──────────────────────────────────────────────────
        off = self._mf_end
        if self._job_to_schedule is not None:
            j = self._job_to_schedule
            buf[off]   = min(j.get("age", 0.0) / MAX_WAIT_REF_S, 1.0)
            buf[off+1] = min(j.get("n_defers", 0) / MAX_DEFERS, 1.0)
            buf[off+2] = min(
                (j.get("age", 0.0) / MAX_WAIT_REF_S) *
                (j.get("n_defers", 0) / max(MAX_DEFERS, 1)),
                1.0
            )

        # ── 9. Cluster state ───────────────────────────────────────────────────
        off = self._def_end
        for i, name in enumerate(POOL_NAMES):
            buf[off + i*2]     = self.pool_free_cores[name] / self._pool_max_cores[i]
            buf[off + i*2 + 1] = self.pool_free_nodes[name] / self._pool_nodes_cap[i]
        off2 = off + N_POOLS * 2
        buf[off2]   = self.free_gpu_slots / max(self._max_gpu_slots, 1)
        used_gpu_nodes = sum(
            POOL_SPECS[p]["nodes"] - self.pool_free_nodes[p]
            for p in GPU_POOL_NAMES
        )
        used_gpu_mem   = used_gpu_nodes * 4 * 80.0   # 4 GPUs × 80 GB HBM per node
        buf[off2+1] = min(used_gpu_mem / max(self._total_gpu_mem_gb, 1), 1.0)
        used_cores  = self._total_cores - sum(self.pool_free_cores.values())
        buf[off2+2] = used_cores / self._total_cores
        buf[off2+3] = min(len(self.pending_jobs) / 200.0, 1.0)
        buf[off2+4] = min(self.current_time / (86400.0 * 30), 1.0)

        # ── 10. Action mask ────────────────────────────────────────────────────
        # Pool actions (0-4): derived from current eligibility.
        # Defer action (5): valid only when:
        #   - the best-fit pool is currently full (deferring has value), AND
        #   - anti-starvation conditions are not triggered.
        if self._job_to_schedule is not None:
            pool_mask = self._eligible_pools_mask(self._job_to_schedule).astype(np.float32)
            j = self._job_to_schedule
            best_pool, _ = self._best_eligible_pool(j)
            best_pool_full = (
                best_pool is not None
                and self.pool_free_nodes[best_pool] < j["nodes_req"]
            )
            can_defer = float(
                j.get("n_defers", 0) < MAX_DEFERS
                and j["age"] < j["wallclock_req"] * 0.5
                and best_pool_full
            )
            mask = np.append(pool_mask, can_defer)   # shape (6,)
            if mask.sum() == 0:
                mask = np.ones(N_ACTIONS, dtype=np.float32)
        else:
            mask = np.ones(N_ACTIONS, dtype=np.float32)

        np.clip(buf, 0.0, 1.0, out=buf)
        return {"obs": buf.copy(), "action_mask": mask.astype(np.float32)}

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self, action: int) -> Tuple:
        """
        Execute one scheduling decision and advance the simulation.

        Reward components:
          r_wait       = -alpha * weighted (80% head age + 20% job age), normalised.
          r_core       = -beta  * core_waste. Meaningful on Kestrel because CPU pools
                         have 104 cores/node and GPU pools have 128 - core waste is a
                         genuine efficiency signal, not a pool fingerprint.
          r_mem        = -gamma * mem_waste  (primary pool selection signal across
                         memory tiers: 256 -> 1024 -> 384/768/1536 GB).
          r_look       = +eps_look if FCFS head is schedulable after this assignment.
          r_thru       = +eps per job completed during time advance.
          r_scarcity   = -POOL_SCARCITY_WEIGHT[pool] * occupancy_fraction.
          r_gpu_misuse = -GPU_MISUSE_PENALTY if CPU job placed on GPU pool
                         while a CPU pool still has capacity.
          r_defer      = -alpha * delay_norm (defer path only; waste improvement
                         is implicit via lower r_mem when the job eventually lands
                         in the best pool).

        Note: gpu_waste is intentionally excluded from the reward. It is already
        captured by r_mem (GPU pools have large memory allocations) and by
        r_gpu_misuse. Adding a third GPU-specific penalty would double-count
        the same signal and destabilise GPU pool learning.

        Final normalisation: reward / 10.0, clipped to [-8, 8].
        All reward paths divide exactly once at the end of their branch.
        """
        reward = 0.0

        if self._job_to_schedule is not None:

            # ================================================================
            # DEFER ACTION
            # ================================================================
            if action == ACTION_DEFER:
                j          = self._job_to_schedule
                starvation = (
                    j.get("n_defers", 0) >= MAX_DEFERS
                    or j["age"] >= j["wallclock_req"] * 0.5
                )
                best_pool, _ = self._best_eligible_pool(j)
                best_pool_full = (
                    best_pool is not None
                    and self.pool_free_nodes[best_pool] < j["nodes_req"]
                )

                # Invalid defer: starvation guard triggered or best pool is
                # already available. Force allocation instead.
                if starvation or not best_pool_full:
                    elig = self._eligible_pools_mask(j)
                    if best_pool is not None and elig[self._pool_idx[best_pool]]:
                        action = POOL_TO_ACTION[best_pool]
                    else:
                        action = int(np.argmax(elig))
                    # Falls through to the pool allocation block below.

                else:
                    # Valid defer: introduce a delay equal to the earliest
                    # release time in the best-fit pool.
                    delay = self._next_release_time(best_pool)

                    j["n_defers"]      = j.get("n_defers", 0) + 1
                    j["eligible_after"] = self.current_time + delay
                    self.total_defers  += 1

                    # Remove from current queue position.
                    for i, pj in enumerate(self.pending_jobs):
                        if pj["job_id"] == j["job_id"]:
                            self.pending_jobs.pop(i)
                            self._pending_keys.pop(i)
                            break

                    # Re-insert at original submit_sec position so FCFS order
                    # is preserved relative to other jobs (eligible_after
                    # guards presentation, not queue position).
                    pos = bisect.bisect_right(self._pending_keys, j["submit_sec"])
                    self._pending_keys.insert(pos, j["submit_sec"])
                    self.pending_jobs.insert(pos, j)

                    queue_len = len(self.pending_jobs)
                    congestion_mult = 1.0 + min(queue_len / 1000.0, 4.0) 
                    
                    saturation = 1.0 - (self.pool_free_nodes[best_pool] / POOL_SPECS[best_pool]["nodes"])
                    r_defer = -self.alpha * min(delay / MAX_WAIT_REF_S, 1.0) * (1.0 + 1.5 * saturation) * congestion_mult
                    reward  = r_defer + self._complete_jobs()
                    reward  = float(np.clip(reward / 10.0, -8.0, 8.0))

                    has_next   = self._determine_schedulable_job()
                    terminated = (
                        not has_next
                        or self.jobs_started >= self.max_jobs_episode
                        or self.current_time >= EPISODE_TIMEOUT_S
                    )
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

            # ================================================================
            # POOL ALLOCATION (actions 0–4)
            # ================================================================
            if action not in ACTION_TO_POOL:
                # Fallback: invalid action index - allocate to best available pool.
                pool_mask = self._eligible_pools_mask(self._job_to_schedule)
                action    = int(np.argmax(pool_mask))

            target_pool = ACTION_TO_POOL[action]
            elig_mask   = self._eligible_pools_mask(self._job_to_schedule)
            job         = self._job_to_schedule

            if elig_mask[self._pool_idx[target_pool]]:

                # ── Wait penalty ───────────────────────────────────────────────
                head_job = self.pending_jobs[0] if self.pending_jobs else None
                head_age = head_job["age"] if head_job else 0.0
                job_age  = job["age"]

                queue_len = len(self.pending_jobs)
                queue_factor = min(queue_len / 2000.0, 1.5) # Amplifica até 2.5x
                
                r_wait = -self.alpha * (
                    0.8 * min(head_age / MAX_WAIT_REF_S, 1.0) +
                    0.2 * min(job_age  / MAX_WAIT_REF_S, 1.0)
                ) * (1.0 + queue_factor)

                # ── GPU misuse penalty ─────────────────────────────────────────
                r_gpu_misuse = 0.0
                if job["gpus_req"] == 0 and target_pool in GPU_POOL_NAMES:
                    cpu_pool_available = any(
                        elig_mask[self._pool_idx[p]] for p in CPU_POOL_NAMES
                    )
                    if cpu_pool_available:
                        r_gpu_misuse = -GPU_MISUSE_PENALTY

                # ── Assign job ────────────────────────────────────────────────
                job_id = job["job_id"]
                self._assign_job(job, target_pool)

                running = next(
                    (j for j in self.running_jobs if j["job_id"] == job_id), None
                )

                # ── Waste penalties ────────────────────────────────────────────
                # r_core: unlike Eagle (36 cores/node everywhere), Kestrel has
                #   104 cores on CPU pools vs 128 on GPU pools. Core waste is
                #   therefore a meaningful signal for pool selection here.
                # r_mem: primary pool selection signal across memory tiers
                #   (256 → 1536 GB). Dominant differentiator between pools.
                # gpu_waste is already captured by r_mem (GPU pools have larger
                #   memory allocations) and by r_gpu_misuse - adding a third
                #   GPU-specific penalty would double-count the same signal.
                if running is not None:
                    r_core = -self.beta  * running["core_waste"]
                    
                    # SPILLOVER IMMUNITY: If the standard is saturated (>90%) and we use
                    # a secondary pool, DO NOT penalize memory waste. It's the cost of draining the queue.
                    standard_occ = 1.0 - (self.pool_free_nodes["standard"] / POOL_SPECS["standard"]["nodes"])
                    is_spillover = (standard_occ > 0.90) and (target_pool != "standard")
                    
                    if is_spillover:
                        r_mem = 0.0 
                    else:
                        r_mem = -self.gamma * running["mem_waste"]
                else:
                    r_core = r_mem = 0.0

                # ── Lookahead bonus ────────────────────────────────────────────
                r_look = self._lookahead_bonus()

                # ── Scarcity penalty ───────────────────────────────────────────
                # Proportional to current occupancy: scarce pools occupied at
                # high utilisation incur larger penalties.
                occupancy = 1.0 - (
                    self.pool_free_nodes[target_pool]
                    / POOL_SPECS[target_pool]["nodes"]
                )
                r_scarcity = -POOL_SCARCITY_WEIGHT[target_pool] * occupancy

                reward += r_wait + r_core + r_mem + r_look + r_scarcity + r_gpu_misuse

            else:
                # Invalid action: chosen pool is not eligible for this job.
                reward -= 3.0

        # ====================================================================
        # COMPLETION REWARDS + TIME ADVANCE
        # ====================================================================
        reward += self._complete_jobs()
        reward  = float(np.clip(reward / 10.0, -8.0, 8.0))

        has_next   = self._determine_schedulable_job()
        terminated = (
            not has_next
            or self.jobs_started >= self.max_jobs_episode
            or self.current_time >= EPISODE_TIMEOUT_S
        )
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
        }

    # ── Render ────────────────────────────────────────────────────────────────

    def render(self, mode="human", last_action=None):
        if mode != "human":
            return

        ACTION_NAMES  = {
            0: "standard", 1: "bigmem", 2: "gpu_384",
            3: "gpu_768",  4: "gpu_1536", 5: "defer",
        }
        bestfit_order = ["standard", "bigmem", "gpu_384", "gpu_768", "gpu_1536"]
        status        = "BACKFILL" if self._is_backfill else "FCFS HEAD"

        print(f"\n{'='*100}")
        print(f"Simulation Time: {self.current_time/86400:7.2f} days  |  "
              f"Pending: {len(self.pending_jobs):4d}  |  "
              f"Running: {len(self.running_jobs):3d}  |  "
              f"Completed: {self.jobs_completed:6d}")
        print(f"{'='*100}")

        if self._job_to_schedule:
            j          = self._job_to_schedule
            eligible   = self._eligible_pools(j)
            mem_req_gb = j["mem_req_mb"] / 1024.0

            print(f"→ {status} Job to schedule:")
            print(f"   Nodes: {j['nodes_req']:4d}  |  "
                  f"Cores: {j['cores_req']:5d}  |  "
                  f"GPUs: {j['gpus_req']:3d}  |  "
                  f"Mem: {mem_req_gb:7.1f} GB  |  "
                  f"Walltime: {j['wallclock_req']/3600:6.1f}h  |  "
                  f"Age: {j['age']/3600:5.1f}h  |  "
                  f"Defers: {j.get('n_defers', 0)}")
            print(f"   Eligible pools: {eligible}")

            if last_action is not None:
                chosen = ACTION_NAMES.get(last_action, "???")
                if last_action == ACTION_DEFER:
                    best_pool, _ = self._best_eligible_pool(j)
                    print(f"   CHOSEN → DEFER (target: {best_pool})")
                else:
                    is_valid = chosen in eligible
                    optimal  = next((p for p in bestfit_order if p in eligible), None)
                    tag = ("  ✗ INVALID (penalty -3.0)" if not is_valid
                           else ("  ✓ optimal (best-fit)" if chosen == optimal
                                 else f"  ⚠ suboptimal (best-fit: '{optimal}')"))
                    print(f"   CHOSEN → {chosen.upper()}{tag}")

                print(f"\n   {'Pool':<10} {'Mem/node':>9} {'Mem req':>9} "
                      f"{'Mem waste':>10} {'Cores/node':>11} {'GPUs/node':>10} {'Free nodes':>11}")
                print(f"   {'-'*75}")
                optimal = None
                for pool in POOL_NAMES:
                    spec           = POOL_SPECS[pool]
                    alloc_mem_gb   = j["nodes_req"] * spec["mem_gb"]
                    mem_waste_pct  = (alloc_mem_gb - mem_req_gb) / max(alloc_mem_gb, 1) * 100

                    if pool not in eligible:
                        status_str = "  (ineligible)"
                    elif pool == chosen:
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
                          f"{spec['gpus']:>9d}  "
                          f"{self.pool_free_nodes[pool]:>10d}"
                          f"{status_str}")
        else:
            print(f"→ No job to schedule (advancing time)")

        print(f"\n   Pool utilization:")
        for pool in POOL_NAMES:
            spec       = POOL_SPECS[pool]
            used_nodes = spec["nodes"] - self.pool_free_nodes[pool]
            util_pct   = used_nodes / spec["nodes"] * 100
            gpu_str    = (f"  GPU slots free: {self.pool_free_nodes[pool] * spec['gpus']}"
                          f"/{spec['nodes'] * spec['gpus']}"
                          if pool in GPU_POOL_NAMES else "")
            print(f"   {pool:<10}  {used_nodes:4d}/{spec['nodes']:4d} nodes  "
                  f"({util_pct:5.1f}% used){gpu_str}")
        print(f"{'='*100}")