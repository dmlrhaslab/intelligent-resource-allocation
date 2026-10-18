"""
eagle_env_coalloc.py
=======================
Eagle HPC Scheduling Environment - with Co-allocation Support.

Co-allocation model
-------------------
Each physical node has 2 sockets x 18 cores (Skylake):
  - "full" job : all 36 cores + 100% node memory (any nodes_req)
  - "half" job : 18 cores + 50% node memory (nodes_req == 1 only)
  - GPU "half" jobs will require 1/2 gpus

Node states per pool (explicit counters, never derived from each other):
  pool_nodes_full_free : both slots free
  pool_nodes_mixed     : exactly one slot occupied, one free
  pool_nodes_occupied  : both slots occupied (derived for observation only)

Invariant (checked on every assignment/release):
  pool_nodes_full_free + pool_nodes_mixed ≤ pool_capacity

pool_free_nodes is always computed as:
  pool_nodes_full_free + pool_nodes_mixed   (nodes with ≥ 1 slot free)

Action space - Discrete(9)
  0  standard / full
  1  standard / half
  2  large    / full
  3  large    / half
  4  huge     / full
  5  huge     / half
  6  gpu      / full
  7  gpu      / half
  8  defer (if a job do not fit in any optimal pool, defer)

"""

import bisect
import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from typing import Dict, List, Optional, Tuple

from src.utils.envs_warmup import warmup_cluster, is_synthetic


# ── Cluster constants ─────────────────────────────────────────────────────────

POOL_SPECS: Dict[str, Dict] = {
    "standard": {"nodes": 1728, "cores_per_node": 36, "mem_gb": 96,  "gpus": 0},
    "large":    {"nodes": 288,  "cores_per_node": 36, "mem_gb": 192, "gpus": 0},
    "huge":     {"nodes": 48,   "cores_per_node": 36, "mem_gb": 768, "gpus": 0},
    "gpu":      {"nodes": 50,   "cores_per_node": 36, "mem_gb": 768, "gpus": 2},
}

POOL_NAMES  = list(POOL_SPECS.keys())
N_POOLS     = len(POOL_NAMES)
TOTAL_NODES = sum(s["nodes"] for s in POOL_SPECS.values())

# Minimum pool required to fit a job by memory (used for opportunity penalty)
# Order matters: smallest first
POOL_MEM_ORDER = ["standard", "large", "huge", "gpu"]

HALF_MEM_GB: Dict[str, float] = {
    "standard": 48.0,
    "large":    96.0,
    "huge":     384.0,
    "gpu":      384.0,
}
CORES_PER_SOCKET = 18
MAX_DEFERS = 3

ACTION_TO_POOL_SLOT: Dict[int, Tuple[str, str]] = {
    0: ("standard", "full"),
    1: ("standard", "half"),
    2: ("large",    "full"),
    3: ("large",    "half"),
    4: ("huge",     "full"),
    5: ("huge",     "half"),
    6: ("gpu",      "full"),
    7: ("gpu",      "half"),
}
DEFER_ACTION = 8
N_ACTIONS = len(ACTION_TO_POOL_SLOT) + 1 # 8 + 1 = 9

POOL_TO_FULL_ACTION = {"standard": 0, "large": 2, "huge": 4, "gpu": 6}
POOL_TO_HALF_ACTION = {"standard": 1, "large": 3, "huge": 5, "gpu": 7}

POOL_SCARCITY_WEIGHT = {
    "standard": 0.00,
    "large":    0.10,
    "huge":     0.25,
    "gpu":      0.35,
}


MAX_WALLTIME_S    = 86400.0 * 7  # 7 days
MAX_CORES         = 91296
MAX_MEM_MB        = 768 * 1024   # 768 GB in MB
MAX_WAIT_REF_S    = 24 * 3600.0  # 24 hours
MAX_GPUS          = 128
EPISODE_TIMEOUT_S = 45 * 86400.0 # 45 days

JOB_FEATS           = 7
RUN_FEATS           = 8
RUN_WINDOW          = 16
QUEUE_AGG_FEATS     = 8
POOL_RELEASE_FEATS  = 4
IS_BACKFILL_FEATS   = 1
ELIGIBLE_MASK_FEATS = N_ACTIONS
MEM_FIT_FEATS       = N_ACTIONS
CLUSTER_FEATS       = 22
DEFER_FEATS         = 3 


class EagleHPCEnvCoalloc(gym.Env):
    """
    Eagle HPC scheduling environment with co-allocation (half-slot) support.

    Key design principle: pool_free_nodes is NEVER stored independently.
    It is always computed as pool_nodes_full_free + pool_nodes_mixed.
    This guarantees that the node-state invariant is maintained by construction.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()
        config = config or {}

        self.window_size      = config.get("window_size", 32)
        self.max_jobs_episode = config.get("max_jobs_episode", 2000)
        self.backfill_enabled = config.get("backfill_enabled", True)
        self.eval_start_idx   = config.get("eval_start_idx", None)

        self.alpha    = config.get("alpha",    0.50)
        self.beta     = config.get("beta",     0.05)
        self.gamma    = config.get("gamma",    0.50)
        self.delta    = config.get("delta",    0.60)  
        self.eps      = config.get("eps",      0.00)
        self.eps_look = config.get("eps_look", 0.15)

        self.r_opportunity_penalty = config.get("r_opportunity_penalty", 0.50)
        self.r_colocation_bonus    = config.get("r_colocation_bonus",    0.15)
        self.r_half_choice         = config.get("r_half_choice",         0.40)
        self.wait_cost_norm        = config.get("wait_cost_norm",        50.0)

        # Trace recording (for replay visualisation / GIF generation).
        # Zero cost when disabled (default). Enable per-window in evaluation.
        self.record_trace = config.get("record_trace", False)

        self.warmup_node_utilization = config.get("warmup_node_utilization", None)
        self.warmup_seed             = config.get("warmup_seed", None)
        self.warmup_verbose          = config.get("warmup_verbose", False)
        self.warmup_stats            = None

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

        self._pool_nodes_cap     = np.array([POOL_SPECS[p]["nodes"]
                                             for p in POOL_NAMES], dtype=np.int32)
        self._pool_cores_cap     = np.array([POOL_SPECS[p]["nodes"] * POOL_SPECS[p]["cores_per_node"]
                                             for p in POOL_NAMES], dtype=np.int32)
        self._pool_gpus_cap      = np.array([POOL_SPECS[p]["gpus"]
                                             for p in POOL_NAMES], dtype=np.int32)
        self._pool_gpu_slots_cap = (self._pool_nodes_cap * self._pool_gpus_cap).astype(np.int32)

        self._pool_idx      = {name: i for i, name in enumerate(POOL_NAMES)}
        self._max_gpu_slots = float(POOL_SPECS["gpu"]["nodes"] * POOL_SPECS["gpu"]["gpus"])
        self._total_cores   = float(sum(s["nodes"] * s["cores_per_node"]
                                        for s in POOL_SPECS.values()))
        self._pool_max_half_slots = {p: POOL_SPECS[p]["nodes"] * 2 for p in POOL_NAMES}

        self._obs_buf  = np.zeros(self._obs_dim, dtype=np.float32)
        self._jw_end   = self.window_size * JOB_FEATS
        self._rw_end   = self._jw_end + RUN_WINDOW * RUN_FEATS
        self._agg_end  = self._rw_end + QUEUE_AGG_FEATS
        self._rel_end  = self._agg_end + POOL_RELEASE_FEATS
        self._bf_end   = self._rel_end + IS_BACKFILL_FEATS
        self._elig_end = self._bf_end + ELIGIBLE_MASK_FEATS
        self._mf_end   = self._elig_end + MEM_FIT_FEATS
        self._def_end  = self._mf_end + DEFER_FEATS

    # ── Data loading ──────────────────────────────────────────────────────────

    def _load_data(self, parquet_path: str):
        NEEDED_COLS = [
            "submit_time", "wallclock_req", "nodes_req", "processors_req",
            "gpus_req", "mem_req", "qos", "run_time",
        ]
        df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)
        df = df.sort_values("submit_time").reset_index(drop=True)
        qos_order     = {"standby": 0, "normal": 1, "high": 2}
        df["qos_enc"] = df["qos"].map(qos_order).fillna(1).astype("float32")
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
        self._obs_dim = (self.window_size * JOB_FEATS # 32 * 7 = 224
                         + RUN_WINDOW * RUN_FEATS # 16 * 8 = 128
                         + QUEUE_AGG_FEATS # 8
                         + POOL_RELEASE_FEATS # 4
                         + IS_BACKFILL_FEATS # 1
                         + ELIGIBLE_MASK_FEATS # 9
                         + MEM_FIT_FEATS # 9
                         + CLUSTER_FEATS # 22
                         + DEFER_FEATS # 3
                         )
        print(f"[EagleCoallocV2] obs_dim = {self._obs_dim}")
        self.observation_space = spaces.Dict({
            "obs":         spaces.Box(0.0, 1.0, (self._obs_dim,), dtype=np.float32),
            "action_mask": spaces.Box(0.0, 1.0, (N_ACTIONS,),    dtype=np.float32),
        })
        self.action_space = spaces.Discrete(N_ACTIONS)

    # ── State helpers (always derived, never stored independently) ────────────

    def _free_nodes(self, pool: str) -> int:
        """Nodes with at least one slot free = full_free + mixed."""
        return self.pool_nodes_full_free[pool] + self.pool_nodes_mixed[pool]

    def _half_slots_free(self, pool: str) -> int:
        """Available half-slots = 2 * full_free + mixed."""
        return 2 * self.pool_nodes_full_free[pool] + self.pool_nodes_mixed[pool]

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
        self._running_keys: List[float] = []
        self.running_jobs:  List[Dict]  = []

        self.total_wait_time  = 0.0
        self.total_turnaround = 0.0
        self.total_slowdown   = 0.0
        self.total_core_waste = 0.0
        self.total_mem_waste  = 0.0
        self.total_gpu_waste  = 0.0

        self._defer_wall_sum  = 0.0
        self._defer_nodes_sum = 0.0
        self._defer_mem_sum   = 0.0
        self._defer_n         = 0
        self._alloc_wall_sum  = 0.0
        self._alloc_nodes_sum = 0.0
        self._alloc_mem_sum   = 0.0
        self._alloc_n         = 0

        self._half_slot_actions = 0
        self._colocation_fills  = 0

        self._accrued_wait_cost = 0.0

        self.trace: List[Dict] = []

        # ── Co-allocation node state (three explicit counters per pool) ────────
        # Invariant: full_free + mixed + occupied = pool_capacity (always)
        # pool_free_nodes = full_free + mixed  (derived, never stored)
        self.pool_nodes_full_free: Dict[str, int] = {
            n: s["nodes"] for n, s in POOL_SPECS.items()
        }
        self.pool_nodes_mixed: Dict[str, int] = {n: 0 for n in POOL_SPECS}

        # Per-node slot tracking for co-located jobs.
        # _mixed_node_slots: node_id -> (pool_name, n_slots_running)
        # n_slots_running is 1 (mixed) or 2 (occupied).
        # Keyed per unique node_id so release is always O(1) by node_id lookup.
        self._mixed_node_slots: Dict[int, Dict] = {}
        self._open_half_slots: Dict[str, Dict[int, None]] = {p: {} for p in POOL_SPECS}
        self._next_node_id: int = 0

        # Cores: tracked separately (half jobs use CORES_PER_SOCKET, not whole node)
        self.pool_free_cores: Dict[str, int] = {
            n: s["nodes"] * s["cores_per_node"] for n, s in POOL_SPECS.items()
        }

        self.free_gpu_slots: int = POOL_SPECS["gpu"]["nodes"] * POOL_SPECS["gpu"]["gpus"]

        # Numpy mirrors of free_nodes and free_cores for fast eligibility checks
        self._pfn = np.array([self.pool_nodes_full_free[p] for p in POOL_NAMES], dtype=np.int32)
        self._pfc = np.array([self.pool_free_cores[p] for p in POOL_NAMES], dtype=np.int32)

        # Episode window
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

        self._render_job            = None
        self._render_eligible        = []
        self._render_was_backfill    = False
        self._render_best_action     = None
        self._render_pool_full_free  = {}
        self._render_pool_mixed      = {}

        if self.warmup_node_utilization:
            warmup_cluster(self, self.warmup_node_utilization,
                        seed=self.warmup_seed,
                        verbose=self.warmup_verbose)

        self._advance_arrivals()
        self._determine_schedulable_job()
        self._accrued_wait_cost = 0.0
        self._trace_event("init")
        return self._get_obs(), {}

    # ── Eligibility ───────────────────────────────────────────────────────────

    def _eligible_actions_mask(self, job: Dict,
                                against_capacity: bool = False) -> np.ndarray:
        """
        Return a binary mask of eligible actions for the given job
        """
        nodes  = job["nodes_req"]
        cores  = job["cores_req"]
        mem_gb = job["mem_req_mb"] / 1024.0
        gpus   = job["gpus_req"]

        mask = np.zeros(N_ACTIONS, dtype=np.float32)

        for action, (pool, slot) in ACTION_TO_POOL_SLOT.items():
            pi   = self._pool_idx[pool]
            spec = POOL_SPECS[pool]

            if slot == "full":
                if not against_capacity:
                    # Full jobs need whole unoccupied nodes - only full_free nodes qualify.
                    # Mixed nodes have one slot taken and cannot host a full job.
                    if self.pool_nodes_full_free[pool] < nodes:
                        continue
                    if self._pfc[pi] < cores:
                        continue
                else:
                    if self._pool_nodes_cap[pi] < nodes:
                        continue
                    if self._pool_cores_cap[pi] < cores:
                        continue
                if mem_gb > 0 and spec["mem_gb"] * max(nodes, 1) < mem_gb:
                    continue
                if gpus > 0:
                    if spec["gpus"] == 0:
                        continue
                    if not against_capacity:
                        gpu_slots = self.pool_nodes_full_free[pool] * spec["gpus"]
                    else:
                        gpu_slots = int(self._pool_gpu_slots_cap[pi])
                    if gpu_slots < gpus:
                        continue

            else:  # half slot
                if nodes != 1:
                    continue
                if cores > CORES_PER_SOCKET:
                    continue
                half_mem = HALF_MEM_GB[pool]
                if half_mem == 0.0 or mem_gb > half_mem:
                    continue
                if gpus > 0 and spec["gpus"] == 0:
                    continue
                if gpus > 0 and gpus > spec["gpus"] // 2:
                    continue

                if not against_capacity:
                    if spec["gpus"] > 0 and gpus > 0:
                        feasible = False
                        # mixed node with GPU room - tried first by _assign_job
                        for nid in self._open_half_slots[pool]:
                            if (self._mixed_node_slots[nid]["gpu_used"]
                                    + gpus <= spec["gpus"]):
                                feasible = True
                                break
                        # otherwise a clean node, which by construction has
                        # spec["gpus"] slots free
                        if not feasible and self.pool_nodes_full_free[pool] > 0:
                            feasible = True
                        if not feasible:
                            continue
                    else:
                        if self._half_slots_free(pool) < 1:
                            continue
                else:
                    if self._pool_nodes_cap[pi] < 1:
                        continue

            mask[action] = 1.0

        return mask

    def _is_permanently_infeasible(self, job: Dict) -> bool:
        return not self._eligible_actions_mask(job, against_capacity=True).any()

    def _eligible_pools(self, job: Dict) -> List[str]:
        mask = self._eligible_actions_mask(job)
        result = [f"{ACTION_TO_POOL_SLOT[i][0]}/{ACTION_TO_POOL_SLOT[i][1]}" 
                  for i in range(N_ACTIONS - 1) if mask[i]]  # 0..7 actions only
        if self._can_defer(job):
            result.append("defer")
        return result

    # ── Mechanics ─────────────────────────────────────────────────────────────

    def _sync_pfn_pfc(self):
        """Sync numpy mirrors from the authoritative dict counters."""
        for i, p in enumerate(POOL_NAMES):
            self._pfn[i] = self.pool_nodes_full_free[p]
            self._pfc[i] = self.pool_free_cores[p]

    def _compute_shadow_time(self, head_job: Dict) -> float:
        nodes  = head_job["nodes_req"]
        cores  = head_job["cores_req"]
        mem_gb = head_job["mem_req_mb"] / 1024.0
        gpus   = head_job["gpus_req"]

        sim_full_free = dict(self.pool_nodes_full_free)
        sim_mixed     = dict(self.pool_nodes_mixed)
        sim_cores     = dict(self.pool_free_cores)
        sim_gpus      = self.free_gpu_slots
        sim_mixed_slots: Dict[int, Dict] = {
            nid: dict(st) for nid, st in self._mixed_node_slots.items()
        }

        def sim_free_nodes(p):
            return sim_full_free[p] + sim_mixed[p]

        for job in self.running_jobs:
            pool = job["pool"]
            spec = POOL_SPECS[pool]
            sc   = job["slot_config"]

            if sc == "full":
                n = job["nodes_req"]
                sim_full_free[pool] += n
                sim_mixed[pool]     = sim_mixed.get(pool, 0)
                sim_cores[pool]     += n * spec["cores_per_node"]
                if spec["gpus"] > 0:
                    sim_gpus += n * spec["gpus"]
            else:
                sim_cores[pool] += CORES_PER_SOCKET
                node_id = job.get("coalloc_node_id")
                if node_id is not None and node_id in sim_mixed_slots:
                    sim_st = sim_mixed_slots[node_id]
                    gpus_freed = job.get("gpus_allocated", 0)
                    if sim_st["slots"] == 2:
                        sim_st["slots"]    -= 1
                        sim_st["gpu_used"] -= gpus_freed
                        sim_gpus           += gpus_freed
                        sim_mixed[pool]    += 1
                    else:
                        sim_mixed_slots.pop(node_id, None)
                        sim_gpus           += gpus_freed 
                        sim_mixed[pool]     = max(0, sim_mixed[pool] - 1)
                        sim_full_free[pool] += 1

            # Check if head_job can now be scheduled
            for i, p in enumerate(POOL_NAMES):
                pspec = POOL_SPECS[p]
                fn    = sim_free_nodes(p)
                fc    = sim_cores[p]
                if sim_full_free[p] < nodes:
                    continue
                if sim_cores[p] < cores:
                    continue
                if self._pool_nodes_cap[i] < nodes:
                    continue
                if mem_gb > 0 and pspec["mem_gb"] * max(nodes, 1) < mem_gb:
                    continue
                if gpus > 0:
                    if pspec["gpus"] == 0:
                        continue
                    if sim_full_free[p] * pspec["gpus"] < gpus: 
                        continue
                return job["remaining"]

        return float("inf")

    def _advance_arrivals(self):
        n_ep = len(self._episode_indices)
        while self.job_idx < n_ep:
            if self._ep_submit_secs[self.job_idx] <= self.current_time:
                global_idx = int(self._episode_indices[self.job_idx])
                job = self._row_to_job(global_idx)
                if job["run_time"] > 0.0 and job["wallclock_req"] > 0.0:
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
        Advance arrivals / completions / time until a schedulable job is found.

        Returns (has_next, throughput_reward), where throughput_reward is the SUM
        of all completion bonuses (eps per completed job) accrued while advancing
        the clock to the next decision point. Previously these completions
        happened here and their reward was silently discarded by the caller.
        """
        _last_completed = self.jobs_completed
        _last_arrived   = self.job_idx
        _backfill_cache: Optional[Dict] = None
        _cache_valid    = False
        throughput      = 0.0

        while True:
            self._advance_arrivals()
            throughput += self._complete_jobs()

            if (self.job_idx >= len(self._episode_indices)
                    and not self.pending_jobs
                    and not self.running_jobs):
                self._job_to_schedule = None
                return False, throughput

            if self.jobs_completed != _last_completed or self.job_idx != _last_arrived:
                _cache_valid    = False
                _last_completed = self.jobs_completed
                _last_arrived   = self.job_idx

            if self.pending_jobs:
                head = self.pending_jobs[0]
                if (self.current_time >= head.get("eligible_after", 0.0)
                        and self._eligible_actions_mask(head).any()):
                    self._job_to_schedule = head
                    self._is_backfill = False
                    return True, throughput

                if self.backfill_enabled and len(self.pending_jobs) > 1:
                    if not _cache_valid:
                        shadow_time = self._compute_shadow_time(head)
                        best_job, best_wt = None, float("inf")
                        for job in self.pending_jobs[1:]:
                            if self.current_time < job.get("eligible_after", 0.0):
                                continue
                            if job["wallclock_req"] > shadow_time:
                                continue
                            if (job["wallclock_req"] < best_wt
                                    and self._eligible_actions_mask(job).any()):
                                best_job = job
                                best_wt  = job["wallclock_req"]
                        _backfill_cache = best_job
                        _cache_valid    = True

                    if _backfill_cache is not None:
                        self._job_to_schedule = _backfill_cache
                        self._is_backfill = True
                        return True, throughput

            advanced = self._advance_time()
            if advanced == 0.0 and not self.running_jobs and not self.pending_jobs:
                self._job_to_schedule = None
                return False, throughput
            if self.current_time >= EPISODE_TIMEOUT_S:
                self._job_to_schedule = None
                return False, throughput
            _cache_valid = False

    def _advance_time(self) -> float:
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
            # causal wait cost - integral of queue length over time
            self._accrued_wait_cost += (dt / 3600.0) * len(self.pending_jobs)
            for j in self.pending_jobs:
                j["age"] += dt
            for i in range(len(self.running_jobs)):
                r = max(0.0, self.running_jobs[i]["remaining"] - dt)
                self.running_jobs[i]["remaining"] = r
                self._running_keys[i]             = r

        return dt

    def _trace_event(self, etype: str, **extra):
        """Append a snapshot event to the trace (no-op unless record_trace).

        Each event stores the simulation time, event type and the full pool
        state (full_free / mixed per pool), queue and running counts. Node
        identity is not needed: nodes are fungible, so any replay can fill
        grids deterministically from the counters.
        """
        if not self.record_trace:
            return
        self.trace.append({
            "t":  round(self.current_time, 1),
            "e":  etype,
            "ff": [self.pool_nodes_full_free[p] for p in POOL_NAMES],
            "mx": [self.pool_nodes_mixed[p] for p in POOL_NAMES],
            "q":  len(self.pending_jobs),
            "r":  len(self.running_jobs),
            **extra,
        })

    def save_trace(self, path) -> None:
        """Write the recorded trace as JSON for the replay/GIF tooling."""
        import json
        payload = {
            "meta": {
                "pool_names": POOL_NAMES,
                "pool_caps":  {p: POOL_SPECS[p]["nodes"] for p in POOL_NAMES},
                "n_events":   len(self.trace),
            },
            "events": self.trace,
        }
        with open(path, "w") as f:
            json.dump(payload, f)

    def _collect_wait_cost(self) -> float:
        """v3: return accrued queue waiting (job-hours) since last collection."""
        c = self._accrued_wait_cost
        self._accrued_wait_cost = 0.0
        return c

    def _assign_job(self, job: Dict, pool: str, slot_config: str) -> bool:
        job_id = job["job_id"]
        filled_existing_mixed = False 
        
        for i, j in enumerate(self.pending_jobs):
            if j["job_id"] == job_id:
                self.pending_jobs.pop(i)
                self._pending_keys.pop(i)
                break

        spec = POOL_SPECS[pool]
        pi   = self._pool_idx[pool]
        running_node_id = None  # only set for half-slot jobs

        if slot_config == "full":
            nodes_used       = job["nodes_req"]
            cores_allocated  = nodes_used * spec["cores_per_node"]
            mem_allocated_gb = nodes_used * spec["mem_gb"]

            assert self.pool_nodes_full_free[pool] >= nodes_used, \
                f"[BUG] full job needs {nodes_used} full-free nodes in {pool}, " \
                f"have {self.pool_nodes_full_free[pool]}"

            self.pool_nodes_full_free[pool] -= nodes_used
            self.pool_free_cores[pool]      -= cores_allocated

            if spec["gpus"] > 0:
                self.free_gpu_slots -= nodes_used * spec["gpus"]

        else:  # half slot
            cores_allocated  = CORES_PER_SOCKET
            mem_allocated_gb = spec["mem_gb"] * 0.5

            node_id = None
            open_nodes = self._open_half_slots[pool]
            if open_nodes:
                if spec["gpus"] == 0 or job["gpus_req"] == 0:
                    node_id = next(iter(open_nodes))
                else:
                    for nid in open_nodes:
                        if (self._mixed_node_slots[nid]["gpu_used"]
                                + job["gpus_req"] <= spec["gpus"]):
                            node_id = nid
                            break

            if node_id is not None:
                filled_existing_mixed = True
                st = self._mixed_node_slots[node_id]
                st["slots"]    += 1
                st["gpu_used"] += job["gpus_req"]
                self.pool_nodes_mixed[pool] -= 1
                del open_nodes[node_id]

            elif self.pool_nodes_full_free[pool] > 0:
                self.pool_nodes_full_free[pool] -= 1
                self.pool_nodes_mixed[pool]     += 1
                node_id = self._next_node_id
                self._next_node_id += 1
                self._mixed_node_slots[node_id] = {
                    "pool":     pool,
                    "slots":    1,
                    "gpu_used": job["gpus_req"],
                }
                open_nodes[node_id] = None

            else:
                raise AssertionError(
                    f"[BUG] half-slot assigned but no capacity in {pool}: "
                    f"full_free={self.pool_nodes_full_free[pool]}, "
                    f"mixed={self.pool_nodes_mixed[pool]}"
                )

            if spec["gpus"] > 0 and job["gpus_req"] > 0:
                self.free_gpu_slots -= job["gpus_req"]
                assert self.free_gpu_slots >= 0, "[BUG] free_gpu_slots negative"

            self.pool_free_cores[pool] -= cores_allocated
            running_node_id = node_id

            self._half_slot_actions += 1
            if filled_existing_mixed:
                self._colocation_fills += 1

        # Sync numpy mirrors
        self._pfn[pi] = self.pool_nodes_full_free[pool]
        self._pfc[pi] = self.pool_free_cores[pool]

        self.jobs_started += 1

        core_waste = (cores_allocated - job["cores_req"]) / max(cores_allocated, 1)
        mem_waste  = (
            max(0.0, mem_allocated_gb - job["mem_req_mb"] / 1024.0) / max(mem_allocated_gb, 1)
            if cores_allocated > 0 else 0.0
        )
        gpu_waste = 0.0
        if spec["gpus"] > 0 and job["gpus_req"] > 0:
            if slot_config == "full":
                allocated_gpus = job["nodes_req"] * spec["gpus"]
            else:
                allocated_gpus = spec["gpus"] // 2  
            gpu_waste = max(0.0, allocated_gpus - job["gpus_req"]) / max(allocated_gpus, 1)

        running_job = {
            **job,
            "pool":           pool,
            "slot_config":    slot_config,
            "coalloc_node_id": running_node_id if slot_config == "half" else None,
            "start_time":     self.current_time,
            "gpus_allocated": (job["gpus_req"] if slot_config == "half" else job["nodes_req"] 
                               * spec["gpus"]  if spec["gpus"] > 0      else 0),
            "remaining":      job["run_time"],
            "core_waste":     core_waste,
            "mem_waste":      mem_waste,
            "gpu_waste":      gpu_waste,
        }

        pos = bisect.bisect_right(self._running_keys, job["run_time"])
        self._running_keys.insert(pos, job["run_time"])
        self.running_jobs.insert(pos, running_job)

        self._trace_event("start", p=pool, s=slot_config)

        assert len(self._open_half_slots[pool]) == self.pool_nodes_mixed[pool]

        return filled_existing_mixed 


    def _complete_jobs(self) -> float:
        throughput_reward = 0.0

        while self.running_jobs and self._running_keys[0] <= 1e-6:
            job = self.running_jobs.pop(0)
            self._running_keys.pop(0)

            pool        = job["pool"]
            slot_config = job["slot_config"]
            spec_r      = POOL_SPECS[pool]
            pi          = self._pool_idx[pool]

            if slot_config == "full":
                nodes_freed = job["nodes_req"]

                self.pool_nodes_full_free[pool] += nodes_freed
                self.pool_free_cores[pool]      += nodes_freed * spec_r["cores_per_node"]

                if spec_r["gpus"] > 0:
                    self.free_gpu_slots += nodes_freed * spec_r["gpus"]

            else:  # half slot
                self.pool_free_cores[pool] += CORES_PER_SOCKET

                node_id = job["coalloc_node_id"]
                st           = self._mixed_node_slots[node_id]
                node_pool    = st["pool"]
                slots_before = st["slots"]

                assert node_pool == pool, (
                    f"[BUG] node_id {node_id} belongs to pool {node_pool}, "
                    f"but completing job was in pool {pool}"
                )

                if spec_r["gpus"] > 0 and job["gpus_allocated"] > 0:
                    self.free_gpu_slots += job["gpus_allocated"]

                if slots_before == 1:
                    del self._mixed_node_slots[node_id]
                    self._open_half_slots[pool].pop(node_id, None)
                    self.pool_nodes_mixed[pool]     -= 1
                    self.pool_nodes_full_free[pool] += 1
                elif slots_before == 2:
                    st["slots"]    -= 1
                    st["gpu_used"] -= job["gpus_allocated"]
                    self.pool_nodes_mixed[pool] += 1
                    self._open_half_slots[pool][node_id] = None
                else:
                    raise RuntimeError(
                        f"[BUG] unexpected slots value {slots_before} for node_id {node_id}"
                    )

            # Sync numpy mirrors
            self._pfn[pi] = self.pool_nodes_full_free[pool]
            self._pfc[pi] = self.pool_free_cores[pool]

            if is_synthetic(job):
                self._trace_event("end", p=pool)
                continue

            self.jobs_completed += 1

            wait_time  = max(0.0, job["start_time"] - job["submit_sec"])
            turnaround = max(0.0, self.current_time  - job["submit_sec"])
            #slowdown   = turnaround / max(job["wallclock_req"], 1.0)
            slowdown = 1.0 + wait_time / max(job["run_time"], 10.0)

            self.total_wait_time  += wait_time
            self.total_turnaround += turnaround
            self.total_slowdown   += slowdown
            self.total_core_waste += job["core_waste"]
            self.total_mem_waste  += job["mem_waste"]
            self.total_gpu_waste  += job["gpu_waste"]

            throughput_reward += self.eps

            self._trace_event("end", p=pool)

        for _p in POOL_NAMES:
            assert len(self._open_half_slots[_p]) == self.pool_nodes_mixed[_p], (
                f"[BUG] open_half_slots desync in {_p}: "
                f"{len(self._open_half_slots[_p])} != {self.pool_nodes_mixed[_p]}"
            )

        return throughput_reward
        
    

    def _lookahead_bonus(self) -> float:
        if not self.pending_jobs:
            return 0.0
        head = self.pending_jobs[0]
        if self.current_time < head.get("eligible_after", 0.0):
            return 0.0
        return self.eps_look if self._eligible_actions_mask(head).any() else 0.0

    # ── Co-allocation reward helpers ──────────────────────────────────────────

    def _opportunity_penalty(self, job: Dict, pool: str) -> float:
        """
        Penalise half-slot allocations that fragment scarce resources.

        Penalty conditions:
        (a) The job fits in a cheaper/smaller pool.
        (b) The target pool is under pressure from jobs that truly need it.
        (c) The allocation would create harmful GPU fragmentation.
        """

        penalty = 0.0

        nodes = max(job["nodes_req"], 1)

        mem_gb_total = job["mem_req_mb"] / 1024.0
        gpus_total   = job["gpus_req"]

        # Normalize per node
        mem_per_node  = mem_gb_total / nodes
        gpus_per_node = gpus_total / nodes

        # (a) Cheaper/smaller pool exists AND can take the job right now.
        # spec-fit alone is the wrong test: it teaches the agent to
        # protect scarce pools even while the cheap pool is saturated and
        # bigger pools sit idle with a full queue. Spilling to an idle pool is free
        # throughput and must not be penalised.
        for cheaper_pool in POOL_MEM_ORDER:
            if cheaper_pool == pool:
                break
            spec = POOL_SPECS[cheaper_pool]

            # GPUs per node do not fit
            if gpus_per_node > spec["gpus"]:
                continue

            # Memory per node does not fit
            if mem_per_node > spec["mem_gb"]:
                continue

            # Does the cheaper pool have room now?
            if (job["nodes_req"] == 1
                    and job["cores_req"] <= CORES_PER_SOCKET
                    and mem_per_node <= HALF_MEM_GB[cheaper_pool]):
                has_room = (self._half_slots_free(cheaper_pool) > 0)
            else:
                has_room = (self.pool_nodes_full_free[cheaper_pool]
                            >= job["nodes_req"])
            if not has_room:
                continue

            # Job fits in a cheaper pool that is actually available
            penalty -= self.r_opportunity_penalty
            break

        # (b) Queue pressure / fragmentation pressure
        if pool in ("large", "huge", "gpu") and penalty == 0.0:
            if pool == "large":
                jobs_needing = sum(
                    1 for j in self.pending_jobs
                    if (
                        (
                            (j["mem_req_mb"] / 1024.0)
                            / max(j["nodes_req"], 1)
                        ) > POOL_SPECS["standard"]["mem_gb"]
                    )
                )
            elif pool == "huge":
                # Jobs that cannot fit in large
                jobs_needing = sum(
                    1 for j in self.pending_jobs
                    if (
                        (
                            (j["mem_req_mb"] / 1024.0)
                            / max(j["nodes_req"], 1)
                        ) > POOL_SPECS["large"]["mem_gb"]
                    )
                )
            else:  # gpu pool
                jobs_needing = sum(
                    1 for j in self.pending_jobs
                    if (
                        # Needs full GPU capacity per node
                        (
                            j["gpus_req"]
                            / max(j["nodes_req"], 1)
                        ) >= POOL_SPECS["gpu"]["gpus"]
                        or
                        # Needs more than half GPU-node memory
                        (
                            (
                                j["mem_req_mb"] / 1024.0
                            )
                            / max(j["nodes_req"], 1)
                        ) > HALF_MEM_GB["gpu"]
                    )
                )
                current_job_fragments = (
                    gpus_per_node < POOL_SPECS["gpu"]["gpus"]
                    and mem_per_node <= HALF_MEM_GB["gpu"]
                )
                if not current_job_fragments:
                    return penalty

            # Penalise fragmentation under pressure
            if (
                jobs_needing > 0
                and self.pool_nodes_full_free[pool] <= jobs_needing
            ):
                penalty -= self.r_opportunity_penalty

        return penalty
    
    def _colocation_bonus(self, pool: str) -> float:
        """
        Small extra bonus for filling an already-mixed node.
        """
        if self.pool_nodes_mixed[pool] <= 0:
            return 0.0
        return self.r_colocation_bonus

    def _half_choice_shaping(self, job: Dict, pool: str, slot_config: str) -> float:
        """
        symmetric shaping for the half-vs-full decision (main packing signal).

        If the job fits a half slot in its cheapest fitting pool and that
        action is currently eligible:
        +w for taking a half slot, -w for consuming a full node.
        w grows with queue pressure and node scarcity: co-allocating two jobs
        per node doubles effective capacity precisely when the queue is long,
        so the incentive must increase under load.
        Returns 0 when no half slot is appropriate/available, so full
        allocations of half-ineligible jobs are never penalised.
        """
        if job["nodes_req"] != 1 or job["cores_req"] > CORES_PER_SOCKET:
            return 0.0

        mem_gb = job["mem_req_mb"] / 1024.0
        gpus   = job["gpus_req"]

        half_actions = {"standard": 1, "large": 3, "huge": 5, "gpu": 7}
        candidates = ["gpu"] if gpus > 0 else ["standard", "large", "huge"]

        mask = self._eligible_actions_mask(job)
        half_action = None
        for p in candidates:
            if gpus > 0 and gpus > POOL_SPECS[p]["gpus"] // 2:
                break
            if mem_gb <= HALF_MEM_GB[p] and mask[half_actions[p]]:
                half_action = half_actions[p]
                break

        if half_action is None:
            return 0.0  # no half slot available anywhere -> full is legitimate

        pressure = min(len(self.pending_jobs) / 200.0, 1.0)
        scarcity = 1.0 - (self.pool_nodes_full_free[pool]
                          / max(POOL_SPECS[pool]["nodes"], 1))
        w = self.r_half_choice * (0.5 + 0.5 * max(pressure, scarcity))
        return w if slot_config == "half" else -w
    
    def _best_eligible_action(self, job: Dict) -> Tuple[Optional[int], float]:
        """
        Return the best eligible action with lowest resource footprint among all
        possible actions, regardless of current capacity. Used to determine the 
        defer target.
        """
        cores = job["cores_req"]
        mem_gb  = job["mem_req_mb"] / 1024.0
        gpus = job["gpus_req"]
        nodes = max(job["nodes_req"], 1)
        mask = self._eligible_actions_mask(job, against_capacity=True)

        best_action, best_waste = None, float("inf")
        for action, (pool, slot) in ACTION_TO_POOL_SLOT.items():
            if not mask[action]:
                continue
            spec = POOL_SPECS[pool]
            alloc_cores = CORES_PER_SOCKET if slot == "half" else job["nodes_req"] * spec["cores_per_node"]
            alloc_mem = (spec["mem_gb"] * job["nodes_req"] if slot == "full" else spec["mem_gb"] * 0.5)
            
            waste_gpus = 0.0
            # Eligible actions have mem and core > 0
            waste_mem = (alloc_mem - mem_gb) / max(alloc_mem, 1.0)
            waste_cores = (alloc_cores - cores) / max(alloc_cores, 1.0)
            if (gpus > 0 and spec["gpus"] > 0):
                alloc_gpus = job["nodes_req"] * spec["gpus"] if slot == "full" else spec["gpus"] * 0.5
                waste_gpus = (alloc_gpus - gpus) / max(alloc_gpus, 1.0) 
            waste_score = (
                0.40 * waste_mem +
                0.20 * waste_cores +
                0.40 * waste_gpus +
                0.15 * POOL_SCARCITY_WEIGHT[pool]
            )
            if waste_score < best_waste:
                best_waste = waste_score
                best_action = action
            
        return best_action, best_waste if best_action is not None else float("inf")


    def _next_release_time_for_action(self, target_action: int) -> float:
        """
        Return the time until the best slot becomes available for target_action.
        For full slots: first completion in that pool.
        For half slots: first completion in that pool (frees a half-slot).
        """
        pool, slot = ACTION_TO_POOL_SLOT[target_action]
        for job in self.running_jobs:   # sorted by remaining
            if job["pool"] == pool:
                return max(job["remaining"], 60.0)
        return 300.0


    def _can_defer(self, job: Dict) -> bool:
        """
        Eligible restritions to defer a job
        """
        current_mask = self._eligible_actions_mask(job)
        no_pool_now = not current_mask.any()
        
        if no_pool_now:
            return True
        
        n_defers = job.get("n_defers", 0)
        if n_defers >= MAX_DEFERS:
            return False
        if job["age"] >= job["wallclock_req"] * 0.5:
            return False
        
        best_action, _ = self._best_eligible_action(job)
        if best_action is None:
            return False
        
        current_mask = self._eligible_actions_mask(job)

        #Only makes sense to defer if the best eligible action is currently ineligible
        return current_mask[best_action] == 0


    # ── Observation ───────────────────────────────────────────────────────────

    def _get_obs(self) -> Dict:
        buf = self._obs_buf
        buf[:] = 0.0

        # 1. Pending queue window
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

        # 2. Running jobs window
        off = self._jw_end
        for job in self.running_jobs[:RUN_WINDOW]:
            buf[off]       = min(job["remaining"] / MAX_WALLTIME_S, 1.0)
            buf[off+1]     = job["nodes_req"] / max(TOTAL_NODES, 1)
            buf[off+2]     = job["cores_req"] / max(MAX_CORES, 1)
            pool_id = self._pool_idx[job["pool"]]
            buf[off+3+pool_id] = 1.0
            buf[off+7]     = 1.0 if job["slot_config"] == "full" else 0.0  
            off += RUN_FEATS

        # 3. Queue aggregates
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

        # 4. Pool release times
        off = self._agg_end
        pool_min_rem: Dict[str, float] = {}
        for j in self.running_jobs:
            p, r = j["pool"], j["remaining"]
            if p not in pool_min_rem or r < pool_min_rem[p]:
                pool_min_rem[p] = r
        for i, pname in enumerate(POOL_NAMES):
            if pname in pool_min_rem:
                buf[off + i] = min(pool_min_rem[pname] / MAX_WALLTIME_S, 1.0)

        # 5. Backfill flag
        buf[self._rel_end] = 1.0 if self._is_backfill else 0.0

        # 6. Eligible action mask
        if self._job_to_schedule is not None:
            elig = self._eligible_actions_mask(self._job_to_schedule).astype(np.float32)
            elig[DEFER_ACTION] = float(self._can_defer(self._job_to_schedule)) 
        else:
            elig = np.ones(N_ACTIONS, dtype=np.float32)
        buf[self._bf_end:self._elig_end] = elig[:ELIGIBLE_MASK_FEATS]

        # 7. Memory fit ratio per action
        off = self._elig_end
        if self._job_to_schedule is not None:
            j = self._job_to_schedule
            mem_req_gb = j["mem_req_mb"] / 1024.0
            for action, (pool, slot) in ACTION_TO_POOL_SLOT.items():
                spec = POOL_SPECS[pool]
                alloc_mem = (spec["mem_gb"] * max(j["nodes_req"], 1)
                             if slot == "full" else spec["mem_gb"] * 0.5)
                buf[off + action] = (min(mem_req_gb / alloc_mem, 1.0)
                                     if alloc_mem > 0 and mem_req_gb <= alloc_mem else 0.0)
        
        # 8. Defer Features [wait_norm, n_defers_norm, defer_cost_norm]
        off = self._mf_end 
        if self._job_to_schedule is not None:
            j = self._job_to_schedule
            buf[off]   = min(j.get("age", 0) / MAX_WAIT_REF_S, 1.0)
            buf[off+1] = min(j.get("n_defers", 0) / MAX_DEFERS, 1.0)
            buf[off+2] = min(
                (j.get("age", 0) / MAX_WAIT_REF_S) *
                (j.get("n_defers", 0) / max(MAX_DEFERS, 1)),
                1.0
            )

        # 9. Cluster state [free_cores, free_nodes, half_slots, mixed] × 4 + 4 global
        off = self._def_end
        for i, name in enumerate(POOL_NAMES):
            nodes_cap = POOL_SPECS[name]["nodes"]
            cores_cap = nodes_cap * POOL_SPECS[name]["cores_per_node"]
            max_half  = self._pool_max_half_slots[name]
            fn        = self._free_nodes(name)
            hs        = self._half_slots_free(name)
            mx        = self.pool_nodes_mixed[name]
            fc        = self.pool_free_cores[name]

            buf[off + i*4]     = fc  / max(cores_cap, 1)
            buf[off + i*4 + 1] = fn  / max(nodes_cap, 1)
            buf[off + i*4 + 2] = hs  / max(max_half,  1)
            buf[off + i*4 + 3] = mx  / max(nodes_cap, 1)

        off2 = off + N_POOLS * 4
        buf[off2]   = self.free_gpu_slots / max(self._max_gpu_slots, 1)
        used_cores  = self._total_cores - sum(self.pool_free_cores.values())
        buf[off2+1] = used_cores / self._total_cores
        buf[off2+2] = min(len(self.pending_jobs) / 2000.0, 1.0)
        buf[off2+3] = min(self.current_time / (86400.0 * 30), 1.0)

        used_gpu_nodes = POOL_SPECS["gpu"]["nodes"] - self._free_nodes("gpu")
        buf[off2 + 4] = used_gpu_nodes / max(POOL_SPECS["gpu"]["nodes"], 1)

        buf[off2 + 5] = (
            sum(1 for j in self.pending_jobs if j["nodes_req"] >= 4)
            / max(len(self.pending_jobs), 1)
        ) if self.pending_jobs else 0.0

        # 10. Action mask for RLlib
        if self._job_to_schedule is not None:
            mask = self._eligible_actions_mask(self._job_to_schedule).astype(np.float32)
            mask[DEFER_ACTION] = float(self._can_defer(self._job_to_schedule))
            if mask.sum() == 0:
                mask = np.ones(N_ACTIONS, dtype=np.float32)
        else:
            mask = np.ones(N_ACTIONS, dtype=np.float32)

        np.clip(buf, 0.0, 1.0, out=buf)
        return {"obs": buf.copy(), "action_mask": mask}

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self, action: int) -> Tuple:
        """
        Execute one scheduling decision and advance the simulation.
        Some reward components:
        - r_opportunity
            Penalises half-slot allocations that fragment scarce pools when
            smaller/cheaper pools could satisfy the job or when queue pressure
            exists for that pool.
        - r_defer
            Penalises delaying jobs. PPO should learn to defer only when the
            future allocation quality compensates the defer penalty.
        """
        reward = 0.0
        _agent_action = action  
        filled_existing = False

        if self._job_to_schedule is not None:
          
            self._render_job            = dict(self._job_to_schedule)
            self._render_eligible       = self._eligible_pools(self._job_to_schedule)
            self._render_was_backfill   = self._is_backfill
            _rb_action, _               = self._best_eligible_action(self._job_to_schedule)
            self._render_best_action    = _rb_action
            self._render_pool_full_free = dict(self.pool_nodes_full_free)
            self._render_pool_mixed     = dict(self.pool_nodes_mixed)

            # ================================================================
            # DEFER ACTION
            # ================================================================
            if action == DEFER_ACTION:
                j = self._job_to_schedule
                starvation = (
                    j.get("n_defers", 0) >= MAX_DEFERS or
                    j["age"] >= j["wallclock_req"] * 0.5
                )
                best_action, _ = self._best_eligible_action(j)
                current_mask   = self._eligible_actions_mask(j)
                best_available = (
                    best_action is not None and
                    current_mask[best_action]
                )
                # ------------------------------------------------------------
                # Invalid defer: if job already starved or the best placement is already available
                # ------------------------------------------------------------
                no_pool_now = not current_mask.any()
                if (starvation and not no_pool_now) or best_available:
                    if best_action is not None and current_mask[best_action]:
                        action = best_action
                    else:
                        valid_actions = np.where(current_mask > 0)[0]
                        action = int(valid_actions[0]) if len(valid_actions) > 0 else 0

                # ------------------------------------------------------------
                # Valid defer
                # ------------------------------------------------------------
                else:
                    self._defer_wall_sum  += j["wallclock_req"]
                    self._defer_nodes_sum += j["nodes_req"]
                    self._defer_mem_sum   += j["mem_req_mb"] / 1024.0
                    self._defer_n         += 1
                    delay = self._next_release_time_for_action(best_action)

                    j["n_defers"] = j.get("n_defers", 0) + 1
                    j["eligible_after"] = self.current_time + delay

                    original_idx = -1
                    for i, pj in enumerate(self.pending_jobs):
                        if pj["job_id"] == j["job_id"]:
                            original_idx = i
                            self.pending_jobs.pop(i)
                            self._pending_keys.pop(i)
                            break

                    r_defer = -self.alpha * 0.25 * min(delay / MAX_WAIT_REF_S, 1.0)
                    reward += r_defer

                    pos = bisect.bisect_right(self._pending_keys, j["submit_sec"])
                    self._pending_keys.insert(pos, j["submit_sec"])
                    self.pending_jobs.insert(pos, j)

                    self._trace_event("defer")

                    has_next, throughput = self._determine_schedulable_job()
                    reward += throughput
                    reward -= self.alpha * min(
                        self._collect_wait_cost() / self.wait_cost_norm, 4.0)

                    reward = float(np.clip(reward, -5.0, 5.0))

                    terminated = (
                        not has_next or
                        self.jobs_started >= self.max_jobs_episode or
                        self.current_time >= EPISODE_TIMEOUT_S
                    )

                    self.step_count += 1

                    info = {
                        "jobs_completed":       self.jobs_completed,
                        "jobs_started":         self.jobs_started,
                        "pending_jobs":         len(self.pending_jobs),
                        "running_jobs":         len(self.running_jobs),
                        "current_time_days":    self.current_time / 86400.0,
                        "pool_nodes_full_free": dict(self.pool_nodes_full_free),
                        "pool_nodes_mixed":     dict(self.pool_nodes_mixed),
                        "is_backfill":          self._is_backfill,
                        "deferred":             True,
                        "defer_delay_s":        delay,
                        "defer_target_action":  best_action,
                        "filled_existing_mixed": False,
                    }

                    return self._get_obs(), reward, terminated, False, info

            # ================================================================
            # NORMAL ALLOCATION
            # ================================================================
            pool, slot_config = ACTION_TO_POOL_SLOT[action]

            mask = self._eligible_actions_mask(self._job_to_schedule)
            # fallback if invalid action selected
            if not mask[action]:
                alloc_mask = mask.copy()
                alloc_mask[DEFER_ACTION] = 0.0  
                valid_actions = np.where(alloc_mask > 0)[0]

                if len(valid_actions) > 0:
                    action = int(valid_actions[0])
                    pool, slot_config = ACTION_TO_POOL_SLOT[action]
                else:
                    reward -= 3.0

            if mask[action]:
                if _agent_action != DEFER_ACTION:
                    _j = self._job_to_schedule
                    self._alloc_wall_sum  += _j["wallclock_req"]
                    self._alloc_nodes_sum += _j["nodes_req"]
                    self._alloc_mem_sum   += _j["mem_req_mb"] / 1024.0
                    self._alloc_n         += 1

                job_age = self._job_to_schedule["age"]

                # ------------------------------------------------------------
                # WAIT PENALTY
                # The system-wide waiting cost is charged causally as the
                # clock advances (see _advance_time / _collect_wait_cost).
                # Only a small residual term on this job's own age remains,
                # weighted so short (slowdown-sensitive) jobs hurt more.
                # ------------------------------------------------------------
                current_job = self._job_to_schedule
                wait_penalty_weight = 1.0 + (1.0 / max(current_job["wallclock_req"] / 3600, 1.0))
                r_wait = -0.2 * self.alpha * wait_penalty_weight * min(
                    job_age / MAX_WAIT_REF_S, 1.0)

                # ------------------------------------------------------------
                # HALF-SLOT SPECIFIC TERMS
                # ------------------------------------------------------------
                r_opportunity = 0.0
                r_colocation  = 0.0
                coloc_bonus   = 0.0

                r_opportunity = self._opportunity_penalty(self._job_to_schedule, pool)

                r_half = self._half_choice_shaping(
                    self._job_to_schedule, pool, slot_config)

                if slot_config == "half":
                    coloc_bonus = self._colocation_bonus(pool)

                filled_existing = self._assign_job(self._job_to_schedule, pool, slot_config)

                if slot_config == "half" and filled_existing:
                    r_colocation = coloc_bonus

                jid = self._job_to_schedule["job_id"]

                running = next(
                    (j for j in self.running_jobs if j["job_id"] == jid),
                    None
                )

                # ------------------------------------------------------------
                # WASTE PENALTIES
                # ------------------------------------------------------------
                r_waste = 0.0

                if running is not None:

                    r_core = -self.beta  * running["core_waste"]
                    r_mem  = -self.gamma * running["mem_waste"]
                    r_gpu  = -self.delta * running["gpu_waste"]

                    r_waste = r_core + r_mem + r_gpu

                # ------------------------------------------------------------
                # LOOKAHEAD BONUS
                # ------------------------------------------------------------
                r_look = self._lookahead_bonus()

                reward += (
                    r_wait +
                    r_waste +
                    r_look +
                    r_opportunity +
                    r_half +
                    r_colocation
                )

        # ====================================================================
        # ADVANCE TO NEXT DECISION POINT (credit completions along the way)
        # ====================================================================
        has_next, throughput = self._determine_schedulable_job()
        reward += throughput
        reward -= self.alpha * min(
            self._collect_wait_cost() / self.wait_cost_norm, 4.0)

        reward = float(np.clip(reward, -5.0, 5.0))

        terminated = (
            not has_next or
            self.jobs_started >= self.max_jobs_episode or
            self.current_time >= EPISODE_TIMEOUT_S
        )
        self.step_count += 1
        info = {
            "jobs_completed":       self.jobs_completed,
            "jobs_started":         self.jobs_started,
            "pending_jobs":         len(self.pending_jobs),
            "running_jobs":         len(self.running_jobs),
            "current_time_days":    self.current_time / 86400.0,
            "pool_nodes_full_free": dict(self.pool_nodes_full_free),
            "pool_nodes_mixed":     dict(self.pool_nodes_mixed),
            "is_backfill":          self._is_backfill,
            "deferred":             False,
            "filled_existing_mixed": filled_existing,
        }
        return self._get_obs(), reward, terminated, False, info

    # ── Metrics ───────────────────────────────────────────────────────────────

    def get_metrics(self) -> Dict:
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
            "half_slot_rate":     self._half_slot_actions / max(self.jobs_started, 1),
            "colocation_rate":    (self._colocation_fills / self._half_slot_actions
                                     if self._half_slot_actions > 0 else 0.0),
            "mean_defer_walltime_h": (self._defer_wall_sum / self._defer_n / 3600.0) if self._defer_n else 0.0,
            "mean_alloc_walltime_h": (self._alloc_wall_sum / self._alloc_n / 3600.0) if self._alloc_n else 0.0,
            "mean_defer_nodes":      (self._defer_nodes_sum / self._defer_n) if self._defer_n else 0.0,
            "mean_alloc_nodes":      (self._alloc_nodes_sum / self._alloc_n) if self._alloc_n else 0.0,
            "mean_defer_mem_gb":     (self._defer_mem_sum / self._defer_n) if self._defer_n else 0.0,
            "mean_alloc_mem_gb":     (self._alloc_mem_sum / self._alloc_n) if self._alloc_n else 0.0,
            "n_defer_decisions":     self._defer_n,
            "n_alloc_decisions":     self._alloc_n,
        }

    # ── Render ────────────────────────────────────────────────────────────────

    def render(self, mode="human", last_action=None):
        if mode != "human":
            return

        use_snapshot = last_action is not None and self._render_job is not None
        status = "BACKFILL" if (self._render_was_backfill if use_snapshot else self._is_backfill) else "FCFS HEAD"

        print(f"\n{'='*100}")
        print(f"Simulation Time: {self.current_time/86400:7.2f} days  |  "
            f"Pending: {len(self.pending_jobs):4d}  |  "
            f"Running: {len(self.running_jobs):3d}  |  "
            f"Completed: {self.jobs_completed:6d}")
        print(f"{'='*100}")

        print(f"   {'Pool':<10} {'full_free':>9} {'mixed':>6} {'occupied':>9} "
            f"{'half_slots':>11} {'gpu_free':>9}")
        print(f"   {'-'*60}")
        for pool in POOL_NAMES:
            frf  = self.pool_nodes_full_free[pool]
            mx   = self.pool_nodes_mixed[pool]
            cap  = POOL_SPECS[pool]["nodes"]
            occ  = cap - frf - mx
            hs   = self._half_slots_free(pool)
            spec = POOL_SPECS[pool]
            if spec["gpus"] > 0:
                gpu_free = frf * spec["gpus"] + sum(
                    spec["gpus"] - st["gpu_used"]
                    for st in self._mixed_node_slots.values()
                    if st["pool"] == pool and st["slots"] == 1
                )
                gpu_str = f"{gpu_free:>9d}"
            else:
                gpu_str = f"{'-':>9}"
            print(f"   {pool:<10} {frf:>9d} {mx:>6d} {occ:>9d} {hs:>11d} {gpu_str}")

        if use_snapshot:
            j        = self._render_job
            eligible = self._render_eligible
            pool_full_free = self._render_pool_full_free
            pool_mixed     = self._render_pool_mixed
            best_action    = self._render_best_action
        else:
            j = self._job_to_schedule
            if not j:
                print("\n-> No job to schedule (advancing time)")
                print(f"{'='*100}")
                return
            eligible = self._eligible_pools(j)
            pool_full_free = self.pool_nodes_full_free
            pool_mixed     = self.pool_nodes_mixed
            best_action, _ = self._best_eligible_action(j)

        mem_req_gb = j["mem_req_mb"] / 1024.0
        nd         = j.get("n_defers", 0)

        print(f"\n-> {status} Job to schedule:  [defers: {nd}/{MAX_DEFERS}]")
        print(f"   Nodes: {j['nodes_req']:4d}  |  "
            f"Cores: {j['cores_req']:5d}  |  "
            f"GPUs: {j['gpus_req']:3d}  |  "
            f"Mem: {mem_req_gb:7.1f} GB  |  "
            f"Walltime: {j['wallclock_req']/3600:6.1f}h  |  "
            f"Age: {j['age']/3600:5.1f}h")
        print(f"   Eligible: {eligible if eligible else '-'}")

        if last_action is None:
            print(f"{'='*100}")
            return

        # ── Defer action ───────────────────────────────────────────────────────
        if last_action == DEFER_ACTION:
            if best_action is not None:
                bp, bs = ACTION_TO_POOL_SLOT[best_action]
                delay  = self._next_release_time_for_action(best_action)
                print(f"   CHOSEN -> DEFER  "
                    f"(target: {bp}/{bs}  |  est. release: {delay/3600:.1f}h  |  "
                    f"defers after: {nd+1}/{MAX_DEFERS})")
            else:
                print(f"   CHOSEN -> DEFER  (no clear target)")
            print(f"{'='*100}")
            return

        # ── Pool/slot allocation ───────────────────────────────────────────────
        if last_action not in ACTION_TO_POOL_SLOT:
            print(f"   CHOSEN -> UNKNOWN action {last_action}")
            print(f"{'='*100}")
            return

        chosen_pool, chosen_slot = ACTION_TO_POOL_SLOT[last_action]
        chosen_label = f"{chosen_pool}/{chosen_slot}"
        is_valid     = chosen_label in eligible

        best_label = (f"{ACTION_TO_POOL_SLOT[best_action][0]}/"
                    f"{ACTION_TO_POOL_SLOT[best_action][1]}"
                    if best_action is not None else "-")

        is_optimal = is_valid and (chosen_label == best_label)
        is_coloc   = (chosen_slot == "half"
                    and pool_mixed.get(chosen_pool, 0) > 0)

        if not is_valid:
            tag = "  X INVALID (penalty -3.0)"
        elif is_optimal:
            tag = "  optimal"
        else:
            tag = f" sub-optimal  (best: {best_label})"

        coloc_note = "  [fills mixed node]" if is_coloc else ""
        print(f"   CHOSEN -> {chosen_label.upper()}{tag}{coloc_note}")

        # Per-action waste table - usa disponibilidade do snapshot (pré-decisão)
        print(f"\n   {'Pool/slot':<20} {'Mem alloc':>10} {'Mem req':>9} "
            f"{'Mem waste':>10} {'Available':>10}")
        print(f"   {'-'*65}")
        for act, (pool, slot) in ACTION_TO_POOL_SLOT.items():
            spec     = POOL_SPECS[pool]
            alloc    = (spec["mem_gb"] * max(j["nodes_req"], 1)
                        if slot == "full" else spec["mem_gb"] * 0.5)
            waste    = max(0.0, alloc - mem_req_gb) / max(alloc, 1) * 100
            label    = f"{pool}/{slot}"
            in_elig  = label in eligible

            if slot == "full":
                avail = pool_full_free[pool]
                avail_str = f"{avail:>9d}n"
            else:
                avail = 2 * pool_full_free[pool] + pool_mixed[pool]
                avail_str = f"{avail:>9d}hs"

            marker = ""
            if label == chosen_label:
                marker = "  <- chosen"
                if not is_valid:
                    marker += " (INVALID)"
                elif is_optimal:
                    marker += " (optimal)"
                else:
                    marker += " (sub-opt)"
            elif label == best_label and not is_optimal:
                marker = "  <- best"

            elig_mark = "" if in_elig else "  (ineligible)"
            print(f"   {label:<20} {alloc:>8.0f} GB  "
                f"{mem_req_gb:>7.1f} GB  "
                f"{waste:>9.1f}%  "
                f"{avail_str}"
                f"{marker}{elig_mark}")

        print(f"{'='*100}")