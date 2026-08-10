"""
kestrel_env_coalloc.py
=======================
Kestrel HPC Scheduling Environment with Co-allocation Support.

Kestrel hardware (NREL, 2023-2025):
  standard : 2240 nodes, 104 cores (Intel Xeon Sapphire Rapids), 256 GB RAM
  bigmem   :   64 nodes, 104 cores (Intel Xeon Sapphire Rapids), 1024 GB RAM
  gpu_384  :  108 nodes, 128 cores (AMD Genoa), 384 GB RAM,  4x H100 SXM GPUs
  gpu_768  :   24 nodes, 128 cores (AMD Genoa), 768 GB RAM,  4x H100 SXM GPUs
  gpu_1536 :   24 nodes, 128 cores (AMD Genoa), 1536 GB RAM, 4x H100 SXM GPUs

Co-allocation model
--------------------
Each physical node has 2 symmetric sockets:
  CPU pools (standard, bigmem)   : 104 cores/node -> 52 cores/socket
  GPU pools (gpu_384/768/1536)   : 128 cores/node -> 64 cores/socket,
                                    4 GPUs/node -> 2 GPUs/socket

  - "full" job : whole node (all cores + 100% node memory, any nodes_req)
  - "half" job : one socket  (52 or 64 cores + 50% node memory,
                  nodes_req == 1 only). GPU "half" jobs require <= half the
                  node's GPUs (2 for all GPU pools here).

Node states per pool (explicit counters, never derived from each other):
  pool_nodes_full_free : both slots free
  pool_nodes_mixed     : exactly one slot occupied, one free
  pool_nodes_occupied  : both slots occupied (derived, for observation only)

Invariant (checked on every assignment/release):
  pool_nodes_full_free + pool_nodes_mixed + pool_nodes_occupied = pool_capacity

pool_free_nodes (nodes with >= 1 slot free) is always computed as:
  pool_nodes_full_free + pool_nodes_mixed

Action space - Discrete(11):
  0  standard / full
  1  standard / half
  2  bigmem   / full
  3  bigmem   / half
  4  gpu_384  / full
  5  gpu_384  / half
  6  gpu_768  / full
  7  gpu_768  / half
  8  gpu_1536 / full
  9  gpu_1536 / half
  10 defer

Running jobs use absolute finish_time (current_time + run_time) rather than
a decrementing remaining counter, per kestrel_env.py's design - critical for
Kestrel where jobs run for days. _advance_time skips directly to the next
event without iterating over all running jobs. _complete_jobs fires when
finish_time <= current_time.

Reward structure (Kestrel weights, extended with co-allocation terms):
  r_wait        = -alpha * weighted (80% head age / 20% job age) * queue factor
  r_core        = -beta  * core_waste   (meaningful: 104 vs 128 cores/node)
  r_mem         = -gamma * mem_waste    (primary pool-selection signal)
  r_look        = +eps_look if FCFS head schedulable after this assignment
  r_thru        = +eps per job completed during time advance
  r_scarcity    = -POOL_SCARCITY_WEIGHT[pool] * occupancy_fraction
  r_gpu_misuse  = -GPU_MISUSE_PENALTY if CPU job placed on GPU pool while a
                  CPU pool still has capacity (full-slot allocations only)
  r_opportunity = -r_opportunity_penalty for half-slot allocations that
                  fragment scarce pools when a cheaper pool / full slot
                  could satisfy the job, or under queue pressure
  r_colocation  = +r_colocation_bonus when a half-slot allocation fills an
                  already-mixed node (completes the pair)
  r_half_choice = ±r_half_choice * (0.5 + 0.5*max(queue_pressure, node_scarcity))
                  symmetric half-vs-full incentive; +w for half, -w for full
                  when a half slot is appropriate and available, 0 otherwise
  r_defer       = -alpha * delay_norm * saturation/congestion multipliers
                  (defer path only)

Final normalisation: reward / 10.0, clipped to [-8, 8].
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
    "standard": {"nodes": 2240, "cores_per_node": 104, "mem_gb":  256, "gpus": 0},
    "bigmem":   {"nodes":   64, "cores_per_node": 104, "mem_gb": 1024, "gpus": 0},
    "gpu_384":  {"nodes":  108, "cores_per_node": 128, "mem_gb":  384, "gpus": 4},
    "gpu_768":  {"nodes":   24, "cores_per_node": 128, "mem_gb":  768, "gpus": 4},
    "gpu_1536": {"nodes":   24, "cores_per_node": 128, "mem_gb": 1536, "gpus": 4},
}

POOL_NAMES  = list(POOL_SPECS.keys())
N_POOLS     = len(POOL_NAMES)   # 5
TOTAL_NODES = sum(s["nodes"] for s in POOL_SPECS.values())  # 2460

GPU_POOL_NAMES = {"gpu_384", "gpu_768", "gpu_1536"}
CPU_POOL_NAMES = {"standard", "bigmem"}

# Order matters: smallest/cheapest first - used for opportunity penalty.
POOL_MEM_ORDER = ["standard", "bigmem", "gpu_384", "gpu_768", "gpu_1536"]

# Cores per socket (half-slot) per pool - node cores / 2.
CORES_PER_SOCKET: Dict[str, int] = {
    p: spec["cores_per_node"] // 2 for p, spec in POOL_SPECS.items()
}

# Half-slot memory (50% of node memory) per pool.
HALF_MEM_GB: Dict[str, float] = {
    p: spec["mem_gb"] / 2.0 for p, spec in POOL_SPECS.items()
}

# Half-slot GPU allocation (50% of node GPUs) - only meaningful for GPU pools.
HALF_GPUS: Dict[str, int] = {
    p: spec["gpus"] // 2 for p, spec in POOL_SPECS.items()
}

# Action space -------------------------------------------------------------
ACTION_TO_POOL_SLOT: Dict[int, Tuple[str, str]] = {
    0: ("standard",  "full"),
    1: ("standard",  "half"),
    2: ("bigmem",    "full"),
    3: ("bigmem",    "half"),
    4: ("gpu_384",   "full"),
    5: ("gpu_384",   "half"),
    6: ("gpu_768",   "full"),
    7: ("gpu_768",   "half"),
    8: ("gpu_1536",  "full"),
    9: ("gpu_1536",  "half"),
}
DEFER_ACTION = 10
N_ACTIONS    = len(ACTION_TO_POOL_SLOT) + 1   # 10 + 1 = 11

POOL_TO_FULL_ACTION: Dict[str, int] = {"standard": 0, "bigmem": 2, "gpu_384": 4, "gpu_768": 6, "gpu_1536": 8}
POOL_TO_HALF_ACTION: Dict[str, int] = {"standard": 1, "bigmem": 3, "gpu_384": 5, "gpu_768": 7, "gpu_1536": 9}

MAX_DEFERS = 3

# Normalisation constants ----------------------------------------------------
MAX_WALLTIME_S = 86400.0 * 7
MAX_CORES      = TOTAL_NODES * 128
MAX_MEM_MB     = 1536 * 1024           # largest GPU pool: 1536 GB
MAX_WAIT_REF_S = 24 * 3600.0
MAX_GPUS       = (108 + 24 + 24) * 4   # 624 total H100 slots

EPISODE_TIMEOUT_S = 45 * 86400.0

# Observation space dimensions ------------------------------------------------
JOB_FEATS           = 7         # per pending job: nodes, cores, GPUs, mem, walltime, QoS, age
RUN_FEATS           = 8         # per running job: remaining, nodes, cores, one-hot pool (5 bits in 5 slots)
RUN_WINDOW          = 16        # number of running jobs shown (soonest to complete)
QUEUE_AGG_FEATS     = 8         # aggregate queue statistics
POOL_RELEASE_FEATS  = N_POOLS   # 5: min remaining time per pool
IS_BACKFILL_FEATS   = 1         # 1 if current job is a backfill candidate
ELIGIBLE_MASK_FEATS = N_ACTIONS   # 11: feasibility bits for the current job (incl. defer)
MEM_FIT_FEATS       = N_ACTIONS   # 11: mem_req / alloc_mem per action
DEFER_FEATS         = 3           # wait_norm, n_defers_norm, defer_cost_norm
CLUSTER_FEATS       = N_POOLS * 4 + 6   # per-pool: free_cores, free_nodes, half_slots_free,
                                        # mixed_frac (20) + 6 global features

# Scarcity penalty - GPU pools are most expensive/scarce.
POOL_SCARCITY_WEIGHT: Dict[str, float] = {
    "standard": 0.00,
    "bigmem":   0.20,
    "gpu_384":  0.40,
    "gpu_768":  0.50,
    "gpu_1536": 0.60,
}

# GPU misuse penalty - applied when a CPU job is placed on a GPU pool (full
# slot) while standard/bigmem (full) still has capacity.
GPU_MISUSE_PENALTY = 0.75


class KestrelHPCEnvCoalloc(gym.Env):
    """
    Kestrel HPC scheduling environment with co-allocation (half-slot) support
    and a defer action.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()
        config = config or {}

        self.window_size      = config.get("window_size", 32)
        self.max_jobs_episode = config.get("max_jobs_episode", 5000)
        self.backfill_enabled = config.get("backfill_enabled", True)
        self.eval_start_idx   = config.get("eval_start_idx", None)

        self.alpha    = config.get("alpha",    0.50)   # wait time penalty weight
        self.beta     = config.get("beta",     0.15)   # core waste penalty weight
        self.gamma    = config.get("gamma",    0.45)   # memory waste penalty weight
        self.delta    = config.get("delta",    0.20)   # GPU waste penalty weight (unused in reward, kept for API compat)
        self.eps      = config.get("eps",      0.00)   # throughput bonus per completed job
        self.eps_look = config.get("eps_look", 0.20)   # lookahead bonus

        self.r_opportunity_penalty = config.get("r_opportunity_penalty", 0.15)
        self.r_colocation_bonus    = config.get("r_colocation_bonus",    0.35)
        self.r_half_choice         = config.get("r_half_choice",         0.40)

        self.warmup_node_utilization = config.get("warmup_node_utilization", 0.0)
        self.warmup_seed             = config.get("warmup_seed",             None)
        self.warmup_verbose          = config.get("warmup_verbose",          False)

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
        self._pool_max_half_slots = {p: POOL_SPECS[p]["nodes"] * 2 for p in POOL_NAMES}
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
            self.window_size * JOB_FEATS   # 32 * 7  = 224
            + RUN_WINDOW * RUN_FEATS        # 16 * 8  = 128
            + QUEUE_AGG_FEATS               # 8
            + POOL_RELEASE_FEATS            # 5
            + IS_BACKFILL_FEATS             # 1
            + ELIGIBLE_MASK_FEATS           # 11
            + MEM_FIT_FEATS                 # 11
            + DEFER_FEATS                   # 3
            + CLUSTER_FEATS                 # 26
        # = 224 + 128 + 8 + 5 + 1 + 11 + 11 + 3 + 26 = 417
        )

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

    def _sync_pfn_pfc(self):
        """Sync numpy mirrors from the authoritative dict counters."""
        for i, p in enumerate(POOL_NAMES):
            self._pfn[i] = self.pool_nodes_full_free[p]
            self._pfc[i] = self.pool_free_cores[p]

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

        # ── Co-allocation behaviour counters (additive metrics only) ───────
        self._half_slot_actions  = 0   # number of half-slot allocations made
        self._colocation_fills   = 0   # half-slot allocations that filled an already-mixed node 
        self.action_counts        = np.zeros(N_ACTIONS, dtype=np.int64)
        self.defer_requested       = 0
        self.defer_executed        = 0
        self.defer_forced          = 0
        self.invalid_action_count  = 0

        # Defer-vs-allocate job profile
        self._defer_wall_sum  = 0.0
        self._defer_nodes_sum = 0.0
        self._defer_mem_sum   = 0.0
        self._defer_n         = 0
        self._alloc_wall_sum  = 0.0
        self._alloc_nodes_sum = 0.0
        self._alloc_mem_sum   = 0.0
        self._alloc_n         = 0

        # ── Co-allocation node state ────────
        # Invariant: full_free + mixed + occupied = pool_capacity (always)
        # pool_free_nodes = full_free + mixed  (derived, never stored)
        self.pool_nodes_full_free: Dict[str, int] = {
            n: s["nodes"] for n, s in POOL_SPECS.items()
        }
        self.pool_nodes_mixed: Dict[str, int] = {n: 0 for n in POOL_SPECS}
        self._open_half_slots: Dict[str, Dict[int, None]] = {p: {} for p in POOL_SPECS}
        self._pool_node_time: Dict[str, float] = {p: 0.0 for p in POOL_NAMES}

        # _mixed_node_slots: node_id -> {"pool": str, "slots": 1|2, "gpu_used": int}
        self._mixed_node_slots: Dict[int, Dict] = {}
        self._next_node_id: int = 0

        # Cores: tracked separately (half jobs use CORES_PER_SOCKET[pool], not whole node).
        self.pool_free_cores: Dict[str, int] = {
            n: s["nodes"] * s["cores_per_node"] for n, s in POOL_SPECS.items()
        }

        self.free_gpu_slots: int = sum(
            POOL_SPECS[p]["nodes"] * POOL_SPECS[p]["gpus"]
            for p in GPU_POOL_NAMES
        )

        # NumPy mirrors of free full-nodes and free cores - used in eligibility checks.
        self._pfn = np.array([self.pool_nodes_full_free[p] for p in POOL_NAMES], dtype=np.int32)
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
        self._render_job                     = None
        self._render_eligible                = None
        self._render_was_backfill            = False
        self._render_best_action             = None
        self._render_pool_nodes_full_free    = {}
        self._render_pool_nodes_mixed        = {}
        
        if self.warmup_node_utilization:
            warmup_cluster(self, self.warmup_node_utilization,
                        seed=self.warmup_seed,
                        verbose=self.warmup_verbose)

        self._advance_arrivals()
        self._determine_schedulable_job()
        return self._get_obs(), {}

    # ── Eligibility ───────────────────────────────────────────────────────────

    def _eligible_actions_mask(self, job: Dict,
                                against_capacity: bool = False) -> np.ndarray:
        """
        Return a binary mask of shape (N_ACTIONS,) indicating which actions
        (pool/slot combinations, excluding defer) are currently feasible for
        this job.

        CPU jobs (gpus_req == 0):
          Eligible for ALL pools (including GPU pools), full or half slot,
          subject to node/core/memory fit. The agent learns to prefer CPU
          pools via the GPU misuse penalty in step().

        GPU jobs (gpus_req > 0):
          Only eligible for GPU pools with sufficient free GPU slots.
          Standard and bigmem are excluded (no GPU hardware). Half-slot GPU
          allocations require gpus_req <= HALF_GPUS[pool].

        Parameters
        ----------
        against_capacity : bool
            False (default): check current free resources.
            True: check pool maximum capacity - used by
            _is_permanently_infeasible and _best_eligible_action.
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
                if cores > CORES_PER_SOCKET[pool]:
                    continue
                half_mem = HALF_MEM_GB[pool]
                if half_mem <= 0.0 or mem_gb > half_mem:
                    continue
                if gpus > 0:
                    if spec["gpus"] == 0:
                        continue
                    if gpus > HALF_GPUS[pool]:
                        continue

                if not against_capacity:
                    if spec["gpus"] > 0 and gpus > 0:
                        feasible = False
                        # A fully-free node has the whole node's GPUs available.
                        if self.pool_nodes_full_free[pool] > 0 and self.free_gpu_slots >= gpus:
                            feasible = True
                        # Or an existing mixed node with enough remaining GPU budget.
                        if not feasible:
                            for nid, st in self._mixed_node_slots.items():
                                if st["pool"] != pool or st["slots"] != 1:
                                    continue
                                if st["gpu_used"] + gpus <= spec["gpus"]:
                                    feasible = True
                                    break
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
        """Return True if this job can never run on any action regardless of state."""
        return not self._eligible_actions_mask(job, against_capacity=True).any()

    def _eligible_pools(self, job: Dict) -> List[str]:
        """Return 'pool/slot' labels currently eligible for this job (for external use / render)."""
        mask = self._eligible_actions_mask(job)
        result = [f"{ACTION_TO_POOL_SLOT[i][0]}/{ACTION_TO_POOL_SLOT[i][1]}"
                  for i in range(N_ACTIONS - 1) if mask[i]]
        if self._can_defer(job):
            result.append("defer")
        return result

    # ── Pool/action selection helpers ────────────────────────────────────────

    def _best_eligible_action(self, job: Dict) -> Tuple[Optional[int], float]:
        """
        Return the action with the lowest resource-waste footprint among all
        actions that are physically capable of running the job (regardless of
        current availability). Used to determine the defer target.

        Returns (action, waste_score) or (None, inf) if nothing fits.
        """
        cores  = job["cores_req"]
        mem_gb = job["mem_req_mb"] / 1024.0
        gpus   = job["gpus_req"]
        nodes  = max(job["nodes_req"], 1)
        mask   = self._eligible_actions_mask(job, against_capacity=True)

        best_action, best_waste = None, float("inf")
        for action, (pool, slot) in ACTION_TO_POOL_SLOT.items():
            if not mask[action]:
                continue
            spec = POOL_SPECS[pool]

            alloc_cores = CORES_PER_SOCKET[pool] if slot == "half" else nodes * spec["cores_per_node"]
            alloc_mem   = (spec["mem_gb"] * nodes if slot == "full"
                           else spec["mem_gb"] * 0.5)

            waste_mem   = (alloc_mem - mem_gb) / max(alloc_mem, 1.0)
            waste_cores = (alloc_cores - cores) / max(alloc_cores, 1.0)
            waste_gpus  = 0.0
            if gpus > 0 and spec["gpus"] > 0:
                alloc_gpus = (nodes * spec["gpus"] if slot == "full"
                               else float(HALF_GPUS[pool]))
                waste_gpus = (alloc_gpus - gpus) / max(alloc_gpus, 1.0)

            waste_score = (
                0.40 * waste_mem +
                0.20 * waste_cores +
                0.40 * waste_gpus +
                0.15 * POOL_SCARCITY_WEIGHT[pool]
            )
            if waste_score < best_waste:
                best_waste  = waste_score
                best_action = action

        return best_action, (best_waste if best_action is not None else float("inf"))

    def _next_release_time_for_action(self, target_action: int) -> float:
        """
        Return the time until the earliest running job in the target action's
        pool completes (frees either a full node or a half-slot).
        remaining = finish_time - current_time (finish_time design).
        Falls back to 300 s if the pool has no running jobs.
        """
        pool, _ = ACTION_TO_POOL_SLOT[target_action]
        for job in self.running_jobs:
            if job["pool"] == pool:
                remaining = max(job["finish_time"] - self.current_time, 0.0)
                return max(remaining, 60.0)
        return 300.0

    def _can_defer(self, job: Dict) -> bool:
        """Eligibility restrictions to defer a job."""
        current_mask = self._eligible_actions_mask(job)
        
        if not current_mask.any():
            return True

        if job.get("n_defers", 0) >= MAX_DEFERS:
            return False
        if job["age"] >= job["wallclock_req"] * 0.5:
            return False

        best_action, _ = self._best_eligible_action(job)
        if best_action is None:
            return False

        current_mask = self._eligible_actions_mask(job)
        # Only makes sense to defer if the best eligible action is currently ineligible.
        return current_mask[best_action] == 0

    # ── Core mechanics ────────────────────────────────────────────────────────

    def _compute_shadow_time(self, head_job: Dict) -> float:
        """
        Estimate the earliest absolute time at which the FCFS head job could
        start, assuming no new arrivals and running jobs complete in
        finish_time order.

        Returns the absolute finish_time of the first completion event that
        makes the head job eligible (all constraints: nodes/slot, cores,
        memory, GPUs). Returns float("inf") if no running job can unblock it.
        """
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

        # running_jobs is sorted by finish_time - simulate completions in order.
        for job in self.running_jobs:
            pool = job["pool"]
            spec = POOL_SPECS[pool]
            sc   = job["slot_config"]

            if sc == "full":
                n = job["nodes_req"]
                sim_full_free[pool] += n
                sim_mixed[pool]      = sim_mixed.get(pool, 0)
                sim_cores[pool]     += n * spec["cores_per_node"]
                if spec["gpus"] > 0:
                    sim_gpus += n * spec["gpus"]
            else:
                sim_cores[pool] += CORES_PER_SOCKET[pool]
                node_id = job.get("coalloc_node_id")
                if node_id is not None and node_id in sim_mixed_slots:
                    sim_st     = sim_mixed_slots[node_id]
                    gpus_freed = job.get("gpus_allocated", 0)
                    if sim_st["slots"] == 2:
                        sim_st["slots"]    -= 1
                        sim_st["gpu_used"] -= gpus_freed
                        sim_gpus           += gpus_freed
                        sim_mixed[pool]    += 1
                    else:
                        sim_mixed_slots.pop(node_id, None)
                        sim_gpus            += gpus_freed
                        sim_mixed[pool]      = max(0, sim_mixed[pool] - 1)
                        sim_full_free[pool] += 1

            # Check if head_job can now be scheduled (full-slot feasibility,
            # consistent with _eligible_actions_mask's "full" branch).
            for i, p in enumerate(POOL_NAMES):
                pspec = POOL_SPECS[p]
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
        Find the next job to present to the agent using FCFS + easy
        backfill. See kestrel_env.py for the original algorithm description;
        eligibility here uses _eligible_actions_mask (action-based, covering
        both full and half slots).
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
                        and self._eligible_actions_mask(head).any()):
                    self._job_to_schedule = head
                    self._is_backfill     = False
                    return True

                # Easy backfill: scan queue[1:] for a short job that
                # will finish before the head job could start.
                if self.backfill_enabled and len(self.pending_jobs) > 1:
                    if not _cache_valid:
                        shadow_time     = self._compute_shadow_time(head)
                        _backfill_cache = None
                        best_wt         = float("inf")
                        for j in self.pending_jobs[1:]:
                            if self.current_time + j["wallclock_req"] > shadow_time:
                                continue
                            if self.current_time < j.get("eligible_after", 0.0):
                                continue
                            if (j["wallclock_req"] < best_wt
                                    and self._eligible_actions_mask(j).any()):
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

        Running jobs use absolute finish_time, so no per-job decrement is
        needed. Only pending_jobs ages are updated.

        Returns the elapsed delta (0.0 if no advance was possible).
        """
        events = []
        if self.running_jobs:
            events.append(self._running_keys[0])
        if self.job_idx < len(self._episode_indices):
            events.append(self._ep_submit_secs[self.job_idx])
        if not events:
            self.current_time = EPISODE_TIMEOUT_S + 1.0
            return 0.0

        next_event = min(events)
        delta      = max(0.0, next_event - self.current_time)

        if delta > 0.0:
            for p in POOL_NAMES:
                cap  = POOL_SPECS[p]["nodes"]
                busy = (cap - self.pool_nodes_full_free[p]) - 0.5 * self.pool_nodes_mixed[p]
                self._pool_node_time[p] += busy * delta
            for j in self.pending_jobs:
                j["age"] += delta

        self.current_time = next_event
        return delta

    def _assign_job(self, job: Dict, pool: str, slot_config: str) -> bool:
        """
        Assign job to (pool, slot_config). Returns True if a half-slot
        allocation filled an already-mixed node (i.e. completed the pair).
        """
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
            nodes_used      = job["nodes_req"]
            cores_allocated = nodes_used * spec["cores_per_node"]
            mem_allocated_gb = nodes_used * spec["mem_gb"]

            assert self.pool_nodes_full_free[pool] >= nodes_used, (
                f"[BUG] full job needs {nodes_used} full-free nodes in {pool}, "
                f"have {self.pool_nodes_full_free[pool]}"
            )

            self.pool_nodes_full_free[pool] -= nodes_used
            self.pool_free_cores[pool]      -= cores_allocated

            if spec["gpus"] > 0:
                self.free_gpu_slots -= nodes_used * spec["gpus"]

        else:  # half slot
            cores_allocated  = CORES_PER_SOCKET[pool]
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

            # ── Additive metrics ─────────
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
                allocated_gpus = HALF_GPUS[pool]
            gpu_waste = max(0.0, allocated_gpus - job["gpus_req"]) / max(allocated_gpus, 1)

        finish_time = self.current_time + job["run_time"]

        running_job = {
            **job,
            "pool":            pool,
            "slot_config":     slot_config,
            "coalloc_node_id": running_node_id if slot_config == "half" else None,
            "start_time":      self.current_time,
            "finish_time":     finish_time,
            "gpus_allocated":  (job["gpus_req"] if slot_config == "half"
                                 else (job["nodes_req"] * spec["gpus"] if spec["gpus"] > 0 else 0)),
            "core_waste":      core_waste,
            "mem_waste":       mem_waste,
            "gpu_waste":       gpu_waste,
        }

        pos = bisect.bisect_right(self._running_keys, finish_time)
        self._running_keys.insert(pos, finish_time)
        self.running_jobs.insert(pos, running_job)

        return filled_existing_mixed

    def _complete_jobs(self) -> float:
        throughput_reward = 0.0
        while self.running_jobs and self._running_keys[0] <= self.current_time:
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
                self.pool_free_cores[pool] += CORES_PER_SOCKET[pool]

                node_id      = job["coalloc_node_id"]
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
                continue 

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
        """Return eps_look if the FCFS head job is schedulable after the current assignment."""
        if not self.pending_jobs:
            return 0.0
        head = self.pending_jobs[0]
        if self.current_time < head.get("eligible_after", 0.0):
            return 0.0
        return self.eps_look if self._eligible_actions_mask(head).any() else 0.0

    # ── Co-allocation reward helpers ────────────────────────────────────────

    def _opportunity_penalty(self, job: Dict, pool: str) -> float:
        """
        Penalise half-slot allocations that fragment scarce resources.

        Penalty conditions:
        (a) The job fits (per-node mem/GPU) in a cheaper/smaller pool than
            the chosen one (POOL_MEM_ORDER).
        (b) The target pool is under pressure from jobs that genuinely need
            it (i.e. half-slotting it now would block those jobs later).
        """
        penalty = 0.0

        nodes = max(job["nodes_req"], 1)
        mem_gb_total = job["mem_req_mb"] / 1024.0
        gpus_total   = job["gpus_req"]

        mem_per_node  = mem_gb_total / nodes
        gpus_per_node = gpus_total / nodes

        # (a) Cheaper/smaller pool exists that this job would fit in.
        for cheaper_pool in POOL_MEM_ORDER:
            if cheaper_pool == pool:
                break
            spec = POOL_SPECS[cheaper_pool]

            if gpus_per_node > spec["gpus"]:
                continue
            if mem_per_node > spec["mem_gb"]:
                continue

            penalty -= self.r_opportunity_penalty
            break

        # (b) Queue pressure / fragmentation pressure for higher pools.
        if pool != "standard" and penalty == 0.0:
            pool_rank = POOL_MEM_ORDER.index(pool)
            cheaper_pool_below = POOL_MEM_ORDER[pool_rank - 1]
            cheaper_spec       = POOL_SPECS[cheaper_pool_below]

            if pool in GPU_POOL_NAMES:
                jobs_needing = sum(
                    1 for j in self.pending_jobs
                    if (
                        (j["gpus_req"] / max(j["nodes_req"], 1)) >= POOL_SPECS[pool]["gpus"]
                        or
                        ((j["mem_req_mb"] / 1024.0) / max(j["nodes_req"], 1)) > HALF_MEM_GB[pool]
                    )
                )
                current_job_fragments = (
                    gpus_per_node < POOL_SPECS[pool]["gpus"]
                    and mem_per_node <= HALF_MEM_GB[pool]
                )
                if not current_job_fragments:
                    return penalty
            else:
                jobs_needing = sum(
                    1 for j in self.pending_jobs
                    if ((j["mem_req_mb"] / 1024.0) / max(j["nodes_req"], 1)) > cheaper_spec["mem_gb"]
                )

            if jobs_needing > 0 and self.pool_nodes_full_free[pool] <= jobs_needing:
                penalty -= self.r_opportunity_penalty

        return penalty

    def _colocation_bonus(self, pool: str) -> float:
        """
        Bonus for filling an already-mixed node.
        """
        if self.pool_nodes_mixed[pool] <= 0:
            return 0.0
        return self.r_colocation_bonus
    
    def _half_choice_shaping(self, job: Dict, pool: str, slot_config: str,
                             mask: Optional[np.ndarray] = None) -> float:
        """
        Symmetric shaping for the half-vs-full decision.

        The waste ratio alone provides only a weak learning signal for small jobs. 
        This term rewards selecting a half slot when appropriate and penalizes 
        unnecessary full-node allocations, 
        with the reward increasing under higher queue pressure and node scarcity. 
        It returns 0 when co-allocation is not applicable.
        """
        if job["nodes_req"] != 1:
            return 0.0

        mem_gb = job["mem_req_mb"] / 1024.0
        gpus   = job["gpus_req"]

        if mask is None:
            mask   = self._eligible_actions_mask(job)

        candidates = ([p for p in POOL_MEM_ORDER if POOL_SPECS[p]["gpus"] > 0]
                      if gpus > 0 else list(POOL_MEM_ORDER))

        half_action = None
        for p in candidates:
            if job["cores_req"] > CORES_PER_SOCKET[p]:
                continue
            if mem_gb > HALF_MEM_GB[p]:
                continue
            if gpus > HALF_GPUS[p]:
                continue
            a = POOL_TO_HALF_ACTION[p]
            if mask[a]:
                half_action = a
                break

        if half_action is None:
            return 0.0   

        pressure = min(len(self.pending_jobs) / 2000.0, 1.0)
        scarcity = 1.0 - (self.pool_nodes_full_free[pool]
                          / max(POOL_SPECS[pool]["nodes"], 1))
        w = self.r_half_choice * (0.5 + 0.5 * max(pressure, scarcity))
        return w if slot_config == "half" else -w

    # ── Observation ───────────────────────────────────────────────────────────

    def _get_obs(self) -> Dict:
        """
        Build the flat observation vector and action mask.

        Sections:
          1. Pending queue window  (window_size * 7)
          2. Running jobs window   (16 * 8): remaining, nodes, cores, one-hot pool (5)
          3. Queue aggregate stats (8)
          4. Pool release times    (5): min remaining time per pool
          5. Backfill flag         (1)
          6. Eligible action mask  (11): feasibility bits per action incl. defer
          7. Memory fit ratio      (11): mem_req / alloc_mem per action
          8. Defer features        (3): wait_norm, n_defers_norm, defer_cost_norm
          9. Cluster state         (26): per-pool [free_cores, free_nodes,
                                     half_slots_free, mixed_frac] (20) + 6 global
         10. Action mask           (11): returned separately in the dict.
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

        # ── 6. Eligible action mask (incl. defer bit) ──────────────────────────
        if self._job_to_schedule is not None:
            elig = self._eligible_actions_mask(self._job_to_schedule).copy()
            elig[DEFER_ACTION] = float(self._can_defer(self._job_to_schedule))
        else:
            elig = np.ones(N_ACTIONS, dtype=np.float32)
        buf[self._bf_end : self._elig_end] = elig

        # ── 7. Memory fit ratio per action ──────────────────────────────────────
        off = self._elig_end
        if self._job_to_schedule is not None:
            j          = self._job_to_schedule
            mem_req_gb = j["mem_req_mb"] / 1024.0
            nodes      = max(j["nodes_req"], 1)
            for action, (pool, slot) in ACTION_TO_POOL_SLOT.items():
                spec      = POOL_SPECS[pool]
                alloc_mem = (spec["mem_gb"] * nodes if slot == "full"
                              else spec["mem_gb"] * 0.5)
                if alloc_mem > 0 and mem_req_gb <= alloc_mem:
                    buf[off + action] = mem_req_gb / alloc_mem
                # else: 0.0 - doesn't fit or zero memory request
            # buf[off + DEFER_ACTION] stays 0.0 (no allocation for defer)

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
            nodes_cap = POOL_SPECS[name]["nodes"]
            cores_cap = nodes_cap * POOL_SPECS[name]["cores_per_node"]
            max_half  = self._pool_max_half_slots[name]

            fc = self.pool_free_cores[name]
            fn = self._free_nodes(name)
            hs = self._half_slots_free(name)
            mx = self.pool_nodes_mixed[name]

            buf[off + i*4]     = fc / max(cores_cap, 1)
            buf[off + i*4 + 1] = fn / max(nodes_cap, 1)
            buf[off + i*4 + 2] = hs / max(max_half, 1)
            buf[off + i*4 + 3] = mx / max(nodes_cap, 1)

        off2 = off + N_POOLS * 4
        buf[off2]   = self.free_gpu_slots / max(self._max_gpu_slots, 1)
        used_gpu_nodes = sum(
            POOL_SPECS[p]["nodes"] - self._free_nodes(p)
            for p in GPU_POOL_NAMES
        )
        used_gpu_mem = used_gpu_nodes * 4 * 80.0   # 4 GPUs x 80 GB HBM per node
        buf[off2+1] = min(used_gpu_mem / max(self._total_gpu_mem_gb, 1), 1.0)
        used_cores  = self._total_cores - sum(self.pool_free_cores.values())
        buf[off2+2] = used_cores / self._total_cores
        buf[off2+3] = min(len(self.pending_jobs) / 5000.0, 1.0)
        buf[off2+4] = min(self.current_time / (86400.0 * 30), 1.0)
        buf[off2+5] = (
            sum(1 for j in self.pending_jobs if j["nodes_req"] >= 4)
            / max(len(self.pending_jobs), 1)
        ) if self.pending_jobs else 0.0

        # ── 10. Action mask ────────────────────────────────────────────────────
        if self._job_to_schedule is not None:
            mask = self._eligible_actions_mask(self._job_to_schedule).copy()
            mask[DEFER_ACTION] = float(self._can_defer(self._job_to_schedule))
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
          r_wait        = -alpha * weighted (80% head age / 20% job age), normalised,
                          amplified by queue pressure.
          r_core        = -beta  * core_waste.
          r_mem         = -gamma * mem_waste (skipped under standard-pool
                          spillover, as in kestrel_env.py).
          r_gpu_waste   = -GPU_WASTE_PENALTY * (wasted_gpus / allocated_gpus)
          r_look        = +eps_look if FCFS head schedulable after this assignment.
          r_thru        = +eps per job completed during time advance.
          r_scarcity    = -POOL_SCARCITY_WEIGHT[pool] * occupancy_fraction.
          r_gpu_misuse  = -GPU_MISUSE_PENALTY if a CPU job is placed
                          on a GPU pool full or half.
          r_opportunity = penalty for fragmenting half-slot allocations
                          (half-slot actions only).
          r_colocation  = bonus for filling an already-mixed node
                          (half-slot actions only).
          r_defer       = -alpha * delay_norm * saturation/congestion
                          multipliers (defer path only).

        Final normalisation: reward / 10.0, clipped to [-8, 8].
        """
        reward = 0.0
        _agent_action = action  
        filled_existing = False

        if self._job_to_schedule is not None:
            self.action_counts[action] += 1
            if action == DEFER_ACTION:
                self.defer_requested += 1

            j0 = self._job_to_schedule
            self._render_job                  = dict(j0)
            self._render_eligible             = self._eligible_pools(j0)
            self._render_was_backfill         = self._is_backfill
            _rb_action, _                     = self._best_eligible_action(j0)
            self._render_best_action          = _rb_action
            self._render_pool_nodes_full_free = dict(self.pool_nodes_full_free)
            self._render_pool_nodes_mixed     = dict(self.pool_nodes_mixed)

            # ================================================================
            # DEFER ACTION
            # ================================================================
            if action == DEFER_ACTION:
                j = self._job_to_schedule
                starvation = (
                    j.get("n_defers", 0) >= MAX_DEFERS
                    or j["age"] >= j["wallclock_req"] * 0.5
                )
                best_action, _ = self._best_eligible_action(j)
                current_mask   = self._eligible_actions_mask(j)
                best_available = (
                    best_action is not None
                    and current_mask[best_action]
                )
                no_pool_now = not current_mask.any() 

                # Invalid defer: starvation guard triggered or best action is
                # already available. Force allocation instead.
                if (starvation and not no_pool_now) or best_available:
                    self.defer_forced += 1
                    if best_action is not None and current_mask[best_action]:
                        action = best_action
                    else:
                        valid_actions = np.where(current_mask > 0)[0]
                        action = int(valid_actions[0]) if len(valid_actions) > 0 else 0
                    # Falls through to the pool/slot allocation block below.

                else:
                    # Valid defer: introduce a delay equal to the earliest
                    # release time for the best-fit action.
                    self.defer_executed += 1
                    self._defer_wall_sum  += j["wallclock_req"]
                    self._defer_nodes_sum += j["nodes_req"]
                    self._defer_mem_sum   += j["mem_req_mb"] / 1024.0
                    self._defer_n         += 1
                    delay = self._next_release_time_for_action(best_action)
                    target_pool, _ = ACTION_TO_POOL_SLOT[best_action]

                    j["n_defers"]       = j.get("n_defers", 0) + 1
                    j["eligible_after"] = self.current_time + delay
                    self.total_defers  += 1

                    # Remove from current queue position.
                    for i, pj in enumerate(self.pending_jobs):
                        if pj["job_id"] == j["job_id"]:
                            self.pending_jobs.pop(i)
                            self._pending_keys.pop(i)
                            break

                    # Re-insert at original submit_sec position so FCFS order
                    # is preserved relative to other jobs.
                    pos = bisect.bisect_right(self._pending_keys, j["submit_sec"])
                    self._pending_keys.insert(pos, j["submit_sec"])
                    self.pending_jobs.insert(pos, j)

                    queue_len       = len(self.pending_jobs)
                    queue_factor    = min(queue_len / 2000.0, 1.5)
                    congestion_mult = 1.0 + min(queue_len / 1000.0, 4.0)

                    saturation = 1.0 - (self._free_nodes(target_pool) / POOL_SPECS[target_pool]["nodes"])
                    head_job = self.pending_jobs[0] if self.pending_jobs else None
                    head_age = head_job["age"] if head_job else 0.0

                    r_wait_defer = (-self.alpha
                                    * min(head_age / MAX_WAIT_REF_S, 1.0)
                                    * (1.0 + queue_factor))
                    r_defer      = (-self.alpha
                                    * min(delay / MAX_WAIT_REF_S, 1.0)
                                    * (1.0 + 1.5 * saturation) * congestion_mult)

                    reward = r_wait_defer + r_defer + self._complete_jobs()
                    reward = float(np.clip(reward / 10.0, -8.0, 8.0))

                    has_next   = self._determine_schedulable_job()
                    terminated = (
                        not has_next
                        or self.jobs_started >= self.max_jobs_episode
                        or self.current_time >= EPISODE_TIMEOUT_S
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
            # POOL/SLOT ALLOCATION (actions 0-9)
            # ================================================================
            mask = self._eligible_actions_mask(self._job_to_schedule)

            if not mask[action]:
                # Invalid action: fall back to best available action.
                valid_actions = np.where(mask > 0)[0]
                if len(valid_actions) > 0:
                    action = int(valid_actions[0])

            if mask[action]:
                pool, slot_config = ACTION_TO_POOL_SLOT[action]
                job = self._job_to_schedule

                if _agent_action != DEFER_ACTION:
                    self._alloc_wall_sum  += job["wallclock_req"]
                    self._alloc_nodes_sum += job["nodes_req"]
                    self._alloc_mem_sum   += job["mem_req_mb"] / 1024.0
                    self._alloc_n         += 1

                # ── Wait penalty ───────────────────────────────────────────────
                head_job = self.pending_jobs[0] if self.pending_jobs else None
                head_age = head_job["age"] if head_job else 0.0
                job_age  = job["age"]

                queue_len    = len(self.pending_jobs)
                queue_factor = min(queue_len / 2000.0, 1.5)

                r_wait = -self.alpha * (
                    0.8 * min(head_age / MAX_WAIT_REF_S, 1.0) +
                    0.2 * min(job_age  / MAX_WAIT_REF_S, 1.0)
                ) * (1.0 + queue_factor)

                # ── GPU misuse penalty (full-slot only) ─────────────────────────
                r_gpu_misuse = 0.0
                if (job["gpus_req"] == 0 and pool in GPU_POOL_NAMES):
                    cpu_pool_available = any(
                        mask[POOL_TO_FULL_ACTION[p]] for p in CPU_POOL_NAMES
                    )
                    if cpu_pool_available:
                        r_gpu_misuse = -GPU_MISUSE_PENALTY

                # ── Co-allocation terms (half-slot only) ────────────────────────
                r_opportunity = 0.0
                if slot_config == "half":
                    r_opportunity = self._opportunity_penalty(job, pool)
                r_half = self._half_choice_shaping(job, pool, slot_config, mask)

                # ── Assign job ────────────────────────────────────────────────
                job_id = job["job_id"]
                filled_existing = self._assign_job(job, pool, slot_config)

                r_colocation = 0.0
                if slot_config == "half" and filled_existing:
                    r_colocation = self._colocation_bonus(pool)
                    # _assign_job already consumed the mixed slot, so
                    # pool_nodes_mixed[pool] was decremented; bonus reflects
                    # the state *before* this assignment via filled_existing.

                running = next(
                    (j for j in self.running_jobs if j["job_id"] == job_id), None
                )

                # ── Waste penalties ────────────────────────────────────────────
                if running is not None:
                    r_core = -self.beta * running["core_waste"]
                    r_gpu_waste = -self.delta * running["gpu_waste"]

                    # SPILLOVER IMMUNITY: if standard is saturated (>90%) and
                    # we use a secondary pool, don't penalize memory waste -
                    # it's the cost of draining the queue.
                    standard_occ = 1.0 - (self._free_nodes("standard") / POOL_SPECS["standard"]["nodes"])
                    is_spillover = (standard_occ > 0.90) and (pool != "standard")

                    if is_spillover:
                        r_mem = 0.0
                    else:
                        r_mem = -self.gamma * running["mem_waste"]
                else:
                    r_core = r_mem = r_gpu_waste = 0.0

                # ── Lookahead bonus ────────────────────────────────────────────
                r_look = self._lookahead_bonus()

                # ── Scarcity penalty ───────────────────────────────────────────
                occupancy  = 1.0 - (self._free_nodes(pool) / POOL_SPECS[pool]["nodes"])
                r_scarcity = -POOL_SCARCITY_WEIGHT[pool] * occupancy

                reward += (r_wait + r_core + r_mem + r_gpu_waste + r_look + r_scarcity
                           + r_gpu_misuse + r_opportunity + r_colocation + r_half)

            else:
                # Invalid action and no fallback available.
                reward -= 3.0
                self.invalid_action_count += 1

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
        """
        Return episode-level scheduling performance metrics averaged over all
        completed jobs. Used for evaluation and baseline comparison.
        """
        n = max(self.jobs_completed, 1)
        n_started = max(self.jobs_started, 1)
        n_decisions = max(int(self.action_counts.sum()), 1)
        metrics = {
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
            "half_slot_rate":     self._half_slot_actions / n_started,
            "colocation_rate":    (self._colocation_fills / self._half_slot_actions if self._half_slot_actions > 0 else 0.0),
            "action_counts":        {i: int(c) for i, c in enumerate(self.action_counts)},
            "defer_requested":      self.defer_requested,
            "defer_executed":       self.defer_executed,
            "defer_forced":         self.defer_forced,
            "defer_request_rate":   self.defer_requested / n_decisions * 100.0,
            "defer_forced_rate":    self.defer_forced / max(self.defer_requested, 1) * 100.0,
            "invalid_action_count": self.invalid_action_count,
            "invalid_action_rate":  self.invalid_action_count / n_decisions,
            "mean_defer_walltime_h": (self._defer_wall_sum / self._defer_n / 3600.0) if self._defer_n else 0.0,
            "mean_alloc_walltime_h": (self._alloc_wall_sum / self._alloc_n / 3600.0) if self._alloc_n else 0.0,
            "mean_defer_nodes":      (self._defer_nodes_sum / self._defer_n) if self._defer_n else 0.0,
            "mean_alloc_nodes":      (self._alloc_nodes_sum / self._alloc_n) if self._alloc_n else 0.0,
            "mean_defer_mem_gb":     (self._defer_mem_sum / self._defer_n) if self._defer_n else 0.0,
            "mean_alloc_mem_gb":     (self._alloc_mem_sum / self._alloc_n) if self._alloc_n else 0.0,
            "n_defer_decisions":     self._defer_n,
            "n_alloc_decisions":     self._alloc_n,
        }

        episode_duration = max(self.current_time, 1.0)
        for p in POOL_NAMES:
            metrics[f"util_{p}"] = self._pool_node_time[p] / (episode_duration * POOL_SPECS[p]["nodes"])

        return metrics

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
            j = self._render_job
            eligible = self._render_eligible
            pool_full_free = self._render_pool_nodes_full_free
            pool_mixed     = self._render_pool_nodes_mixed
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
            tag = f"  sub-optimal  (best: {best_label})"

        coloc_note = "  [fills mixed node]" if is_coloc else ""
        print(f"   CHOSEN -> {chosen_label.upper()}{tag}{coloc_note}")

        print(f"\n   {'Pool/slot':<20} {'Mem alloc':>10} {'Mem req':>9} "
            f"{'Mem waste':>10} {'Available':>10}")
        print(f"   {'-'*65}")
        for act, (pool, slot) in ACTION_TO_POOL_SLOT.items():
            spec  = POOL_SPECS[pool]
            alloc = (spec["mem_gb"] * max(j["nodes_req"], 1)
                    if slot == "full" else spec["mem_gb"] * 0.5)
            waste = max(0.0, alloc - mem_req_gb) / max(alloc, 1) * 100
            label   = f"{pool}/{slot}"
            in_elig = label in eligible

            if slot == "full":
                avail     = pool_full_free[pool]
                avail_str = f"{avail:>9d}n"
            else:
                avail     = 2 * pool_full_free[pool] + pool_mixed[pool]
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