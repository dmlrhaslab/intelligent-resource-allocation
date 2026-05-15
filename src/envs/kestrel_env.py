"""
kestrel_env.py
==============
Kestrel HPC Scheduling Environment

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
  - 5 pools model the exact hardware tiers (no averaging).
  - CPU jobs (gpus_req == 0) are eligible for ALL pools including GPU pools.
    This enables the agent to learn to co-use GPU nodes for CPU jobs when
    CPU pools are saturated, but at a cost (GPU misuse penalty).
  - A GPU misuse penalty applies when a CPU job is assigned to a GPU pool
    while cheaper CPU pools still have capacity. The agent learns to prefer
    standard/bigmem without a hard exclusion rule.

Key differences vs EagleHPCEnv:
  - 5 pools instead of 4, each faithfully representing a hardware tier
  - GPU pools open to CPU jobs (with penalty) - enables realistic co-use
  - GPU misuse penalty: r_gpu_misuse when CPU job occupies GPU pool unnecessarily
  - Uses absolute finish_time (no O(n) update loop in _advance_time)
  - qos_enc already computed in preprocessing (no re-encoding needed)
  - mem_req already in MB from preprocessing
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

ACTION_STANDARD = 0
ACTION_BIGMEM   = 1
ACTION_GPU_384  = 2
ACTION_GPU_768  = 3
ACTION_GPU_1536 = 4
N_ACTIONS       = 5

ACTION_TO_POOL = {
    ACTION_STANDARD: "standard",
    ACTION_BIGMEM:   "bigmem",
    ACTION_GPU_384:  "gpu_384",
    ACTION_GPU_768:  "gpu_768",
    ACTION_GPU_1536: "gpu_1536",
}
POOL_TO_ACTION = {v: k for k, v in ACTION_TO_POOL.items()}

# GPU pools - used for misuse penalty logic
GPU_POOL_NAMES = {"gpu_384", "gpu_768", "gpu_1536"}
CPU_POOL_NAMES = {"standard", "bigmem"}

MAX_WALLTIME_S = 86400.0 * 7
MAX_CORES      = TOTAL_NODES * 128
MAX_MEM_MB     = 1536 * 1024   # largest GPU pool: 1536 GB
MAX_WAIT_REF_S = 24 * 3600.0
MAX_GPUS       = (108 + 24 + 24) * 4   # 624 total H100 slots

EPISODE_TIMEOUT_S = 14 * 86400.0

JOB_FEATS           = 7
RUN_FEATS           = 7
RUN_WINDOW          = 16
QUEUE_AGG_FEATS     = 8
POOL_RELEASE_FEATS  = N_POOLS
IS_BACKFILL_FEATS   = 1
ELIGIBLE_MASK_FEATS = N_POOLS
MEM_FIT_FEATS       = N_POOLS
CLUSTER_FEATS       = N_POOLS * 2 + 5   # 10 + 5 = 15

# Scarcity penalty - GPU pools are most expensive/scarce
POOL_SCARCITY_WEIGHT = {
    "standard": 0.00,
    "bigmem":   0.20,
    "gpu_384":  0.40,
    "gpu_768":  0.50,
    "gpu_1536": 0.60,
}

# GPU misuse penalty weight - applied when CPU job goes to GPU pool
# while standard or bigmem still has capacity
GPU_MISUSE_PENALTY = 0.55


class KestrelHPCEnv(gym.Env):
    """
    Kestrel HPC scheduling environment.

    FCFS + conservative backfilling, event-driven time advance.
    Agent chooses pool (standard/bigmem/gpu) for each schedulable job.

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

        self.alpha    = config.get("alpha",    0.35) 
        self.beta     = config.get("beta",     0.20)
        self.gamma    = config.get("gamma",    0.32)
        self.delta    = config.get("delta",    0.20)
        self.eps      = config.get("eps",      0.40)
        self.eps_look = config.get("eps_look", 0.35)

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
            108 * 4 * 80.0 +   # gpu_384: 108 nodes x 4 GPUs x 80 GB
             24 * 4 * 80.0 +   # gpu_768: 24 nodes x 4 GPUs x 80 GB
             24 * 4 * 80.0     # gpu_1536: 24 nodes x 4 GPUs x 80 GB
        )

        self._obs_buf  = np.zeros(self._obs_dim, dtype=np.float32)
        self._jw_end   = self.window_size * JOB_FEATS
        self._rw_end   = self._jw_end + RUN_WINDOW * RUN_FEATS
        self._agg_end  = self._rw_end + QUEUE_AGG_FEATS
        self._rel_end  = self._agg_end + POOL_RELEASE_FEATS
        self._bf_end   = self._rel_end + IS_BACKFILL_FEATS
        self._elig_end = self._bf_end + ELIGIBLE_MASK_FEATS
        self._mf_end   = self._elig_end + MEM_FIT_FEATS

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
        # Observation vector structure: 
        # [ job_window (32*7=224) | running_jobs (16*7=112) | queue_aggs (8) | pool_release (5) | is_backfill (1) | eligible_mask (5) | mem_fit (5) | cluster_state (15) ]
        # = 224 + 112 + 8 + 5 + 1 + 5 + 5 + 15 = 391 total dimensions
        self._obs_dim = (self.window_size * JOB_FEATS
                         + RUN_WINDOW * RUN_FEATS
                         + QUEUE_AGG_FEATS
                         + POOL_RELEASE_FEATS
                         + IS_BACKFILL_FEATS
                         + ELIGIBLE_MASK_FEATS
                         + MEM_FIT_FEATS
                         + CLUSTER_FEATS)

        self.observation_space = spaces.Dict({
            "obs": spaces.Box(
                low=np.float32(0.0),
                high=np.float32(1.0),
                shape=(self._obs_dim,),
                dtype=np.float32,
            ),
            "action_mask": spaces.Box(
                low=np.float32(0.0),
                high=np.float32(1.0),
                shape=(N_ACTIONS,),
                dtype=np.float32,
            ),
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
        self._running_keys: List[float] = []   # absolute finish_time values, sorted
        self.running_jobs:  List[Dict]  = []

        self.total_wait_time  = 0.0
        self.total_turnaround = 0.0
        self.total_slowdown   = 0.0
        self.total_core_waste = 0.0
        self.total_mem_waste  = 0.0
        self.total_gpu_waste  = 0.0

        self.pool_free_nodes: Dict[str, int] = {n: s["nodes"] for n, s in POOL_SPECS.items()}
        self.pool_free_cores: Dict[str, int] = {
            n: s["nodes"] * s["cores_per_node"] for n, s in POOL_SPECS.items()
        }
        self.free_gpu_slots: int = sum(
            POOL_SPECS[p]["nodes"] * POOL_SPECS[p]["gpus"]
            for p in GPU_POOL_NAMES
        )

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
        Boolean mask (N_POOLS,) of pools that can accept this job.

        CPU jobs (gpus_req == 0):
          Eligible for ALL pools (standard, bigmem, gpu_384, gpu_768, gpu_1536).
          GPU pools are not excluded - the agent learns via GPU misuse penalty
          in step() to prefer CPU pools when they have capacity.

        GPU jobs (gpus_req > 0):
          Only eligible for GPU pools with enough free GPU slots.
          Cannot go to standard or bigmem (no GPU hardware).
        """
        nodes  = job["nodes_req"]
        cores  = job["cores_req"]
        mem_gb = job["mem_req_mb"] / 1024.0
        gpus   = job["gpus_req"]

        avail_nodes = self._pool_nodes_cap if against_capacity else self._pfn
        avail_cores = self._pool_cores_cap if against_capacity else self._pfc

        mask = (avail_nodes >= nodes) & (avail_cores >= cores)
        mask &= (self._pool_nodes_cap >= nodes) & (self._pool_cores_cap >= cores)

        if mem_gb > 0:
            mask &= (self._pool_mem_gb_cap * max(nodes, 1) >= mem_gb)

        if gpus > 0:
            # GPU job: only GPU pools with enough slots
            gpu_slots = (self._pool_gpu_slots_cap if against_capacity
                         else self._pfn * self._pool_gpus_cap)
            mask &= (self._pool_gpus_cap > 0) & (gpu_slots >= gpus)
        # CPU jobs: no restriction - all eligible pools remain in mask

        return mask

    def _is_permanently_infeasible(self, job: Dict) -> bool:
        return not self._eligible_pools_mask(job, against_capacity=True).any()

    def _eligible_pools(self, job: Dict) -> List[str]:
        mask = self._eligible_pools_mask(job)
        return [POOL_NAMES[i] for i in range(N_POOLS) if mask[i]]

    # ── Core mechanics ────────────────────────────────────────────────────────

    def _compute_shadow_time(self, head_job: Dict) -> float:
        """
        Returns the absolute finish_time of the earliest running job that
        would free enough resources for head_job.
        Sorts running_jobs by finish_time and simulates releases in order.
        """
        nodes  = head_job["nodes_req"]
        cores  = head_job["cores_req"]
        mem_gb = head_job["mem_req_mb"] / 1024.0
        gpus   = head_job["gpus_req"]

        sim_nodes = dict(self.pool_free_nodes)
        sim_cores = dict(self.pool_free_cores)
        sim_gpus  = self.free_gpu_slots

        for job in sorted(self.running_jobs, key=lambda j: j["finish_time"]):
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
                # else:
                #     if pspec["gpus"] > 0:
                #         continue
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
        }

    def _determine_schedulable_job(self) -> bool:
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
                if self._eligible_pools_mask(head).any():
                    self._job_to_schedule = head
                    self._is_backfill     = False
                    return True

                if self.backfill_enabled:
                    if not _cache_valid:
                        shadow_time     = self._compute_shadow_time(head)
                        _backfill_cache = None
                        for j in self.pending_jobs[1:]:
                            if (self.current_time + j["wallclock_req"] <= shadow_time
                                    and self._eligible_pools_mask(j).any()):
                                _backfill_cache = j
                                break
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
        No per-job update needed - running_jobs use absolute finish_time.
        Only pending_jobs ages need updating.
        """
        events = []
        if self.running_jobs:
            events.append(self._running_keys[0])  # earliest finish_time (sorted)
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
        if not self.pending_jobs:
            return 0.0
        return self.eps_look if self._eligible_pools_mask(self.pending_jobs[0]).any() else 0.0

    # ── Observation ───────────────────────────────────────────────────────────

    def _get_obs(self) -> Dict:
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
            pool_base  = off + 3 + self._pool_idx[job["pool"]]
            remaining  = max(0.0, job["finish_time"] - self.current_time)
            buf[off]   = min(remaining / MAX_WALLTIME_S, 1.0)
            buf[off+1] = job["nodes_req"] / max(TOTAL_NODES, 1)
            buf[off+2] = job["cores_req"] / max(MAX_CORES, 1)
            buf[pool_base] = 1.0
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
        off = self._agg_end
        pool_min_rem: Dict[str, float] = {}
        for job in self.running_jobs:
            p   = job["pool"]
            rem = max(0.0, job["finish_time"] - self.current_time)
            if p not in pool_min_rem or rem < pool_min_rem[p]:
                pool_min_rem[p] = rem
        for i, pool_name in enumerate(POOL_NAMES):
            if pool_name in pool_min_rem:
                buf[off + i] = min(pool_min_rem[pool_name] / MAX_WALLTIME_S, 1.0)

        # ── 5. Backfill flag ───────────────────────────────────────────────────
        buf[self._rel_end] = 1.0 if self._is_backfill else 0.0

        # ── 6. Eligible pool mask ──────────────────────────────────────────────
        if self._job_to_schedule is not None:
            elig = self._eligible_pools_mask(self._job_to_schedule).astype(np.float32)
        else:
            elig = np.ones(N_ACTIONS, dtype=np.float32)
        buf[self._bf_end : self._elig_end] = elig

        # ── 6.5. Memory fit ratio per pool ────────────────────────────────────
        off = self._elig_end
        if self._job_to_schedule is not None:
            j          = self._job_to_schedule
            mem_req_gb = j["mem_req_mb"] / 1024.0
            nodes      = max(j["nodes_req"], 1)
            for pi, pool_name in enumerate(POOL_NAMES):
                pool_mem_total = POOL_SPECS[pool_name]["mem_gb"] * nodes
                if pool_mem_total > 0 and mem_req_gb <= pool_mem_total:
                    buf[off + pi] = mem_req_gb / pool_mem_total
                else:
                    buf[off + pi] = 0.0

        # ── 7. Cluster state (11 features) ────────────────────────────────────
        off = self._mf_end
        for i, name in enumerate(POOL_NAMES):
            buf[off + i*2]     = self.pool_free_cores[name] / self._pool_max_cores[i]
            buf[off + i*2 + 1] = self.pool_free_nodes[name] / self._pool_nodes_cap[i]
        off2 = off + N_POOLS * 2
        buf[off2]   = self.free_gpu_slots / max(self._max_gpu_slots, 1)
        used_gpu_nodes = sum(
            POOL_SPECS[p]["nodes"] - self.pool_free_nodes[p]
            for p in GPU_POOL_NAMES
        )
        used_gpu_mem   = used_gpu_nodes * 4 * 80.0  # 4 GPUs x 80 GB per node
        buf[off2+1] = min(used_gpu_mem / max(self._total_gpu_mem_gb, 1), 1.0)
        used_cores  = self._total_cores - sum(self.pool_free_cores.values())
        buf[off2+2] = used_cores / self._total_cores
        buf[off2+3] = min(len(self.pending_jobs) / 200.0, 1.0)
        buf[off2+4] = min(self.current_time / (86400.0 * 30), 1.0)

        # ── 8. Action mask ─────────────────────────────────────────────────────
        if self._job_to_schedule is not None:
            mask = self._eligible_pools_mask(self._job_to_schedule).astype(np.float32)
            if mask.sum() == 0:
                mask = np.ones(N_ACTIONS, dtype=np.float32)
        else:
            mask = np.ones(N_ACTIONS, dtype=np.float32)

        np.clip(buf, 0.0, 1.0, out=buf)
        return {"obs": buf.copy().astype(np.float32), "action_mask": mask.astype(np.float32)}

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self, action: int) -> Tuple:
        reward = 0.0

        if self._job_to_schedule is not None:

            job         = self._job_to_schedule
            target_pool = ACTION_TO_POOL[action]

            # Compute eligibility once
            elig_mask = self._eligible_pools_mask(job)

            if elig_mask[self._pool_idx[target_pool]]:

                # ── Wait penalty ───────────────────────────────────────────────
                head_job = self.pending_jobs[0] if self.pending_jobs else None
                head_age = head_job["age"] if head_job else 0.0
                job_age  = job["age"]

                r_wait = -self.alpha * (
                    0.8 * min(head_age / MAX_WAIT_REF_S, 1.0) +
                    0.2 * min(job_age  / MAX_WAIT_REF_S, 1.0)
                )

                # ── GPU misuse penalty ────────────────────────────────────────
                r_gpu_misuse = 0.0

                # CPU job placed on GPU pool while CPU pools still available
                if (
                    job["gpus_req"] == 0
                    and target_pool in GPU_POOL_NAMES
                ):
                    cpu_pool_available = any(
                        elig_mask[self._pool_idx[p]]
                        for p in CPU_POOL_NAMES
                    )

                    if cpu_pool_available:
                        r_gpu_misuse = -GPU_MISUSE_PENALTY

                # ── Assign job ────────────────────────────────────────────────
                self._assign_job(job, target_pool)
                self._job_to_schedule_pool = target_pool

                # Retrieve assigned running job
                running = self.running_jobs[
                    next(
                        i for i, j in enumerate(self.running_jobs)
                        if j["job_id"] == job["job_id"]
                    )
                ]

                # ── Resource waste penalties ──────────────────────────────────
                r_core = -self.beta  * running["core_waste"]
                r_mem  = -self.gamma * running["mem_waste"]
                r_gpu  = -self.delta * running["gpu_waste"]

                # ── Lookahead bonus ───────────────────────────────────────────
                r_look = self._lookahead_bonus()

                # ── Scarcity penalty ──────────────────────────────────────────
                occupancy = 1.0 - (
                    self.pool_free_nodes[target_pool]
                    / POOL_SPECS[target_pool]["nodes"]
                )

                r_scarcity = (
                    -POOL_SCARCITY_WEIGHT[target_pool] * occupancy
                )

                # ── Total reward ──────────────────────────────────────────────
                reward += (
                    r_wait
                    + r_core
                    + r_mem
                    + r_gpu
                    + r_look
                    + r_scarcity
                    + r_gpu_misuse
                )

            else:
                # Invalid action
                reward -= 3.0

        # ── Completion rewards ─────────────────────────────────────────────────
        reward += self._complete_jobs()

        reward = reward / 10
        reward = float(np.clip(reward, -8.0, 8.0))

        # ── Advance environment ───────────────────────────────────────────────
        has_next    = self._determine_schedulable_job()
        max_reached = self.jobs_started >= self.max_jobs_episode
        timeout     = self.current_time >= EPISODE_TIMEOUT_S

        terminated = (not has_next) or max_reached or timeout
        truncated  = False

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

        ACTION_NAMES  = {0: "standard", 1: "bigmem", 2: "gpu_384", 3: "gpu_768", 4: "gpu_1536"}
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
                  f"QoS: {int(j['qos'])}")
            print(f"   Eligible pools: {eligible}")

            if last_action is not None:
                chosen_pool  = ACTION_NAMES.get(last_action, "???")
                is_valid     = chosen_pool in eligible
                optimal      = next((p for p in bestfit_order if p in eligible), None)
                decision_str = f"CHOSEN → {chosen_pool.upper()}"
                if not is_valid:
                    decision_str += "  ✗ INVALID (penalty -3.0)"
                elif optimal and chosen_pool != optimal:
                    decision_str += f"  ⚠ suboptimal (best-fit seria '{optimal}')"
                else:
                    decision_str += "  ✓ optimal (best-fit)"
                print(f"   {decision_str}")

                print(f"\n   {'Pool':<10} {'Mem/node':>9} {'Mem req':>9} {'Mem waste':>10} "
                      f"{'Cores/node':>11} {'Core waste':>11} {'GPUs/node':>10} {'Free nodes':>11}")
                print(f"   {'-'*85}")
                for pool in POOL_NAMES:
                    spec           = POOL_SPECS[pool]
                    alloc_cores    = j["nodes_req"] * spec["cores_per_node"]
                    alloc_mem_gb   = j["nodes_req"] * spec["mem_gb"]
                    core_waste_pct = (alloc_cores  - j["cores_req"])  / max(alloc_cores,  1) * 100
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