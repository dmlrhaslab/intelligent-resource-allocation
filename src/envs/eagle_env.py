"""
Eagle HPC Scheduling Environment
=================================
Simulates the NREL Eagle cluster for DRL-based job scheduling.

Cluster specs:
  - 1728 CPU-Standard nodes : 36 cores, 96 GB RAM
  -  288 CPU-Large nodes    : 36 cores, 192 GB RAM
  -   48 CPU-Huge nodes     : 36 cores, 768 GB RAM
  -   50 GPU nodes          : 36 cores, 768 GB RAM, 2x V100

Scheduling policy:
  - Queue ordering  : FCFS (by submit_time)
  - Allocation      : DRL PPO decides WHICH pool to assign + backfilling
  - Resource unit   : cores (not nodes) — enables future co-allocation
                      1 node = 36 core-slots tracked independently

Observation space  : [job_window × JOB_FEATS] + [cluster_state]
Action space       : Discrete — assign head-of-queue job to a pool, or defer

Reward             : Normalised composite of temporal + resource waste signals
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from typing import Dict, List, Optional, Tuple


# ── Cluster constants ─────────────────────────────────────────────────────────

POOL_SPECS: Dict[str, Dict] = {
    "standard": {"nodes": 1728, "cores_per_node": 36, "mem_gb": 96,  "gpus": 0},
    "large":    {"nodes": 288,  "cores_per_node": 36, "mem_gb": 192, "gpus": 0},
    "huge":     {"nodes": 48,   "cores_per_node": 36, "mem_gb": 768, "gpus": 0},
    "gpu":      {"nodes": 50,   "cores_per_node": 36, "mem_gb": 768, "gpus": 2},
}

POOL_NAMES  = list(POOL_SPECS.keys())          # ["standard","large","huge","gpu"]
N_POOLS     = len(POOL_NAMES)                  # 4
TOTAL_NODES = sum(s["nodes"] for s in POOL_SPECS.values())  # 2114

# Actions: 0=defer, 1=standard, 2=large, 3=huge, 4=gpu
ACTION_DEFER    = 0
ACTION_STANDARD = 1
ACTION_LARGE    = 2
ACTION_HUGE     = 3
ACTION_GPU      = 4
N_ACTIONS       = 5

# Normalisation references (from Eagle dataset analysis)
MAX_WALLTIME_S  = 86400.0 * 7     # 7 days upper bound
MAX_CORES       = 91296           # dataset max processors_req
MAX_MEM_MB      = 768 * 1024      # 768 GB in MB
MAX_WAIT_REF_S  = 24 * 3600.0    # 24h reference for wait_time normalisation
MAX_GPUS        = 128             # dataset max gpus_req

# Job features per slot in the observation window
JOB_FEATS = 10  # nodes_req, cores_req, gpus_req, mem_req, wallclock_req,
               #  qos, age, user_freq, account_freq, partition_enc
               # Excluded: job_id (identifier), state (future leakage),
               #           start/end_time (unknown at submission),
               #           submit_time (captured via age)


class EagleHPCEnv(gym.Env):
    """
    Eagle HPC scheduling environment.

    At each step the agent observes:
      - The FCFS head-of-queue job (always index 0)
      - The next (window_size - 1) jobs in the queue
      - The current cluster state (free resources per pool)

    The agent picks an action:
      0  → defer: skip this step, let time advance to next event
      1  → assign to standard pool
      2  → assign to large pool
      3  → assign to huge pool
      4  → assign to gpu pool

    The FCFS head job is always the target for assignment actions.
    Backfilling is handled by the defer mechanism: if the agent defers,
    the environment tries to fill gaps with smaller eligible jobs from
    the queue automatically (conservative backfilling).
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()
        config = config or {}

        self.window_size        = config.get("window_size", 32)
        self.max_jobs_episode   = config.get("max_jobs_episode", 2000)
        self.backfill_enabled   = config.get("backfill_enabled", True)

        # Reward weights (ablation-ready)
        self.alpha = config.get("alpha", 0.4)
        self.beta  = config.get("beta",  0.2)
        self.gamma = config.get("gamma", 0.2)
        self.delta = config.get("delta", 0.1)
        self.eps   = config.get("eps",   0.1)

        # ── Data loading ──────────────────────────────────────────────────────
        # Two modes:
        #   1. data_ref  — Ray object store reference (shared across all workers,
        #                  single copy in RAM regardless of worker count)
        #   2. parquet_path — fallback, loads from disk (single-process / eval)
        data_ref = config.get("data_ref", None)
        if data_ref is not None:
            import ray
            payload = ray.get(data_ref)
            self._data       = payload["data"]
            self._col_index  = payload["col_index"]
            self._n_partitions = payload["n_partitions"]
            self.n_jobs      = len(self._data)
        else:
            parquet_path = config.get("parquet_path")
            if parquet_path is None:
                raise ValueError("config must include 'parquet_path' or 'data_ref'")
            self._load_data(parquet_path)

        self._build_spaces()

    # ── Initialisation ────────────────────────────────────────────────────────

    def _load_data(self, parquet_path: str):
        # Load only the columns needed — avoids loading full parquet width
        NEEDED_COLS = [
            "submit_time", "wallclock_req", "nodes_req", "processors_req",
            "gpus_req", "mem_req", "qos", "run_time",
            "user", "account", "partition",
        ]
        df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)

        missing = [c for c in NEEDED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in dataset: {missing}")

        # Sort by submit_time — FCFS ordering baseline
        df = df.sort_values("submit_time").reset_index(drop=True)

        # ── Encode categoricals once, store as float32 to save RAM ───────────
        qos_order = {"standby": 0, "normal": 1, "high": 2}
        df["qos_enc"] = df["qos"].map(qos_order).fillna(1).astype("float32")

        # user_freq / account_freq: normalised submission frequency
        # Computed globally so each worker has consistent values
        n = len(df)
        df["user_freq"]    = df["user"].map(df["user"].value_counts()) / n
        df["account_freq"] = df["account"].map(df["account"].value_counts()) / n

        partition_cats       = pd.Categorical(df["partition"])
        df["partition_enc"]  = partition_cats.codes.astype("float32")
        self._n_partitions   = float(max(partition_cats.codes.max(), 1))

        # Convert submit_time to float32 elapsed seconds — saves ~50% RAM vs float64
        t0 = df["submit_time"].min()
        df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")

        # Drop raw string columns — no longer needed after encoding
        df = df.drop(columns=["user", "account", "partition", "qos", "submit_time"])

        # Cast remaining numerics to float32
        for col in ["wallclock_req", "nodes_req", "processors_req",
                    "gpus_req", "mem_req", "run_time",
                    "user_freq", "account_freq"]:
            if col in df.columns:
                df[col] = df[col].astype("float32")

        # Store as numpy arrays — faster iloc and lower overhead than DataFrame
        self._col_index = {c: i for i, c in enumerate(df.columns)}
        self._data = df.to_numpy(dtype="float32")
        self.n_jobs = len(self._data)

        print(f"  Dataset loaded: {self.n_jobs:,} jobs | "
              f"RAM ~{self._data.nbytes / 1e9:.2f} GB per worker")

    def _build_spaces(self):
        # Observation: [window_size × JOB_FEATS] + [N_POOLS × 2 free metrics] + [3 global]
        cluster_feats = N_POOLS * 2 + 3   # free_cores_ratio, free_nodes_ratio per pool + globals
        obs_dim = self.window_size * JOB_FEATS + cluster_feats

        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(obs_dim,),
            dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

    # ── Reset ─────────────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.current_time   = 0.0
        self.job_idx        = 0
        self.step_count     = 0
        self.jobs_started   = 0
        self.jobs_completed = 0

        self.pending_jobs: List[Dict] = []
        self.running_jobs: List[Dict] = []

        # Accumulators for metrics
        self.total_wait_time      = 0.0
        self.total_turnaround     = 0.0
        self.total_slowdown       = 0.0
        self.total_core_waste     = 0.0
        self.total_mem_waste      = 0.0
        self.total_gpu_waste      = 0.0

        # Cluster state: free cores per pool
        self.pool_free_cores: Dict[str, int] = {
            name: spec["nodes"] * spec["cores_per_node"]
            for name, spec in POOL_SPECS.items()
        }
        # Free nodes per pool (needed for mem/gpu eligibility checks)
        self.pool_free_nodes: Dict[str, int] = {
            name: spec["nodes"] for name, spec in POOL_SPECS.items()
        }

        # Sample a contiguous slice of max_jobs_episode jobs from the dataset
        # This ensures each episode sees a realistic burst of workload
        # without loading the full dataset into each worker's active memory
        max_start = max(0, self.n_jobs - self.max_jobs_episode)
        start_idx = self.np_random.integers(0, max_start + 1) if max_start > 0 else 0
        end_idx   = min(start_idx + self.max_jobs_episode, self.n_jobs)
        self._episode_indices = list(range(start_idx, end_idx))

        # Normalise submit_sec within this episode so time starts at 0
        ci = self._col_index
        first_submit = float(self._data[self._episode_indices[0], ci["submit_sec"]])
        self._episode_time_offset = first_submit

        self._advance_arrivals()
        return self._get_obs(), {}

    # ── Core mechanics ────────────────────────────────────────────────────────

    def _advance_arrivals(self):
        """Enqueue all jobs whose submit_sec <= current_time."""
        ci = self._col_index
        while self.job_idx < len(self._episode_indices):
            # Map episode-local index to global dataset index
            global_idx = self._episode_indices[self.job_idx]
            submit_sec = float(self._data[global_idx, ci["submit_sec"]]) - self._episode_time_offset
            if submit_sec <= self.current_time:
                self.pending_jobs.append(self._row_to_job(global_idx))
                self.job_idx += 1
            else:
                break

    def _row_to_job(self, row_idx: int) -> Dict:
        """Read job from numpy array by row index.
        submit_sec is stored episode-relative (offset already subtracted)
        so that start_time and submit_sec are on the same time axis.
        wait_time = start_time - submit_sec is then always >= 0.
        """
        ci = self._col_index  # column name → array column index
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
            "user_freq":      float(row[ci["user_freq"]]),
            "account_freq":   float(row[ci["account_freq"]]),
            "partition_enc":  float(row[ci["partition_enc"]]),
        }

    def _eligible_pools(self, job: Dict) -> List[str]:
        """
        Return which pools CAN satisfy this job's resource requirements.
        This is the physical constraint — the agent still decides which one.
        """
        eligible = []
        cores  = job["cores_req"]
        mem_gb = job["mem_req_mb"] / 1024.0
        gpus   = job["gpus_req"]
        nodes  = job["nodes_req"]

        for name, spec in POOL_SPECS.items():
            # Must have enough free cores
            if self.pool_free_cores[name] < cores:
                continue
            # Must have enough free nodes (for mem/gpu checks per node)
            if self.pool_free_nodes[name] < nodes:
                continue
            # Memory: job mem_req must fit within pool's node memory
            if mem_gb > 0 and mem_gb > spec["mem_gb"] * nodes:
                continue
            # GPU jobs MUST go to gpu pool; non-GPU jobs CANNOT go to gpu pool
            if gpus > 0 and spec["gpus"] == 0:
                continue
            if gpus == 0 and spec["gpus"] > 0:
                continue
            eligible.append(name)

        return eligible

    def _assign_job(self, job: Dict, pool: str):
        """Move job from pending to running in the given pool."""
        self.pending_jobs.remove(job)
        self.pool_free_cores[pool] -= job["cores_req"]
        self.pool_free_nodes[pool] -= job["nodes_req"]
        self.jobs_started += 1

        spec = POOL_SPECS[pool]
        # Waste metrics at assignment time
        allocated_cores = job["nodes_req"] * spec["cores_per_node"]
        core_waste      = (allocated_cores - job["cores_req"]) / max(allocated_cores, 1)
        mem_waste       = max(0.0, (spec["mem_gb"] * job["nodes_req"] - job["mem_req_mb"] / 1024.0)) \
                          / (spec["mem_gb"] * job["nodes_req"]) if job["nodes_req"] > 0 else 0.0
        gpu_waste       = 0.0
        if spec["gpus"] > 0:
            allocated_gpus = job["nodes_req"] * spec["gpus"]
            gpu_waste = (allocated_gpus - job["gpus_req"]) / max(allocated_gpus, 1)

        self.running_jobs.append({
            **job,
            "pool":        pool,
            "start_time":  self.current_time,
            "remaining":   job["run_time"],     # simulate with actual run_time
            "core_waste":  core_waste,
            "mem_waste":   mem_waste,
            "gpu_waste":   gpu_waste,
        })

    def _complete_jobs(self) -> float:
        """
        Finalise jobs that have finished. Returns throughput reward component.
        """
        still_running = []
        throughput_reward = 0.0

        for job in self.running_jobs:
            if job["remaining"] <= 1e-6:
                # Release resources
                self.pool_free_cores[job["pool"]] += job["cores_req"]
                self.pool_free_nodes[job["pool"]] += job["nodes_req"]
                self.jobs_completed += 1

                wait_time   = max(0.0, job["start_time"] - job["submit_sec"])
                turnaround  = max(0.0, self.current_time - job["submit_sec"])
                slowdown    = turnaround / max(job["wallclock_req"], 1.0)

                self.total_wait_time  += wait_time
                self.total_turnaround += turnaround
                self.total_slowdown   += slowdown
                self.total_core_waste += job["core_waste"]
                self.total_mem_waste  += job["mem_waste"]
                self.total_gpu_waste  += job["gpu_waste"]

                throughput_reward += self.eps  # small bonus per completion

            else:
                still_running.append(job)

        self.running_jobs = still_running
        return throughput_reward

    def _advance_time(self) -> float:
        """
        Event-driven time advance to the next meaningful event:
        next job arrival or next job completion.
        """
        if self.job_idx < len(self._episode_indices):
            global_idx   = self._episode_indices[self.job_idx]
            next_arrival = float(self._data[global_idx, self._col_index["submit_sec"]]) - self._episode_time_offset
        else:
            next_arrival = float("inf")
        next_completion = (
            min(j["remaining"] for j in self.running_jobs)
            if self.running_jobs else float("inf")
        )

        candidates = []
        if next_arrival > self.current_time:
            candidates.append(next_arrival - self.current_time)
        if next_completion < float("inf"):
            candidates.append(next_completion)

        delta = min(candidates) if candidates else 0.0
        delta = max(delta, 0.0)

        self.current_time += delta
        for j in self.pending_jobs:
            j["age"] += delta
        for j in self.running_jobs:
            j["remaining"] -= delta

        return delta

    def _backfill(self):
        """
        Conservative backfilling: after a defer action, try to schedule
        any eligible smaller jobs from the queue that fit right now,
        without delaying the head-of-queue job.
        Only fills if there are free resources in any pool.
        """
        if not self.backfill_enabled:
            return

        # Sort by wallclock_req ascending (shortest first — most conservative)
        candidates = sorted(self.pending_jobs[1:], key=lambda j: j["wallclock_req"])

        for job in candidates:
            eligible = self._eligible_pools(job)
            if eligible:
                # Prefer least-capable pool that fits (avoid wasting large/gpu nodes)
                pool = eligible[0]
                self._assign_job(job, pool)

    # ── Observation ───────────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        # Queue window: FCFS order (by submit_sec)
        fcfs_queue = sorted(self.pending_jobs, key=lambda j: j["submit_sec"])
        window = fcfs_queue[:self.window_size]

        job_vec = []
        for job in window:
            job_vec.extend([
                # Resource request features
                float(job["nodes_req"])    / max(TOTAL_NODES, 1),
                float(job["cores_req"])    / max(MAX_CORES, 1),
                float(job["gpus_req"])     / max(MAX_GPUS, 1),
                float(job["mem_req_mb"])   / max(MAX_MEM_MB, 1),
                float(job["wallclock_req"])/ MAX_WALLTIME_S,
                # Priority and age
                float(job["qos"])          / 2.0,   # 0,1,2 → 0,0.5,1
                float(min(job["age"] / MAX_WAIT_REF_S, 1.0)),
                # Context features (known at submission, not future leakage)
                float(job["user_freq"]),            # already in [0,1]
                float(job["account_freq"]),         # already in [0,1]
                float(job["partition_enc"]) / max(self._n_partitions, 1),
            ])

        # Pad to fixed size
        pad = self.window_size * JOB_FEATS - len(job_vec)
        job_vec.extend([0.0] * pad)

        # Cluster state: free cores ratio + free nodes ratio per pool
        cluster_vec = []
        for name, spec in POOL_SPECS.items():
            max_cores = spec["nodes"] * spec["cores_per_node"]
            cluster_vec.append(self.pool_free_cores[name] / max_cores)
            cluster_vec.append(self.pool_free_nodes[name] / spec["nodes"])

        # Global cluster features
        total_cores = sum(
            spec["nodes"] * spec["cores_per_node"]
            for spec in POOL_SPECS.values()
        )
        used_cores = total_cores - sum(self.pool_free_cores.values())
        cluster_vec.extend([
            used_cores / total_cores,                               # global utilisation
            min(len(self.pending_jobs) / 200.0, 1.0),              # queue pressure
            min(self.current_time / (86400.0 * 30), 1.0),          # time in episode
        ])

        obs = np.array(job_vec + cluster_vec, dtype=np.float32)
        return np.clip(obs, 0.0, 1.0)

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self, action: int) -> Tuple:
        reward = 0.0

        # 1. Advance time to next event
        self._advance_time()

        # 2. Process arrivals at new time
        self._advance_arrivals()

        # 3. Complete any finished jobs
        reward += self._complete_jobs()

        # 4. Execute action
        if len(self.pending_jobs) == 0:
            # Nothing to schedule — no-op
            pass

        elif action == ACTION_DEFER:
            # Defer head job; attempt backfilling with smaller jobs
            self._backfill()
            # Small penalty for deferring when resources are available
            eligible = self._eligible_pools(
                sorted(self.pending_jobs, key=lambda j: j["submit_sec"])[0]
            ) if self.pending_jobs else []
            if eligible:
                reward -= 0.05   # discourage unnecessary defer

        else:
            pool_map = {
                ACTION_STANDARD: "standard",
                ACTION_LARGE:    "large",
                ACTION_HUGE:     "huge",
                ACTION_GPU:      "gpu",
            }
            target_pool = pool_map[action]

            # Always target the FCFS head job
            head_job = sorted(self.pending_jobs, key=lambda j: j["submit_sec"])[0]
            eligible = self._eligible_pools(head_job)

            if target_pool in eligible:
                # ── Valid assignment ──────────────────────────────────────────
                self._assign_job(head_job, target_pool)

                # Temporal reward: normalised wait_time penalty
                # submit_sec is episode-relative so this is always >= 0
                wait_time = max(0.0, self.current_time - head_job["submit_sec"])
                r_wait = -self.alpha * min(wait_time / MAX_WAIT_REF_S, 1.0)

                # Resource waste rewards (computed at assignment in _assign_job)
                running = self.running_jobs[-1]  # just added
                r_core  = -self.beta  * running["core_waste"]
                r_mem   = -self.gamma * running["mem_waste"]
                r_gpu   = -self.delta * running["gpu_waste"]

                reward += r_wait + r_core + r_mem + r_gpu

            else:
                # ── Invalid assignment (physically impossible) ────────────────
                # Hard penalty — agent must learn eligibility constraints
                reward -= 1.0

        # 5. Standing penalties
        # Penalise long queues
        if len(self.pending_jobs) > 0:
            reward -= 0.01 * min(len(self.pending_jobs) / 100.0, 1.0)

        # 6. Termination
        all_done = (
            self.job_idx >= len(self._episode_indices)
            and len(self.pending_jobs) == 0
            and len(self.running_jobs) == 0
        )
        max_reached = self.jobs_started >= self.max_jobs_episode
        timeout     = self.current_time >= (90 * 86400.0)

        terminated = all_done or max_reached or timeout
        truncated  = False

        self.step_count += 1

        info = {
            "jobs_completed":     self.jobs_completed,
            "jobs_started":       self.jobs_started,
            "pending_jobs":       len(self.pending_jobs),
            "running_jobs":       len(self.running_jobs),
            "current_time_days":  self.current_time / 86400.0,
            "pool_free_nodes":    dict(self.pool_free_nodes),
        }

        return self._get_obs(), reward, terminated, truncated, info

    # ── Metrics ───────────────────────────────────────────────────────────────

    def get_metrics(self) -> Dict:
        n = max(self.jobs_completed, 1)
        return {
            "jobs_completed":      self.jobs_completed,
            "jobs_started":        self.jobs_started,
            "avg_wait_time_h":     self.total_wait_time / n / 3600.0,
            "avg_turnaround_h":    self.total_turnaround / n / 3600.0,
            "avg_slowdown":        self.total_slowdown / n,
            "avg_core_waste_pct":  self.total_core_waste / n * 100.0,
            "avg_mem_waste_pct":   self.total_mem_waste / n * 100.0,
            "avg_gpu_waste_pct":   self.total_gpu_waste / n * 100.0,
        }

    def render(self, mode="human"):
        pass