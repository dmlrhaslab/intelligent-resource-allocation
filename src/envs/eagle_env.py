"""
Eagle HPC Scheduling Environment - v4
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
       YES → present shortest eligible job to agent
    3. No. Advance time to next event (no agent intervention)

  The agent decides WHICH pool to assign the presented job to.
  Action space: Discrete(4) - standard, large, huge, gpu
  (defer is removed - timing is handled by the environment)

Observation space:
  [job_window x JOB_FEATS]       pending queue (FCFS order)
  [RUN_WINDOW x RUN_FEATS]       running jobs (closest to completion)
  [QUEUE_AGG_FEATS]              aggregate queue statistics
  [POOL_RELEASE_FEATS]           min remaining time per pool (4 features)
  [cluster_state]                free resources per pool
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

# Actions: 0=standard, 1=large, 2=huge, 3=gpu
# NOTE: defer removed - agent only allocates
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

# Normalisation references
MAX_WALLTIME_S  = 86400.0 * 7
MAX_CORES       = 91296
MAX_MEM_MB      = 768 * 1024
MAX_WAIT_REF_S  = 24 * 3600.0
MAX_GPUS        = 128

# Observation window sizes
JOB_FEATS         = 10   # features per pending job
RUN_FEATS         = 7    # features per running job
RUN_WINDOW        = 16   # running jobs to observe
QUEUE_AGG_FEATS    = 8    # aggregate queue statistics
POOL_RELEASE_FEATS = 4    # min remaining time per pool
IS_BACKFILL_FEATS  = 1    # is current job a backfill candidate?


class EagleHPCEnv(gym.Env):
    """
    Eagle HPC scheduling environment v3.

    The environment always presents a job to allocate.
    The agent chooses which pool. If no job is allocatable,
    the environment advances time internally until one is.

    The job presented to the agent (self._job_to_schedule) is either:
      - The FCFS head job (if it has eligible pools), or
      - The shortest backfill candidate from queue[1:] (if head is blocked)
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()
        config = config or {}

        self.window_size      = config.get("window_size", 32)
        self.max_jobs_episode = config.get("max_jobs_episode", 2000)
        self.backfill_enabled = config.get("backfill_enabled", True)
        self.eval_start_idx   = config.get("eval_start_idx", None)

        # Reward weights
        self.alpha    = config.get("alpha",    0.4)   # wait time penalty
        self.beta     = config.get("beta",     0.2)   # core waste penalty
        self.gamma    = config.get("gamma",    0.2)   # mem waste penalty
        self.delta    = config.get("delta",    0.1)   # gpu waste penalty
        self.eps      = config.get("eps",      0.1)   # throughput bonus
        self.eps_look = config.get("eps_look", 0.15)  # lookahead bonus

        # ── Data loading ──────────────────────────────────────────────────────
        data_ref = config.get("data_ref", None)
        if data_ref is not None:
            import ray
            payload            = ray.get(data_ref)
            self._data         = payload["data"]
            self._col_index    = payload["col_index"]
            self._n_partitions = payload["n_partitions"]
            self.n_jobs        = len(self._data)
        else:
            parquet_path = config.get("parquet_path")
            if parquet_path is None:
                raise ValueError("config must include 'parquet_path' or 'data_ref'")
            self._load_data(parquet_path)

        self._build_spaces()

    # ── Initialisation ────────────────────────────────────────────────────────

    def _load_data(self, parquet_path: str):
        NEEDED_COLS = [
            "submit_time", "wallclock_req", "nodes_req", "processors_req",
            "gpus_req", "mem_req", "qos", "run_time",
            "user", "account", "partition",
        ]
        df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)
        missing = [c for c in NEEDED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        df = df.sort_values("submit_time").reset_index(drop=True)

        qos_order = {"standby": 0, "normal": 1, "high": 2}
        df["qos_enc"] = df["qos"].map(qos_order).fillna(1).astype("float32")

        n = len(df)
        df["user_freq"]    = df["user"].map(df["user"].value_counts()) / n
        df["account_freq"] = df["account"].map(df["account"].value_counts()) / n

        partition_cats      = pd.Categorical(df["partition"])
        df["partition_enc"] = partition_cats.codes.astype("float32")
        self._n_partitions  = float(max(partition_cats.codes.max(), 1))

        t0 = df["submit_time"].min()
        df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")
        df = df.drop(columns=["user", "account", "partition", "qos", "submit_time"])

        for col in ["wallclock_req", "nodes_req", "processors_req",
                    "gpus_req", "mem_req", "run_time", "user_freq", "account_freq"]:
            if col in df.columns:
                df[col] = df[col].astype("float32")

        self._col_index = {c: i for i, c in enumerate(df.columns)}
        self._data = df.to_numpy(dtype="float32")
        self.n_jobs = len(self._data)
        print(f"  Dataset loaded: {self.n_jobs:,} jobs | "
              f"RAM ~{self._data.nbytes / 1e9:.2f} GB per worker")

    def _build_spaces(self):
        # Flat obs layout (inside Dict["obs"]):
        #   [window_size  × JOB_FEATS]     pending queue          = 32×10 = 320
        #   [RUN_WINDOW   × RUN_FEATS]     running jobs           = 16×7  = 112
        #   [QUEUE_AGG_FEATS]              queue aggregates        =         8
        #   [POOL_RELEASE_FEATS]           min release time/pool   =         4
        #   [IS_BACKFILL_FEATS]            backfill flag           =         1
        #   [N_POOLS×2 + 1 + 3]           cluster state           =        12
        #                                                  Total   =       457
        #
        # Action masking: Dict["action_mask"] = float32 array of shape (N_ACTIONS,)
        #   1.0 = eligible pool, 0.0 = ineligible pool
        #   RLlib ActionMaskModel uses this to zero out logits of invalid actions.
        cluster_feats = N_POOLS * 2 + 1 + 3
        self._obs_dim = (self.window_size * JOB_FEATS
                         + RUN_WINDOW * RUN_FEATS
                         + QUEUE_AGG_FEATS
                         + POOL_RELEASE_FEATS
                         + IS_BACKFILL_FEATS
                         + cluster_feats)

        self.observation_space = spaces.Dict({
            "obs": spaces.Box(
                low=0.0, high=1.0,
                shape=(self._obs_dim,),
                dtype=np.float32,
            ),
            "action_mask": spaces.Box(
                low=0.0, high=1.0,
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

        self.pending_jobs: List[Dict] = []
        self.running_jobs: List[Dict] = []

        self.total_wait_time  = 0.0
        self.total_turnaround = 0.0
        self.total_slowdown   = 0.0
        self.total_core_waste = 0.0
        self.total_mem_waste  = 0.0
        self.total_gpu_waste  = 0.0

        self.pool_free_nodes: Dict[str, int] = {
            name: spec["nodes"] for name, spec in POOL_SPECS.items()
        }
        self.pool_free_cores: Dict[str, int] = {
            name: spec["nodes"] * spec["cores_per_node"]
            for name, spec in POOL_SPECS.items()
        }
        self.free_gpu_slots: int = (
            POOL_SPECS["gpu"]["nodes"] * POOL_SPECS["gpu"]["gpus"]
        )

        # Episode window: fixed (eval) or random (train)
        if self.eval_start_idx is not None:
            start_idx = min(self.eval_start_idx,
                            max(0, self.n_jobs - self.max_jobs_episode))
        else:
            max_start = max(0, self.n_jobs - self.max_jobs_episode)
            start_idx = int(self.np_random.integers(0, max_start + 1)) if max_start > 0 else 0
        end_idx = min(start_idx + self.max_jobs_episode, self.n_jobs)
        self._episode_indices = list(range(start_idx, end_idx))

        ci = self._col_index
        first_submit = float(self._data[self._episode_indices[0], ci["submit_sec"]])
        self._episode_time_offset = first_submit

        # The job currently presented to the agent for allocation
        self._job_to_schedule: Optional[Dict] = None
        self._is_backfill: bool = False  # is the current job a backfill candidate?

        self._advance_arrivals()
        self._determine_schedulable_job()   # find first job to present to agent
        return self._get_obs(), {}

    # ── Core mechanics ────────────────────────────────────────────────────────

    def _advance_arrivals(self):
        """Enqueue all jobs whose submit_sec <= current_time."""
        ci = self._col_index
        while self.job_idx < len(self._episode_indices):
            global_idx = self._episode_indices[self.job_idx]
            submit_sec = (float(self._data[global_idx, ci["submit_sec"]])
                          - self._episode_time_offset)
            if submit_sec <= self.current_time:
                self.pending_jobs.append(self._row_to_job(global_idx))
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
            "user_freq":     float(row[ci["user_freq"]]),
            "account_freq":  float(row[ci["account_freq"]]),
            "partition_enc": float(row[ci["partition_enc"]]),
        }

    def _eligible_pools(self, job: Dict) -> List[str]:
        """
        Return pools that physically satisfy this job's requirements.
        Order: standard → large → huge → gpu (least capable first).
        """
        eligible = []
        cores  = job["cores_req"]
        mem_gb = job["mem_req_mb"] / 1024.0
        gpus   = job["gpus_req"]
        nodes  = job["nodes_req"]

        for name, spec in POOL_SPECS.items():
            if self.pool_free_nodes[name] < nodes:
                continue
            if self.pool_free_cores[name] < cores:
                continue
            if mem_gb > 0 and mem_gb > spec["mem_gb"] * nodes:
                continue
            if gpus > 0 and spec["gpus"] == 0:
                continue
            if gpus == 0 and spec["gpus"] > 0:
                continue
            eligible.append(name)

        return eligible

    def _determine_schedulable_job(self):
        """
        Determine the next job to present to the agent.
        This implements the FCFS + backfill scheduling logic:

          1. Head job has eligible pools? → schedule head
          2. Head blocked, backfill enabled?
             → find shortest job from queue[1:] with eligible pools
          3. Nothing schedulable? → advance time until something is

        Sets self._job_to_schedule and self._is_backfill.
        Returns False if episode is over (no more jobs anywhere).
        """
        while True:
            # Ensure arrivals are up to date
            self._advance_arrivals()
            self._complete_jobs()

            # Episode termination check
            if (self.job_idx >= len(self._episode_indices)
                    and not self.pending_jobs
                    and not self.running_jobs):
                self._job_to_schedule = None
                return False

            if self.pending_jobs:
                # 1. Try head job (FCFS)
                head = sorted(self.pending_jobs, key=lambda j: j["submit_sec"])[0]
                eligible = self._eligible_pools(head)
                if eligible:
                    self._job_to_schedule = head
                    self._is_backfill = False
                    return True

                # 2. Try backfill candidate
                if self.backfill_enabled and len(self.pending_jobs) > 1:
                    candidates = sorted(
                        self.pending_jobs[1:],
                        key=lambda j: j["wallclock_req"]
                    )
                    for job in candidates:
                        if self._eligible_pools(job):
                            self._job_to_schedule = job
                            self._is_backfill = True
                            return True

            # 3. Nothing schedulable - advance time
            advanced = self._advance_time()
            if advanced == 0.0 and not self.running_jobs and not self.pending_jobs:
                # Deadlock guard
                self._job_to_schedule = None
                return False

    def _advance_time(self) -> float:
        """Advance to next arrival or job completion."""
        if self.job_idx < len(self._episode_indices):
            global_idx   = self._episode_indices[self.job_idx]
            next_arrival = (
                float(self._data[global_idx, self._col_index["submit_sec"]])
                - self._episode_time_offset
            )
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

    def _assign_job(self, job: Dict, pool: str):
        """Assign job to pool. Node exclusivity: consumes full nodes."""
        self.pending_jobs.remove(job)
        spec = POOL_SPECS[pool]

        nodes_used     = job["nodes_req"]
        cores_consumed = nodes_used * spec["cores_per_node"]
        self.pool_free_nodes[pool] -= nodes_used
        self.pool_free_cores[pool] -= cores_consumed
        if spec["gpus"] > 0:
            self.free_gpu_slots -= nodes_used * spec["gpus"]

        self.jobs_started += 1

        allocated_cores = cores_consumed
        core_waste = (allocated_cores - job["cores_req"]) / max(allocated_cores, 1)
        mem_waste  = (
            max(0.0, spec["mem_gb"] * job["nodes_req"] - job["mem_req_mb"] / 1024.0)
            / (spec["mem_gb"] * job["nodes_req"])
            if job["nodes_req"] > 0 else 0.0
        )
        gpu_waste = 0.0
        if spec["gpus"] > 0:
            allocated_gpus = job["nodes_req"] * spec["gpus"]
            gpu_waste = (allocated_gpus - job["gpus_req"]) / max(allocated_gpus, 1)

        self.running_jobs.append({
            **job,
            "pool":       pool,
            "start_time": self.current_time,
            "remaining":  job["run_time"],
            "core_waste": core_waste,
            "mem_waste":  mem_waste,
            "gpu_waste":  gpu_waste,
        })

    def _complete_jobs(self) -> float:
        """Finalise finished jobs. Returns throughput reward."""
        still_running     = []
        throughput_reward = 0.0

        for job in self.running_jobs:
            if job["remaining"] <= 1e-6:
                spec_r = POOL_SPECS[job["pool"]]
                self.pool_free_nodes[job["pool"]] += job["nodes_req"]
                self.pool_free_cores[job["pool"]] += job["nodes_req"] * spec_r["cores_per_node"]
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
            else:
                still_running.append(job)

        self.running_jobs = still_running
        return throughput_reward

    def _lookahead_bonus(self) -> float:
        """Bonus if the next pending job (after current assignment) is immediately schedulable."""
        if not self.pending_jobs:
            return 0.0
        # After assignment, find new head
        remaining = sorted(self.pending_jobs, key=lambda j: j["submit_sec"])
        if remaining:
            return self.eps_look if self._eligible_pools(remaining[0]) else 0.0
        return 0.0

    # ── Observation ───────────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:

        # ── 1. Pending queue window (FCFS order) ──────────────────────────────
        # job_to_schedule at index 0 so agent knows what it's allocating
        if self._job_to_schedule is not None:
            rest = [j for j in self.pending_jobs
                    if j["job_id"] != self._job_to_schedule["job_id"]]
            fcfs_rest = sorted(rest, key=lambda j: j["submit_sec"])
            window = [self._job_to_schedule] + fcfs_rest[:self.window_size - 1]
        else:
            window = sorted(self.pending_jobs,
                            key=lambda j: j["submit_sec"])[:self.window_size]

        job_vec = []
        for job in window:
            job_vec.extend([
                float(job["nodes_req"])     / max(TOTAL_NODES, 1),
                float(job["cores_req"])     / max(MAX_CORES, 1),
                float(job["gpus_req"])      / max(MAX_GPUS, 1),
                float(job["mem_req_mb"])    / max(MAX_MEM_MB, 1),
                float(job["wallclock_req"]) / MAX_WALLTIME_S,
                float(job["qos"])           / 2.0,
                float(min(job["age"] / MAX_WAIT_REF_S, 1.0)),
                float(job["user_freq"]),
                float(job["account_freq"]),
                float(job["partition_enc"]) / max(self._n_partitions, 1),
            ])
        job_vec.extend([0.0] * (self.window_size * JOB_FEATS - len(job_vec)))

        # ── 2. Running jobs window (closest to completion first) ───────────────
        pool_idx       = {name: i for i, name in enumerate(POOL_NAMES)}
        running_sorted = sorted(self.running_jobs, key=lambda j: j["remaining"])
        run_window     = running_sorted[:RUN_WINDOW]

        run_vec = []
        for job in run_window:
            pool_oh = [0.0] * N_POOLS
            pool_oh[pool_idx[job["pool"]]] = 1.0
            run_vec.extend([
                float(min(job["remaining"] / MAX_WALLTIME_S, 1.0)),
                float(job["nodes_req"]) / max(TOTAL_NODES, 1),
                float(job["cores_req"]) / max(MAX_CORES, 1),
                *pool_oh,
            ])
        run_vec.extend([0.0] * (RUN_WINDOW * RUN_FEATS - len(run_vec)))

        # ── 3. Queue aggregate statistics ─────────────────────────────────────
        if self.pending_jobs:
            walltimes = [j["wallclock_req"] for j in self.pending_jobs]
            nodes_all = [j["nodes_req"]     for j in self.pending_jobs]
            q_len     = len(self.pending_jobs)
            n_gpu     = sum(1 for j in self.pending_jobs if j["gpus_req"] > 0)
            n_small   = sum(1 for j in self.pending_jobs if j["nodes_req"] <= 4)
            n_large   = sum(1 for j in self.pending_jobs if j["nodes_req"] > 16)
            agg_vec = [
                min(float(np.mean(walltimes)) / MAX_WALLTIME_S, 1.0),
                min(float(np.max(walltimes))  / MAX_WALLTIME_S, 1.0),
                min(float(np.mean(nodes_all)) / TOTAL_NODES,    1.0),
                min(float(np.max(nodes_all))  / TOTAL_NODES,    1.0),
                min(n_gpu   / max(q_len, 1), 1.0),
                min(n_small / max(q_len, 1), 1.0),
                min(n_large / max(q_len, 1), 1.0),
                min(q_len   / 500.0,         1.0),
            ]
        else:
            agg_vec = [0.0] * QUEUE_AGG_FEATS

        # ── 4. Pool release features - min remaining time per pool ────────────
        # Tells the agent when the next node will free up in each pool.
        # Useful for decisions like "worth waiting for standard pool?"
        release_vec = []
        for pool_name in POOL_NAMES:
            jobs_in_pool = [j["remaining"] for j in self.running_jobs
                            if j["pool"] == pool_name]
            min_release = min(jobs_in_pool) if jobs_in_pool else 0.0
            release_vec.append(float(min(min_release / MAX_WALLTIME_S, 1.0)))

        # ── 5. Cluster state per pool ─────────────────────────────────────────
        cluster_vec = []
        for name, spec in POOL_SPECS.items():
            max_cores = spec["nodes"] * spec["cores_per_node"]
            cluster_vec.append(self.pool_free_cores[name] / max_cores)
            cluster_vec.append(self.pool_free_nodes[name] / spec["nodes"])

        max_gpu_slots = POOL_SPECS["gpu"]["nodes"] * POOL_SPECS["gpu"]["gpus"]
        cluster_vec.append(self.free_gpu_slots / max_gpu_slots)

        total_cores = sum(
            spec["nodes"] * spec["cores_per_node"] for spec in POOL_SPECS.values()
        )
        used_cores = total_cores - sum(self.pool_free_cores.values())
        cluster_vec.extend([
            used_cores / total_cores,
            min(len(self.pending_jobs) / 200.0, 1.0),
            min(self.current_time / (86400.0 * 30), 1.0),
        ])

        # ── 6. Backfill flag ──────────────────────────────────────────────────
        backfill_vec = [1.0 if self._is_backfill else 0.0]

        # ── 7. Action mask - 1.0 for eligible pools, 0.0 for ineligible ───────
        if self._job_to_schedule is not None:
            eligible = self._eligible_pools(self._job_to_schedule)
            action_mask = np.array(
                [1.0 if ACTION_TO_POOL[a] in eligible else 0.0
                 for a in range(N_ACTIONS)],
                dtype=np.float32,
            )
            # Safety: if all actions masked (shouldn't happen), unmask all
            if action_mask.sum() == 0:
                action_mask = np.ones(N_ACTIONS, dtype=np.float32)
        else:
            action_mask = np.ones(N_ACTIONS, dtype=np.float32)

        obs = np.clip(
            np.array(
                job_vec + run_vec + agg_vec + release_vec
                + backfill_vec + cluster_vec,
                dtype=np.float32,
            ),
            0.0, 1.0,
        )
        return {"obs": obs, "action_mask": action_mask}

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self, action: int) -> Tuple:
        reward = 0.0

        # 1. Allocate the presented job
        if self._job_to_schedule is not None:
            target_pool = ACTION_TO_POOL[action]
            eligible    = self._eligible_pools(self._job_to_schedule)

            if target_pool in eligible:
                # Valid assignment
                self._assign_job(self._job_to_schedule, target_pool)

                wait_time = max(0.0, self.current_time
                                - self._job_to_schedule["submit_sec"])
                r_wait  = -self.alpha * min(wait_time / MAX_WAIT_REF_S, 1.0)
                running = self.running_jobs[-1]
                r_core  = -self.beta  * running["core_waste"]
                r_mem   = -self.gamma * running["mem_waste"]
                r_gpu   = -self.delta * running["gpu_waste"]
                r_look  = self._lookahead_bonus()

                reward += r_wait + r_core + r_mem + r_gpu + r_look
            else:
                # Should not happen with action masking enabled.
                # Kept as safety net for baseline policies that bypass masking.
                reward -= 1.0

        # 2. Collect throughput reward for completed jobs
        reward += self._complete_jobs()

        # 3. Find next job to present (may advance time internally)
        has_next = self._determine_schedulable_job()

        # 4. Termination
        max_reached = self.jobs_started >= self.max_jobs_episode
        timeout     = self.current_time >= (90 * 86400.0)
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

    def render(self, mode="human"):
        pass