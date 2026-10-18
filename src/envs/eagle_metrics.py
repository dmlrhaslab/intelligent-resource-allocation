"""
Eagle HPC Environment with detailed metrics tracking
=====================================================================
"""

import numpy as np
from typing import Dict, List

from src.envs.eagle_env import EagleHPCEnv, POOL_NAMES, POOL_SPECS
from src.utils.envs_warmup import is_synthetic


class EagleHPCEnvWithMetrics(EagleHPCEnv):
    """
    Wraps EagleHPCEnv with fine-grained metrics collection:
      - Per-job completion records (wait, turnaround, slowdown, waste)
      - Per-pool utilization snapshots over time
      - Resource utilization integral (area under utilization curve)
      - Throughput (jobs/hour of simulation time)
      - Jain Fairness Index over wait times
      - Wait time standard deviation and 95th percentile

    Action, defer and invalid-action counters are inherited from the base
    environment and must NOT be re-initialized or incremented here, otherwise
    they are double-counted.
    """

    def reset(self, *, seed=None, options=None):
        # Wrapper-only state. These must exist before super().reset() because
        # super().reset() may call _complete_jobs() during warm-up/initialization.
        self.completed_jobs_history: List[Dict] = []
        self.utilization_snapshots: List[Dict] = []
        self._last_snapshot_time = 0.0

        # Resource-time integral per pool (node·seconds used)
        self.pool_node_time: Dict[str, float] = {p: 0.0 for p in POOL_NAMES}

        # Per-job wait times for fairness/distribution metrics
        self._wait_times: List[float] = []

        obs, info = super().reset(seed=seed, options=options)
        return obs, info

    # ── Override _complete_jobs - collect extra per-job metrics ───────────────

    def _complete_jobs(self) -> float:
        """
        Pop finished jobs from the front of the sorted running list.
        Synthetic warm-up jobs are released silently: their nodes return to the
        pool (so occupancy stays correct) but they contribute to no per-job
        metric accumulator.
        """
        throughput_reward = 0.0

        while self.running_jobs and self._running_keys[0] <= 1e-6:
            job = self.running_jobs.pop(0)
            self._running_keys.pop(0)

            spec_r = POOL_SPECS[job["pool"]]

            # Release resources
            self.pool_free_nodes[job["pool"]] += job["nodes_req"]
            self.pool_free_cores[job["pool"]] += job["nodes_req"] * spec_r["cores_per_node"]
            pi = self._pool_idx[job["pool"]]
            self._pfn[pi] += job["nodes_req"]
            self._pfc[pi] += job["nodes_req"] * spec_r["cores_per_node"]
            if spec_r["gpus"] > 0:
                self.free_gpu_slots += job["nodes_req"] * spec_r["gpus"]

            # Synthetic warm-up jobs do not count toward metrics
            if is_synthetic(job):
                continue

            self.jobs_completed += 1

            wait_time = max(0.0, job["start_time"] - job["submit_sec"])
            turnaround = max(0.0, self.current_time - job["submit_sec"])
            slowdown = 1.0 + wait_time / max(job["run_time"], 10.0)

            self.total_wait_time += wait_time
            self.total_turnaround += turnaround
            self.total_slowdown += slowdown
            self.total_core_waste += job["core_waste"]
            self.total_mem_waste += job["mem_waste"]
            self.total_gpu_waste += job["gpu_waste"]

            # Collect per-job wait time for distribution metrics
            self._wait_times.append(wait_time)

            self.completed_jobs_history.append({
                "job_id": job["job_id"],
                "pool": job["pool"],
                "submit_sec": job["submit_sec"],
                "start_time": job["start_time"],
                "end_time": self.current_time,
                "wait_time": wait_time,
                "turnaround": turnaround,
                "slowdown": slowdown,
                "nodes_req": job["nodes_req"],
                "cores_req": job["cores_req"],
                "gpus_req": job["gpus_req"],
                "mem_req_mb": job["mem_req_mb"],
                "wallclock_req": job["wallclock_req"],
                "run_time": job["run_time"],
                "core_waste": job["core_waste"],
                "mem_waste": job["mem_waste"],
                "gpu_waste": job["gpu_waste"],
                "qos": job["qos"],
            })

            throughput_reward += self.eps

        return throughput_reward

    # ── Override step - capture utilization snapshots + invalid actions ───────

    def step(self, action: int):
        """
        Capture temporal utilization state before delegating to the base step.
        """
        dt = self.current_time - self._last_snapshot_time
        if dt > 0.0:
            for pool in POOL_NAMES:
                spec = POOL_SPECS[pool]
                used_nodes = spec["nodes"] - self.pool_free_nodes[pool]
                self.pool_node_time[pool] += used_nodes * dt

            total_cores = self._total_cores
            used_cores = total_cores - sum(self.pool_free_cores.values())
            self.utilization_snapshots.append({
                "time_days": self.current_time / 86400.0,
                "utilization": used_cores / total_cores,
                "pending": len(self.pending_jobs),
                "running": len(self.running_jobs),
                **{f"free_{p}": self.pool_free_nodes[p] for p in POOL_NAMES},
            })

        self._last_snapshot_time = self.current_time
        return super().step(action)

    # ── Extended metrics ──────────────────────────────────────────────────────

    def get_metrics(self) -> Dict:
        base       = super().get_metrics()
        total_time = max(self.current_time, 1.0)
        n = max(self.jobs_completed, 1)

        # ── Pool utilization ──────────────────────────────────────────────────
        pool_util = {}
        for pool, spec in POOL_SPECS.items():
            max_node_time = spec["nodes"] * total_time
            pool_util[f"util_{pool}"] = (
                self.pool_node_time[pool] / max(max_node_time, 1.0)
            )

        # ── Throughput (jobs per simulated hour) ──────────────────────────────
        total_hours = total_time / 3600.0
        throughput_jobs_per_hour = self.jobs_completed / max(total_hours, 1.0)

        # ── Wait time distribution metrics ────────────────────────────────────
        if self._wait_times:
            wt_arr = np.asarray(self._wait_times, dtype=np.float64)
            wait_time_std = float(np.std(wt_arr)) / 3600.0
            p95_wait_time = float(np.percentile(wt_arr, 95)) / 3600.0

            sum_x = float(np.sum(wt_arr))
            sum_x2 = float(np.sum(wt_arr * wt_arr))
            jain_fairness = (sum_x * sum_x) / (n * max(sum_x2, 1e-12))
        else:
            wait_time_std = 0.0
            p95_wait_time = 0.0
            jain_fairness = 1.0

        metrics = {
            **base,
            **pool_util,

            # ── New wrapper metrics ───────────────────────────────────────────
            "throughput_jobs_per_hour": throughput_jobs_per_hour,
            "wait_time_std_h": wait_time_std,
            "p95_wait_time_h": p95_wait_time,
            "jain_fairness_index": jain_fairness,

            # ── Time/detail ──────────────────────────────────────────────────
            "total_time_days": total_time / 86400.0,
            "completed_jobs_details": self.completed_jobs_history,
            "utilization_snapshots": self.utilization_snapshots,
        }

        action_counts = base.get("action_counts", {})
        if isinstance(action_counts, dict):
            n_decisions = sum(int(v) for v in action_counts.values())
        else:
            n_decisions = int(np.sum(action_counts))

        if n_decisions <= 0:
            n_decisions = 1

        metrics["invalid_action_rate"] = (
            float(base.get("invalid_action_count", 0)) / n_decisions * 100.0
        )

        return metrics