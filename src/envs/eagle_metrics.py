"""
Eagle HPC Environment with detailed metrics tracking 
=====================================================================
Compatible with EagleHPCEnv (bisect-sorted lists, _pfn/_pfc arrays).

Changes vs previous version:
  - _complete_jobs overrides the bisect-based correctly
    (pops from front of sorted list, updates _pfn/_pfc arrays)
  - step() override preserves internal state
  - Removed ACTION_DEFER references (action space is now 4, not 5)
  - action_counts uses 4 actions: 0=standard, 1=large, 2=huge, 3=gpu
"""

import numpy as np
from typing import Dict, List
from src.envs.eagle_env import EagleHPCEnv, POOL_NAMES, POOL_SPECS


class EagleHPCEnvWithMetrics(EagleHPCEnv):
    """
    Wraps EagleHPCEnv with fine-grained metrics collection:
      - Per-job completion records (wait, turnaround, slowdown, waste)
      - Per-pool utilisation snapshots over time
      - Resource utilisation integral (area under utilisation curve)
    """

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)

        self.completed_jobs_history: List[Dict] = []
        self.utilisation_snapshots:  List[Dict] = []
        self._last_snapshot_time = 0.0

        # Resource-time integral per pool (node·seconds used)
        self.pool_node_time: Dict[str, float] = {p: 0.0 for p in POOL_NAMES}

        # 4 actions: 0=standard, 1=large, 2=huge, 3=gpu
        self.action_counts = {i: 0 for i in range(4)}

        return obs, info

    # ── Override _complete_jobs — keeps v5 bisect list in sync ───────────────

    def _complete_jobs(self) -> float:
        """
        Pop finished jobs from the front of the sorted running list.
        Mirrors v5 logic exactly, adding per-job telemetry.
        """
        throughput_reward = 0.0

        while self.running_jobs and self._running_keys[0] <= 1e-6:
            job = self.running_jobs.pop(0)
            self._running_keys.pop(0)

            spec_r = POOL_SPECS[job["pool"]]

            # ── Release resources (mirrors v5) ─────────────────────────────
            self.pool_free_nodes[job["pool"]] += job["nodes_req"]
            self.pool_free_cores[job["pool"]] += job["nodes_req"] * spec_r["cores_per_node"]

            pi = self._pool_idx[job["pool"]]
            self._pfn[pi] += job["nodes_req"]
            self._pfc[pi] += job["nodes_req"] * spec_r["cores_per_node"]

            if spec_r["gpus"] > 0:
                self.free_gpu_slots += job["nodes_req"] * spec_r["gpus"]

            self.jobs_completed += 1

            # ── Aggregate metrics ──────────────────────────────────────────
            wait_time  = max(0.0, job["start_time"] - job["submit_sec"])
            turnaround = max(0.0, self.current_time - job["submit_sec"])
            slowdown   = turnaround / max(job["wallclock_req"], 1.0)

            self.total_wait_time  += wait_time
            self.total_turnaround += turnaround
            self.total_slowdown   += slowdown
            self.total_core_waste += job["core_waste"]
            self.total_mem_waste  += job["mem_waste"]
            self.total_gpu_waste  += job["gpu_waste"]

            # ── Per-job record ─────────────────────────────────────────────
            self.completed_jobs_history.append({
                "job_id":        job["job_id"],
                "pool":          job["pool"],
                "submit_sec":    job["submit_sec"],
                "start_time":    job["start_time"],
                "end_time":      self.current_time,
                "wait_time":     wait_time,
                "turnaround":    turnaround,
                "slowdown":      slowdown,
                "nodes_req":     job["nodes_req"],
                "cores_req":     job["cores_req"],
                "gpus_req":      job["gpus_req"],
                "mem_req_mb":    job["mem_req_mb"],
                "wallclock_req": job["wallclock_req"],
                "run_time":      job["run_time"],
                "core_waste":    job["core_waste"],
                "mem_waste":     job["mem_waste"],
                "gpu_waste":     job["gpu_waste"],
                "qos":           job["qos"],
            })

            throughput_reward += self.eps

        return throughput_reward

    # ── Override step - capture utilisation snapshots ────────────────────────

    def step(self, action: int):
        self.action_counts[action] = self.action_counts.get(action, 0) + 1

        # Snapshot utilisation before this step advances time
        dt = self.current_time - self._last_snapshot_time
        if dt > 0:
            for pool in POOL_NAMES:
                spec      = POOL_SPECS[pool]
                used_nodes = spec["nodes"] - self.pool_free_nodes[pool]
                self.pool_node_time[pool] += used_nodes * dt

            total_cores = self._total_cores
            used_cores  = total_cores - sum(self.pool_free_cores.values())
            self.utilisation_snapshots.append({
                "time_days":   self.current_time / 86400.0,
                "utilisation": used_cores / total_cores,
                "pending":     len(self.pending_jobs),
                "running":     len(self.running_jobs),
                **{f"free_{p}": self.pool_free_nodes[p] for p in POOL_NAMES},
            })

        self._last_snapshot_time = self.current_time
        return super().step(action)

    # ── Extended metrics ──────────────────────────────────────────────────────

    def get_metrics(self) -> Dict:
        base       = super().get_metrics()
        total_time = max(self.current_time, 1.0)

        pool_util = {}
        for pool, spec in POOL_SPECS.items():
            max_node_time      = spec["nodes"] * total_time
            pool_util[f"util_{pool}"] = (
                self.pool_node_time[pool] / max(max_node_time, 1.0)
            )

        total_actions = max(sum(self.action_counts.values()), 1)
        action_labels = {0: "standard", 1: "large", 2: "huge", 3: "gpu"}
        action_dist   = {
            f"action_{action_labels[a]}": self.action_counts.get(a, 0) / total_actions
            for a in range(4)
        }

        return {
            **base,
            **pool_util,
            **action_dist,
            "total_time_days":        total_time / 86400.0,
            "completed_jobs_details": self.completed_jobs_history,
            "utilisation_snapshots":  self.utilisation_snapshots,
        }