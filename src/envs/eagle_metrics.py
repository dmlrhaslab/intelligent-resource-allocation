"""
Eagle HPC Environment with detailed metrics tracking
=====================================================================
Compatible with EagleHPCEnv (bisect-sorted lists, _pfn/_pfc arrays).

Changes vs previous version:
  - _complete_jobs overrides the bisect-based correctly
    (pops from front of sorted list, updates _pfn/_pfc arrays)
  - step() override preserves internal state
  - ACTION_DEFER references (action space is now 5)
  - warmup_utilization: optionally pre-fills the cluster with synthetic
    running jobs so evaluation starts under realistic load conditions.
  - Added metrics: invalid_actions, throughput_jobs_per_hour,
    jain_fairness_index, wait_time_std, p95_wait_time_h.
"""

import bisect
import numpy as np
from typing import Dict, List, Optional
from src.envs.eagle_env import EagleHPCEnv, POOL_NAMES, POOL_SPECS, POOL_TO_ACTION


class EagleHPCEnvWithMetrics(EagleHPCEnv):
    """
    Wraps EagleHPCEnv with fine-grained metrics collection:
      - Per-job completion records (wait, turnaround, slowdown, waste)
      - Per-pool utilization snapshots over time
      - Resource utilization integral (area under utilization curve)
      - Invalid action tracking (actions attempted on ineligible pools)
      - Throughput (jobs/hour of simulation time)
      - Jain Fairness Index over wait times
      - Wait time standard deviation and 95th percentile
      - Optional warm-up: pre-fills the cluster to a target utilization
        before the first real scheduling decision, simulating a realistic
        steady-state load rather than an empty-cluster start.
    """

    def __init__(self, config: Optional[Dict] = None):
        config = config or {}
        # Warm-up parameters - consumed here, not passed to parent
        self._warmup_utilization = float(config.pop("warmup_utilization", 0.0))
        self._warmup_seed        = config.pop("warmup_seed", None)
        super().__init__(config)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)

        self.completed_jobs_history: List[Dict] = []
        self.utilization_snapshots:  List[Dict] = []
        self._last_snapshot_time = 0.0

        # Resource-time integral per pool (node·seconds used)
        self.pool_node_time: Dict[str, float] = {p: 0.0 for p in POOL_NAMES}

        # 5 actions: 0=standard, 1=large, 2=huge, 3=gpu, 4=defer
        self.action_counts = {i: 0 for i in range(5)}

        # Invalid action counter - actions attempted on ineligible pools
        self.invalid_action_count = 0

        # Per-job wait times for fairness/distribution metrics
        self._wait_times: List[float] = []

        # Inject synthetic warm-up load if requested
        if self._warmup_utilization > 0.0:
            self._inject_warmup_jobs(self._warmup_utilization)
            obs = self._get_obs()   # rebuild obs with warm-up cluster state

        return obs, info

    # ── Warm-up ───────────────────────────────────────────────────────────────

    def _inject_warmup_jobs(self, target_utilization: float):
        """
        Pre-fill the cluster with synthetic running jobs until total core
        utilization reaches approximately target_utilization.

        Synthetic jobs are drawn from the first 200 real jobs in the episode
        to ensure plausible resource footprints. Their remaining time is
        sampled uniformly between 30 minutes and 8 hours, representing a
        realistic mid-execution state.

        The warm-up does NOT affect metrics accumulators (total_wait_time,
        etc.) - synthetic jobs are excluded from all performance measurements.
        Only real jobs scheduled after reset() count toward metrics.
        """
        rng = np.random.default_rng(self._warmup_seed)

        total_cores    = self._total_cores
        target_used    = target_utilization * total_cores
        currently_used = total_cores - sum(self.pool_free_cores.values())

        # Sample pool order: try standard first (largest), then others
        pool_order = ["standard", "large", "huge", "gpu"]

        # Collect candidate job profiles from the first real episode jobs
        n_candidates = min(200, len(self._episode_indices))
        candidates   = []
        for idx in self._episode_indices[:n_candidates]:
            job = self._row_to_job(int(idx))
            if not self._is_permanently_infeasible(job):
                candidates.append(job)

        if not candidates:
            return

        attempts      = 0
        max_attempts  = 5000
        no_fit_streak = 0

        while currently_used < target_used and attempts < max_attempts:
            attempts += 1

            # Pick a random real job as template - prefer small jobs for packing
            template = candidates[int(rng.integers(0, len(candidates)))]

            # Find an eligible pool with enough free space
            mask     = self._eligible_pools_mask(template)
            eligible = [POOL_NAMES[i] for i in range(len(POOL_NAMES)) if mask[i]]
            if not eligible:
                no_fit_streak += 1
                if no_fit_streak > 200:
                    break   # cluster is genuinely full, stop trying
                continue
            no_fit_streak = 0

            # Prefer least-capable pool (best-fit) to spread load realistically
            pool = next((p for p in pool_order if p in eligible), eligible[0])
            spec = POOL_SPECS[pool]

            nodes_used     = template["nodes_req"]
            cores_consumed = nodes_used * spec["cores_per_node"]

            # Allow slight overshoot (5%) to get close to target
            if currently_used + cores_consumed > target_used * 1.05:
                # Try to find a smaller job that fits exactly
                small = [c for c in candidates
                         if c["nodes_req"] * spec["cores_per_node"]
                            <= (target_used - currently_used) * 1.1]
                if not small:
                    break   # nothing fits, stop
                template       = small[int(rng.integers(0, len(small)))]
                nodes_used     = template["nodes_req"]
                cores_consumed = nodes_used * spec["cores_per_node"]
                mask2          = self._eligible_pools_mask(template)
                eligible2      = [POOL_NAMES[i] for i in range(len(POOL_NAMES)) if mask2[i]]
                if not eligible2:
                    continue
                pool = next((p for p in pool_order if p in eligible2), eligible2[0])
                spec = POOL_SPECS[pool]

            # Remaining time: uniform between 30 min and 8 hours
            remaining = float(rng.uniform(1800.0, 28800.0))

            # Build synthetic running job (negative job_id = synthetic)
            synthetic_job = {
                **template,
                "job_id":     -(attempts),          # negative = synthetic
                "pool":       pool,
                "start_time": self.current_time - remaining,
                "remaining":  remaining,
                # Waste metrics: use actual allocation vs request
                "core_waste": (cores_consumed - template["cores_req"])
                               / max(cores_consumed, 1),
                "mem_waste":  max(0.0,
                               spec["mem_gb"] * nodes_used
                               - template["mem_req_mb"] / 1024.0)
                               / max(spec["mem_gb"] * nodes_used, 1.0),
                "gpu_waste":  0.0,
            }
            if spec["gpus"] > 0:
                allocated_gpus = nodes_used * spec["gpus"]
                synthetic_job["gpu_waste"] = (
                    (allocated_gpus - template["gpus_req"])
                    / max(allocated_gpus, 1)
                )

            # Deduct resources
            self.pool_free_nodes[pool] -= nodes_used
            self.pool_free_cores[pool] -= cores_consumed
            pi = self._pool_idx[pool]
            self._pfn[pi] -= nodes_used
            self._pfc[pi] -= cores_consumed
            if spec["gpus"] > 0:
                self.free_gpu_slots -= nodes_used * spec["gpus"]

            # Insert into running list sorted by remaining time
            pos = bisect.bisect_right(self._running_keys, remaining)
            self._running_keys.insert(pos, remaining)
            self.running_jobs.insert(pos, synthetic_job)

            currently_used += cores_consumed

        achieved = (total_cores - sum(self.pool_free_cores.values())) / total_cores
        n_synthetic = sum(1 for j in self.running_jobs if j["job_id"] < 0)
        print(f"  Warm-up: {n_synthetic} synthetic jobs injected "
              f"→ {achieved*100:.1f}% cluster utilization "
              f"(target: {target_utilization*100:.0f}%)")

    # ── Override _complete_jobs - skip metrics for synthetic jobs ─────────────

    def _complete_jobs(self) -> float:
        """
        Pop finished jobs from the front of the sorted running list.
        Synthetic warm-up jobs (job_id < 0) are released silently without
        contributing to metrics accumulators.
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
            if job["job_id"] < 0:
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

            # Collect per-job wait time for distribution metrics
            self._wait_times.append(wait_time)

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

    # ── Override step - capture utilization snapshots + invalid actions ───────

    def step(self, action: int):
        self.action_counts[action] = self.action_counts.get(action, 0) + 1

        # Track invalid actions before delegating to parent
        if self._job_to_schedule is not None:
            from src.envs.eagle_env import ACTION_TO_POOL

            # Only validate pool-selection actions
            if action in ACTION_TO_POOL:
                target_pool = ACTION_TO_POOL[action]

                mask = self._eligible_pools_mask(self._job_to_schedule)

                if not mask[self._pool_idx[target_pool]]:
                    self.invalid_action_count += 1

        dt = self.current_time - self._last_snapshot_time
        if dt > 0:
            for pool in POOL_NAMES:
                spec       = POOL_SPECS[pool]
                used_nodes = spec["nodes"] - self.pool_free_nodes[pool]
                self.pool_node_time[pool] += used_nodes * dt

            total_cores = self._total_cores
            used_cores  = total_cores - sum(self.pool_free_cores.values())
            self.utilization_snapshots.append({
                "time_days":   self.current_time / 86400.0,
                "utilization": used_cores / total_cores,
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
        n          = max(self.jobs_completed, 1)

        # ── Pool utilization ──────────────────────────────────────────────────
        pool_util = {}
        for pool, spec in POOL_SPECS.items():
            max_node_time = spec["nodes"] * total_time
            pool_util[f"util_{pool}"] = (
                self.pool_node_time[pool] / max(max_node_time, 1.0)
            )

        # ── Action distribution ───────────────────────────────────────────────
        total_actions = max(sum(self.action_counts.values()), 1)
        action_labels = {0: "standard", 1: "large", 2: "huge", 3: "gpu", 4: "defer"}
        action_dist   = {
            f"action_{action_labels[a]}": self.action_counts.get(a, 0) / total_actions
            for a in range(5)
        }

        # ── Invalid actions ───────────────────────────────────────────────────
        invalid_rate = self.invalid_action_count / max(total_actions, 1)

        # ── Throughput (jobs per simulated hour) ──────────────────────────────
        total_hours = total_time / 3600.0
        throughput_jobs_per_hour = self.jobs_completed / max(total_hours, 1.0)

        # ── Wait time distribution metrics ────────────────────────────────────
        if self._wait_times:
            wt_arr         = np.array(self._wait_times)
            wait_time_std  = float(np.std(wt_arr)) / 3600.0   # hours
            p95_wait_time  = float(np.percentile(wt_arr, 95)) / 3600.0  # hours

            # Jain Fairness Index: J = (Σx)² / (n · Σx²)
            # 1.0 = perfectly fair (all jobs wait the same), lower = unfair
            sum_x  = float(np.sum(wt_arr))
            sum_x2 = float(np.sum(wt_arr ** 2))
            jain_fairness = (sum_x ** 2) / (n * max(sum_x2, 1e-9))
        else:
            wait_time_std  = 0.0
            p95_wait_time  = 0.0
            jain_fairness  = 1.0

        return {
            **base,
            **pool_util,
            **action_dist,
            # ── New metrics ───────────────────────────────────────────────────
            "invalid_action_count":      self.invalid_action_count,
            "invalid_action_rate":       invalid_rate,
            "throughput_jobs_per_hour":  throughput_jobs_per_hour,
            "wait_time_std_h":           wait_time_std,
            "p95_wait_time_h":           p95_wait_time,
            "jain_fairness_index":       jain_fairness,
            # ── Time/detail ──────────────────────────────────────────────────
            "total_time_days":           total_time / 86400.0,
            "completed_jobs_details":    self.completed_jobs_history,
            "utilization_snapshots":     self.utilization_snapshots,
        }