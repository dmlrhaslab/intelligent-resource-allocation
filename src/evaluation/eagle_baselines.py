"""
Baseline scheduling policies for Eagle HPC environment
=======================================================================
Compatible with EagleHPCEnv (4-action space, no defer).

Key design:
  - The env presents exactly one job per step (already determined by
    FCFS + easy backfill). Baselines decide WHICH pool only.

Action space: Discrete(4) - for baselines
  0 = standard · 1 = large · 2 = huge · 3 = gpu

Baselines:
  FCFS+FirstFit  - first eligible pool (standard→large→huge→gpu)
                   Represents real SLURM default behaviour - O(1), no search.
  MemoryFitBest  - pool with minimum memory waste for this job.
                   Informed heuristic - upper bound for simple approaches.
  WorstFit       - most-capable eligible pool (worst-fit, lower bound)
  Random         - random valid action (absolute lower bound)
"""

import time
import numpy as np
from typing import Dict, Optional

from src.envs.eagle_metrics import EagleHPCEnvWithMetrics
from src.envs.eagle_env import (
    POOL_NAMES, POOL_SPECS,
    ACTION_STANDARD, ACTION_LARGE, ACTION_HUGE, ACTION_GPU,
    ACTION_TO_POOL, POOL_TO_ACTION,
)

# Worst-fit: most capable first
WORSTFIT_ORDER = ["gpu", "huge", "large", "standard"]


# ── Helpers ───────────────────────────────────────────────────────────────────
def _compute_latency_metrics(decision_times: list) -> Dict:
    if not decision_times:
        return {
            "total_inference_time_s": 0.0,
            "avg_inference_time_ms": 0.0,
            "p50_inference_time_ms": 0.0,
            "p95_inference_time_ms": 0.0,
            "p99_inference_time_ms": 0.0,
        }
    
    arr = np.array(decision_times) * 1000.0
    return {
        "total_inference_time_s": float(np.sum(arr) / 1000.0),
        "avg_inference_time_ms": float(np.mean(arr)),
        "p50_inference_time_ms": float(np.percentile(arr, 50)),
        "p95_inference_time_ms": float(np.percentile(arr, 95)),
        "p99_inference_time_ms": float(np.percentile(arr, 99)),
    }

def _firstfit_action(mask: np.ndarray,
                      pool_order=("standard", "large", "huge", "gpu")) -> Optional[int]:
    """First eligible pool in standard→large→huge→gpu order.
    Mimics SLURM default - picks the first node that fits, no optimisation."""
    for pool in pool_order:
        action = POOL_TO_ACTION[pool]
        if mask[action] > 0:
            return action
    return None


def _memoryfit_action(mask: np.ndarray, job: Dict) -> Optional[int]:
    """
    Pool where memory waste is minimised.
    Selects the eligible pool whose (mem_gb * nodes_req) is closest to
    mem_req_mb/1024 from above - tightest memory fit without under-allocation.
    """
    mem_req_gb = job["mem_req_mb"] / 1024.0
    nodes      = max(job["nodes_req"], 1)

    best_action, best_waste = None, float("inf")
    for pool in POOL_NAMES:
        action = POOL_TO_ACTION[pool]
        if mask[action] == 0:
            continue
        pool_mem_total = POOL_SPECS[pool]["mem_gb"] * nodes
        waste = (pool_mem_total - mem_req_gb) / max(pool_mem_total, 1.0)
        if waste < best_waste:
            best_waste  = waste
            best_action = action
    return best_action


def _worstfit_action(mask: np.ndarray) -> Optional[int]:
    """Most-capable eligible pool (worst-fit - wastes most resources)."""
    for pool in WORSTFIT_ORDER:
        action = POOL_TO_ACTION[pool]
        if mask[action] > 0:
            return action
    return None


def _safe_action(action: Optional[int], obs: Dict) -> int:
    """
    Fall back to first valid action from the mask if action is None
    or points to an ineligible pool. Defensive - should never trigger
    in practice because the env guarantees at least one eligible pool.
    """
    if action is not None:
        mask = obs.get("action_mask", np.ones(4))
        if mask[action] > 0:
            return action
    mask  = obs.get("action_mask", np.ones(4))
    valid = [i for i, m in enumerate(mask) if m > 0]
    return valid[0] if valid else 0


def _run_episode(env: EagleHPCEnvWithMetrics, policy_fn) -> Dict:
    """
    Generic episode runner.
    policy_fn(env, obs) → int action
    """
    obs, _ = env.reset()
    done   = False
    decision_times = []

    while not done:
        t0 = time.perf_counter()
        action             = policy_fn(env, obs)
        t1 = time.perf_counter()
        decision_times.append(t1 - t0)

        obs, _, done, _, _ = env.step(action)
    metrics = env.get_metrics()
    metrics["steps"] = len(decision_times)
    metrics.update(_compute_latency_metrics(decision_times))
    return metrics


# ── FCFS + First-fit ──────────────────────────────────────────────────────────

def evaluate_fcfs_firstfit(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    FCFS ordering (handled by env) + first eligible pool.

    Represents SLURM's default scheduling behaviour - assigns a job to
    the first pool that can accommodate it without any optimisation.
    This is the primary baseline that DRL must beat.
    """
    def policy(env, obs):
        if env._job_to_schedule is None:
            return 0
        return _safe_action(_firstfit_action(obs["action_mask"]), obs)
    return _run_episode(env, policy)


# ── Memory-Fit Best ───────────────────────────────────────────────────────────

def evaluate_memory_fit_best(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    For each job, choose the eligible pool that minimises memory waste -
    pool whose mem_gb * nodes_req is closest to mem_req without being less.

    This is an informed heuristic that directly targets the main source of
    waste in the Eagle workload (most jobs use far less memory than the pool
    provides). Serves as an upper bound for memory-unaware heuristics.
    """
    def policy(env, obs):
        job = env._job_to_schedule
        if job is None:
            return 0
        return _safe_action(_memoryfit_action(obs["action_mask"], job), obs)
    return _run_episode(env, policy)


# ── Worst-fit ─────────────────────────────────────────────────────────────────

def evaluate_backfill_only(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    Always assigns to the most-capable eligible pool (worst-fit).
    Wastes the most resources - shows the cost of poor pool selection.
    Lower bound for pool selection quality.
    """
    def policy(env, obs):
        if env._job_to_schedule is None:
            return 0
        return _safe_action(_worstfit_action(obs["action_mask"]), obs)
    return _run_episode(env, policy)


# ── Random ────────────────────────────────────────────────────────────────────

def evaluate_random(env: EagleHPCEnvWithMetrics, seed: int = 42) -> Dict:
    """
    Random valid action from action_mask.
    Absolute lower bound - DRL must beat this convincingly.
    Only picks from eligible pools (respects action mask).
    """
    rng = np.random.default_rng(seed)

    def policy(env, obs):
        mask  = obs.get("action_mask", np.ones(4))
        valid = [i for i, m in enumerate(mask) if m > 0]
        return int(rng.choice(valid))

    return _run_episode(env, policy)


# ── Run all ───────────────────────────────────────────────────────────────────

def run_all_baselines(env_config: Dict) -> Dict[str, Dict]:
    """
    Convenience: instantiate envs and run all baselines.

    Usage:
        results = run_all_baselines({"data_ref": ref, "max_jobs_episode": 20000})
    """
    baselines = {
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "MemoryFitBest": evaluate_memory_fit_best,
        "WorstFit":      evaluate_backfill_only,
        "Random":        evaluate_random,
    }
    results = {}
    for name, fn in baselines.items():
        print(f"  Running {name}...")
        env = EagleHPCEnvWithMetrics(env_config)
        results[name] = fn(env)
        m = results[name]
        print(f"    jobs={m['jobs_completed']} | "
              f"wait={m['avg_wait_time_h']:.2f}h | "
              f"core_waste={m['avg_core_waste_pct']:.1f}% | "
              f"fairness={m['jain_fairness_index']:.3f} | "
              f"invalids={m['invalid_action_count']}")
    return results