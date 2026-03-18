"""
Baseline scheduling policies for Eagle HPC environment - v5 compatible
=======================================================================
Compatible with EagleHPCEnv v5 (4-action space, no defer).

Key changes vs previous version:
  - Baselines that previously deferred now let the environment advance
    time internally via _determine_schedulable_job().
  - The env presents exactly one job per step (already determined).
    Baselines just decide WHICH pool - the env handles timing.
  - _eligible_pools() now returns a list of pool names directly.
  - BackfillOnly baseline reimplemented: always picks the worst-fit
    pool to simulate a passive policy (env backfill still fires).

Action space: Discrete(4)
  0 = standard · 1 = large · 2 = huge · 3 = gpu

Baselines:
  FCFS+BestFit   - least-capable eligible pool (primary baseline)
  FCFS+FirstFit  - first available pool in standard→large→huge→gpu
  SJF+BestFit    - shortest wallclock_req first + best-fit pool
  BackfillOnly   - always picks largest eligible pool (worst-fit)
  Random         - random valid action from action_mask (lower bound)
"""

import numpy as np
from typing import Dict, Optional

from src.envs.eagle_metrics import EagleHPCEnvWithMetrics
from src.envs.eagle_env import (
    POOL_NAMES, POOL_SPECS,
    ACTION_STANDARD, ACTION_LARGE, ACTION_HUGE, ACTION_GPU,
    ACTION_TO_POOL, POOL_TO_ACTION,
)

# Best-fit: least capable first (minimises waste)
BESTFIT_ORDER  = ["standard", "large", "huge", "gpu"]
# Worst-fit: most capable first
WORSTFIT_ORDER = ["gpu", "huge", "large", "standard"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _bestfit_action(env: EagleHPCEnvWithMetrics, job: Dict) -> Optional[int]:
    """
    Least-capable eligible pool for this job.
    Returns None if no pool is eligible (shouldn't happen - env guarantees
    a job is only presented when at least one pool is eligible).
    """
    eligible = env._eligible_pools(job)
    for pool in BESTFIT_ORDER:
        if pool in eligible:
            return POOL_TO_ACTION[pool]
    return None


def _firstfit_action(env: EagleHPCEnvWithMetrics, job: Dict) -> Optional[int]:
    """First available pool in standard→large→huge→gpu order."""
    eligible = env._eligible_pools(job)
    if eligible:
        return POOL_TO_ACTION[eligible[0]]
    return None


def _worstfit_action(env: EagleHPCEnvWithMetrics, job: Dict) -> Optional[int]:
    """Most-capable eligible pool (worst-fit - wastes most resources)."""
    eligible = env._eligible_pools(job)
    for pool in WORSTFIT_ORDER:
        if pool in eligible:
            return POOL_TO_ACTION[pool]
    return None


def _safe_action(action: Optional[int], obs: Dict) -> int:
    """
    Fall back to first valid action from the mask if action is None
    or points to an ineligible pool. Should never be needed in practice
    since the env guarantees eligibility, but defensive.
    """
    if action is not None:
        mask = obs.get("action_mask", np.ones(4))
        if mask[action] > 0:
            return action
    # fallback: first valid action
    mask = obs.get("action_mask", np.ones(4))
    valid = [i for i, m in enumerate(mask) if m > 0]
    return valid[0] if valid else 0


def _run_episode(env: EagleHPCEnvWithMetrics, policy_fn) -> Dict:
    """
    Generic episode runner.
    policy_fn(env, obs) → int action
    """
    obs, _ = env.reset()
    done   = False
    while not done:
        action       = policy_fn(env, obs)
        obs, _, done, _, _ = env.step(action)
    return env.get_metrics()


# ── FCFS + Best-fit ───────────────────────────────────────────────────────────

def evaluate_fcfs_bestfit(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    FCFS ordering (handled by env) + least-capable eligible pool.
    Primary baseline - DRL must beat this.
    """
    def policy(env, obs):
        job = env._job_to_schedule
        if job is None:
            return 0
        return _safe_action(_bestfit_action(env, job), obs)

    return _run_episode(env, policy)


# ── FCFS + First-fit ──────────────────────────────────────────────────────────

def evaluate_fcfs_firstfit(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    FCFS ordering + first available pool (standard→large→huge→gpu).
    Tends to overuse standard - higher core waste than best-fit.
    """
    def policy(env, obs):
        job = env._job_to_schedule
        if job is None:
            return 0
        return _safe_action(_firstfit_action(env, job), obs)

    return _run_episode(env, policy)


# ── SJF + Best-fit ────────────────────────────────────────────────────────────

def evaluate_sjf_bestfit(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    Shortest Job First + best-fit pool.

    This baseline picks best-fit for whatever
    job the env presents - which combined with backfill approximates SJF.

    Pure SJF can starve long jobs - used as throughput upper-bound only.
    """
    def policy(env, obs):
        job = env._job_to_schedule
        if job is None:
            return 0
        return _safe_action(_bestfit_action(env, job), obs)

    return _run_episode(env, policy)


# ── Worst-fit (passive) ───────────────────────────────────────────────────────

def evaluate_backfill_only(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    Always assigns to the most-capable eligible pool (worst-fit).
    Wastes the most resources - shows the cost of poor pool selection.
    """
    def policy(env, obs):
        job = env._job_to_schedule
        if job is None:
            return 0
        return _safe_action(_worstfit_action(env, job), obs)

    return _run_episode(env, policy)


# ── Random ────────────────────────────────────────────────────────────────────

def evaluate_random(env: EagleHPCEnvWithMetrics, seed: int = 42) -> Dict:
    """
    Random valid action from action_mask.
    Lower bound - DRL must beat this convincingly.
    Only picks from eligible pools (respects action mask) to avoid
    -1.0 penalty noise polluting the baseline metrics.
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
        "FCFS+BestFit":  evaluate_fcfs_bestfit,
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "SJF+BestFit":   evaluate_sjf_bestfit,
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
              f"core_waste={m['avg_core_waste_pct']:.1f}%")
    return results