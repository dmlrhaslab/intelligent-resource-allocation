"""
Baseline scheduling policies for Eagle HPC environment.

All baselines use EagleHPCEnvWithMetrics and the same 5-action space:
  0=defer, 1=standard, 2=large, 3=huge, 4=gpu

The baselines handle FCFS ordering themselves and map to the correct
pool action based on job requirements and resource availability.
Backfilling is enabled in the environment for all baselines.
"""

from typing import Dict
from src.envs.eagle_metrics import EagleHPCEnvWithMetrics
from src.envs.eagle_env import POOL_NAMES, POOL_SPECS, ACTION_DEFER

# Action index → pool name
ACTION_TO_POOL = {1: "standard", 2: "large", 3: "huge", 4: "gpu"}
POOL_TO_ACTION = {v: k for k, v in ACTION_TO_POOL.items()}


def _best_pool_for_job(env: EagleHPCEnvWithMetrics, job: Dict) -> int:
    """
    Given a job, return the action for the most resource-efficient
    eligible pool (least capable pool that still satisfies requirements).
    Returns ACTION_DEFER if no pool is currently available.
    """
    eligible = env._eligible_pools(job)
    if not eligible:
        return ACTION_DEFER

    # Pool preference order: standard < large < huge < gpu (least wasteful first)
    preference = ["standard", "large", "huge", "gpu"]
    for pool in preference:
        if pool in eligible:
            return POOL_TO_ACTION[pool]

    return ACTION_DEFER


def _run_episode(env: EagleHPCEnvWithMetrics, policy_fn) -> Dict:
    """Generic episode runner given a policy function."""
    obs, _ = env.reset()
    done = False
    while not done:
        action = policy_fn(env)
        obs, _, done, _, _ = env.step(action)
    return env.get_metrics()


# ── FCFS + Best-fit pool ──────────────────────────────────────────────────────

def evaluate_fcfs_bestfit(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    FCFS ordering (enforced by env) + assign to least-capable eligible pool.
    This is the primary baseline to beat with DRL.
    """
    def policy(env):
        if not env.pending_jobs:
            return ACTION_DEFER
        head = sorted(env.pending_jobs, key=lambda j: j["submit_sec"])[0]
        return _best_pool_for_job(env, head)

    return _run_episode(env, policy)


# ── FCFS + First-fit pool ─────────────────────────────────────────────────────

def evaluate_fcfs_firstfit(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    FCFS + assign to first pool with available resources (standard → gpu order).
    Less efficient than best-fit — tends to overuse standard nodes.
    """
    def policy(env):
        if not env.pending_jobs:
            return ACTION_DEFER
        head = sorted(env.pending_jobs, key=lambda j: j["submit_sec"])[0]
        eligible = env._eligible_pools(head)
        if not eligible:
            return ACTION_DEFER
        return POOL_TO_ACTION[eligible[0]]

    return _run_episode(env, policy)


# ── SJF + Best-fit pool ───────────────────────────────────────────────────────

def evaluate_sjf_bestfit(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    Shortest Job First (by wallclock_req) + best-fit pool.
    Maximises throughput but may starve long jobs.
    Note: breaks FCFS ordering — useful as upper-bound throughput reference.
    """
    def policy(env):
        if not env.pending_jobs:
            return ACTION_DEFER
        # Override FCFS: pick shortest job
        shortest = min(env.pending_jobs, key=lambda j: j["wallclock_req"])
        # We cannot directly target a non-head job with the current action space.
        # SJF here means: if head-of-FCFS is also shortest, schedule it; else defer
        head = sorted(env.pending_jobs, key=lambda j: j["submit_sec"])[0]
        if head["job_id"] == shortest["job_id"]:
            return _best_pool_for_job(env, head)
        return ACTION_DEFER  # let backfilling handle it

    return _run_episode(env, policy)


# ── Backfill-only (always defer, rely entirely on backfilling) ────────────────

def evaluate_backfill_only(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    Always defers the head job and relies purely on automatic backfilling.
    Shows the value of the backfilling mechanism in isolation.
    """
    def policy(env):
        return ACTION_DEFER

    return _run_episode(env, policy)


# ── Random policy ─────────────────────────────────────────────────────────────

def evaluate_random(env: EagleHPCEnvWithMetrics, seed: int = 42) -> Dict:
    """
    Random action selection. Lower bound — DRL should easily beat this.
    """
    import numpy as np
    rng = np.random.default_rng(seed)

    def policy(env):
        return int(rng.integers(0, env.action_space.n))

    return _run_episode(env, policy)


# ── Run all baselines ─────────────────────────────────────────────────────────

def run_all_baselines(env_config: Dict) -> Dict[str, Dict]:
    """
    Convenience function: run all baselines and return results dict.

    Usage:
        results = run_all_baselines({"parquet_path": "eagle_cleaned.parquet"})
    """
    results = {}
    baselines = {
        "FCFS+BestFit":    evaluate_fcfs_bestfit,
        "FCFS+FirstFit":   evaluate_fcfs_firstfit,
        "SJF+BestFit":     evaluate_sjf_bestfit,
        "BackfillOnly":    evaluate_backfill_only,
        "Random":          evaluate_random,
    }

    for name, fn in baselines.items():
        print(f"Running baseline: {name}...")
        env = EagleHPCEnvWithMetrics(env_config)
        results[name] = fn(env)
        n = results[name]["jobs_completed"]
        wt = results[name]["avg_wait_time_h"]
        cw = results[name]["avg_core_waste_pct"]
        print(f"  jobs={n}, avg_wait={wt:.2f}h, core_waste={cw:.1f}%")

    return results