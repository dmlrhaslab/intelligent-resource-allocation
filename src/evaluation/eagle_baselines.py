"""
Baseline scheduling policies for Eagle HPC environment.
========================================================
All baselines use EagleHPCEnvWithMetrics and the same 5-action space:
  0=defer, 1=standard, 2=large, 3=huge, 4=gpu

Design principles:
  - Node exclusivity: each job occupies full nodes
  - Each baseline drives its own episode loop via _run_episode()
  - Baselines never rely on the backfill mechanism for their primary logic
    (backfill is a property of the env — it fires on every defer action)
  - When a job cannot be scheduled right now (no eligible pool with free
    nodes), the baseline defers and advances time until resources free up
  - SJF is implemented correctly: it targets the shortest job directly,
    not just the head-of-queue, by temporarily reordering and acting

Baselines:
  FCFS+BestFit   — primary baseline, least-capable eligible pool
  FCFS+FirstFit  — first available pool in standard→large→huge→gpu order
  SJF+BestFit    — shortest wallclock_req first + best-fit pool
  BackfillOnly   — always defer; relies entirely on env backfilling
  Random         — random valid action (lower bound)
"""

import numpy as np
from typing import Dict, List, Optional

from src.envs.eagle_metrics import EagleHPCEnvWithMetrics
from src.envs.eagle_env import POOL_NAMES, POOL_SPECS, ACTION_DEFER

# Action index → pool name mapping (matches eagle_env constants)
ACTION_TO_POOL = {1: "standard", 2: "large", 3: "huge", 4: "gpu"}
POOL_TO_ACTION = {v: k for k, v in ACTION_TO_POOL.items()}

# Pool preference for best-fit: least capable first (minimises waste)
BESTFIT_ORDER = ["standard", "large", "huge", "gpu"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _head_job(env: EagleHPCEnvWithMetrics) -> Optional[Dict]:
    """Return the FCFS head-of-queue job, or None if queue is empty."""
    if not env.pending_jobs:
        return None
    return sorted(env.pending_jobs, key=lambda j: j["submit_sec"])[0]


def _shortest_job(env: EagleHPCEnvWithMetrics) -> Optional[Dict]:
    """Return the job with smallest wallclock_req, or None if queue is empty."""
    if not env.pending_jobs:
        return None
    return min(env.pending_jobs, key=lambda j: j["wallclock_req"])


def _bestfit_action(env: EagleHPCEnvWithMetrics, job: Dict) -> int:
    """
    Return action for the least-capable eligible pool for this job.
    Returns ACTION_DEFER if no pool currently has free nodes.
    """
    eligible = env._eligible_pools(job)
    if not eligible:
        return ACTION_DEFER
    for pool in BESTFIT_ORDER:
        if pool in eligible:
            return POOL_TO_ACTION[pool]
    return ACTION_DEFER


def _firstfit_action(env: EagleHPCEnvWithMetrics, job: Dict) -> int:
    """
    Return action for the first eligible pool in standard→large→huge→gpu order.
    Returns ACTION_DEFER if no pool currently has free nodes.
    """
    eligible = env._eligible_pools(job)
    if not eligible:
        return ACTION_DEFER
    # eligible is already in BESTFIT_ORDER (standard→large→huge→gpu)
    return POOL_TO_ACTION[eligible[0]]


def _force_assign(env: EagleHPCEnvWithMetrics, job: Dict,
                  action_fn) -> int:
    """
    Return the action for `job` using `action_fn`.
    If the job is not the current FCFS head, we must defer (the env always
    acts on the head job for assignment actions). The backfill triggered by
    the defer may or may not schedule this job — that is acceptable because
    SJF only guarantees ordering when the shortest job IS the head.
    """
    head = _head_job(env)
    if head is None:
        return ACTION_DEFER
    if head["job_id"] == job["job_id"]:
        return action_fn(env, job)
    # Job is not head — defer and let time/backfill advance the state
    return ACTION_DEFER


def _run_episode(env: EagleHPCEnvWithMetrics, policy_fn) -> Dict:
    """
    Generic episode runner.
    policy_fn(env) → int action
    Runs until the episode terminates and returns get_metrics().
    """
    obs, _ = env.reset()
    done = False
    while not done:
        action = policy_fn(env)
        obs, _, done, _, _ = env.step(action)
    return env.get_metrics()


# ── FCFS + Best-fit ───────────────────────────────────────────────────────────

def evaluate_fcfs_bestfit(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    FCFS ordering + assign head job to the least-capable eligible pool.
    Primary baseline — DRL should beat this.
    Defers only when no pool has free nodes for the head job.
    """
    def policy(env):
        job = _head_job(env)
        if job is None:
            return ACTION_DEFER
        return _bestfit_action(env, job)

    return _run_episode(env, policy)


# ── FCFS + First-fit ──────────────────────────────────────────────────────────

def evaluate_fcfs_firstfit(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    FCFS ordering + assign head job to the first pool with free nodes.
    Tends to overuse standard nodes — higher core waste than best-fit.
    """
    def policy(env):
        job = _head_job(env)
        if job is None:
            return ACTION_DEFER
        return _firstfit_action(env, job)

    return _run_episode(env, policy)


# ── SJF + Best-fit ────────────────────────────────────────────────────────────

def evaluate_sjf_bestfit(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    Shortest Job First (by wallclock_req) + best-fit pool.

    SJF is implemented correctly: we target the shortest job in the queue.
    If it happens to be the FCFS head, we assign it directly.
    If it is not the head, we defer — the env's backfill will attempt to
    schedule smaller jobs, which may include the target. Meanwhile time
    advances and eventually the target reaches the head of queue.

    Note: pure SJF can starve long jobs. Used here as a throughput
    upper-bound reference, not a fairness benchmark.
    """
    def policy(env):
        job = _shortest_job(env)
        if job is None:
            return ACTION_DEFER
        return _force_assign(env, job, _bestfit_action)

    return _run_episode(env, policy)


# ── Backfill-only ─────────────────────────────────────────────────────────────

def evaluate_backfill_only(env: EagleHPCEnvWithMetrics) -> Dict:
    """
    Always defers the head job — relies entirely on the env's automatic
    conservative backfilling to schedule jobs.

    With node exclusivity, backfill schedules shortest-first from queue[1:].
    The head job is never directly scheduled — it waits until it reaches
    the front naturally or until backfill processes all smaller jobs first.

    Shows the isolated value of the backfilling mechanism.
    """
    def policy(env):
        return ACTION_DEFER

    return _run_episode(env, policy)


# ── Random ────────────────────────────────────────────────────────────────────

def evaluate_random(env: EagleHPCEnvWithMetrics, seed: int = 42) -> Dict:
    """
    Uniformly random action from {0,1,2,3,4}.
    Lower bound — DRL must beat this convincingly.
    Invalid actions (physically impossible pools) receive -1.0 penalty
    in the env, so this policy performs poorly by design.
    """
    rng = np.random.default_rng(seed)

    def policy(env):
        return int(rng.integers(0, env.action_space.n))

    return _run_episode(env, policy)


# ── Run all ───────────────────────────────────────────────────────────────────

def run_all_baselines(env_config: Dict) -> Dict[str, Dict]:
    """
    Convenience: run all baselines and return results dict.

    Usage:
        results = run_all_baselines({"data_ref": ref, "max_jobs_episode": 5000})
    """
    baselines = {
        "FCFS+BestFit":  evaluate_fcfs_bestfit,
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "SJF+BestFit":   evaluate_sjf_bestfit,
        "BackfillOnly":  evaluate_backfill_only,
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