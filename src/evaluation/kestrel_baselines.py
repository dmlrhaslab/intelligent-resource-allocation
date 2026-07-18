"""
Baseline scheduling policies for Kestrel HPC environments
=======================================================================
Shared module for both Kestrel evaluation scripts:

  - "simple"  baselines -> KestrelHPCEnv        (script 23, Discrete(6):
                            5 pools + defer, full-slot only)
  - "coalloc" baselines -> KestrelHPCEnvCoalloc  (script 25, Discrete(11):
                            5 pools x {full, half} + defer)

Both environments share the same 5-pool physical layout (standard, bigmem,
gpu_384, gpu_768, gpu_1536), so the pool-ordering tables and the shared
runner/latency utilities below are common to both families. The action
encodings differ (plain pool index vs pool+slot pair), so the per-family
functions are kept separate rather than unified behind one signature.

Baselines (simple / KestrelHPCEnv):
  evaluate_fcfs_firstfit  - first eligible pool (standard->bigmem->gpu tiers)
  evaluate_memory_fit_best- pool with minimum normalised memory waste
  evaluate_worst_fit      - most-capable eligible pool (lower bound)
  evaluate_random         - random valid action (absolute lower bound)

Baselines (coalloc / KestrelHPCEnvCoalloc):
  evaluate_fcfs_firstfit_coalloc  - first eligible pool, always full slot
  evaluate_memory_fit_best_coalloc - min normalised memory waste, full slot
  evaluate_worst_fit_coalloc      - most-capable eligible pool, full slot
  evaluate_random_coalloc         - random valid action (incl. half/defer)
  evaluate_greedy_coalloc         - prefers half slot on a mixed node first,
                                     then half on a fresh node, then FirstFit
"""

import time
import numpy as np
from typing import Dict, Optional

from src.envs.kestrel_env import (
    KestrelHPCEnv,
    POOL_NAMES as SIMPLE_POOL_NAMES,
    POOL_SPECS as SIMPLE_POOL_SPECS,
    POOL_TO_ACTION,
    N_ACTIONS as SIMPLE_N_ACTIONS,
)
from src.envs.kestrel_env_coalloc import (
    KestrelHPCEnvCoalloc,
    POOL_NAMES as COALLOC_POOL_NAMES,
    POOL_SPECS as COALLOC_POOL_SPECS,
    POOL_TO_FULL_ACTION,
    POOL_TO_HALF_ACTION,
    ACTION_TO_POOL_SLOT,
    N_ACTIONS as COALLOC_N_ACTIONS,
    DEFER_ACTION,
)

# Pool order, cheapest/smallest first - used by FirstFit in both families.
# Same physical pools in both envs (standard, bigmem, gpu_384, gpu_768, gpu_1536).
FIRSTFIT_ORDER = ["standard", "bigmem", "gpu_384", "gpu_768", "gpu_1536"]

# Pool order, most-capable first - used by WorstFit in both families.
WORSTFIT_ORDER = ["gpu_1536", "gpu_768", "gpu_384", "bigmem", "standard"]


# -- Shared utilities -----------------------------------------------------------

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


def _run_episode(env, policy_fn) -> Dict:
    """
    Generic episode runner shared by both families.
    policy_fn(env, obs) -> int action

    Captures per-step decision latency automatically (used to be missing
    entirely from the coalloc script 25 - now both families get it for free).
    """
    obs, _ = env.reset()
    done   = False
    decision_times = []

    while not done:
        t0 = time.perf_counter()
        action = policy_fn(env, obs)
        t1 = time.perf_counter()
        decision_times.append(t1 - t0)

        obs, _, done, _, _ = env.step(action)

    metrics = env.get_metrics()
    metrics["steps"] = len(decision_times)
    metrics.update(_compute_latency_metrics(decision_times))
    return metrics


def _memoryfit_action(mask: np.ndarray, job: Dict, pool_names, pool_specs,
                       pool_to_action: Dict[str, int]) -> Optional[int]:
    """
    Pool where memory waste is minimised, normalised by pool capacity
    """
    mem_req_gb = job["mem_req_mb"] / 1024.0
    nodes      = max(job["nodes_req"], 1)

    best_action, best_waste = None, float("inf")
    for pool in pool_names:
        action = pool_to_action[pool]
        if mask[action] == 0:
            continue
        pool_mem_total = pool_specs[pool]["mem_gb"] * nodes
        waste = (pool_mem_total - mem_req_gb) / max(pool_mem_total, 1.0)
        if waste < best_waste:
            best_waste  = waste
            best_action = action
    return best_action


# ===============================================================================
# SIMPLE family - KestrelHPCEnv, Discrete(6): 5 pools + defer
# ===============================================================================

def _pick_pool_action_simple(mask: np.ndarray, pool_order: list) -> Optional[int]:
    """First eligible pool in a named order. Never selects defer directly -
    defer (index 5) is only reached via the _safe_action fallback below."""
    for pool in pool_order:
        action = POOL_TO_ACTION[pool]
        if mask[action] > 0:
            return action
    return None


def _safe_action_simple(action: Optional[int], obs: Dict) -> int:
    """Fall back to the first valid action from the mask (may be defer)
    if action is None or ineligible."""
    mask = obs.get("action_mask", np.ones(SIMPLE_N_ACTIONS))
    if action is not None and mask[action] > 0:
        return action
    valid = [i for i, m in enumerate(mask) if m > 0]
    return valid[0] if valid else 0


def evaluate_fcfs_firstfit(env: KestrelHPCEnv) -> Dict:
    """FCFS + FirstFit: first eligible pool, standard->bigmem->gpu tiers.
    Represents SLURM default behaviour - primary baseline."""
    def policy(env, obs):
        action = _pick_pool_action_simple(obs["action_mask"], FIRSTFIT_ORDER)
        return _safe_action_simple(action, obs)
    return _run_episode(env, policy)


def evaluate_memory_fit_best(env: KestrelHPCEnv) -> Dict:
    """Pool with minimum normalised memory waste. Informed upper bound."""
    def policy(env, obs):
        job = env._job_to_schedule
        if job is None:
            return _safe_action_simple(None, obs)
        action = _memoryfit_action(obs["action_mask"], job,
                                    SIMPLE_POOL_NAMES, SIMPLE_POOL_SPECS,
                                    POOL_TO_ACTION)
        return _safe_action_simple(action, obs)
    return _run_episode(env, policy)


def evaluate_worst_fit(env: KestrelHPCEnv) -> Dict:
    """Most-capable eligible pool (worst-fit). Lower bound - maximises waste.

    Fixed vs the original inline version: walks WORSTFIT_ORDER by pool name
    instead of reversed(range(N_ACTIONS)), which used to hit ACTION_DEFER
    (index 5) before any real pool whenever defer was eligible."""
    def policy(env, obs):
        action = _pick_pool_action_simple(obs["action_mask"], WORSTFIT_ORDER)
        return _safe_action_simple(action, obs)
    return _run_episode(env, policy)


def evaluate_random(env: KestrelHPCEnv, seed: int = 42) -> Dict:
    """Random valid action (may include defer). Absolute lower bound."""
    rng = np.random.default_rng(seed)

    def policy(env, obs):
        mask  = obs.get("action_mask", np.ones(SIMPLE_N_ACTIONS))
        valid = [i for i, m in enumerate(mask) if m > 0]
        return int(rng.choice(valid)) if valid else 0

    return _run_episode(env, policy)


def _alignment_action(env, mask: np.ndarray, job: Dict,
                       pool_names, pool_specs, pool_to_action) -> Optional[int]:
    """Tetris-style alignment (Grandl et al., SIGCOMM'14), 5-pool Kestrel."""
    nodes_req  = max(job["nodes_req"], 1)
    mem_req_gb = job["mem_req_mb"] / 1024.0
    gpus_req   = job["gpus_req"]

    best_action, best_score = None, -1.0
    for pool in pool_names:
        action = pool_to_action[pool]
        if mask[action] == 0:
            continue

        spec = pool_specs[pool]
        cap_nodes = spec["nodes"]
        cap_mem   = spec["mem_gb"] * spec["nodes"]
        cap_gpus  = spec["gpus"]  * spec["nodes"]

        free_nodes = env.pool_free_nodes[pool]
        free_mem   = spec["mem_gb"] * free_nodes
        free_gpus  = spec["gpus"]  * free_nodes

        score = 0.0
        if cap_nodes > 0:
            score += (nodes_req / cap_nodes) * (free_nodes / cap_nodes)
        if cap_mem > 0:
            score += (mem_req_gb / cap_mem) * (free_mem / cap_mem)
        if cap_gpus > 0:
            score += (gpus_req / cap_gpus) * (free_gpus / cap_gpus)

        if score > best_score:
            best_score, best_action = score, action

    return best_action 

def evaluate_alignment(env) -> Dict:
    """FCFS + Tetris-style multi-resource alignment (5-pool Kestrel)."""
    def policy(env, obs):
        job = env._job_to_schedule
        if job is None:
            return 0
        return _safe_action_simple(
            _alignment_action(env, obs["action_mask"], job,
                               SIMPLE_POOL_NAMES, SIMPLE_POOL_SPECS, POOL_TO_ACTION),
            obs)
    return _run_episode(env, policy)  

# ===============================================================================
# COALLOC family - KestrelHPCEnvCoalloc, Discrete(11):
#                   5 pools x {full, half} + defer
# ===============================================================================

def _pick_full_action(mask: np.ndarray, pool_order: list) -> int:
    """First eligible pool in a named order, always full slot."""
    for pool in pool_order:
        a = POOL_TO_FULL_ACTION[pool]
        if mask[a] > 0:
            return a
    # Fallback: any valid non-defer action
    for i in range(DEFER_ACTION):
        if mask[i] > 0:
            return i
    return int(np.argmax(mask))


def _coalloc_action_counts() -> Dict[int, int]:
    return {i: 0 for i in range(COALLOC_N_ACTIONS)}


def evaluate_fcfs_firstfit_coalloc(env: KestrelHPCEnvCoalloc) -> Dict:
    """FCFS + FirstFit: first eligible pool, always full slot."""
    action_counts = _coalloc_action_counts()

    def policy(env, obs):
        action = _pick_full_action(obs["action_mask"], FIRSTFIT_ORDER)
        action_counts[action] += 1
        return action

    metrics = _run_episode(env, policy)
    metrics["invalid_action_count"] = 0
    metrics["invalid_action_rate"]  = 0.0
    metrics["half_slot_rate"]       = 0.0
    metrics["colocation_rate"]      = 0.0
    metrics["action_counts"]        = action_counts
    return metrics


def evaluate_memory_fit_best_coalloc(env: KestrelHPCEnvCoalloc) -> Dict:
    """Full-slot pool with minimum normalised memory waste."""
    action_counts = _coalloc_action_counts()

    def policy(env, obs):
        mask = obs["action_mask"]
        job  = env._job_to_schedule
        action = None
        if job is not None:
            action = _memoryfit_action(mask, job, FIRSTFIT_ORDER,
                                        COALLOC_POOL_SPECS, POOL_TO_FULL_ACTION)
        if action is None:
            action = _pick_full_action(mask, FIRSTFIT_ORDER)
        action_counts[action] += 1
        return action

    metrics = _run_episode(env, policy)
    metrics["invalid_action_count"] = 0
    metrics["invalid_action_rate"]  = 0.0
    metrics["half_slot_rate"]       = 0.0
    metrics["colocation_rate"]      = 0.0
    metrics["action_counts"]        = action_counts
    return metrics


def evaluate_worst_fit_coalloc(env: KestrelHPCEnvCoalloc) -> Dict:
    """Most-capable eligible pool, always full slot. Lower bound.

    (This one was already correct in script 25 - _pick_full_action already
    excluded defer explicitly. Kept here unchanged for parity with the
    simple family's naming.)"""
    action_counts = _coalloc_action_counts()

    def policy(env, obs):
        action = _pick_full_action(obs["action_mask"], WORSTFIT_ORDER)
        action_counts[action] += 1
        return action

    metrics = _run_episode(env, policy)
    metrics["invalid_action_count"] = 0
    metrics["invalid_action_rate"]  = 0.0
    metrics["half_slot_rate"]       = 0.0
    metrics["colocation_rate"]      = 0.0
    metrics["action_counts"]        = action_counts
    return metrics


def evaluate_random_coalloc(env: KestrelHPCEnvCoalloc, seed: int = 42) -> Dict:
    """Random valid action, including half-slot and defer."""
    rng = np.random.default_rng(seed)
    action_counts = _coalloc_action_counts()

    def policy(env, obs):
        mask   = obs["action_mask"]
        valid  = [i for i in range(COALLOC_N_ACTIONS) if mask[i] > 0]
        action = int(rng.choice(valid)) if valid else 0
        action_counts[action] += 1
        return action

    metrics = _run_episode(env, policy)
    metrics["invalid_action_count"] = 0
    metrics["invalid_action_rate"]  = 0.0
    metrics["half_slot_rate"]       = 0.0
    metrics["colocation_rate"]      = 0.0
    metrics["action_counts"]        = action_counts
    return metrics


def evaluate_greedy_coalloc(env: KestrelHPCEnvCoalloc) -> Dict:
    """
    Prefers half-slot when a mixed node already exists in the eligible pool
    (fills the pair immediately, generating the colocation bonus). Falls
    back to half-slot on a fresh node, then to FirstFit full-slot.

    Co-allocation-aware heuristic - directly comparable to the learned
    PPO policy's half-slot decisions.
    """
    action_counts = _coalloc_action_counts()
    counters = {"half": 0, "coloc": 0}

    def policy(env, obs):
        mask   = obs["action_mask"]
        action = None

        # 1. Prefer half-slot on a mixed node (co-location bonus target)
        for pool in FIRSTFIT_ORDER:
            half_a = POOL_TO_HALF_ACTION.get(pool)
            if half_a is None or mask[half_a] == 0:
                continue
            if env.pool_nodes_mixed.get(pool, 0) > 0:
                action = half_a
                counters["coloc"] += 1
                break

        # 2. Half-slot on a fresh node (intra-node packing)
        if action is None:
            for pool in FIRSTFIT_ORDER:
                half_a = POOL_TO_HALF_ACTION.get(pool)
                if half_a is not None and mask[half_a] > 0:
                    action = half_a
                    break

        # 3. Full-slot first-fit
        if action is None:
            action = _pick_full_action(mask, FIRSTFIT_ORDER)

        # 4. Any valid action (defensive)
        if action is None or mask[action] == 0:
            valid  = np.where(mask > 0)[0]
            action = int(valid[0]) if len(valid) > 0 else 0

        _, slot = ACTION_TO_POOL_SLOT.get(action, ("standard", "full"))
        if slot == "half":
            counters["half"] += 1

        action_counts[action] += 1
        return action

    metrics = _run_episode(env, policy)
    steps   = metrics["steps"]
    metrics["half_slot_rate"]       = counters["half"]  / max(steps, 1)
    metrics["colocation_rate"]      = counters["coloc"] / max(counters["half"], 1)
    metrics["invalid_action_count"] = 0
    metrics["invalid_action_rate"]  = 0.0
    metrics["action_counts"]        = action_counts
    return metrics

def _best_alignment_pool(env, mask, job) -> Optional[str]:
    nodes_req  = max(job["nodes_req"], 1)
    mem_req_gb = job["mem_req_mb"] / 1024.0
    gpus_req   = job["gpus_req"]

    best_pool, best_score = None, -1.0
    for pool in COALLOC_POOL_NAMES:
        full_action = POOL_TO_FULL_ACTION[pool]
        if mask[full_action] == 0:
            continue

        spec = COALLOC_POOL_SPECS[pool]
        cap_nodes = spec["nodes"]
        cap_mem   = spec["mem_gb"] * spec["nodes"]
        cap_gpus  = spec["gpus"]  * spec["nodes"]

        # só nós TOTALMENTE livres contam para uma alocação full
        free_nodes = env.pool_nodes_full_free[pool]
        free_mem   = spec["mem_gb"] * free_nodes
        free_gpus  = spec["gpus"]  * free_nodes

        score = 0.0
        if cap_nodes > 0:
            score += (nodes_req / cap_nodes) * (free_nodes / cap_nodes)
        if cap_mem > 0:
            score += (mem_req_gb / cap_mem) * (free_mem / cap_mem)
        if cap_gpus > 0:
            score += (gpus_req / cap_gpus) * (free_gpus / cap_gpus)

        if score > best_score:
            best_score, best_pool = score, pool
    return best_pool


def evaluate_alignment_coalloc(env) -> Dict:
    """FCFS + alignment by pool (full-slot only)."""
    def policy(env, obs):
        job = env._job_to_schedule
        if job is None:
            return DEFER_ACTION
        mask = obs["action_mask"]
        pool = _best_alignment_pool(env, mask, job)
        if pool is None:
            return DEFER_ACTION
        action = POOL_TO_FULL_ACTION[pool]
        return action if mask[action] > 0 else DEFER_ACTION
    return _run_episode(env, policy)

# -- Convenience registries ------------------------------------------------------

SIMPLE_BASELINES = {
    "FCFS+FirstFit": evaluate_fcfs_firstfit,
    "MemoryFitBest": evaluate_memory_fit_best,
    "WorstFit":      evaluate_worst_fit,
    "Random":        evaluate_random,
    "Tetris":     evaluate_alignment,
}

COALLOC_BASELINES = {
    "FCFS+FirstFit": evaluate_fcfs_firstfit_coalloc,
    "MemoryFitBest": evaluate_memory_fit_best_coalloc,
    "WorstFit":      evaluate_worst_fit_coalloc,
    "Random":        evaluate_random_coalloc,
    "GreedyCoalloc": evaluate_greedy_coalloc,
    "Tetris based Heuristic":     evaluate_alignment_coalloc,
}