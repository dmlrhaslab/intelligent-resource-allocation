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
    HALF_GPUS,
    POOL_SCARCITY_WEIGHT,
    GPU_MISUSE_PENALTY,
    GPU_POOL_NAMES,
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

    Also counts real co-allocations from info["filled_existing_mixed"], so the
    metric reflects what the allocator did rather than what the policy
    intended.
    """
    obs, _ = env.reset()
    done   = False
    decision_times = []
    n_coloc = 0

    while not done:
        t0 = time.perf_counter()
        action = policy_fn(env, obs)
        t1 = time.perf_counter()
        decision_times.append(t1 - t0)

        obs, _, done, _, info = env.step(action)
        if info.get("filled_existing_mixed"):
            n_coloc += 1

    metrics = env.get_metrics()
    metrics["steps"]       = len(decision_times)
    metrics["coloc_count"] = n_coloc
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


def _loadbalance_action(env, mask: np.ndarray, job: Dict,
                        pool_names, pool_specs, pool_to_action) -> Optional[int]:
    """
    Spread load across pools, weighted by how well the job fills a node.

    Deliberately not called Tetris. In a homogeneous-node pool model the
    Tetris alignment score degenerates: a pool's free-resource vector is
    always a scalar multiple of the node spec, so the dot product factorises
    to (free_nodes / cap_nodes^2) * f(demand) and merely ranks pools by
    emptiness - with a 1/cap_nodes^2 term that overwhelmingly favours the
    smallest pool.

    Here demand is normalised per node rather than per pool, and availability
    is the pool's free fraction, so the score reads as "prefer the emptier
    pool among those the job fills well".
    """
    nodes_req     = max(job["nodes_req"], 1)
    mem_per_node  = (job["mem_req_mb"] / 1024.0) / nodes_req
    gpus_per_node = job["gpus_req"] / nodes_req

    # Do not drain GPU pools with CPU work just because they sit emptier.
    cpu_pool_open = any(
        mask[pool_to_action[p]] > 0
        for p in pool_names if pool_specs[p]["gpus"] == 0
    )

    best_action, best_score = None, -1.0
    for pool in pool_names:
        action = pool_to_action[pool]
        if mask[action] == 0:
            continue
        spec = pool_specs[pool]
        if job["gpus_req"] == 0 and spec["gpus"] > 0 and cpu_pool_open:
            continue

        avail = env.pool_free_nodes[pool] / max(spec["nodes"], 1)
        fill  = 1.0
        if spec["mem_gb"] > 0:
            fill += mem_per_node / spec["mem_gb"]
        if spec["gpus"] > 0:
            fill += gpus_per_node / spec["gpus"]

        score = avail * fill
        if score > best_score:
            best_score, best_action = score, action

    return best_action

def evaluate_loadbalance(env) -> Dict:
    """FCFS + pool-level load balancing (5-pool Kestrel, full-slot only)."""
    def policy(env, obs):
        job = env._job_to_schedule
        if job is None:
            return _safe_action_simple(None, obs)
        return _safe_action_simple(
            _loadbalance_action(env, obs["action_mask"], job, SIMPLE_POOL_NAMES, SIMPLE_POOL_SPECS, POOL_TO_ACTION), obs)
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
    return _run_episode(env, policy)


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
    return _run_episode(env, policy)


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
    return _run_episode(env, policy)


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
    return _run_episode(env, policy)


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
    return metrics

def evaluate_bestfit_coalloc(env: KestrelHPCEnvCoalloc) -> Dict:
    """
    Greedy one-step minimiser of the environment's own placement-dependent
    cost terms (memory waste, GPU waste, pool scarcity, GPU misuse),
    evaluated over all (pool, slot) pairs.

    This is the correct null hypothesis for the learned policy: PPO's only
    structural advantage over it is multi-step lookahead, so any improvement
    it shows is attributable to anticipation rather than to better
    instantaneous fitting.
    """
    gamma = getattr(env, "gamma", 0.45)
    def policy(env, obs):
        mask, job = obs["action_mask"], env._job_to_schedule
        if job is None:
            return _pick_full_action(mask, FIRSTFIT_ORDER)

        mem_req_gb = job["mem_req_mb"] / 1024.0
        gpus_req   = job["gpus_req"]
        nodes      = max(job["nodes_req"], 1)
        best_action, best_waste = None, float("inf")

        for a, (pool, slot) in ACTION_TO_POOL_SLOT.items():
            if mask[a] == 0:
                continue
            spec = COALLOC_POOL_SPECS[pool]
            if slot == "full":
                alloc_mem  = spec["mem_gb"] * nodes
                alloc_gpus = spec["gpus"] * nodes
            else:
                alloc_mem  = spec["mem_gb"] * 0.5
                alloc_gpus = HALF_GPUS[pool]

            waste_mem  = (alloc_mem - mem_req_gb) / max(alloc_mem, 1.0)
            waste_gpu  = ((alloc_gpus - gpus_req) / max(alloc_gpus, 1.0)
                          if gpus_req > 0 and alloc_gpus > 0 else 0.0)

            occupancy  = 1.0 - (env._free_nodes(pool) / spec["nodes"])
            misuse     = (GPU_MISUSE_PENALTY
                          if gpus_req == 0 and pool in GPU_POOL_NAMES else 0.0)

            cost = (gamma * (waste_mem + waste_gpu)
                    + POOL_SCARCITY_WEIGHT[pool] * occupancy
                    + misuse)

            if cost < best_waste:
                best_waste, best_action = cost, a

        return best_action if best_action is not None else _pick_full_action(mask, FIRSTFIT_ORDER)

    return _run_episode(env, policy)

def evaluate_conservative_coalloc(env: KestrelHPCEnvCoalloc) -> Dict:
    """
    Co-allocate only when it is free: take a half slot exclusively when the
    pool already has a node with an idle socket, otherwise allocate a whole
    node. Contrast to GreedyCoalloc, which opens a clean node to co-allocate.
    Isolates the central trade-off: is aggressive co-allocation worth the
    whole-node supply it consumes?

    Expected colocation_rate ~= 100%.
    """
    def policy(env, obs):
        mask = obs["action_mask"]
        for pool in FIRSTFIT_ORDER:
            half_a = POOL_TO_HALF_ACTION.get(pool)
            if (half_a is not None and mask[half_a] > 0
                    and env.pool_nodes_mixed.get(pool, 0) > 0):
                return half_a
        return _pick_full_action(mask, FIRSTFIT_ORDER)

    return _run_episode(env, policy)

def _target_residual(env, pool: str, slot: str, gpus_req: int):
    """
    Residual capacity of the node that _assign_job would actually use, as a
    fraction of node capacity: (cores, mem, gpus).

    Mirrors the allocator's best-fit rule exactly, which is what makes a
    genuine Tetris alignment score possible: the co-allocation env is the
    only one here where target machines have distinct residual *shapes*.
    """
    spec = COALLOC_POOL_SPECS[pool]
    if slot == "full":
        return 1.0, 1.0, 1.0                      # whole clean node

    open_nodes = env._open_half_slots[pool]
    node_id = None
    if open_nodes:
        if spec["gpus"] == 0 or gpus_req == 0:
            node_id = next(iter(open_nodes))
        else:
            for nid in open_nodes:
                if env._mixed_node_slots[nid]["gpu_used"] + gpus_req <= spec["gpus"]:
                    node_id = nid
                    break

    if node_id is None:
        return 1.0, 1.0, 1.0                      # allocator will open a clean node

    gpu_used = env._mixed_node_slots[node_id]["gpu_used"]
    gpu_free = (spec["gpus"] - gpu_used) / spec["gpus"] if spec["gpus"] else 0.0
    return 0.5, 0.5, gpu_free


def evaluate_tetris_coalloc(env: KestrelHPCEnvCoalloc) -> Dict:
    """
    Tetris-style alignment (Grandl et al., SIGCOMM'14) adapted to the
    co-allocation env: the dot product between the job's per-node demand
    vector and the residual capacity vector of the node the allocator will
    actually use. Both normalised by node capacity.
    """
    def policy(env, obs):
        mask, job = obs["action_mask"], env._job_to_schedule
        if job is None:
            return _pick_full_action(mask, FIRSTFIT_ORDER)

        nodes = max(job["nodes_req"], 1)
        best_action, best_score = None, -1.0

        for a, (pool, slot) in ACTION_TO_POOL_SLOT.items():
            if mask[a] == 0:
                continue
            spec = COALLOC_POOL_SPECS[pool]

            d_cores = (job["cores_req"] / nodes) / spec["cores_per_node"]
            d_mem   = ((job["mem_req_mb"] / 1024.0) / nodes) / spec["mem_gb"]
            d_gpus  = ((job["gpus_req"] / nodes) / spec["gpus"]) if spec["gpus"] else 0.0

            r_cores, r_mem, r_gpus = _target_residual(env, pool, slot, job["gpus_req"])
            score = d_cores * r_cores + d_mem * r_mem + d_gpus * r_gpus

            if score > best_score:
                best_score, best_action = score, a

        return best_action if best_action is not None else _pick_full_action(mask, FIRSTFIT_ORDER)

    return _run_episode(env, policy)

# -- Convenience registries ------------------------------------------------------

SIMPLE_BASELINES = {
    "FirstFit": evaluate_fcfs_firstfit,
    "MemoryFitBest": evaluate_memory_fit_best,
    "WorstFit":      evaluate_worst_fit,
    "Random":        evaluate_random,
    "LoadBalance":   evaluate_loadbalance,
}

COALLOC_BASELINES = {
    "FirstFit": evaluate_fcfs_firstfit_coalloc,
    #"MemoryFitBest": evaluate_memory_fit_best_coalloc,
    #"WorstFit":      evaluate_worst_fit_coalloc,
    "BestFitCoalloc": evaluate_bestfit_coalloc,
    "ConservativeCoalloc": evaluate_conservative_coalloc,
    "GreedyCoalloc": evaluate_greedy_coalloc,
    "Random":        evaluate_random_coalloc,
    "Tetris":        evaluate_tetris_coalloc,
}