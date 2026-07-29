"""
Baseline scheduling policies for the Eagle HPC co-allocation environment
========================================================================
Compatible with EagleHPCEnvCoalloc.

Action space - Discrete(9)
  0 = standard/full   1 = standard/half
  2 = large/full      3 = large/half
  4 = huge/full       5 = huge/half
  6 = gpu/full        7 = gpu/half
  8 = defer           (never selected by these baselines)

Baselines:
  FirstFit            - first eligible pool, full slot. Slurm-like default and
                        the "no co-allocation" control.
  MemoryFitBest       - full-slot pool with minimum memory waste.
  WorstFit            - most-capable eligible pool, full slot (upper bound on
                        waste).
  BestFitCoalloc      - greedy one-step minimiser of the environment's own
                        placement cost over all (pool, slot) pairs.
  ConservativeCoalloc - half slot only when a mixed node already exists.
  GreedyCoalloc       - half slot whenever eligible, preferring a pool that
                        already has an idle socket.
  Tetris              - alignment against the residual shape of the node the
                        allocator will actually use.
  Random              - random valid full-slot action (lower bound).

Co-allocation metrics (half_slot_rate, colocation_rate) come from the
environment's get_metrics(), which counts what the allocator actually did.
They must never be overwritten here with policy intent.
"""

import time
import numpy as np
from typing import Dict, Optional

from src.envs.eagle_env_coalloc import (
    EagleHPCEnvCoalloc,
    POOL_SPECS,
    POOL_NAMES,
    ACTION_TO_POOL_SLOT,
    POOL_TO_FULL_ACTION,
    POOL_TO_HALF_ACTION,
    POOL_SCARCITY_WEIGHT,
    CORES_PER_SOCKET,
    DEFER_ACTION,
    N_ACTIONS,
)

# Cheapest / smallest pool first - used by FirstFit and as a fallback order.
FIRSTFIT_ORDER = ["standard", "large", "huge", "gpu"]

# Most-capable pool first - used by WorstFit.
WORSTFIT_ORDER = ["gpu", "huge", "large", "standard"]


# ── Shared utilities ──────────────────────────────────────────────────────────

def _compute_latency_metrics(decision_times: list) -> Dict:
    if not decision_times:
        return {
            "total_inference_time_s": 0.0,
            "avg_inference_time_ms":  0.0,
            "p50_inference_time_ms":  0.0,
            "p95_inference_time_ms":  0.0,
            "p99_inference_time_ms":  0.0,
        }
    arr = np.array(decision_times) * 1000.0
    return {
        "total_inference_time_s": float(np.sum(arr) / 1000.0),
        "avg_inference_time_ms":  float(np.mean(arr)),
        "p50_inference_time_ms":  float(np.percentile(arr, 50)),
        "p95_inference_time_ms":  float(np.percentile(arr, 95)),
        "p99_inference_time_ms":  float(np.percentile(arr, 99)),
    }


def _run_episode(env: EagleHPCEnvCoalloc, policy_fn) -> Dict:
    """
    Generic episode runner. policy_fn(env, obs) -> int action.

    Records per-decision latency and the action histogram, and counts real
    co-allocations from info["filled_existing_mixed"] so the metric reflects
    what the allocator did rather than what the policy intended.
    """
    obs, _ = env.reset()
    done = False
    decision_times = []
    action_counts = {i: 0 for i in range(N_ACTIONS)}
    n_coloc = 0

    while not done:
        t0 = time.perf_counter()
        action = policy_fn(env, obs)
        t1 = time.perf_counter()
        decision_times.append(t1 - t0)

        action_counts[action] += 1
        obs, _, done, _, info = env.step(action)
        if info.get("filled_existing_mixed"):
            n_coloc += 1

    metrics = env.get_metrics()
    metrics["steps"]                = len(decision_times)
    metrics["coloc_count"]          = n_coloc
    metrics["action_counts"]        = action_counts
    metrics["invalid_action_count"] = 0
    metrics["invalid_action_rate"]  = 0.0
    metrics.update(_compute_latency_metrics(decision_times))
    return metrics


def _pick_full_action(mask: np.ndarray, pool_order: list) -> int:
    """First eligible pool in a named order, always full slot. Never defer."""
    for pool in pool_order:
        a = POOL_TO_FULL_ACTION[pool]
        if mask[a] > 0:
            return a
    for i in range(DEFER_ACTION):          # any valid non-defer action
        if mask[i] > 0:
            return i
    return int(np.argmax(mask))


# ── FirstFit ──────────────────────────────────────────────────────────────────

def evaluate_fcfs_firstfit(env: EagleHPCEnvCoalloc) -> Dict:
    """FCFS + first eligible pool, always full slot.

    Represents Slurm's default behaviour and acts as the no-co-allocation
    control: this is the baseline the learned policy has to beat.
    """
    def policy(env, obs):
        return _pick_full_action(obs["action_mask"], FIRSTFIT_ORDER)
    return _run_episode(env, policy)


# ── MemoryFitBest ─────────────────────────────────────────────────────────────

def evaluate_memory_fit_best(env: EagleHPCEnvCoalloc) -> Dict:
    """Full-slot pool with minimum normalised memory waste."""
    def policy(env, obs):
        mask, job = obs["action_mask"], env._job_to_schedule
        if job is None:
            return _pick_full_action(mask, FIRSTFIT_ORDER)

        mem_req_gb = job["mem_req_mb"] / 1024.0
        nodes = max(job["nodes_req"], 1)
        best_action, best_waste = None, float("inf")

        for pool in FIRSTFIT_ORDER:
            a = POOL_TO_FULL_ACTION[pool]
            if mask[a] == 0:
                continue
            alloc_mem = POOL_SPECS[pool]["mem_gb"] * nodes
            waste = (alloc_mem - mem_req_gb) / max(alloc_mem, 1.0)
            if waste < best_waste:
                best_waste, best_action = waste, a

        return best_action if best_action is not None else _pick_full_action(mask, FIRSTFIT_ORDER)

    return _run_episode(env, policy)


# ── WorstFit ──────────────────────────────────────────────────────────────────

def evaluate_worstfit(env: EagleHPCEnvCoalloc) -> Dict:
    """Most-capable eligible pool, full slot. Upper bound on waste."""
    def policy(env, obs):
        return _pick_full_action(obs["action_mask"], WORSTFIT_ORDER)
    return _run_episode(env, policy)


# ── Random ────────────────────────────────────────────────────────────────────

def evaluate_random(env: EagleHPCEnvCoalloc, seed: int = 42) -> Dict:
    """Random valid full-slot action. Absolute lower bound."""
    rng = np.random.default_rng(seed)

    def policy(env, obs):
        mask = obs["action_mask"]
        eligible = [POOL_TO_FULL_ACTION[p] for p in FIRSTFIT_ORDER
                    if mask[POOL_TO_FULL_ACTION[p]] > 0]
        if not eligible:
            return _pick_full_action(mask, FIRSTFIT_ORDER)
        return int(rng.choice(eligible))

    return _run_episode(env, policy)


# ── BestFitCoalloc ────────────────────────────────────────────────────────────

def evaluate_bestfit_coalloc(env: EagleHPCEnvCoalloc) -> Dict:
    """
    Greedy one-step minimiser of the environment's own placement-dependent
    cost terms, evaluated over all (pool, slot) pairs:

        beta * core_waste + gamma * mem_waste + delta * gpu_waste
        + 0.15 * POOL_SCARCITY_WEIGHT[pool]

    The weights are read from the env and the scarcity term mirrors
    _best_eligible_action, so the project holds a single definition of "best
    placement". This is the correct null hypothesis for the learned policy:
    PPO's only structural advantage over it is multi-step lookahead, so any
    improvement is attributable to anticipation rather than to better
    instantaneous fitting.
    """
    beta  = getattr(env, "beta",  0.05)
    gamma = getattr(env, "gamma", 0.50)
    delta = getattr(env, "delta", 0.60)

    def policy(env, obs):
        mask, job = obs["action_mask"], env._job_to_schedule
        if job is None:
            return _pick_full_action(mask, FIRSTFIT_ORDER)

        mem_req_gb = job["mem_req_mb"] / 1024.0
        cores_req  = job["cores_req"]
        gpus_req   = job["gpus_req"]
        nodes      = max(job["nodes_req"], 1)
        best_action, best_cost = None, float("inf")

        for a, (pool, slot) in ACTION_TO_POOL_SLOT.items():
            if mask[a] == 0:
                continue
            spec = POOL_SPECS[pool]

            if slot == "full":
                alloc_cores = nodes * spec["cores_per_node"]
                alloc_mem   = spec["mem_gb"] * nodes
                alloc_gpus  = spec["gpus"] * nodes
            else:
                alloc_cores = CORES_PER_SOCKET
                alloc_mem   = spec["mem_gb"] * 0.5
                alloc_gpus  = spec["gpus"] // 2

            waste_core = (alloc_cores - cores_req) / max(alloc_cores, 1)
            waste_mem  = (alloc_mem - mem_req_gb) / max(alloc_mem, 1.0)
            waste_gpu  = ((alloc_gpus - gpus_req) / max(alloc_gpus, 1)
                          if gpus_req > 0 and alloc_gpus > 0 else 0.0)

            cost = (beta * waste_core + gamma * waste_mem + delta * waste_gpu
                    + 0.15 * POOL_SCARCITY_WEIGHT[pool])

            if cost < best_cost:
                best_cost, best_action = cost, a

        return best_action if best_action is not None else _pick_full_action(mask, FIRSTFIT_ORDER)

    return _run_episode(env, policy)


# ── ConservativeCoalloc ───────────────────────────────────────────────────────

def evaluate_conservative_coalloc(env: EagleHPCEnvCoalloc) -> Dict:
    """
    Co-allocate only when it is free: take a half slot exclusively when the
    pool already has a node with an idle socket, otherwise allocate a whole
    node. Contrast to GreedyCoalloc, which will open a clean node in order to
    co-allocate. Isolates the central trade-off - is aggressive co-allocation
    worth the whole-node supply it consumes?

    Expected colocation_rate ~= 100%, which also serves as the sanity check
    that the best-fit allocator in _assign_job is wired correctly.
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


# ── GreedyCoalloc ─────────────────────────────────────────────────────────────

def evaluate_greedy_coalloc(env: EagleHPCEnvCoalloc) -> Dict:
    """
    Take a half slot whenever one is eligible, preferring a pool that already
    has an idle socket so the pair is completed immediately; otherwise a half
    slot on a clean node; otherwise first-fit full slot.

    Upper bound on packing aggressiveness.
    """
    def policy(env, obs):
        mask = obs["action_mask"]

        # 1. Half slot in a pool that already has an idle socket.
        for pool in FIRSTFIT_ORDER:
            half_a = POOL_TO_HALF_ACTION.get(pool)
            if (half_a is not None and mask[half_a] > 0
                    and env.pool_nodes_mixed.get(pool, 0) > 0):
                return half_a

        # 2. Half slot on a clean node.
        for pool in FIRSTFIT_ORDER:
            half_a = POOL_TO_HALF_ACTION.get(pool)
            if half_a is not None and mask[half_a] > 0:
                return half_a

        # 3. First-fit full slot.
        return _pick_full_action(mask, FIRSTFIT_ORDER)

    return _run_episode(env, policy)


# ── Tetris ────────────────────────────────────────────────────────────────────

def _target_residual(env: EagleHPCEnvCoalloc, pool: str, slot: str, gpus_req: int):
    """
    Residual capacity of the node that _assign_job would actually use, as a
    fraction of node capacity: (cores, mem, gpus).

    Mirrors the allocator's best-fit rule exactly. This is what makes a
    genuine Tetris alignment score possible: the co-allocation env is the
    only one here where candidate machines have distinct residual *shapes*
    (a clean node versus a mixed node whose co-tenant may or may not hold
    the GPUs).
    """
    spec = POOL_SPECS[pool]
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


def evaluate_tetris_coalloc(env: EagleHPCEnvCoalloc) -> Dict:
    """
    Tetris-style alignment (Grandl et al., SIGCOMM'14) adapted to the
    co-allocation env: the dot product between the job's per-node demand
    vector and the residual capacity vector of the node the allocator will
    actually use, both normalised by node capacity.

    Note that the raw dot product retains a magnitude bias towards emptier
    targets, so this policy co-allocates conservatively. That is a property
    of the published formulation, not a defect of the implementation, and is
    reported as such.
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
            spec = POOL_SPECS[pool]

            d_cores = (job["cores_req"] / nodes) / spec["cores_per_node"]
            d_mem   = ((job["mem_req_mb"] / 1024.0) / nodes) / spec["mem_gb"]
            d_gpus  = ((job["gpus_req"] / nodes) / spec["gpus"]) if spec["gpus"] else 0.0

            r_cores, r_mem, r_gpus = _target_residual(env, pool, slot, job["gpus_req"])
            score = d_cores * r_cores + d_mem * r_mem + d_gpus * r_gpus

            if score > best_score:
                best_score, best_action = score, a

        return best_action if best_action is not None else _pick_full_action(mask, FIRSTFIT_ORDER)

    return _run_episode(env, policy)


# ── Registry ──────────────────────────────────────────────────────────────────

COALLOC_BASELINES = {
    "FirstFit":            evaluate_fcfs_firstfit,
    "BestFitCoalloc":      evaluate_bestfit_coalloc,
    "ConservativeCoalloc": evaluate_conservative_coalloc,
    "GreedyCoalloc":       evaluate_greedy_coalloc,
    "Tetris":              evaluate_tetris_coalloc,
    "Random":              evaluate_random,
    # "MemoryFitBest":     evaluate_memory_fit_best, 
    # "WorstFit":          evaluate_worstfit,        
}


def run_all_baselines(env_config: Dict) -> Dict[str, Dict]:
    """Instantiate a fresh env per baseline and run them all on the same window."""
    results = {}
    for name, fn in COALLOC_BASELINES.items():
        print(f"  Running {name}...")
        env = EagleHPCEnvCoalloc(dict(env_config))
        results[name] = fn(env)
        m = results[name]
        print(f"    jobs={m['jobs_completed']} | "
              f"wait={m['avg_wait_time_h']:.2f}h | "
              f"core_waste={m['avg_core_waste_pct']:.1f}% | "
              f"half={m['half_slot_rate']*100:.1f}% | "
              f"coloc={m['colocation_rate']*100:.1f}%")
    return results