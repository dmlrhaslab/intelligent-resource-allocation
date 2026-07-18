"""
Baseline scheduling policies for Eagle HPC co-allocation environment
=======================================================================
Compatible with EagleHPCEnvCoalloc (7-action space).

Action space: Discrete(7)
  0 = standard/full  · 1 = standard/half
  2 = large/full     · 3 = large/half
  4 = huge/full      · 5 = huge/half
  6 = gpu/full       (sem half)

Baselines:
  FCFS+FirstFit  - first eligible pool, always full slot
  MemoryFitBest  - pool with minimum memory waste, always full slot
  WorstFit       - most-capable eligible pool, always full slot
  Random         - random valid full-slot action
  GreedyCoalloc  - prefers half slot when mixed nodes exist, else first-fit
"""

import time
import numpy as np
from typing import Dict, Optional

from src.envs.eagle_env_coalloc import (
    EagleHPCEnvCoalloc, ACTION_TO_POOL_SLOT, N_ACTIONS
)
from src.envs.eagle_env import POOL_SPECS

POOL_PRIORITY_FIRSTFIT = ["standard", "large", "huge", "gpu"]
POOL_TO_FULL_ACTION    = {"standard": 0, "large": 2, "huge": 4, "gpu": 6}
WORSTFIT_ORDER         = ["gpu", "huge", "large", "standard"]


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

def _empty_coalloc_metrics(steps: int) -> Dict:
    return {
        "steps":                steps,
        "invalid_action_count": 0,
        "invalid_action_rate":  0.0,
        "half_slot_rate":       0.0,
        "colocation_rate":      0.0,
        "action_counts":        {i: 0 for i in range(N_ACTIONS)},
    }


def _pick_full_action(mask: np.ndarray, pool_order: list) -> int:
    for pool in pool_order:
        action = POOL_TO_FULL_ACTION[pool]
        if mask[action] > 0:
            return action
    return int(np.argmax(mask))


def _run_episode_full(env: EagleHPCEnvCoalloc, pool_order: list,
                      worst_fit: bool = False,
                      random_fit: bool = False,
                      seed: int = 42) -> Dict:
    rng    = np.random.default_rng(seed)
    obs, _ = env.reset()
    done   = False
    steps  = 0
    action_counts = {i: 0 for i in range(N_ACTIONS)}
    decision_times = []

    while not done:
        mask = obs["action_mask"]

        t0 = time.perf_counter()

        if random_fit:
            full_eligible = [POOL_TO_FULL_ACTION[p] for p in POOL_PRIORITY_FIRSTFIT
                             if mask[POOL_TO_FULL_ACTION[p]] > 0]
            action = int(rng.choice(full_eligible)) if full_eligible else int(np.argmax(mask))
        elif worst_fit:
            action = _pick_full_action(mask, WORSTFIT_ORDER)
        else:
            action = _pick_full_action(mask, pool_order)
        t1 = time.perf_counter()
        decision_times.append(t1 - t0)

        action_counts[action] += 1
        obs, _, done, _, _ = env.step(action)
        steps += 1

    m = env.get_metrics()
    m.update(_empty_coalloc_metrics(steps))
    m.update(_compute_latency_metrics(decision_times))
    m["action_counts"] = action_counts
    return m


# ── FCFS + First-fit ──────────────────────────────────────────────────────────

def evaluate_fcfs_firstfit(env: EagleHPCEnvCoalloc) -> Dict:
    return _run_episode_full(env, POOL_PRIORITY_FIRSTFIT)


# ── Memory-Fit Best ───────────────────────────────────────────────────────────

def evaluate_memory_fit_best(env: EagleHPCEnvCoalloc) -> Dict:
    obs, _ = env.reset()
    done   = False
    steps  = 0
    action_counts = {i: 0 for i in range(N_ACTIONS)}
    decision_times = []

    while not done:
        mask = obs["action_mask"]
        job  = env._job_to_schedule

        t0 = time.perf_counter()
        action = None
        if job is not None:
            mem_req_gb = job.get("mem_req_mb", 0) / 1024.0
            nodes      = max(job.get("nodes_req", 1), 1)
            best_waste = float("inf")
            for pool in POOL_PRIORITY_FIRSTFIT:
                a = POOL_TO_FULL_ACTION[pool]
                if mask[a] == 0:
                    continue
                pool_mem = POOL_SPECS[pool]["mem_gb"] * nodes
                waste    = (pool_mem - mem_req_gb) / max(pool_mem, 1.0)
                if waste < best_waste:
                    best_waste = waste
                    action     = a

        if action is None:
            action = _pick_full_action(mask, POOL_PRIORITY_FIRSTFIT)
        t1 = time.perf_counter()
        decision_times.append(t1 - t0)

        action_counts[action] += 1
        obs, _, done, _, _ = env.step(action)
        steps += 1

    m = env.get_metrics()
    m.update(_empty_coalloc_metrics(steps))
    m.update(_compute_latency_metrics(decision_times))
    m["action_counts"] = action_counts
    return m


# ── Worst-fit ─────────────────────────────────────────────────────────────────

def evaluate_worstfit(env: EagleHPCEnvCoalloc) -> Dict:
    return _run_episode_full(env, POOL_PRIORITY_FIRSTFIT, worst_fit=True)


# ── Random ────────────────────────────────────────────────────────────────────

def evaluate_random(env: EagleHPCEnvCoalloc, seed: int = 42) -> Dict:
    return _run_episode_full(env, POOL_PRIORITY_FIRSTFIT, random_fit=True, seed=seed)


# ── Greedy Co-allocation ──────────────────────────────────────────────────────

def evaluate_greedy_coalloc(env: EagleHPCEnvCoalloc) -> Dict:
    """
    Prefere half slot quando possível (cria ou completa nós mistos).
    Fallback: first-fit full slot.
    """
    obs, _ = env.reset()
    done   = False
    steps  = 0
    half_count    = 0
    coloc_count   = 0
    action_counts = {i: 0 for i in range(N_ACTIONS)}
    decision_times = []

    while not done:
        mask   = obs["action_mask"]
        action = None

        t0 = time.perf_counter()
        # 1. Half in the first eligible pool
        for pool in POOL_PRIORITY_FIRSTFIT:
            half_action = POOL_TO_FULL_ACTION[pool] + 1
            if half_action < N_ACTIONS and mask[half_action] > 0:
                action = half_action
                break

        # 2. Fallback: first-fit full
        if action is None:
            action = _pick_full_action(mask, POOL_PRIORITY_FIRSTFIT)

        # 3. Last resort: pick any valid action 
        if action is None or mask[action] == 0:
            valid  = np.where(mask > 0)[0]
            action = int(valid[0]) if len(valid) > 0 else 0

        t1 = time.perf_counter()
        decision_times.append(t1 - t0)

        pool_name, slot = ACTION_TO_POOL_SLOT[action]
        action_counts[action] += 1
        if slot == "half":
            half_count += 1
            if env.pool_nodes_mixed[pool_name] > 0:
                coloc_count += 1

        obs, _, done, _, _ = env.step(action)
        steps += 1

    m = env.get_metrics()
    m.update(_empty_coalloc_metrics(steps))
    m.update(_compute_latency_metrics(decision_times))
    m["half_slot_rate"]  = half_count / max(steps, 1)
    m["colocation_rate"] = coloc_count / max(half_count, 1)
    m["action_counts"]   = action_counts
    return m

# ── Tetris based Heuristic ──────────────────────────────────────────────────────

def _best_alignment_pool(env: EagleHPCEnvCoalloc, mask: np.ndarray, job: Dict) -> Optional[str]:
    """
    Tetris-style multi-resource alignment (Grandl et al., SIGCOMM'14),
    scored over full-slot free capacity only - mesma simplificação da
    versão coalloc do Kestrel: pontua a escolha de pool, pede sempre slot
    full. Não pontua a dimensão half-slot/colocation - o GreedyCoalloc
    cobre isso à parte.
    """
    nodes_req  = max(job.get("nodes_req", 1), 1)
    mem_req_gb = job.get("mem_req_mb", 0) / 1024.0
    gpus_req   = job.get("gpus_req", 0)

    best_pool, best_score = None, -1.0
    for pool in POOL_PRIORITY_FIRSTFIT:
        full_action = POOL_TO_FULL_ACTION[pool]
        if mask[full_action] == 0:
            continue

        spec = POOL_SPECS[pool]
        cap_nodes = spec["nodes"]
        cap_mem   = spec["mem_gb"] * spec["nodes"]
        cap_gpus  = spec["gpus"]  * spec["nodes"]

        # só nós totalmente livres contam para uma alocação full
        free_nodes = env.pool_nodes_full_free[pool]
        free_mem   = spec["mem_gb"] * free_nodes
        free_gpus  = env.free_gpu_slots if pool == "gpu" else 0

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

def evaluate_alignment_coalloc(env: EagleHPCEnvCoalloc) -> Dict:
    """
    FCFS + Tetris-style multi-resource alignment para escolha de pool,
    sempre full slot (mesmo estilo do MemoryFitBest/WorstFit).

    Referência: R. Grandl et al., "Multi-Resource Packing for Cluster
    Schedulers", ACM SIGCOMM 2014.
    """
    obs, _ = env.reset()
    done   = False
    steps  = 0
    action_counts  = {i: 0 for i in range(N_ACTIONS)}
    decision_times = []

    while not done:
        mask = obs["action_mask"]
        job  = env._job_to_schedule

        t0 = time.perf_counter()
        action = None
        if job is not None:
            pool = _best_alignment_pool(env, mask, job)
            if pool is not None:
                action = POOL_TO_FULL_ACTION[pool]
        if action is None or mask[action] == 0:
            action = _pick_full_action(mask, POOL_PRIORITY_FIRSTFIT)
        t1 = time.perf_counter()
        decision_times.append(t1 - t0)

        action_counts[action] += 1
        obs, _, done, _, _ = env.step(action)
        steps += 1

    m = env.get_metrics()
    m.update(_empty_coalloc_metrics(steps))
    m.update(_compute_latency_metrics(decision_times))
    m["action_counts"] = action_counts
    return m


# ── Run all ───────────────────────────────────────────────────────────────────

def run_all_baselines(env_config: Dict) -> Dict[str, Dict]:
    baselines = {
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "MemoryFitBest": evaluate_memory_fit_best,
        "WorstFit":      evaluate_worstfit,
        "Random":        evaluate_random,
        "GreedyCoalloc": evaluate_greedy_coalloc,
    }
    results = {}
    for name, fn in baselines.items():
        print(f"  Running {name}...")
        env           = EagleHPCEnvCoalloc(env_config)
        results[name] = fn(env)
        m             = results[name]
        print(f"    jobs={m['jobs_completed']} | "
              f"wait={m['avg_wait_time_h']:.2f}h | "
              f"core_waste={m['avg_core_waste_pct']:.1f}% | "
              f"half={m['half_slot_rate']*100:.1f}% | "
              f"coloc={m['colocation_rate']*100:.1f}%")
    return results

COALLOC_BASELINES = {
    "FCFS+FirstFit": evaluate_fcfs_firstfit,
    "MemoryFitBest": evaluate_memory_fit_best,
    "WorstFit":      evaluate_worstfit,
    "Random":        evaluate_random,
    "GreedyCoalloc": evaluate_greedy_coalloc,
    "Tetris":        evaluate_alignment_coalloc,
}