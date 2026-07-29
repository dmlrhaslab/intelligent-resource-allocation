"""
envs_warmup.py
==============
Shared synthetic cluster warm-up for the Eagle / Kestrel scheduling
environments (plain and co-allocation variants).
 
Motivation
----------
An evaluation window that starts on a completely idle cluster is trivially
easy. For the first few hundred jobs *every* scheduler - FCFS, first-fit,
greedy best-fit, PPO - simply drops jobs onto idle nodes, so wait time is
~0 and the policies are indistinguishable. Whatever difference the window
finally reports comes almost entirely from its tail, where contention
appears. Heuristics look artificially strong under that regime.
 
`warmup_cluster()` pre-loads the cluster with synthetic *running* jobs
until a target fraction of the nodes of EACH pool is occupied, so every
method starts the window under identical, realistic contention.
 
Design decisions
----------------
1. **Whole nodes only.** Warm-up never places half slots, even in the
   co-allocation environments. Two reasons:
     - The resulting state ("X% of nodes busy, the rest completely free")
       is expressible in *both* env families, so `eagle` and
       `eagle_coalloc` can be started from the identical node state. Any
       state containing mixed nodes cannot be reproduced in the plain env,
       which would confound the central comparison of the work.
     - It is neutral. A pre-fragmented cluster penalises full jobs and
       hands free co-allocation partners to half jobs; whole nodes favour
       neither.
   Consequence: at t=0, `pool_nodes_mixed == 0` for every pool. All
   fragmentation observed during the window is produced by the scheduler
   under test, which is exactly what we want to measure.
 
2. **The target is per pool, not global.** A global target would be met
   almost entirely inside `standard` (1728 nodes), leaving `huge` (48) and
   `gpu` (50) idle - and those small pools are where the interesting
   decisions live (GPU waste, fragmentation of scarce memory). Each pool is
   filled to the same fraction of its own capacity.
 
3. **The target is in NODES.** What gates scheduling in these envs is
   `pool_nodes_full_free`, not free cores. With whole-node placement a job
   consumes the node's full core count regardless of `cores_req`, so node
   utilization and core utilization coincide anyway when `cores_per_node`
   is uniform across pools (Eagle). Targeting nodes controls the binding
   constraint directly.
 
4. **No duplicated bookkeeping.** Placement goes through the environment's
   own `_assign_job()`, the only code that knows how to maintain the
   node-state invariants and the numpy mirrors `_pfn` / `_pfc`.
 
5. **Synthetic jobs carry a negative `job_id`.** Environments must skip
   them in the metric accumulators of `_complete_jobs()` - see
   `is_synthetic()` and the integration notes at the bottom of this file.
   `jobs_started` is decremented here so episode length is unaffected.
 
6. **Determinism per window, not per run.** The RNG is seeded from the
   episode start index and the target, never from the env seed. PPO, DQN
   and every baseline evaluated on the same window therefore see a
   byte-identical initial cluster. That is what makes the comparison fair.
 
Usage
-----
    from src.utils.envs_warmup import warmup_cluster, is_synthetic
 
    # in reset(), after the episode window is set up, before
    # _advance_arrivals():
    if self.warmup_node_utilization:
        warmup_cluster(self, self.warmup_node_utilization,
                       seed=self.warmup_seed,
                       verbose=self.warmup_verbose)
"""
 
from __future__ import annotations
 
import inspect
import sys
from typing import Dict, List, Optional, Union
 
import numpy as np
 
 
__all__ = ["warmup_cluster", "is_synthetic", "WARMUP_ID_BASE"]
 
# Synthetic jobs get job_id <= WARMUP_ID_BASE; real jobs use the non-negative
# parquet row index, so the two ranges can never collide.
WARMUP_ID_BASE = -1
 
MIN_REMAINING_S = 600.0                 # 10 min - avoid instant-completion storms
DEFAULT_MAX_REMAINING_S = 8 * 3600.0    # warm-up load must drain during the window
DEFAULT_N_CANDIDATES = 500
 
 
def is_synthetic(job: Dict) -> bool:
    """True for warm-up jobs, which must never reach the metric accumulators."""
    return job.get("job_id", 0) < 0
 
 
# ──────────────────────────────────────────────────────────────────────────────
# Environment adapter
#
# The env families differ in only two places: the arity of _assign_job and the
# name of the free-node counter. Cluster constants come from the env's own
# module, which avoids hard-coding specs here and avoids a circular import.
# ──────────────────────────────────────────────────────────────────────────────
 
class _Adapter:
    def __init__(self, env):
        self.env = env
        self.M = sys.modules[type(env).__module__]
 
        self.POOL_SPECS = self.M.POOL_SPECS
        self.POOL_NAMES = self.M.POOL_NAMES
 
        # Co-allocation is detected structurally, not by module name.
        self.coalloc = hasattr(env, "pool_nodes_full_free")
 
        # _assign_job(job, pool) vs _assign_job(job, pool, slot_config)
        self.assign_takes_slot = (
            len(inspect.signature(env._assign_job).parameters) >= 3
        )
 
    def free_nodes(self, pool: str) -> int:
        """Nodes that can still host a whole job."""
        if self.coalloc:
            return self.env.pool_nodes_full_free[pool]
        return self.env.pool_free_nodes[pool]
 
    def occupied_nodes(self, pool: str) -> int:
        return self.POOL_SPECS[pool]["nodes"] - self.free_nodes(pool)
 
    def place_full(self, job: Dict, pool: str) -> None:
        """Delegate to the env's own allocator so invariants stay intact."""
        if self.assign_takes_slot:
            self.env._assign_job(job, pool, "full")
        else:
            self.env._assign_job(job, pool)
 
 
# ──────────────────────────────────────────────────────────────────────────────
# Candidate templates
# ──────────────────────────────────────────────────────────────────────────────
 
def _collect_candidates(env, n: int) -> List[Dict]:
    """
    Real jobs used as templates for the synthetic warm-up load.
 
    Drawn from the jobs submitted immediately BEFORE the window: those are
    physically the jobs that would still be running when the window opens.
    Falls back to the head of the window when the window starts at index 0.
    """
    start = int(env._episode_indices[0])
    lo, hi = max(0, start - n), start
    idxs = list(range(lo, hi))
    if not idxs:
        idxs = [int(i) for i in env._episode_indices[:n]]
 
    out: List[Dict] = []
    for idx in idxs:
        job = env._row_to_job(int(idx))
        if job["run_time"] <= 0.0 or job["wallclock_req"] <= 0.0:
            continue
        if job["nodes_req"] < 1:
            continue
        if env._is_permanently_infeasible(job):
            continue
        out.append(job)
    return out
 
 
def _fits_pool(job: Dict, pool: str, POOL_SPECS: Dict) -> bool:
    """Per-node memory and GPU demand fit this pool's node spec."""
    spec = POOL_SPECS[pool]
    nodes = max(job["nodes_req"], 1)
    mem_per_node = (job["mem_req_mb"] / 1024.0) / nodes
    gpus_per_node = job["gpus_req"] / nodes
    return mem_per_node <= spec["mem_gb"] and gpus_per_node <= spec["gpus"]
 
 
def _requires_pool(job: Dict, pool: str, ad: _Adapter) -> bool:
    """True when no cheaper pool in POOL_MEM_ORDER could host this job."""
    order = getattr(ad.M, "POOL_MEM_ORDER", ad.POOL_NAMES)
    for cheaper in order:
        if cheaper == pool:
            return True
        if _fits_pool(job, cheaper, ad.POOL_SPECS):
            return False
    return True
 
 
def _shape_to_budget(template: Dict, pool: str, max_nodes: int,
                     POOL_SPECS: Dict) -> Dict:
    """
    Build a synthetic job from `template`, truncated to `max_nodes`.
 
    Per-node demand (memory, GPUs, cores) is preserved when the node count is
    truncated, so the shaped job stays a plausible member of the trace and
    still fits the pool it was selected for.
    """
    spec = POOL_SPECS[pool]
    src_nodes = max(template["nodes_req"], 1)
    nodes = max(1, min(src_nodes, max_nodes))
 
    mem_per_node = (template["mem_req_mb"] / 1024.0) / src_nodes
    gpus_per_node = min(template["gpus_req"] / src_nodes, spec["gpus"])
    cores_per_node = min(template["cores_req"] / src_nodes, spec["cores_per_node"])
 
    job = dict(template)
    job["nodes_req"] = int(nodes)
    job["cores_req"] = int(max(1, round(cores_per_node * nodes)))
    job["gpus_req"] = int(round(gpus_per_node * nodes))
    job["mem_req_mb"] = float(mem_per_node * nodes * 1024.0)
    job["age"] = 0.0
    job["n_defers"] = 0
    job["eligible_after"] = 0.0
    return job
 
 
# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────
 
def warmup_cluster(env,
                   target_node_utilization: Union[float, Dict[str, float]],
                   *,
                   seed: Optional[int] = None,
                   max_remaining_s: float = DEFAULT_MAX_REMAINING_S,
                   n_candidates: int = DEFAULT_N_CANDIDATES,
                   verbose: bool = False) -> Optional[Dict]:
    """
    Occupy `target_node_utilization` of the nodes of every pool with synthetic
    running jobs, using whole nodes only.
 
    Must be called from `reset()` AFTER the episode window (`_episode_indices`,
    `_episode_time_offset`) is established and BEFORE `_advance_arrivals()` /
    `_determine_schedulable_job()`.
 
    Parameters
    ----------
    target_node_utilization : float in [0, 1) applied to every pool, or a dict
        {pool_name: fraction} for per-pool control. Falsy / 0 disables warm-up.
    seed : override the per-window derived seed. Leave None for the fair
        default, which is identical across schedulers on the same window.
    max_remaining_s : cap on the remaining runtime of a synthetic job, so the
        warm-up load drains during the window instead of pinning nodes for the
        whole episode.
 
    Returns
    -------
    dict of statistics (also stored on `env.warmup_stats`), or None when the
    warm-up was disabled or no usable templates exist.
    """
    if not target_node_utilization:
        env.warmup_stats = None
        return None
 
    ad = _Adapter(env)
    POOL_SPECS, POOL_NAMES = ad.POOL_SPECS, ad.POOL_NAMES
 
    if isinstance(target_node_utilization, dict):
        targets = {p: float(target_node_utilization.get(p, 0.0)) for p in POOL_NAMES}
    else:
        targets = {p: float(target_node_utilization) for p in POOL_NAMES}
 
    # ── deterministic per-window seed ────────────────────────────────────────
    if seed is None:
        start_idx = int(env._episode_indices[0]) if len(env._episode_indices) else 0
        tkey = int(round(sum(targets.values()) * 1000))
        seed = (start_idx * 1_000_003 + tkey * 9_176) % (2 ** 31 - 1)
    rng = np.random.default_rng(seed)
 
    candidates = _collect_candidates(env, n_candidates)
    if not candidates:
        env.warmup_stats = None
        if verbose:
            print("  Warm-up: no usable templates, cluster left idle")
        return None
 
    # ── warm-up must not leak into the episode's trace ───────────────────────
    trace_was_on = getattr(env, "record_trace", False)
    if trace_was_on:
        env.record_trace = False
 
    n_placed = 0
    per_pool: Dict[str, Dict] = {}
 
    for pool in POOL_NAMES:
        cap = POOL_SPECS[pool]["nodes"]
        target_nodes = int(round(targets[pool] * cap))
        if target_nodes <= 0:
            per_pool[pool] = {"target_nodes": 0, "occupied_nodes": ad.occupied_nodes(pool),
                              "n_jobs": 0}
            continue
 
        # Templates that physically fit this pool. Prefer the ones that could
        # not run anywhere cheaper, so each pool is warmed with the kind of job
        # it exists for; fall back to any fitting job when the trace slice does
        # not contain enough of them (typical for `huge` and `gpu`).
        fitting = [c for c in candidates if _fits_pool(c, pool, POOL_SPECS)]
        native = [c for c in fitting if _requires_pool(c, pool, ad)]
        preferred = native if len(native) >= 5 else fitting
        if not preferred:
            per_pool[pool] = {"target_nodes": target_nodes,
                              "occupied_nodes": ad.occupied_nodes(pool),
                              "n_jobs": 0}
            continue
 
        n_pool_jobs = 0
        while True:
            occupied = ad.occupied_nodes(pool)
            remaining = min(target_nodes - occupied, ad.free_nodes(pool))
            if remaining <= 0:
                break
 
            template = preferred[int(rng.integers(0, len(preferred)))]
            job = _shape_to_budget(template, pool, remaining, POOL_SPECS)
 
            # Remaining runtime: a fraction of the job's own wallclock, so the
            # residual-time distribution stays correlated with job size.
            frac = float(rng.uniform(0.10, 0.90))
            rem = float(np.clip(frac * template["wallclock_req"],
                                MIN_REMAINING_S, max_remaining_s))
 
            # _assign_job uses job["run_time"] both as `remaining` and as the
            # sort key for _running_keys, so setting it here avoids a re-sort.
            job["job_id"] = WARMUP_ID_BASE - n_placed
            job["run_time"] = rem
 
            ad.place_full(job, pool)
 
            # _assign_job counts this as a started job; warm-up must not
            # shorten the episode (termination checks jobs_started).
            env.jobs_started -= 1
 
            # Back-date the start so the job looks mid-execution. Only affects
            # rendering - synthetic jobs never reach the metrics.
            for rj in reversed(env.running_jobs):
                if rj["job_id"] == job["job_id"]:
                    elapsed = max(0.0, template["wallclock_req"] - rem)
                    rj["start_time"] = env.current_time - elapsed
                    rj["submit_sec"] = rj["start_time"]
                    break
 
            n_placed += 1
            n_pool_jobs += 1
 
        per_pool[pool] = {
            "target_nodes": target_nodes,
            "occupied_nodes": ad.occupied_nodes(pool),
            "n_jobs": n_pool_jobs,
        }
 
    if trace_was_on:
        env.record_trace = True
 
    node_cap = sum(s["nodes"] for s in POOL_SPECS.values())
    occupied_total = sum(ad.occupied_nodes(p) for p in POOL_NAMES)
    used_cores = env._total_cores - sum(env.pool_free_cores.values())
 
    stats = {
        "seed": int(seed),
        "target_node_util": targets,
        "achieved_node_util": occupied_total / node_cap,
        "achieved_core_util": used_cores / env._total_cores,
        "n_synthetic_jobs": n_placed,
        "per_pool": per_pool,
        "n_mixed_nodes": (sum(env.pool_nodes_mixed[p] for p in POOL_NAMES)
                          if ad.coalloc else 0),
    }
    env.warmup_stats = stats
 
    if verbose:
        print(f"  Warm-up: {n_placed} synthetic jobs, seed={seed}")
        for p in POOL_NAMES:
            d = per_pool[p]
            cap = POOL_SPECS[p]["nodes"]
            print(f"    {p:<9} {d['occupied_nodes']:>5}/{cap:<5} nodes "
                  f"({d['occupied_nodes']/cap*100:5.1f}%)  "
                  f"target {d['target_nodes']:>5}  jobs {d['n_jobs']:>4}")
        print(f"    total node util {stats['achieved_node_util']*100:.1f}%  |  "
              f"core util {stats['achieved_core_util']*100:.1f}%  |  "
              f"mixed nodes {stats['n_mixed_nodes']}")
 
    return stats