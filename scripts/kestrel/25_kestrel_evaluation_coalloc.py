"""
25_kestrel_evaluation_coalloc.py
==================================
Stratified evaluation of the PPO co-allocation agent vs baselines on the
Kestrel test set.

KestrelHPCEnvCoalloc environment (Discrete(11): 5 pools x {full, half} + defer).

Action space - Discrete(11):
  0  standard / full    1  standard / half
  2  bigmem   / full    3  bigmem   / half
  4  gpu_384  / full    5  gpu_384  / half
  6  gpu_768  / full    7  gpu_768  / half
  8  gpu_1536 / full    9  gpu_1536 / half
  10 defer

Usage:
    python scripts/kestrel/25_kestrel_evaluation_coalloc.py
    python scripts/kestrel/25_kestrel_evaluation_coalloc.py --episode-jobs 5000 --n-periods 3 --windows-per-period 3
    python scripts/kestrel/25_kestrel_evaluation_coalloc.py --baselines-only
    python scripts/kestrel/25_kestrel_evaluation_coalloc.py --checkpoint checkpoints/ppo_kestrel_coalloc_v1

Baselines:
    FCFS+FirstFit  - first eligible pool, always full slot (SLURM default)
    MemoryFitBest  - memory-aware heuristic, always full slot (informed upper bound)
    WorstFit       - most-capable eligible pool, full slot (lower bound)
    Random         - random valid action (absolute lower bound)
    GreedyCoalloc  - prefers half slot when mixed nodes exist, else first-fit full
"""

import sys
import json
import argparse
import time
from pathlib import Path
from datetime import datetime

import ray
import numpy as np
import pandas as pd
import torch
import pickle
import contextlib
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.kestrel_env_coalloc import (
    KestrelHPCEnvCoalloc, ACTION_TO_POOL_SLOT, POOL_SPECS, POOL_NAMES,
    N_ACTIONS, DEFER_ACTION, POOL_TO_FULL_ACTION, POOL_TO_HALF_ACTION,
)
from src.models.set_transformer_kestrel_ppo import SetTransformerScheduler
from src.evaluation.kestrel_baselines import COALLOC_BASELINES as baselines

from src.evaluation.eval_common import (
    load_split_info, load_dataset, compute_stratified_starts,
    find_best_checkpoint, load_set_transformer_policy,
    run_episode_with_action_fn, print_distribution,
    aggregate_windows, aggregate_by_period,
)

PROJECT_ROOT   = Path(__file__).parent.parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "Kestrel" / "processed" / "split_infoKestrel.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "kestrel" / "evaluation_coalloc"


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Stratified evaluation of PPO co-allocation scheduler on Kestrel test set"
    )
    p.add_argument("--episode-jobs",       type=int,   default=10_000)
    p.add_argument("--n-periods",          type=int,   default=5)
    p.add_argument("--windows-per-period", type=int,   default=5)
    p.add_argument("--checkpoint",         type=str,   default=None)
    p.add_argument("--baselines-only",     action="store_true")
    p.add_argument("--warmup", type=float, default=0.0)
    return p.parse_args()


# -- Metrics helpers --------------------------------------------------------------------

def enrich_metrics(m: dict, env: KestrelHPCEnvCoalloc) -> dict:
    """Add co-allocation metrics not already produced by get_metrics()."""
    mixed_total = sum(env.pool_nodes_mixed.values())
    total_nodes = sum(POOL_SPECS[p]["nodes"] for p in POOL_NAMES)
    m["mixed_node_frac"] = mixed_total / max(total_nodes, 1)

    m.setdefault("half_slot_rate",       0.0)
    m.setdefault("colocation_rate",      0.0)
    m.setdefault("avg_defers_per_job",   0.0)
    m.setdefault("total_defers",         0)
    m.setdefault("invalid_action_count", 0)
    m.setdefault("invalid_action_rate",  0.0)
    m.setdefault("action_counts",        {i: 0 for i in range(N_ACTIONS)})
    return m

def _merge_action_counts(vals: list) -> dict:
    merged = {}
    for v in vals:
        for k, c in v.get("action_counts", {}).items():
            merged[int(k)] = merged.get(int(k), 0) + c
    return merged


SCALAR_KEYS = [
    "jobs_completed", "jobs_started",
    "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
    "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
    "util_standard", "util_bigmem", "util_gpu_384", "util_gpu_768", "util_gpu_1536",
    "mixed_node_frac", "half_slot_rate", "colocation_rate",
    "avg_defers_per_job", "total_defers",
    "invalid_action_count", "invalid_action_rate",
    "total_inference_time_s", "avg_inference_time_ms",
    "p50_inference_time_ms", "p95_inference_time_ms", "p99_inference_time_ms", "mean_defer_walltime_h",
    "mean_alloc_walltime_h", "mean_defer_nodes", "mean_alloc_nodes", "mean_defer_mem_gb", 
    "mean_alloc_mem_gb", "n_defer_decisions", "n_alloc_decisions",
]

# ── Reporting ─────────────────────────────────────────────────────────────────

def print_results_table(results: dict, title: str = "RESULTS"):
    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)
    print(f"{'Method':<20} {'Wait(h)':>8} {'Slowdown':>9} "
          f"{'CoreW%':>8} {'MemW%':>7} {'GPUW%':>7} "
          f"{'Std%':>6} {'Big%':>6} {'G384%':>6} {'G768%':>7} {'G1536%':>8} "
          f"{'Half%':>7} {'Coloc%':>8} {'Defers':>7} {'InferMs':>10} {'Jobs':>7} ")
    print("-" * 120)
    for method, m in results.items():
        print(f"{method:<20} "
              f"{m.get('avg_wait_time_h',    0):>8.2f} "
              f"{m.get('avg_slowdown',       0):>9.2f} "
              f"{m.get('avg_core_waste_pct', 0):>8.1f} "
              f"{m.get('avg_mem_waste_pct',  0):>7.1f} "
              f"{m.get('avg_gpu_waste_pct',  0):>7.1f} "
              f"{m.get('util_standard',      0)*100:>6.1f} "
              f"{m.get('util_bigmem',        0)*100:>6.1f} "
              f"{m.get('util_gpu_384',       0)*100:>6.1f} "
              f"{m.get('util_gpu_768',       0)*100:>7.1f} "
              f"{m.get('util_gpu_1536',      0)*100:>8.1f} "
              f"{m.get('half_slot_rate',     0)*100:>7.1f} "
              f"{m.get('colocation_rate',    0)*100:>8.1f} "
              f"{m.get('avg_defers_per_job', 0):>7.3f} "
              f"{m.get('avg_inference_time_ms', 0):>8.3f} "
              f"{int(m.get('jobs_completed', 0)):>7}")


def print_ppo_vs_fcfs(averaged: dict):
    if "PPO" not in averaged:
        return
    print("\n" + "=" * 90)
    print("PPO vs FCFS+FirstFit  (averaged across all windows)")
    print("=" * 90)
    ppo  = averaged["PPO"]
    base = averaged.get("FCFS+FirstFit", {})
    for metric, label in [
        ("avg_wait_time_h",    "Wait time    "),
        ("avg_slowdown",       "Slowdown     "),
        ("avg_core_waste_pct", "Core waste   "),
        ("avg_mem_waste_pct",  "Memory waste "),
        ("avg_gpu_waste_pct",  "GPU waste    "),
        ("half_slot_rate",     "Half-slot %  "),
        ("avg_defers_per_job", "Defers/job   "),
        ("total_inference_time_s", "Total inference time (s)"),
        ("avg_inference_time_ms", "Avg inference time (ms)"),
        ("p50_inference_time_ms", "P50 inference time (ms)"),
        ("p95_inference_time_ms", "P95 inference time (ms)"),
        ("p99_inference_time_ms", "P99 inference time (ms)"),
    ]:
        bv, pv = base.get(metric, 0), ppo.get(metric, 0)
        if bv > 0:
            imp  = (bv - pv) / bv * 100
            sign = "better" if imp > 0 else "worse"
            print(f"  {label}: {imp:+.1f}%  ({bv:.3f} -> {pv:.3f})  {sign}")
        else:
            print(f"  {label}: baseline=0  ppo={pv:.3f}")


# -- Main ---------------------------------------------------------------------------

def main():
    args = parse_args()

    print("\n" + "=" * 76)
    print("KESTREL CO-ALLOCATION STRATIFIED EVALUATION")
    print("=" * 76 + "\n")

    info      = load_split_info(SPLIT_INFO)
    test_path = info["test_parquet"]
    n_test    = info["n_test"]

    starts, win_labels, period_ids = compute_stratified_starts(
        n_test, args.episode_jobs, args.n_periods, args.windows_per_period
    )
    n_windows = len(starts)

    print(f"Test set            : {test_path}")
    print(f"Test jobs           : {n_test:,}")
    print(f"Period              : {info['test_start']} -> {info['test_end']}")
    print(f"Episode jobs        : {args.episode_jobs:,}")
    print(f"Periods             : {args.n_periods}")
    print(f"Windows per period  : {args.windows_per_period}")
    print(f"Total windows       : {n_windows}")
    print(f"Warm-up             : "f"{args.warmup:.0%} of nodes per pool" if args.warmup
            else "Warm-up             : disabled (idle cluster)")
    print(f"\nEvaluation windows:")
    for s, lbl, pid in zip(starts, win_labels, period_ids):
        print(f"  [{lbl}] Period {pid}  jobs [{s:,} → {s + args.episode_jobs:,}]")

    t_start_total = time.time()

    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)
    print("\nLoading test dataset...")
    data_ref, _ = load_dataset(test_path)

    # ── Load PPO policy ───────────────────────────────────────────────────────
    action_fn = None
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path, "PPO_kestrel-coalloc_95251*")
            print("\nLoading PPO policy (SetTransformer, once, reused across all windows)...")
            action_fn, _  = load_set_transformer_policy(checkpoint, SetTransformerScheduler, "set_transformer_kestrel_coalloc")
        except Exception as e:
            print(f"WARNING: Could not load PPO - {e}\nRunning baselines only.\n")

    # -- Run all windows -----------------------------------------------------
    all_window_results = []
    methods_seen       = []
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plots_dir = RESULTS_DIR / f"plots25_{timestamp}"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for w_idx, (start, label, period) in enumerate(zip(starts, win_labels, period_ids)):
        t_win = time.time()
        print(f"\n{'-' * 76}")
        print(f"WINDOW {w_idx+1}/{n_windows} [{label}]  Period {period}  "
              f"jobs [{start:,} -> {start + args.episode_jobs:,}]")
        print(f"{'-' * 76}")

        env_config = {
            "data_ref":         data_ref,
            "window_size":      32,
            "max_jobs_episode": args.episode_jobs,
            "backfill_enabled": True,
            "eval_start_idx":   start,
            "warmup_node_utilization": args.warmup,
        }
        window_results = {}

        # PPO
        if action_fn is not None:
            t0  = time.time()
            env = KestrelHPCEnvCoalloc(dict(env_config))
            render_path = plots_dir / f"ppo_render_{label}.txt"
            m   = run_episode_with_action_fn(action_fn, env, render_path)
            m   = enrich_metrics(m, env)
            window_results["PPO"] = m
            if "PPO" not in methods_seen:
                methods_seen.append("PPO")
            print(f"  [1] PPO            OK  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"slowdown={m['avg_slowdown']:.2f}  "
                  f"half={m['half_slot_rate']*100:.1f}%  "
                  f"jobs={m['jobs_completed']}  "
                  f"({time.time()-t0:.0f}s)")

        # Baselines
        start_n = 2 if action_fn else 1
        for i, (name, fn) in enumerate(baselines.items(), start_n):
            t0  = time.time()
            env = KestrelHPCEnvCoalloc(dict(env_config))
            m   = fn(env)
            m   = enrich_metrics(m, env)
            window_results[name] = m
            if name not in methods_seen:
                methods_seen.append(name)
            print(f"  [{i}] {name:<16} OK  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"slowdown={m['avg_slowdown']:.2f}  "
                  f"half={m['half_slot_rate']*100:.1f}%  "
                  f"jobs={m['jobs_completed']}  "
                  f"({time.time()-t0:.0f}s)")

        all_window_results.append(window_results)
        elapsed = time.time() - t_start_total
        eta     = elapsed / (w_idx + 1) * (n_windows - w_idx - 1)
        print(f"  Window done in {time.time()-t_win:.0f}s  |  "
              f"Elapsed: {elapsed/60:.1f}min  |  ETA: {eta/60:.1f}min")

    ray.shutdown()

    # ── Aggregate ─────────────────────────────────────────────────────────────
    averaged  = aggregate_windows(all_window_results, SCALAR_KEYS)
    by_period = aggregate_by_period(all_window_results, period_ids, args.n_periods, SCALAR_KEYS)

    print_results_table(averaged,
                        title=f"AVERAGED RESULTS ({n_windows} windows x "
                              f"{args.episode_jobs:,} jobs)")
    print_ppo_vs_fcfs(averaged)

    for metric, label in [("avg_wait_time_h", "Wait time (h)"),
                           ("avg_slowdown",    "Slowdown"),
                           ("half_slot_rate",  "Half-slot rate")]:
        print_distribution(all_window_results, methods_seen,
                           metric=metric, label=label)

    print_distribution(all_window_results, methods_seen,
                       metric="avg_inference_time_ms", label="Inference time (ms/action)")

    # Per-period breakdown
    print(f"\n{'-' * 76}")
    print("PER-PERIOD BREAKDOWN  [avg_wait_time_h]")
    print(f"{'-' * 76}")
    for p in sorted(by_period.keys()):
        print(f"  Period {p}:")
        for method in methods_seen:
            if method in by_period[p]:
                wt = by_period[p][method].get("avg_wait_time_h", 0)
                sl = by_period[p][method].get("avg_slowdown",    0)
                hs = by_period[p][method].get("half_slot_rate",  0) * 100
                print(f"    {method:<20}  wait={wt:.2f}h  slowdown={sl:.2f}  half={hs:.1f}%")

    # Per-window table
    print(f"\n{'-' * 76}")
    print("PER-WINDOW DETAIL  [wait_h]")
    print(f"{'-' * 76}")
    header = f"{'Method':<20}" + "".join(f"  {lbl:>6}" for lbl in win_labels)
    print(header)
    for method in methods_seen:
        row = f"{method:<20}"
        for wr in all_window_results:
            if method in wr:
                row += f"  {wr[method]['avg_wait_time_h']:>5.1f}h"
        print(row)

    # ── Save ──────────────────────────────────────────────────────────────────

    per_window_path = plots_dir / f"eval25_per_window_{timestamp}.json"
    with open(per_window_path, "w") as f:
        json.dump([{
            "window":    i + 1,
            "label":     win_labels[i],
            "period":    period_ids[i],
            "start_idx": s,
            "end_idx":   s + args.episode_jobs,
            "results": {
                method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
                for method, m in wr.items()
            }
        } for i, (s, wr) in enumerate(zip(starts, all_window_results))], f, indent=2)

    avg_path = plots_dir / f"eval25_averaged_{timestamp}.json"
    with open(avg_path, "w") as f:
        json.dump({
            method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
            for method, m in averaged.items()
        }, f, indent=2)

    period_path = plots_dir / f"eval25_by_period_{timestamp}.json"
    with open(period_path, "w") as f:
        json.dump({
            str(p): {
                method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
                for method, m in period_data.items()
            }
            for p, period_data in by_period.items()
        }, f, indent=2)

    # -- Plots ------------------------------------------------------------------------
    from src.evaluation.kestrel_visualizations import plot_comparison, _plot_per_window_wait
    
    action_labels = {a: f"{pool}/{slot}" for a, (pool, slot) in ACTION_TO_POOL_SLOT.items()}
    action_labels[DEFER_ACTION] = "Defer"
    try:
        plot_comparison(averaged, plots_dir, action_labels=action_labels)
        _plot_per_window_wait(averaged, all_window_results, starts, plots_dir, win_labels)
    except Exception as e:
        print(f"  Plots skipped: {e}")

    print(f"\n  Per-window  : {per_window_path}")
    print(f"  Averaged    : {avg_path}")
    print(f"  By period   : {period_path}")
    print(f"  Plots       : {plots_dir}")

    total_time = time.time() - t_start_total
    print(f"\n  Total time  : {total_time/60:.1f} min")
    print("\n" + "=" * 76)
    print("KESTREL CO-ALLOCATION EVALUATION COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()