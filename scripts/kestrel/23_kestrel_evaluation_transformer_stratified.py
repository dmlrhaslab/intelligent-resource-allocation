"""
23_kestrel_evaluation_transformer_stratified.py
================================================
Stratified evaluation of the PPO / DQN agent vs baselines
on the Kestrel test set.

Usage:
    python scripts/kestrel/23_kestrel_evaluation_transformer_stratified.py
    python scripts/kestrel/23_kestrel_evaluation_transformer_stratified.py --episode-jobs 5000 --n-periods 3 --windows-per-period 3
    python scripts/kestrel/23_kestrel_evaluation_transformer_stratified.py --baselines-only
    python scripts/kestrel/23_kestrel_evaluation_transformer_stratified.py --checkpoint checkpoints/my_exp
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

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.kestrel_env import KestrelHPCEnv, N_ACTIONS,  ACTION_TO_POOL, ACTION_DEFER
from src.models.set_transformer_kestrel_ppo import SetTransformerScheduler
from gymnasium import spaces
from src.evaluation.kestrel_baselines import SIMPLE_BASELINES as baselines
from src.evaluation.eval_common import (
    load_split_info, load_dataset, compute_stratified_starts,
    find_best_checkpoint, load_set_transformer_policy,
    run_episode_with_action_fn, print_distribution,
    aggregate_windows, aggregate_by_period,
)

PROJECT_ROOT   = Path(__file__).parent.parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "Kestrel" / "processed" / "split_infoKestrel.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "kestrel" / "evaluation"

ACTION_LABELS_SIMPLE = {**ACTION_TO_POOL, ACTION_DEFER: "defer"}

# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Stratified evaluation of PPO on Kestrel test set"
    )
    p.add_argument("--episode-jobs",       type=int, default=15_000,
                   help="Jobs per evaluation window (default: 10_000)")
    p.add_argument("--n-periods",          type=int, default=5,
                   help="Number of temporal periods (default: 5)")
    p.add_argument("--windows-per-period", type=int, default=5,
                   help="Windows sampled per period (default: 3 → 9 total)")
    p.add_argument("--checkpoint",         type=str, default=None,
                   help="Path to checkpoint dir. Auto-detects latest if omitted.")
    p.add_argument("--baselines-only",     action="store_true",
                   help="Skip PPO and run baselines only")
    p.add_argument("--warmup", type=float, default=0.0,
               help="Fraction of each pool's nodes pre-filled with synthetic "
                    "running jobs (0 = idle cluster)")
    return p.parse_args()


# ── Metrics ───────────────────────────────────────────────────────────────────

def enrich_metrics(m: dict, env) -> dict:
    """Add per-pool utilization metrics."""
    from src.envs.kestrel_env import POOL_SPECS
    pool_free = (env.env.pool_free_nodes if hasattr(env, "env")
                 else env.pool_free_nodes)
    for pool, spec in POOL_SPECS.items():
        used = spec["nodes"] - pool_free.get(pool, spec["nodes"])
        m[f"util_{pool}"] = used / spec["nodes"]
    m.setdefault("wait_time_std_h",          0.0)
    m.setdefault("p95_wait_time_h",          0.0)
    m.setdefault("jain_fairness_index",      0.0)
    m.setdefault("throughput_jobs_per_hour", 0.0)
    m.setdefault("invalid_action_count",     0)
    m.setdefault("invalid_action_rate",      0.0)
    m.setdefault("utilization_snapshots",    [])
    return m


SCALAR_KEYS = [
    "jobs_completed", "jobs_started",
    "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
    "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
    "util_standard", "util_bigmem", "util_gpu_384", "util_gpu_768", "util_gpu_1536",
    "invalid_action_count", "invalid_action_rate",
    "throughput_jobs_per_hour", "wait_time_std_h",
    "p95_wait_time_h", "jain_fairness_index", "total_inference_time_s", "avg_inference_time_ms",
    "p50_inference_time_ms", "p95_inference_time_ms", "p99_inference_time_ms",
    "pct_action_standard", "pct_action_bigmem", "pct_action_gpu_384",
    "pct_action_gpu_768", "pct_action_gpu_1536",
    "defer_requested", "defer_executed", "defer_forced",
    "defer_request_rate", "defer_forced_rate",
]


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_results_table(results: dict, title: str = "RESULTS"):
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)
    print(f"{'Method':<25} {'Wait(h)':>8} {'Slowdown':>9} "
          f"{'CoreW%':>8} {'MemW%':>7} {'GPUW%':>7} "
          f"{'Std%':>6} {'Big%':>6} {'G384%':>6} {'G768%':>7} {'G1536%':>8} "
          f"{'Defer%':>7} {'Forced%':>8} "
          f"{'InferMs':>10} {'Jobs':>7}")
    print("-" * 110)
    for method, m in results.items():
        print(f"{method:<25} "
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
              f"{m.get('defer_request_rate', 0):>7.1f} "
              f"{m.get('defer_forced_rate',  0):>8.1f} "
              f"{m.get('avg_inference_time_ms', 0):>10.3f} "
              f"{int(m.get('jobs_completed', 0)):>7}")

def print_ppo_vs_fcfs(averaged: dict, ppo_label: str = "PPO"):
    if ppo_label not in averaged:
        return
    print("\n" + "=" * 110)
    print(f"{ppo_label} vs FCFS+FirstFit  (averaged across all windows)")
    print("=" * 110)
    ppo  = averaged[ppo_label]
    base = averaged.get("FCFS+FirstFit", {})
    for metric, label in [
        ("avg_wait_time_h",    "Wait time    "),
        ("avg_slowdown",       "Slowdown     "),
        ("avg_core_waste_pct", "Core waste   "),
        ("avg_mem_waste_pct",  "Memory waste "),
        ("avg_gpu_waste_pct",  "GPU waste    "),
        ("total_inference_time_s", "Total inference time (s)"),
        ("avg_inference_time_ms", "Avg inference time (ms)"),
        ("p50_inference_time_ms", "P50 inference time (ms)"),
        ("p95_inference_time_ms", "P95 inference time (ms)"),
        ("p99_inference_time_ms", "P99 inference time (ms)"),
    ]:
        bv, pv = base.get(metric, 0), ppo.get(metric, 0)
        if bv > 0:
            imp  = (bv - pv) / bv * 100
            sign = "↓ better" if imp > 0 else "↑ worse"
            print(f"  {label}: {imp:+.1f}%  ({bv:.3f} → {pv:.3f})  {sign}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("\n" + "=" * 76)
    print("KESTREL STRATIFIED EVALUATION - PPO / DQN vs Baselines")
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
    print(f"Period              : {info['test_start']} → {info['test_end']}")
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

    # ── Init Ray ─────────────────────────────────────────────────────────
    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)
    print("\nLoading test dataset...")
    data_ref, _ = load_dataset(test_path)

    # ── Load policy ───────────────────────────────────────
    action_fn  = None
    ppo_label  = "PPO"
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path, "PPO_kestrel-scheduler_109a3*")
            print("\nLoading PPO policy (once, reused across all windows)...")
            action_fn, _ = load_set_transformer_policy(checkpoint, SetTransformerScheduler, "set_transformer_kestrel")
        except Exception as e:
            print(f"WARNING: Could not load PPO policy - {e}\n"
                  f"Running baselines only.\n")


    # ── Run all windows ───────────────────────────────────────────────────────
    all_window_results = []
    methods_seen       = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_plot = RESULTS_DIR / f"plots23_{timestamp}"
    dir_plot.mkdir(parents=True, exist_ok=True)

    for w_idx, (start, label, period) in enumerate(zip(starts, win_labels, period_ids)):
        t_win = time.time()
        print(f"\n{'-' * 76}")
        print(f"WINDOW {w_idx+1}/{n_windows} [{label}]  Period {period}  "
              f"jobs [{start:,} → {start + args.episode_jobs:,}]")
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
            env = KestrelHPCEnv(dict(env_config))
            render_path = dir_plot / f"render_ppo_{label}.txt"
            m = run_episode_with_action_fn(action_fn, env, render_path)
            m   = enrich_metrics(m, env)
            window_results[ppo_label] = m
            if ppo_label not in methods_seen:
                methods_seen.append(ppo_label)
            print(f"  [1] {ppo_label:<20} ✓  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"slowdown={m['avg_slowdown']:.2f}  "
                  f"jobs={m['jobs_completed']}  "
                  f"({time.time()-t0:.0f}s)")

        # Baselines
        start_n = 2 if action_fn else 1
        for i, (name, fn) in enumerate(baselines.items(), start_n):
            t0  = time.time()
            env = KestrelHPCEnv(dict(env_config))
            m   = fn(env)
            m   = enrich_metrics(m, env)
            window_results[name] = m
            if name not in methods_seen:
                methods_seen.append(name)
            print(f"  [{i}] {name:<20} ✓  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"slowdown={m['avg_slowdown']:.2f}  "
                  f"jobs={m['jobs_completed']}  "
                  f"({time.time()-t0:.0f}s)")

        all_window_results.append(window_results)
        elapsed   = time.time() - t_start_total
        remaining = elapsed / (w_idx + 1) * (n_windows - w_idx - 1)
        print(f"  Window done in {time.time()-t_win:.0f}s  |  "
              f"Elapsed: {elapsed/60:.1f}min  |  ETA: {remaining/60:.1f}min")

    ray.shutdown()

    # ── Aggregate and report ──────────────────────────────────────────────────
    averaged  = aggregate_windows(all_window_results, SCALAR_KEYS)
    by_period = aggregate_by_period(all_window_results, period_ids, args.n_periods, SCALAR_KEYS)

    print_results_table(averaged, title=f"AVERAGED RESULTS ({n_windows} windows x "
                                         f"{args.episode_jobs:,} jobs) - PPO ")
    print_ppo_vs_fcfs(averaged, ppo_label)
    print_distribution(all_window_results, methods_seen,
                       metric="avg_wait_time_h", label="Wait time (h)")
    print_distribution(all_window_results, methods_seen,
                       metric="avg_slowdown",    label="Slowdown")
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
                sl = by_period[p][method].get("avg_slowdown", 0)
                print(f"    {method:<25}  wait={wt:.2f}h  slowdown={sl:.2f}")

    # Per-window table
    print(f"\n{'-' * 76}")
    print("PER-WINDOW DETAIL  [wait_h]")
    print(f"{'-' * 76}")
    header = f"{'Method':<25}" + "".join(f"  {lbl:>6}" for lbl in win_labels)
    print(header)
    for method in methods_seen:
        row = f"{method:<25}"
        for wr in all_window_results:
            if method in wr:
                row += f"  {wr[method]['avg_wait_time_h']:>5.1f}h"
        print(row)

    # ── Save results ──────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
   

    dir_plot = RESULTS_DIR / f"plots23_{timestamp}"
    dir_plot.mkdir(parents=True, exist_ok=True)
    per_window_path = dir_plot / f"eval23_per_window_{timestamp}.json"
    with open(per_window_path, "w") as f:
        json.dump([{
            "window":    i + 1,
            "label":     win_labels[i],
            "period":    period_ids[i],
            "start_idx": s,
            "end_idx":   s + args.episode_jobs,
            "results": {
                method: {k: v for k, v in m.items() if k in SCALAR_KEYS or k == "action_counts"}
                for method, m in wr.items()
            }
        } for i, (s, wr) in enumerate(zip(starts, all_window_results))], f, indent=2)

    avg_path = dir_plot / f"eval23_averaged_{timestamp}.json"
    with open(avg_path, "w") as f:
        json.dump({
            method: {k: v for k, v in m.items() if k in SCALAR_KEYS or k == "action_counts"}
            for method, m in averaged.items()
        }, f, indent=2)

    period_path = dir_plot / f"eval23_by_period_{timestamp}.json"
    with open(period_path, "w") as f:
        json.dump({
            str(p): {
                method: {k: v for k, v in m.items() if k in SCALAR_KEYS or k == "action_counts"}
                for method, m in period_data.items()
            }
            for p, period_data in by_period.items()
        }, f, indent=2)

    print(f"\n  Per-window  : {per_window_path}")
    print(f"  Averaged    : {avg_path}")
    print(f"  By period   : {period_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    try:
        from src.evaluation.kestrel_visualizations import plot_comparison, _plot_per_window_wait
        plots_dir = RESULTS_DIR / f"plots23_{timestamp}"
        plots_dir.mkdir(parents=True, exist_ok=True)
        plot_comparison(averaged, plots_dir, action_labels=ACTION_LABELS_SIMPLE)
        _plot_per_window_wait(averaged, all_window_results, starts, plots_dir, win_labels)
        print(f"  Plots       : {plots_dir}")
    except Exception as e:
        print(f"  Plots skipped: {e}")

    total_time = time.time() - t_start_total
    print(f"\n  Total time  : {total_time/60:.1f} min")
    print("\n" + "=" * 76)
    print("STRATIFIED EVALUATION COMPLETE - PPO / DQN vs Baselines")
    print("=" * 76)


if __name__ == "__main__":
    main()