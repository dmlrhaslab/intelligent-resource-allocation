"""
14.1_eagle_evaluation_stratified.py
====================================
Stratified evaluation of the SetTransformer PPO agent (base, always evaluated)
vs baselines on the Eagle test set. Optionally also evaluates a DQN checkpoint
side by side, in the same windows, with --dqn.

Usage:
    python scripts/14.1_eagle_evaluation_stratified.py
    python scripts/14.1_eagle_evaluation_stratified.py --n-periods 3 --windows-per-period 3
    python scripts/14.1_eagle_evaluation_stratified.py --episode-jobs 5000 --warmup 0.6
    python scripts/14.1_eagle_evaluation_stratified.py --baselines-only
    python scripts/14.1_eagle_evaluation_stratified.py --checkpoint checkpoints/my_exp
    python scripts/14.1_eagle_evaluation_stratified.py --dqn
    python scripts/14.1_eagle_evaluation_stratified.py --dqn --dqn-checkpoint checkpoints/dqn_eagle_v2
"""

import sys
import json
import argparse
import contextlib
import pickle
import time
from pathlib import Path
from datetime import datetime

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.eagle_metrics import EagleHPCEnvWithMetrics
from src.evaluation.eagle_baselines import SIMPLE_EAGLE_BASELINES as baselines
from src.evaluation.eval_common import (
    load_split_info, load_dataset, compute_stratified_starts,
    find_best_checkpoint, load_set_transformer_policy,
    run_episode_with_action_fn, reset_seeds, print_distribution,
    aggregate_windows, aggregate_by_period,
)

from src.models.set_transformer_eagle_ppo import SetTransformerScheduler as EagleSchedulerPPO
from src.models.set_transformer_eagle_dqn import SetTransformerSchedulerDQN as EagleSchedulerDQN

PROJECT_ROOT   = Path(__file__).parent.parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "Eagle" / "processed" / "split_infoEagle.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "eagle" / "evaluation"


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Stratified evaluation of SetTransformer PPO (base) [+ DQN] scheduler on Eagle test set"
    )
    p.add_argument("--episode-jobs",       type=int,   default=10_000,
                   help="Jobs per evaluation window (default: 10,000)")
    p.add_argument("--n-periods",          type=int,   default=5,
                   help="Number of temporal periods to stratify over (default: 3)")
    p.add_argument("--windows-per-period", type=int,   default=5,
                   help="Evaluation windows sampled per period (default: 3 → 9 total)")
    p.add_argument("--checkpoint",         type=str,   default=None,
                   help="Path to PPO checkpoint dir or experiment. Auto-detects latest if omitted.")
    p.add_argument("--dqn",                action="store_true",
                   help="Also evaluate a DQN checkpoint alongside PPO, in the same windows")
    p.add_argument("--dqn-checkpoint",     type=str,   default=None,
                   help="Path to DQN checkpoint dir or experiment (only used with --dqn). "
                        "Auto-detects latest if omitted.")
    p.add_argument("--baselines-only",     action="store_true",
                   help="Skip PPO (and DQN) and run baselines only")
    p.add_argument("--warmup",             type=float, default=0.0,
                   help="Pre-fill cluster to this utilization before each window "
                        "(0.0 = disabled, 0.7 = 70%% occupied).")
    return p.parse_args()


# ── Policy loading ─────────

def load_ppo_policy(checkpoint_path: Path):
    return load_set_transformer_policy(
        checkpoint_path, EagleSchedulerPPO, "set_transformer_eagle_ppo",
    )  # default output_layer_key="logits_layer.weight", no extra model_kwargs


def load_dqn_policy(checkpoint_path: Path):
    return load_set_transformer_policy(
        checkpoint_path, EagleSchedulerDQN, "set_transformer_eagle_dqn",
        output_layer_key="q_layer.weight",
        model_kwargs={"q_hiddens": [], "dueling": False},
    )

def _make_simple_step_hook():
    stats = {"invalid_count": 0, "action_counts": {}}

    def hook(action, obs, env):
        mask = obs["action_mask"]
        if mask[action] == 0:
            stats["invalid_count"] += 1
            valid  = np.where(mask > 0)[0]
            action = int(np.random.choice(valid)) if len(valid) > 0 else 0
        stats["action_counts"][action] = stats["action_counts"].get(action, 0) + 1
        return action

    return hook, stats


def run_policy_on_window(action_fn, env, render_path=None) -> dict:
    hook, stats = _make_simple_step_hook()
    m = run_episode_with_action_fn(action_fn, env, render_path=render_path, step_hook=hook)
    m["action_counts"] = stats["action_counts"]
    m.setdefault("_runner_invalid_count", stats["invalid_count"])
    return m


# ── Metrics ───────────────────────────────────────────────────────────────────

SCALAR_KEYS = [
    "jobs_completed", "jobs_started",
    "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
    "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
    "util_standard", "util_large", "util_huge", "util_gpu",
    "invalid_action_count", "invalid_action_rate",
    "throughput_jobs_per_hour", "wait_time_std_h",
    "p95_wait_time_h", "jain_fairness_index",
    "total_inference_time_s", "avg_inference_time_ms",
    "p50_inference_time_ms", "p95_inference_time_ms", "p99_inference_time_ms",
    "mean_defer_walltime_h", "mean_alloc_walltime_h", 
    "mean_defer_nodes", "mean_alloc_nodes", "mean_defer_mem_gb", 
    "mean_alloc_mem_gb", "n_defer_decisions", "n_alloc_decisions",
    "pct_action_standard", "pct_action_large", 
    "pct_action_huge", "pct_action_gpu", "pct_action_defer",
    "defer_requested", "defer_executed", "defer_forced",
    "defer_request_rate", "defer_executed_rate", "defer_forced_rate",
]


# ── Reporting ─────────────────────────────────────

def print_results_table(results: dict, title: str = "RESULTS"):
    print("\n" + "=" * 138)
    print(title)
    print("=" * 138)
    print(f"{'Method':<20} {'Wait(h)':>8} {'P95Wait':>8} {'Slowdown':>9} "
          f"{'CoreW%':>8} {'MemW%':>7} {'Fairness':>9} "
          f"{'Std%':>6} {'Lrg%':>6} {'Hug%':>6} {'GPU%':>6}  "
          f"{'avgInf':>6} {'Jobs':>7} "
          f"{'DefR':>5} {'DefE':>5} {'DefF':>6}")
    print("-" * 138)
    for method, m in results.items():
        print(f"{method:<20} "
              f"{m.get('avg_wait_time_h',    0):>8.2f} "
              f"{m.get('p95_wait_time_h',    0):>8.2f} "
              f"{m.get('avg_slowdown',       0):>9.2f} "
              f"{m.get('avg_core_waste_pct', 0):>8.1f} "
              f"{m.get('avg_mem_waste_pct',  0):>7.1f} "
              f"{m.get('jain_fairness_index',0):>9.3f} "
              f"{m.get('util_standard',      0)*100:>6.1f} "
              f"{m.get('util_large',         0)*100:>6.1f} "
              f"{m.get('util_huge',          0)*100:>6.1f} "
              f"{m.get('util_gpu',           0)*100:>6.1f} "
              f"{m.get('avg_inference_time_ms', 0):>6.1f} "
              f"{int(m.get('jobs_completed', 0)):>7} "
              f"{int(m.get('defer_requested', 0)):>5} "
              f"{int(m.get('defer_executed', 0)):>5} "
              f"{int(m.get('defer_forced', 0)):>6}")


def print_vs_fcfs(averaged: dict, method_name: str):
    """Generalized from print_ppo_vs_fcfs - works for PPO or DQN against First-Fit."""
    if method_name not in averaged:
        return
    print("\n" + "=" * 105)
    print(f"{method_name} vs First-Fit  (averaged across all windows)")
    print("=" * 105)
    m    = averaged[method_name]
    base = averaged.get("First-Fit", {})
    for metric, label, higher_better in [
        ("avg_wait_time_h",     "Wait time     ", False),
        ("p95_wait_time_h",     "P95 wait time ", False),
        ("avg_slowdown",        "Slowdown      ", False),
        ("avg_core_waste_pct",  "Core waste    ", False),
        ("avg_mem_waste_pct",   "Memory waste  ", False),
        ("jain_fairness_index", "Fairness      ", True),
    ]:
        bv, pv = base.get(metric, 0), m.get(metric, 0)
        if bv > 0:
            imp  = (bv - pv) / bv * 100
            if higher_better:
                imp = -imp
            sign = "↓ better" if imp > 0 else "↑ worse"
            print(f"  {label}: {imp:+.1f}%  ({bv:.3f} → {pv:.3f})  {sign}")


def print_ppo_vs_dqn(averaged: dict):
    if "PPO" not in averaged or "DQN" not in averaged:
        return
    print("\n" + "=" * 105)
    print("PPO vs DQN  (direct comparison, averaged across all windows)")
    print("=" * 105)
    ppo, dqn = averaged["PPO"], averaged["DQN"]
    for metric, label, higher_better in [
        ("avg_wait_time_h",     "Wait time     ", False),
        ("p95_wait_time_h",     "P95 wait time ", False),
        ("avg_slowdown",        "Slowdown      ", False),
        ("avg_core_waste_pct",  "Core waste    ", False),
        ("avg_mem_waste_pct",   "Memory waste  ", False),
        ("jain_fairness_index", "Fairness      ", True),
        ("invalid_action_rate", "Invalid rate  ", False),
    ]:
        pv, dv = ppo.get(metric, 0), dqn.get(metric, 0)
        winner = "PPO" if (pv < dv) != higher_better else "DQN"
        print(f"  {label}: PPO={pv:.3f}  DQN={dv:.3f}   -> {winner} better")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("\n" + "=" * 76)
    print("EAGLE SETTRANSFORMER - STRATIFIED EVALUATION")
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
    print(f"DQN comparison      : {'enabled' if args.dqn else 'disabled (use --dqn to enable)'}")
    print(f"Warmup utilization  : {args.warmup:.0%}" if args.warmup > 0
          else "Warmup utilization  : disabled")
    print(f"\nEvaluation windows:")
    for s, lbl, pid in zip(starts, win_labels, period_ids):
        print(f"  [{lbl}] Period {pid}  jobs [{s:,} → {s + args.episode_jobs:,}]")

    t_start_total = time.time()

    import ray
    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)
    print("\nLoading test dataset...")
    data_ref, _ = load_dataset(test_path)

    # PPO - the base model, loaded unless --baselines-only
    ppo_action_fn = None
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path, "PPO_eagle-scheduler_afc35*", "PPO")
            print("\nLoading PPO policy (once, reused across all windows)...")
            ppo_action_fn, _ = load_ppo_policy(checkpoint)
        except Exception as e:
            print(f"WARNING: Could not load PPO - {e}\n")

    # DQN - opt-in via --dqn, evaluated in the same windows as PPO
    dqn_action_fn = None
    if args.dqn and not args.baselines_only:
        try:
            cp_path    = Path(args.dqn_checkpoint) if args.dqn_checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path, "DQN_eagle-scheduler_*", "DQN")
            print("\nLoading DQN policy (once, reused across all windows)...")
            dqn_action_fn, _ = load_dqn_policy(checkpoint)
        except Exception as e:
            print(f"WARNING: Could not load DQN - {e}\n")

    # ── Run all windows ───────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_window_results = []
    methods_seen       = []
    timestamp          = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_plot = RESULTS_DIR / f"plots14_{timestamp}"
    dir_plot.mkdir(parents=True, exist_ok=True)

    for w_idx, (start, label, period) in enumerate(zip(starts, win_labels, period_ids)):
        t_win = time.time()

        print(f"\n{'-' * 76}")
        print(f"WINDOW {w_idx+1}/{n_windows} [{label}]  Period {period}  "
              f"jobs [{start:,} → {start + args.episode_jobs:,}]")
        print(f"{'-' * 76}")

        env_config = {
            "data_ref":                data_ref,
            "window_size":             32,
            "max_jobs_episode":        args.episode_jobs,
            "backfill_enabled":        True,
            "eval_start_idx":          start,
            "warmup_node_utilization": args.warmup,
            "warmup_seed":             None,
        }
        window_results = {}
        next_idx = 1

        # PPO always first (base), DQN second if enabled
        for method_name, action_fn in [("PPO", ppo_action_fn), ("DQN", dqn_action_fn)]:
            if action_fn is None:
                continue
            reset_seeds()
            t0          = time.time()
            env         = EagleHPCEnvWithMetrics(dict(env_config))
            render_path = dir_plot / f"render_{label}_{method_name}.txt"
            m           = run_policy_on_window(action_fn, env, render_path=render_path)
            window_results[method_name] = m
            if method_name not in methods_seen:
                methods_seen.append(method_name)
            print(f"  [{next_idx}] {method_name:<12}✓  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"p95={m['p95_wait_time_h']:.2f}h  "
                  f"fairness={m['jain_fairness_index']:.3f}  "
                  f"jobs={m['jobs_completed']}  "
                  f"invalids={m.get('invalid_action_count', m.get('_runner_invalid_count', 0))}  "
                  f"({time.time()-t0:.0f}s)")
            print(f"    Render → {render_path}")
            next_idx += 1

        # Baselines
        for name, fn in baselines.items():
            reset_seeds()
            t0  = time.time()
            env = EagleHPCEnvWithMetrics(dict(env_config))
            m   = fn(env)
            window_results[name] = m
            if name not in methods_seen:
                methods_seen.append(name)
            print(f"  [{next_idx}] {name:<15} ✓  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"p95={m['p95_wait_time_h']:.2f}h  "
                  f"fairness={m['jain_fairness_index']:.3f}  "
                  f"jobs={m['jobs_completed']}  "
                  f"({time.time()-t0:.0f}s)")
            next_idx += 1

        all_window_results.append(window_results)
        elapsed   = time.time() - t_start_total
        remaining = elapsed / (w_idx + 1) * (n_windows - w_idx - 1)
        print(f"  Window done in {time.time()-t_win:.0f}s  |  "
              f"Elapsed: {elapsed/60:.1f}min  |  ETA: {remaining/60:.1f}min")

    ray.shutdown()

    # ── Aggregate ─────────────────────────────────────────────────────────────
    averaged  = aggregate_windows(all_window_results, SCALAR_KEYS)
    by_period = aggregate_by_period(all_window_results, period_ids, args.n_periods, SCALAR_KEYS)

    # ── Report ─────────────────────────────────────
    print_results_table(averaged, title=f"AVERAGED RESULTS ({n_windows} windows x "
                                         f"{args.episode_jobs:,} jobs)")
    print_vs_fcfs(averaged, "PPO")
    print_vs_fcfs(averaged, "DQN")
    print_ppo_vs_dqn(averaged)
    print_distribution(all_window_results, methods_seen,
                       metric="avg_wait_time_h", label="Wait time (h)")
    print_distribution(all_window_results, methods_seen,
                       metric="p95_wait_time_h", label="P95 wait time (h)")
    print_distribution(all_window_results, methods_seen,
                       metric="avg_slowdown",    label="Slowdown")

    # Per-period breakdown
    print(f"\n{'-' * 76}")
    print("PER-PERIOD BREAKDOWN  [avg_wait_time_h]")
    print(f"{'-' * 76}")
    for p in sorted(by_period.keys()):
        print(f"  Period {p}:")
        for method in methods_seen:
            if method in by_period[p]:
                wt  = by_period[p][method].get("avg_wait_time_h", 0)
                p95 = by_period[p][method].get("p95_wait_time_h", 0)
                sl  = by_period[p][method].get("avg_slowdown", 0)
                print(f"    {method:<20}  wait={wt:.2f}h  p95={p95:.2f}h  "
                      f"slowdown={sl:.2f}")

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

    # ── Save  ───────────────────────────
    per_window_path = dir_plot / f"eval14_per_window_{timestamp}.json"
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

    avg_path = dir_plot / f"eval14_averaged_{timestamp}.json"
    with open(avg_path, "w") as f:
        json.dump({
            method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
            for method, m in averaged.items()
        }, f, indent=2)

    period_path = dir_plot / f"eval14_by_period_{timestamp}.json"
    with open(period_path, "w") as f:
        json.dump({
            str(p): {
                method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
                for method, m in period_data.items()
            }
            for p, period_data in by_period.items()
        }, f, indent=2)

    print(f"\n  Per-window  : {per_window_path}")
    print(f"  Averaged    : {avg_path}")
    print(f"  By period   : {period_path}")

    # ── Plots ─────────────────────────────────────────────
    print(f"\n{'-' * 76}")
    print("Generating plots...")
    try:
        from src.evaluation.eagle_visualizations import plot_comparison, _plot_per_window_wait
        plot_comparison(averaged, dir_plot)
        _plot_per_window_wait(averaged, all_window_results, starts, dir_plot)
        print(f"  Plots       : {dir_plot}")
    except Exception as e:
        print(f"  Plots skipped: {e}")

    total_time = time.time() - t_start_total
    print(f"\n  Total time  : {total_time/60:.1f} min")
    print("\n" + "=" * 76)
    print("STRATIFIED EVALUATION COMPLETE")
    print("=" * 76)

if __name__ == "__main__":
    main()