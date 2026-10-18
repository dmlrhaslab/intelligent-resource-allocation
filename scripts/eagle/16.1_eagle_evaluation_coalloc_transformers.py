"""
16.1_eagle_evaluation_coalloc_transformers.py
================================
Stratified evaluation of the SetTransformer PPO co-allocation agent (base,
always evaluated) [+ DQN, via --dqn] vs baselines on the Eagle test set.

Usage:
    python scripts/16.1_eagle_evaluation_coalloc_transformers.py
    python scripts/16.1_eagle_evaluation_coalloc_transformers.py --n-periods 3 --windows-per-period 3
    python scripts/16.1_eagle_evaluation_coalloc_transformers.py --baselines-only
    python scripts/16.1_eagle_evaluation_coalloc_transformers.py --dqn
    python scripts/16.1_eagle_evaluation_coalloc_transformers.py --dqn --dqn-checkpoint checkpoints/dqn_eagle_coalloc_v2
"""

import sys
import json
import argparse
import time
from pathlib import Path
from datetime import datetime

import ray
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.eagle_env_coalloc import (
    EagleHPCEnvCoalloc,
    ACTION_TO_POOL_SLOT,
    DEFER_ACTION,
    N_ACTIONS,
)

from src.evaluation.eagle_baselines_coalloc import COALLOC_BASELINES as baselines
from src.evaluation.eagle_visualizations import plot_comparison, save_metrics, _plot_per_window_wait
from src.evaluation.eval_common import (
    load_split_info, load_dataset, compute_stratified_starts,
    find_best_checkpoint, load_set_transformer_policy,
    run_episode_with_action_fn, reset_seeds, print_distribution,
    aggregate_windows, aggregate_by_period,
)
from src.models.set_transformer_eagle_ppo import SetTransformerScheduler
from src.models.set_transformer_eagle_dqn import SetTransformerSchedulerDQN

PROJECT_ROOT   = Path(__file__).parent.parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "Eagle" / "processed" / "split_infoEagle_coalloc.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "eagle" / "evaluation_coalloc"


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Stratified evaluation of SetTransformer PPO (base) [+ DQN] "
                     "co-allocation scheduler on Eagle test set"
    )
    p.add_argument("--episode-jobs",       type=int, default=10_000,
                    help="Jobs per evaluation window (default: 20,000)")
    p.add_argument("--n-periods",          type=int, default=5,
                    help="Number of temporal periods to stratify over (default: 5)")
    p.add_argument("--windows-per-period", type=int, default=5,
                    help="Evaluation windows sampled per period (default: 3 -> 9 total)")
    p.add_argument("--checkpoint",         type=str, default=None,
                    help="Path to PPO checkpoint dir or experiment. Auto-detects latest if omitted.")
    p.add_argument("--dqn",                action="store_true",
                    help="Also evaluate a DQN co-allocation checkpoint alongside PPO, in the same windows")
    p.add_argument("--dqn-checkpoint",     type=str, default=None,
                    help="Path to DQN checkpoint dir or experiment (only used with --dqn). "
                         "Auto-detects latest if omitted.")
    p.add_argument("--baselines-only",     action="store_true")
    p.add_argument("--warmup-nodes", type=float, default=0.00,
                help="Fraction of each pool's nodes occupied at window start "
                     "(0 disables). Whole nodes only.")
    return p.parse_args()


# ── Policy loading ─────────

def load_ppo_policy(checkpoint_path: Path):
    return load_set_transformer_policy(
        checkpoint_path, SetTransformerScheduler, "set_transformer_eval_ppo",
    )  # default output_layer_key="logits_layer.weight", no extra model_kwargs


def load_dqn_policy(checkpoint_path: Path):
    return load_set_transformer_policy(
        checkpoint_path, SetTransformerSchedulerDQN, "set_transformer_eval_dqn",
        output_layer_key="q_layer.weight",
        model_kwargs={"q_hiddens": [], "dueling": False},
    )

def _make_coalloc_step_hook():
    stats = {
        "invalid_count": 0, "half_count": 0, "coloc_count": 0, "defer_count": 0,
        "action_counts": {i: 0 for i in range(N_ACTIONS)},
    }

    def hook(action, obs, env):
        mask = obs["action_mask"]
        if mask[action] == 0:
            stats["invalid_count"] += 1
            valid  = np.where(mask > 0)[0]
            action = int(valid[0]) if len(valid) > 0 else action

        stats["action_counts"][action] = stats["action_counts"].get(action, 0) + 1

        if action == DEFER_ACTION:
            stats["defer_count"] += 1
        else:
            pool, slot = ACTION_TO_POOL_SLOT[action]
            if slot == "half":
                stats["half_count"] += 1
                if env.pool_nodes_mixed.get(pool, 0) > 0:
                    stats["coloc_count"] += 1

        return action

    return hook, stats


def run_policy_on_window(action_fn, env: EagleHPCEnvCoalloc, render_path=None) -> dict:
    """Roll out a policy (PPO or DQN) on one evaluation window."""
    hook, stats = _make_coalloc_step_hook()
    m = run_episode_with_action_fn(action_fn, env, render_path=render_path, step_hook=hook)

    steps = m["steps"]
    m["invalid_action_count"] = stats["invalid_count"]
    m["invalid_action_rate"]  = stats["invalid_count"] / max(steps, 1)
    m["defer_rate"]           = stats["defer_count"] / max(steps, 1)
    m["action_counts"]        = stats["action_counts"]
    return m


# ── Results helpers ───────────────────────────────────────────────────────────

SCALAR_KEYS = [
    "jobs_completed", "jobs_started",
    "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
    "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
    "half_slot_rate", "colocation_rate", "defer_rate",
    "invalid_action_count", "invalid_action_rate", "total_inference_time_s",
    "avg_inference_time_ms", "p50_inference_time_ms", "p95_inference_time_ms",
    "p99_inference_time_ms", "mean_defer_walltime_h", "mean_alloc_walltime_h",
    "mean_defer_nodes", "mean_alloc_nodes", "mean_defer_mem_gb", "mean_alloc_mem_gb", 
    "n_defer_decisions", "n_alloc_decisions",
]

def print_results(averaged: dict, title: str = "RESULTS"):
    col_w = 10
    print(f"\n{'=' * 115}")
    print(title)
    print(f"{'=' * 115}")
    print(f"{'Method':<22} {'Wait(h)':>{col_w}} {'Slowdown':>{col_w}} "
          f"{'CoreW%':>{col_w}} {'MemW%':>{col_w}} "
          f"{'Half%':>{col_w}} {'ColocR%':>{col_w}} "
          f"{'Defer%':>{col_w}} {'Invalids':>{col_w}}")
    print("-" * 115)

    for method, m in averaged.items():
        wait  = m.get("avg_wait_time_h",    0.0)
        slow  = m.get("avg_slowdown",        0.0)
        core  = m.get("avg_core_waste_pct",  0.0)
        mem   = m.get("avg_mem_waste_pct",   0.0)
        half  = m.get("half_slot_rate",      0.0) * 100
        coloc = m.get("colocation_rate",     0.0) * 100
        defer = m.get("defer_rate",          0.0) * 100
        inv   = int(m.get("invalid_action_count", 0))
        print(f"{method:<22} {wait:>{col_w}.2f} {slow:>{col_w}.3f} "
              f"{core:>{col_w}.1f} {mem:>{col_w}.1f} "
              f"{half:>{col_w}.1f} {coloc:>{col_w}.1f} "
              f"{defer:>{col_w}.1f} {inv:>{col_w}}")

    print(f"{'=' * 115}")


def print_vs_fcfs(averaged: dict, method_name: str):
    if method_name not in averaged:
        return
    base = averaged.get("FCFS+FirstFit", {})
    if not base:
        return
    m = averaged[method_name]
    print(f"\n{'=' * 65}")
    print(f"{method_name} vs FCFS+FirstFit")
    print(f"{'=' * 65}")
    for key, label in [
        ("avg_wait_time_h",    "Wait time    "),
        ("avg_slowdown",       "Slowdown     "),
        ("avg_core_waste_pct", "Core waste   "),
        ("avg_mem_waste_pct",  "Memory waste "),
    ]:
        if key in m and key in base and base[key] != 0:
            diff  = (base[key] - m[key]) / abs(base[key]) * 100
            arrow = "↓ better" if diff > 0 else "↑ worse"
            print(f"  {label}: {diff:+.1f}%  ({base[key]:.3f} → {m[key]:.3f})  {arrow}")
    print(f"\n  {method_name} half-slot rate : {m.get('half_slot_rate', 0)*100:.1f}%")
    print(f"  {method_name} colocation rate: {m.get('colocation_rate', 0)*100:.1f}%  "
          f"(of half-slot steps)")
    print(f"  {method_name} defer rate     : {m.get('defer_rate', 0)*100:.1f}%  "
          f"(of all steps)")


def print_ppo_vs_dqn(averaged: dict):
    if "PPO" not in averaged or "DQN" not in averaged:
        return
    print(f"\n{'=' * 65}")
    print("PPO vs DQN  (direct comparison, averaged across all windows)")
    print(f"{'=' * 65}")
    ppo, dqn = averaged["PPO"], averaged["DQN"]
    for metric, label in [
        ("avg_wait_time_h",     "Wait time      "),
        ("avg_slowdown",        "Slowdown       "),
        ("avg_core_waste_pct",  "Core waste     "),
        ("avg_mem_waste_pct",   "Memory waste   "),
        ("half_slot_rate",      "Half-slot rate "),
        ("colocation_rate",     "Colocation rate"),
        ("defer_rate",          "Defer rate     "),
        ("invalid_action_rate", "Invalid rate   "),
    ]:
        pv, dv = ppo.get(metric, 0), dqn.get(metric, 0)
        winner = "PPO" if pv < dv else "DQN"
        print(f"  {label}: PPO={pv:.3f}  DQN={dv:.3f}   -> {winner} lower")


def print_inference_latency(averaged: dict, method_name: str):
    if method_name not in averaged:
        return
    m = averaged[method_name]
    print(f"\n{'=' * 65}")
    print(f"{method_name} Inference Latency")
    print(f"{'=' * 65}")
    print(f"  Total inference time : {m.get('total_inference_time_s', 0.0):.2f} s")
    print(f"  Avg per step         : {m.get('avg_inference_time_ms', 0.0):.3f} ms")
    print(f"  P50 (median)         : {m.get('p50_inference_time_ms', 0.0):.3f} ms")
    print(f"  P95                  : {m.get('p95_inference_time_ms', 0.0):.3f} ms")
    print(f"  P99                  : {m.get('p99_inference_time_ms', 0.0):.3f} ms")


# ── obs_dim compatibility probe ───────────────────────────────────────────────

def probe_obs_dim(ckpt_obs_dim: int, env_config: dict, label: str = "PPO"):
    probe_cfg = {**env_config, "max_jobs_episode": 10, "eval_start_idx": 0, "warmup_node_utilization": None}
    probe_env = EagleHPCEnvCoalloc(probe_cfg)
    obs_d, _  = probe_env.reset()
    env_obs_dim = len(obs_d["obs"])

    print(f"\n  [{label}] Checkpoint obs_dim  = {ckpt_obs_dim}")
    print(f"  [{label}] Environment obs_dim = {env_obs_dim}")
    if ckpt_obs_dim == env_obs_dim:
        print("  OK obs_dim matched\n")
    else:
        print(f"  X Mismatch: diff={ckpt_obs_dim - env_obs_dim:+d}\n")

    return env_obs_dim


# ──  Plot action distribution with half/full breakdown ──────

def _plot_coalloc_action_dist(averaged: dict, output_dir: Path):
    """
    Bar chart of PPO action distribution with half/full colour coding,
    plus a pie chart of full vs half slot usage.
    Only generated when PPO results are present.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    def _bar_color(i):
        if i == DEFER_ACTION:
            return "#95a5a6"
        return "#3498db" if ACTION_TO_POOL_SLOT[i][1] == "full" else "#e74c3c"

    labels = []
    for i in range(N_ACTIONS):
        if i == DEFER_ACTION:
            labels.append("defer")
        else:
            pool, slot = ACTION_TO_POOL_SLOT[i]
            labels.append(f"{pool}\n/{slot}")
    acols = [_bar_color(i) for i in range(N_ACTIONS)]

    for method_name in ("PPO", "DQN"):
        if method_name not in averaged or "action_counts" not in averaged[method_name]:
            continue

        counts = averaged[method_name]["action_counts"]
        vals   = [counts.get(i, 0) for i in range(N_ACTIONS)]
        total  = max(sum(vals), 1)

        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        fig.suptitle(f"{method_name} Action Distribution",
                     fontsize=13, fontweight="bold")

        ax = axes[0]
        bars = ax.bar(range(N_ACTIONS), vals, color=acols, edgecolor="white")
        ax.set_xticks(range(N_ACTIONS))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Number of steps")
        ax.set_title("Assignments per action")
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + total * 0.003,
                        f"{val/total*100:.1f}%",
                        ha="center", va="bottom", fontsize=7)
        legend_patches = [
            mpatches.Patch(color="#3498db", label="Full slot"),
            mpatches.Patch(color="#e74c3c", label="Half slot"),
            mpatches.Patch(color="#95a5a6", label="Defer"),
        ]
        ax.legend(handles=legend_patches, fontsize=9)

        ax = axes[1]
        full_t  = sum(vals[i] for i in range(N_ACTIONS)
                      if i != DEFER_ACTION and ACTION_TO_POOL_SLOT[i][1] == "full")
        half_t  = sum(vals[i] for i in range(N_ACTIONS)
                      if i != DEFER_ACTION and ACTION_TO_POOL_SLOT[i][1] == "half")
        defer_t = vals[DEFER_ACTION]
        pie_vals   = [v for v in [full_t, half_t, defer_t] if v > 0]
        pie_labels = [l for l, v in
                      zip(["Full slots", "Half slots", "Defer"], [full_t, half_t, defer_t])
                      if v > 0]
        pie_colors = [c for c, v in
                      zip(["#3498db", "#e74c3c", "#95a5a6"], [full_t, half_t, defer_t])
                      if v > 0]
        ax.pie(pie_vals, labels=pie_labels, colors=pie_colors,
               autopct="%1.1f%%", startangle=90,
               textprops={"fontsize": 10})
        ax.set_title("Full / Half / Defer usage")

        plt.tight_layout()
        p = output_dir / f"eval_{method_name.lower()}_action_dist.png"
        plt.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Plot → {p}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("\n" + "=" * 76)
    print("EAGLE EVALUATION - Co-allocation (SetTransformer, stratified)")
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
    print(f"Warmup              . {args.warmup_nodes} ")
    print(f"\nEvaluation windows:")
    for s, lbl, pid in zip(starts, win_labels, period_ids):
        print(f"  [{lbl}] Period {pid}  jobs [{s:,} → {s + args.episode_jobs:,}]")

    t_start_total = time.time()

    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)
    print("\nLoading test dataset...")
    data_ref, _ = load_dataset(test_path)

    base_env_config = {
        "data_ref":          data_ref,
        "window_size":       32,
        "max_jobs_episode":  args.episode_jobs,
        "backfill_enabled":  True,
        "warmup_node_utilization": args.warmup_nodes,
        "warmup_verbose":          False,
    }

    ppo_action_fn = None
    dqn_action_fn = None
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path, "PPO_eagle-coalloc_416d3*", "PPO")
            print("\nLoading PPO policy (once, reused across all windows)...")
            ppo_action_fn, ppo_obs_dim = load_ppo_policy(checkpoint)
            probe_obs_dim(ppo_obs_dim, base_env_config, label="PPO")
        except Exception as e:
            print(f"WARNING: Could not load PPO - {e}\n")

        if args.dqn:
            try:
                dqn_cp_path    = Path(args.dqn_checkpoint) if args.dqn_checkpoint else CHECKPOINT_DIR
                dqn_checkpoint = find_best_checkpoint(dqn_cp_path, "DQN_eagle-coalloc_*", "DQN")
                print("\nLoading DQN policy (once, reused across all windows)...")
                dqn_action_fn, dqn_obs_dim = load_dqn_policy(dqn_checkpoint)
                probe_obs_dim(dqn_obs_dim, base_env_config, label="DQN")
            except Exception as e:
                print(f"WARNING: Could not load DQN - {e}\n")

    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_plot   = RESULTS_DIR / f"plots16_{timestamp}"
    dir_plot.mkdir(parents=True, exist_ok=True)

    all_window_results = []
    methods_seen = []

    for w_idx, (start, label, period) in enumerate(zip(starts, win_labels, period_ids)):
        t_win = time.time()
        print(f"\n{'-' * 76}")
        print(f"WINDOW {w_idx+1}/{n_windows} [{label}]  Period {period}  "
              f"jobs [{start:,} → {start + args.episode_jobs:,}]")
        print(f"{'-' * 76}")

        env_config     = {**base_env_config, "eval_start_idx": start}
        window_results = {}
        next_idx = 1

        for method_name, action_fn in [("PPO", ppo_action_fn), ("DQN", dqn_action_fn)]:
            if action_fn is None:
                continue
            reset_seeds()
            env         = EagleHPCEnvCoalloc(dict(env_config))
            render_path = dir_plot / f"render_{label}_{method_name}.txt"
            m           = run_policy_on_window(action_fn, env, render_path=render_path)
            window_results[method_name] = m
            if method_name not in methods_seen:
                methods_seen.append(method_name)
            print(f"  [{next_idx}] {method_name:<12}✓ {m['jobs_completed']} jobs · "
                  f"wait={m['avg_wait_time_h']:.2f}h · "
                  f"half={m['half_slot_rate']*100:.1f}% · "
                  f"coloc={m['colocation_rate']*100:.1f}% · "
                  f"defer={m['defer_rate']*100:.1f}% · "
                  f"invalids={m['invalid_action_count']}  ({m['steps']} steps)")
            next_idx += 1

        for name, fn in baselines.items():
            reset_seeds()
            env = EagleHPCEnvCoalloc(dict(env_config))
            m   = fn(env)
            window_results[name] = m
            if name not in methods_seen:
                methods_seen.append(name)
            print(f"  [{next_idx}] {name:<15} ✓  "
                  f"jobs={m['jobs_completed']}  wait={m['avg_wait_time_h']:.2f}h")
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

    # ── Report ─────────────────────────────────────────────────────────────────
    print_results(averaged, title=f"AVERAGED RESULTS ({n_windows} windows × "
                                   f"{args.episode_jobs:,} jobs)")
    print_vs_fcfs(averaged, "PPO")
    print_vs_fcfs(averaged, "DQN")
    print_ppo_vs_dqn(averaged)
    print_inference_latency(averaged, "PPO")
    print_inference_latency(averaged, "DQN")
    print_distribution(all_window_results, methods_seen,
                        metric="avg_wait_time_h", label="Wait time (h)")
    print_distribution(all_window_results, methods_seen,
                        metric="avg_slowdown", label="Slowdown")

    print(f"\n{'-' * 76}")
    print("PER-PERIOD BREAKDOWN  [avg_wait_time_h]")
    print(f"{'-' * 76}")
    for p in sorted(by_period.keys()):
        print(f"  Period {p}:")
        for method in methods_seen:
            if method in by_period[p]:
                wt = by_period[p][method].get("avg_wait_time_h", 0)
                sl = by_period[p][method].get("avg_slowdown", 0)
                print(f"    {method:<20}  wait={wt:.2f}h  slowdown={sl:.2f}")

    print(f"\n{'-' * 76}")
    print("PER-WINDOW DETAIL  [wait_h]")
    print(f"{'-' * 76}")
    header = f"{'Method':<22}" + "".join(f"  {lbl:>6}" for lbl in win_labels)
    print(header)
    for method in methods_seen:
        row = f"{method:<22}"
        for wr in all_window_results:
            if method in wr:
                row += f"  {wr[method]['avg_wait_time_h']:>5.1f}h"
        print(row)

    # ── Plots ─────────────────────────────────────────────────────────────────
    print(f"\n{'-' * 76}")
    print("Generating plots...")
    viz_metrics = {
        method: {k: v for k, v in m.items() if k not in ("action_counts",)}
        for method, m in averaged.items()
    }
    plot_comparison(viz_metrics, dir_plot)
    save_metrics(viz_metrics, dir_plot / f"eval_averaged_{timestamp}.json")
    _plot_coalloc_action_dist(averaged, dir_plot)
    _plot_per_window_wait(averaged, all_window_results, starts, dir_plot)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    per_win_path = dir_plot / f"eval_per_window_{timestamp}.json"
    with open(per_win_path, "w") as f:
        json.dump([{
            "window":    i + 1,
            "label":     win_labels[i],
            "period":    period_ids[i],
            "start_idx": s,
            "results": {
                method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
                for method, m in wr.items()
            }
        } for i, (s, wr) in enumerate(zip(starts, all_window_results))],
            f, indent=2)

    period_path = dir_plot / f"eval_by_period_{timestamp}.json"
    with open(period_path, "w") as f:
        json.dump({
            str(p): {
                method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
                for method, m in period_data.items()
            }
            for p, period_data in by_period.items()
        }, f, indent=2)

    print(f"\n  Per-window : {per_win_path}")
    print(f"  By period  : {period_path}")
    print(f"  Plots      : {dir_plot}")

    total_time = time.time() - t_start_total
    print(f"\n  Total time  : {total_time/60:.1f} min")
    print("\n" + "=" * 76)
    print("EVALUATION COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()