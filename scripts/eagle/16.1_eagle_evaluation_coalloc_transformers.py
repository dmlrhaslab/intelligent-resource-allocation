"""
23_kestrel_evaluation_transformer.py
=====================================
Evaluate trained PPO SetTransformer agent vs baselines on the Kestrel test set.

Usage:
    python scripts/kestrel/23_kestrel_evaluation_transformer.py
    python scripts/kestrel/23_kestrel_evaluation_transformer.py --eval-starts "50000,150000,250000"
    python scripts/kestrel/23_kestrel_evaluation_transformer.py --baselines-only
    python scripts/kestrel/23_kestrel_evaluation_transformer.py --checkpoint checkpoints/my_exp
    python scripts/kestrel/23_kestrel_evaluation_transformer.py --episode-jobs 5000 --n-windows 5
"""

import sys
import json
import argparse
import contextlib
from pathlib import Path
from datetime import datetime

import ray
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.kestrel_env import (
    KestrelHPCEnv,
    POOL_NAMES,
    POOL_SPECS,
    N_ACTIONS,
    ACTION_TO_POOL,
    ACTION_DEFER,
)
from src.models.set_transformer import SetTransformerScheduler

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

PROJECT_ROOT   = Path(__file__).parent.parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "Kestrel" / "processed" / "split_infoKestrel.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "kestrel" / "evaluation" / f"plots_{timestamp}"

COLORS = {
    "PPO":           "#2ecc71",
    "FCFS+FirstFit": "#3498db",
    "MemoryFitBest": "#a839d4",
    "WorstFit":      "#e74c3c",
    "Random":        "#f39c12",
}


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episode-jobs",   type=int, default=10_000)
    p.add_argument("--n-windows",      type=int, default=3)
    p.add_argument("--eval-starts",    type=str, default=None,
                   help="Comma-separated start indices, e.g. '50000,150000,250000'")
    p.add_argument("--checkpoint",     type=str, default=None)
    p.add_argument("--baselines-only", action="store_true")
    return p.parse_args()


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_split_info():
    with open(SPLIT_INFO) as f:
        return json.load(f)


def load_dataset(parquet_path: str):
    NEEDED_COLS = [
        "submit_time", "wallclock_req", "nodes_req", "processors_req",
        "gpus_req", "mem_req", "qos_enc", "run_time",
    ]
    df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)
    df = df.sort_values("submit_time").reset_index(drop=True)

    t0 = df["submit_time"].min()
    df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")
    df = df.drop(columns=["submit_time"])

    for col in ["wallclock_req", "nodes_req", "processors_req",
                "gpus_req", "mem_req", "run_time", "qos_enc"]:
        df[col] = df[col].astype("float32")

    col_index  = {c: i for i, c in enumerate(df.columns)}
    data_array = df.to_numpy(dtype="float32")
    data_ref   = ray.put({"data": data_array, "col_index": col_index})
    print(f"  Dataset in object store: {data_array.nbytes/1e6:.0f} MB "
          f"({len(data_array):,} jobs)")
    return data_ref, len(data_array)


# ── Checkpoint loading ────────────────────────────────────────────────────────

def find_best_checkpoint(checkpoint_dir: Path) -> Path:
    ppo_dirs = sorted(
        [p for p in checkpoint_dir.glob("*/PPO_eagle*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    ppo_dirs += sorted(
        [p for p in checkpoint_dir.glob("PPO_eagle*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    if not ppo_dirs:
        raise FileNotFoundError(f"No PPO experiment found under {checkpoint_dir}")
    latest_exp  = ppo_dirs[-1]
    checkpoints = list(latest_exp.glob("checkpoint_*"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints in {latest_exp}")
    best = max(checkpoints, key=lambda p: int(p.name.split("_")[-1]))
    print(f"  Experiment : {latest_exp.name}")
    print(f"  Checkpoint : {best.name}")
    return best


def load_policy_once(checkpoint_path: Path):
    """
    Load SetTransformerScheduler weights from a checkpoint pickle.
    Infers mlp_input_dim from checkpoint weights - no hardcoding needed.
    """
    import pickle
    from gymnasium import spaces

    policy_pkl = checkpoint_path / "policies" / "default_policy" / "policy_state.pkl"
    print(f"  Loading: {policy_pkl.relative_to(checkpoint_path.parent.parent.parent.parent)}")
    with open(policy_pkl, "rb") as f:
        state = pickle.load(f)

    weights = state.get("weights", state.get("model", state))

    # Infer mlp_input_dim from the saved weight shape
    mlp_weight_key = next((k for k in weights if "mlp.0.weight" in k), None)
    if mlp_weight_key is None:
        raise ValueError("Could not find mlp.0.weight in checkpoint")

    mlp_input_dim = weights[mlp_weight_key].shape[1]
    n_actions     = next(
        weights[k].shape[0] for k in weights if "logits_layer.weight" in k
    )

    # Infer obs_dim: mlp_input = embed*N + rest_dim, rest_dim = obs_dim - queue_dim
    # queue_dim = 32*7 = 224. We need to know how many embed slots were used.
    # Use the kestrel env obs_dim directly (378) as ground truth for rest_dim.
    kestrel_obs_dim = 375  # fixed env obs_dim

    print(f"  Inferred mlp_input_dim={mlp_input_dim}, n_actions={n_actions}")

    obs_space = spaces.Dict({
        "obs":         spaces.Box(0.0, 1.0, (kestrel_obs_dim,), dtype=np.float32),
        "action_mask": spaces.Box(0.0, 1.0, (n_actions,),       dtype=np.float32),
    })

    model = SetTransformerScheduler(
        obs_space    = obs_space,
        action_space = spaces.Discrete(n_actions),
        num_outputs  = n_actions,
        model_config = {"mlp_input_dim_override": mlp_input_dim},
        name         = "set_transformer_kestrel_eval",
    )

    model_keys = set(model.state_dict().keys())
    filtered_w = {}
    for k, v in weights.items():
        clean_k = k
        for prefix in ["_model.", "model.", "module.", "default_policy."]:
            if clean_k.startswith(prefix):
                clean_k = clean_k[len(prefix):]
        if clean_k not in model_keys and "." in clean_k:
            suffix = clean_k.split(".", 1)[1]
            if suffix in model_keys:
                clean_k = suffix
        if clean_k in model_keys:
            filtered_w[clean_k] = torch.FloatTensor(v)

    missing = model_keys - set(filtered_w.keys())
    print(f"  Matched keys: {len(filtered_w)}/{len(model_keys)}")
    if missing:
        print(f"  ⚠ Missing keys (random init): {missing}")

    model.load_state_dict(filtered_w, strict=False)
    model.eval()
    print(f"  ✓ SetTransformer loaded (obs_dim={kestrel_obs_dim}, n_actions={n_actions})")

    def action_fn(obs_dict: dict) -> int:
        with torch.no_grad():
            input_dict = {
                "obs": {
                    "obs":         torch.FloatTensor(obs_dict["obs"]).unsqueeze(0),
                    "action_mask": torch.FloatTensor(obs_dict["action_mask"]).unsqueeze(0),
                }
            }
            logits, _ = model.forward(input_dict, None, None)
            return int(logits.argmax(dim=-1).item())

    return action_fn, kestrel_obs_dim


# ── obs_dim probe ─────────────────────────────────────────────────────────────

def probe_obs_dim(ckpt_obs_dim: int, data_ref):
    probe_env   = KestrelHPCEnv({
        "data_ref": data_ref, "max_jobs_episode": 10,
        "backfill_enabled": True, "eval_start_idx": 0, "window_size": 32,
    })
    obs_d, _    = probe_env.reset()
    env_obs_dim = len(obs_d["obs"])
    print(f"\n  Checkpoint obs_dim  = {ckpt_obs_dim}")
    print(f"  Environment obs_dim = {env_obs_dim}")
    if ckpt_obs_dim == env_obs_dim:
        print("  ✓ obs_dim matched\n")
    else:
        print(f"  ⚠ Mismatch (diff={ckpt_obs_dim - env_obs_dim:+d})\n")
    return env_obs_dim


# ── PPO evaluation ────────────────────────────────────────────────────────────

def run_ppo_on_window(action_fn, env: KestrelHPCEnv,
                      render_path=None) -> dict:
    obs, _ = env.reset()
    done   = False
    steps         = 0
    invalid_count = 0
    defer_count   = 0
    action_counts = {i: 0 for i in range(N_ACTIONS)}

    render_file = open(render_path, "w", encoding="utf-8") if render_path else None

    try:
        while not done:
            action = action_fn(obs)
            mask   = obs["action_mask"]

            if mask[action] == 0:
                invalid_count += 1
                valid  = np.where(mask > 0)[0]
                action = int(valid[0]) if len(valid) > 0 else action

            action_counts[action] = action_counts.get(action, 0) + 1

            if action == ACTION_DEFER:
                defer_count += 1

            obs, _, done, _, _ = env.step(action)
            steps += 1

            if render_file and (steps % 50 == 0 or done):
                with contextlib.redirect_stdout(render_file):
                    env.render(last_action=action)
    finally:
        if render_file:
            render_file.close()

    m = env.get_metrics()
    m["steps"]                = steps
    m["invalid_action_count"] = invalid_count
    m["invalid_action_rate"]  = invalid_count / max(steps, 1)
    m["defer_rate"]           = defer_count / max(steps, 1)
    m["action_counts"]        = action_counts
    return m


# ── Baselines ─────────────────────────────────────────────────────────────────

def evaluate_fcfs_firstfit(env: KestrelHPCEnv) -> dict:
    obs, _ = env.reset()
    done   = False
    while not done:
        mask   = obs["action_mask"]
        action = next((i for i in range(N_ACTIONS) if mask[i] > 0), 0)
        obs, _, done, _, _ = env.step(action)
    m = env.get_metrics()
    m["steps"] = 0
    m["invalid_action_count"] = 0
    m["invalid_action_rate"]  = 0.0
    m["defer_rate"]           = 0.0
    m["action_counts"]        = {i: 0 for i in range(N_ACTIONS)}
    return m


def evaluate_memory_fit_best(env: KestrelHPCEnv) -> dict:
    obs, _ = env.reset()
    done   = False
    while not done:
        mask = obs["action_mask"]
        job  = env._job_to_schedule
        if job is not None:
            mem_gb      = job["mem_req_mb"] / 1024.0
            best_action = None
            best_waste  = float("inf")
            for i, pool in enumerate(POOL_NAMES):
                if mask[i] == 0:
                    continue
                pool_mem  = POOL_SPECS[pool]["mem_gb"] * max(job["nodes_req"], 1)
                mem_waste = pool_mem - mem_gb
                if mem_waste < best_waste:
                    best_waste  = mem_waste
                    best_action = i
            action = best_action if best_action is not None else 0
        else:
            action = next((i for i in range(N_ACTIONS) if mask[i] > 0), 0)
        obs, _, done, _, _ = env.step(action)
    m = env.get_metrics()
    m["steps"] = 0
    m["invalid_action_count"] = 0
    m["invalid_action_rate"]  = 0.0
    m["defer_rate"]           = 0.0
    m["action_counts"]        = {i: 0 for i in range(N_ACTIONS)}
    return m


def evaluate_worst_fit(env: KestrelHPCEnv) -> dict:
    obs, _ = env.reset()
    done   = False
    while not done:
        mask   = obs["action_mask"]
        action = next((i for i in reversed(range(N_ACTIONS)) if mask[i] > 0), 0)
        obs, _, done, _, _ = env.step(action)
    m = env.get_metrics()
    m["steps"] = 0
    m["invalid_action_count"] = 0
    m["invalid_action_rate"]  = 0.0
    m["defer_rate"]           = 0.0
    m["action_counts"]        = {i: 0 for i in range(N_ACTIONS)}
    return m


def evaluate_random(env: KestrelHPCEnv) -> dict:
    rng    = np.random.default_rng(42)
    obs, _ = env.reset()
    done   = False
    while not done:
        mask   = obs["action_mask"]
        valid  = [i for i in range(N_ACTIONS) if mask[i] > 0]
        action = int(rng.choice(valid)) if valid else 0
        obs, _, done, _, _ = env.step(action)
    m = env.get_metrics()
    m["steps"] = 0
    m["invalid_action_count"] = 0
    m["invalid_action_rate"]  = 0.0
    m["defer_rate"]           = 0.0
    m["action_counts"]        = {i: 0 for i in range(N_ACTIONS)}
    return m


# ── Results helpers ───────────────────────────────────────────────────────────

SCALAR_KEYS = [
    "jobs_completed", "jobs_started",
    "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
    "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
    "defer_rate", "invalid_action_count", "invalid_action_rate",
]


def average_across_windows(all_results: list) -> dict:
    averaged = {}
    methods  = list(all_results[0].keys())
    for method in methods:
        averaged[method] = {}
        for key in SCALAR_KEYS:
            vals = [wr[method][key] for wr in all_results
                    if method in wr and key in wr[method]]
            if vals:
                averaged[method][key] = float(np.mean(vals))
        total_counts = {}
        for wr in all_results:
            if method in wr and "action_counts" in wr[method]:
                for a, c in wr[method]["action_counts"].items():
                    total_counts[a] = total_counts.get(a, 0) + c
        if total_counts:
            averaged[method]["action_counts"] = total_counts
    return averaged


def print_results(averaged: dict):
    col_w = 10
    print(f"\n{'=' * 105}")
    print("RESULTS")
    print(f"{'=' * 105}")
    print(f"{'Method':<22} {'Wait(h)':>{col_w}} {'Slowdown':>{col_w}} "
          f"{'CoreW%':>{col_w}} {'MemW%':>{col_w}} {'GPUW%':>{col_w}} "
          f"{'Defer%':>{col_w}} {'Invalids':>{col_w}}")
    print("-" * 105)

    for method, m in averaged.items():
        wait  = m.get("avg_wait_time_h",    0.0)
        slow  = m.get("avg_slowdown",        0.0)
        core  = m.get("avg_core_waste_pct",  0.0)
        mem   = m.get("avg_mem_waste_pct",   0.0)
        gpu   = m.get("avg_gpu_waste_pct",   0.0)
        defer = m.get("defer_rate",          0.0) * 100
        inv   = int(m.get("invalid_action_count", 0))
        print(f"{method:<22} {wait:>{col_w}.2f} {slow:>{col_w}.3f} "
              f"{core:>{col_w}.1f} {mem:>{col_w}.1f} {gpu:>{col_w}.1f} "
              f"{defer:>{col_w}.1f} {inv:>{col_w}}")

    print(f"{'=' * 105}")

    if "PPO" in averaged and "FCFS+FirstFit" in averaged:
        ppo  = averaged["PPO"]
        fcfs = averaged["FCFS+FirstFit"]
        print(f"\n{'=' * 65}")
        print("PPO vs FCFS+FirstFit")
        print(f"{'=' * 65}")
        for key, label in [
            ("avg_wait_time_h",    "Wait time    "),
            ("avg_slowdown",       "Slowdown     "),
            ("avg_core_waste_pct", "Core waste   "),
            ("avg_mem_waste_pct",  "Memory waste "),
            ("avg_gpu_waste_pct",  "GPU waste    "),
        ]:
            if key in ppo and key in fcfs and fcfs[key] != 0:
                diff  = (fcfs[key] - ppo[key]) / abs(fcfs[key]) * 100
                arrow = "↓ better" if diff > 0 else "↑ worse"
                print(f"  {label}: {diff:+.1f}%  ({fcfs[key]:.3f} → {ppo[key]:.3f})  {arrow}")
        print(f"\n  PPO defer rate : {ppo.get('defer_rate', 0)*100:.1f}%  (of all steps)")


# ── Plots ─────────────────────────────────────────────────────────────────────

def _plot_action_dist(averaged: dict, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    if "PPO" not in averaged or "action_counts" not in averaged["PPO"]:
        return

    counts = averaged["PPO"]["action_counts"]
    labels = []
    colors = []
    for i in range(N_ACTIONS):
        if i == ACTION_DEFER:
            labels.append("defer")
            colors.append("#95a5a6")
        else:
            pool = ACTION_TO_POOL.get(i, f"action{i}")
            labels.append(pool.replace("_", "\n"))
            colors.append("#3498db")

    vals  = [counts.get(i, 0) for i in range(N_ACTIONS)]
    total = max(sum(vals), 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("PPO Action Distribution (aggregated across all windows)",
                 fontsize=13, fontweight="bold")

    ax = axes[0]
    bars = ax.bar(range(N_ACTIONS), vals, color=colors, edgecolor="white")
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

    ax = axes[1]
    defer_t  = vals[ACTION_DEFER] if ACTION_DEFER < len(vals) else 0
    pool_t   = sum(vals) - defer_t
    pie_vals   = [v for v in [pool_t, defer_t] if v > 0]
    pie_labels = [l for l, v in zip(["Pool allocation", "Defer"], [pool_t, defer_t]) if v > 0]
    pie_colors = [c for c, v in zip(["#3498db", "#95a5a6"], [pool_t, defer_t]) if v > 0]
    ax.pie(pie_vals, labels=pie_labels, colors=pie_colors,
           autopct="%1.1f%%", startangle=90, textprops={"fontsize": 10})
    ax.set_title("Pool allocation vs Defer")

    plt.tight_layout()
    p = output_dir / "eval_ppo_action_dist.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot → {p}")


def _plot_per_window_wait(averaged: dict, all_window_results: list,
                          starts: list, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods   = list(averaged.keys())
    n_methods = len(methods)
    n_windows = len(starts)

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Per-Window Avg Wait Time (h)", fontsize=13, fontweight="bold")

    w = 0.8 / n_methods
    for j, method in enumerate(methods):
        waits = [wr[method]["avg_wait_time_h"] for wr in all_window_results
                 if method in wr]
        xs    = np.arange(len(waits)) + j * w - (n_methods - 1) * w / 2
        ax.bar(xs, waits, width=w * 0.9,
               color=COLORS.get(method, "#888888"), label=method, edgecolor="white")

    ax.set_xticks(np.arange(n_windows))
    ax.set_xticklabels([f"Window {i+1}\n(jobs {starts[i]:,}+)" for i in range(n_windows)])
    ax.set_ylabel("Avg Wait Time (h)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    p = output_dir / "eval_per_window_wait.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot → {p}")


def _plot_comparison(averaged: dict, output_dir: Path):
    """Bar chart comparing all methods on key metrics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = list(averaged.keys())
    metrics = [
        ("avg_wait_time_h",    "Avg Wait Time (h)"),
        ("avg_slowdown",       "Avg Slowdown"),
        ("avg_mem_waste_pct",  "Avg Mem Waste (%)"),
        ("avg_gpu_waste_pct",  "Avg GPU Waste (%)"),
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 5))
    fig.suptitle("Method Comparison - Kestrel HPC Scheduler", fontsize=13, fontweight="bold")

    for ax, (key, label) in zip(axes, metrics):
        vals  = [averaged[m].get(key, 0) for m in methods]
        cols  = [COLORS.get(m, "#888888") for m in methods]
        bars  = ax.bar(range(len(methods)), vals, color=cols, edgecolor="white")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
        ax.set_title(label, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    p = output_dir / "comparison_bar.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Bar chart:   comparison_bar.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    info = load_split_info()

    test_path = info["test_parquet"]
    n_test    = info["n_test"]

    if args.eval_starts:
        starts = [int(x) for x in args.eval_starts.split(",")]
    else:
        step   = n_test // (args.n_windows + 1)
        starts = [step * (i + 1) for i in range(args.n_windows)]
        starts = [min(s, n_test - args.episode_jobs) for s in starts]

    print("\n" + "=" * 76)
    print("KESTREL EVALUATION - SetTransformer PPO")
    print("=" * 76)
    print(f"\nTest set   : {test_path}")
    print(f"Test jobs  : {n_test:,}")
    print(f"Period     : {info['test_start']} → {info['test_end']}")
    print(f"Window size: {args.episode_jobs:,} jobs")
    print(f"N windows  : {len(starts)}")
    print(f"\nEval windows:")
    for i, s in enumerate(starts):
        print(f"  Window {i+1}: jobs [{s:,} → {s + args.episode_jobs:,}]")

    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)
    print("\nLoading test dataset...")
    data_ref, _ = load_dataset(test_path)

    base_env_config = {
        "data_ref":         data_ref,
        "window_size":      32,
        "max_jobs_episode": args.episode_jobs,
        "backfill_enabled": True,
    }

    action_fn    = None
    ckpt_obs_dim = None
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path)
            print("\nLoading PPO policy (once, reused across all windows)...")
            action_fn, ckpt_obs_dim = load_policy_once(checkpoint)
            probe_obs_dim(ckpt_obs_dim, data_ref)
        except Exception as e:
            print(f"WARNING: Could not load PPO - {e}\nRunning baselines only.\n")

    baselines = {
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "MemoryFitBest": evaluate_memory_fit_best,
        "WorstFit":      evaluate_worst_fit,
        "Random":        evaluate_random,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_window_results = []

    for w_idx, start in enumerate(starts):
        print(f"\n{'─' * 76}")
        print(f"WINDOW {w_idx+1}/{len(starts)}  -  "
              f"jobs [{start:,} → {start + args.episode_jobs:,}]")
        print(f"{'─' * 76}")

        env_config     = {**base_env_config, "eval_start_idx": start}
        window_results = {}

        if action_fn is not None:
            print("  [1] PPO (SetTransformer)...")
            env         = KestrelHPCEnv(dict(env_config))
            render_path = RESULTS_DIR / f"render_ppo_win{w_idx+1}.txt"
            m           = run_ppo_on_window(action_fn, env, render_path=render_path)
            window_results["PPO"] = m
            print(f"    ✓ {m['jobs_completed']} jobs · "
                  f"wait={m['avg_wait_time_h']:.2f}h · "
                  f"defer={m['defer_rate']*100:.1f}% · "
                  f"invalids={m['invalid_action_count']}  ({m['steps']} steps)")
            print(f"    Render → {render_path}")

        start_n = 2 if action_fn else 1
        for i, (name, fn) in enumerate(baselines.items(), start_n):
            print(f"  [{i}] {name}...")
            env = KestrelHPCEnv(dict(env_config))
            m   = fn(env)
            window_results[name] = m
            print(f"    ✓ {m['jobs_completed']} jobs · "
                  f"wait={m['avg_wait_time_h']:.2f}h")

        all_window_results.append(window_results)

    ray.shutdown()

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'─' * 76}")
    print(f"AVERAGED RESULTS ({len(starts)} windows × {args.episode_jobs:,} jobs)")
    print(f"{'─' * 76}")
    averaged = average_across_windows(all_window_results)
    print_results(averaged)

    print(f"\n{'─' * 76}")
    print("PER-WINDOW BREAKDOWN  (wait_h)")
    print(f"{'─' * 76}")
    methods = list(all_window_results[0].keys())
    print(f"{'Method':<22}" + "".join(f"  Win{i+1}" for i in range(len(starts))))
    for method in methods:
        row = f"{method:<22}"
        for wr in all_window_results:
            if method in wr:
                row += f"  {wr[method]['avg_wait_time_h']:>4.1f}h"
        print(row)

    # ── Plots ─────────────────────────────────────────────────────────────────
    print(f"\n{'─' * 76}")
    print("Generating plots...")
    _plot_comparison(averaged, RESULTS_DIR)
    _plot_action_dist(averaged, RESULTS_DIR)
    _plot_per_window_wait(averaged, all_window_results, starts, RESULTS_DIR)
    print(f"  Plots saved → {RESULTS_DIR}")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    avg_path = RESULTS_DIR / f"eval_averaged_{timestamp}.json"
    with open(avg_path, "w") as f:
        json.dump({
            method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
            for method, m in averaged.items()
        }, f, indent=2)
    print(f"  Metrics saved: {avg_path}")

    per_win_path = RESULTS_DIR / f"eval_per_window_{timestamp}.json"
    with open(per_win_path, "w") as f:
        json.dump([{
            "window":    i + 1,
            "start_idx": s,
            "end_idx":   s + args.episode_jobs,
            "results": {
                method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
                for method, m in wr.items()
            }
        } for i, (s, wr) in enumerate(zip(starts, all_window_results))], f, indent=2)
    print(f"  Per-window : {per_win_path}")

    print("\n" + "=" * 76)
    print("EVALUATION COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()