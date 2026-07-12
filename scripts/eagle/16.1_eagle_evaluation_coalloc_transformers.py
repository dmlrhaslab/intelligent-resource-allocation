"""
16.1_eagle_evaluation_coalloc_transformers.py
================================
Evaluate trained PPO co-allocation agent vs baselines on the Eagle test set.

Usage:
    python scripts/16.1_eagle_evaluation_coalloc_transformers.py
    python scripts/16.1_eagle_evaluation_coalloc_transformers.py --eval-starts "170256,223400,683496"
    python scripts/16.1_eagle_evaluation_coalloc_transformers.py --baselines-only
"""

import sys
import json
import argparse
import contextlib
from pathlib import Path
from datetime import datetime
import time

import ray
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.eagle_env_coalloc import (
    EagleHPCEnvCoalloc,
    ACTION_TO_POOL_SLOT,
    DEFER_ACTION,
    N_ACTIONS,
)
from src.evaluation.eagle_baselines_coalloc import (
    evaluate_fcfs_firstfit,
    evaluate_memory_fit_best,
    evaluate_worstfit,
    evaluate_random,
    evaluate_greedy_coalloc,
)
from src.evaluation.visualizations import plot_comparison, save_metrics

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

PROJECT_ROOT   = Path(__file__).parent.parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "Eagle" / "processed" / "split_infoEagle_coalloc.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "eagle" / "evaluation_coalloc" / f"plots_{timestamp}"

POOL_PRIORITY_FIRSTFIT = ["standard", "large", "huge", "gpu"]
POOL_TO_FULL_ACTION    = {"standard": 0, "large": 2, "huge": 4, "gpu": 6}

COLORS = {
    "PPO":           "#2ecc71",
    "FCFS+FirstFit": "#3498db",
    "MemoryFitBest": "#a839d4",
    "GreedyCoalloc": "#e3d518",
    "WorstFit":      "#e74c3c",
    "Random":        "#f39c12",
}


# ── Baselines ─────────────────────────────────────────────────────────────────

def _pick_full_action(env: EagleHPCEnvCoalloc, job: dict, pool_order: list) -> int:
    mask = env._eligible_actions_mask(job)
    for pool in pool_order:
        action = POOL_TO_FULL_ACTION[pool]
        if mask[action]:
            return action
    eligible = np.where(mask > 0)[0]
    return int(eligible[0]) if len(eligible) > 0 else 0


def _run_baseline(env: EagleHPCEnvCoalloc,
                  pool_order: list,
                  worst_fit: bool = False,
                  random_fit: bool = False) -> dict:
    obs, _ = env.reset()
    done   = False
    steps  = 0

    while not done:
        if random_fit:
            mask          = obs["action_mask"]
            full_eligible = [a for a in POOL_TO_FULL_ACTION.values() if mask[a] > 0]
            action = int(np.random.choice(full_eligible)) if full_eligible else int(np.argmax(mask))
        elif worst_fit:
            mask = obs["action_mask"]
            for pool in reversed(POOL_PRIORITY_FIRSTFIT):
                action = POOL_TO_FULL_ACTION[pool]
                if mask[action] > 0:
                    break
            else:
                action = int(np.argmax(mask))
        else:
            job    = env._job_to_schedule
            action = _pick_full_action(env, job, pool_order) if job is not None else 0

        obs, _, done, _, _ = env.step(action)
        steps += 1

    m = env.get_metrics()
    m["steps"]                = steps
    m["half_slot_rate"]       = 0.0
    m["colocation_rate"]      = 0.0
    m["defer_rate"]           = 0.0
    m["invalid_action_count"] = 0
    m["invalid_action_rate"]  = 0.0
    m["action_counts"]        = {i: 0 for i in range(N_ACTIONS)}
    return m


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episode-jobs",   type=int,  default=20_000)
    p.add_argument("--n-windows",      type=int,  default=9)
    p.add_argument("--eval-starts",    type=str,  default=None,
                   help="Comma-separated start indices, e.g. '170256,223400,683496'")
    p.add_argument("--checkpoint",     type=str,  default=None)
    p.add_argument("--baselines-only", action="store_true")
    return p.parse_args()


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_split_info():
    with open(SPLIT_INFO) as f:
        return json.load(f)


def load_dataset(parquet_path: str):
    NEEDED_COLS = [
        "submit_time", "wallclock_req", "nodes_req", "processors_req",
        "gpus_req", "mem_req", "qos", "run_time",
    ]
    df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)
    df = df.sort_values("submit_time").reset_index(drop=True)
    qos_order     = {"standby": 0, "normal": 1, "high": 2}
    df["qos_enc"] = df["qos"].map(qos_order).fillna(1).astype("float32")
    t0 = df["submit_time"].min()
    df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")
    df = df.drop(columns=["qos", "submit_time"])
    for col in ["wallclock_req", "nodes_req", "processors_req",
                "gpus_req", "mem_req", "run_time"]:
        df[col] = df[col].astype("float32")
    col_index  = {c: i for i, c in enumerate(df.columns)}
    data_array = df.to_numpy(dtype="float32")
    data_ref   = ray.put({"data": data_array, "col_index": col_index})
    print(f"  Dataset in object store: {data_array.nbytes/1e6:.0f} MB ({len(data_array):,} jobs)")
    return data_ref, len(data_array)


# ── Checkpoint loading ────────────────────────────────────────────────────────

def find_best_checkpoint(checkpoint_dir: Path) -> Path:
    ppo_dirs = sorted(
        [p for p in checkpoint_dir.glob("*PPO_eagle-coalloc_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    if not ppo_dirs:
        ppo_dirs = sorted(
            [p for p in checkpoint_dir.glob("*/PPO_eagle-coalloc_*") if p.is_dir()],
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
    The obs_dim is inferred from the checkpoint weights themselves so this
    function never needs to be updated when the observation space changes.
    """
    import pickle
    import torch
    from src.models.set_transformer_eaglev2 import SetTransformerScheduler
    import gymnasium as gym

    policy_pkl = checkpoint_path / "policies" / "default_policy" / "policy_state.pkl"
    print(f"  Loading: {policy_pkl.relative_to(checkpoint_path.parent.parent.parent.parent)}")
    with open(policy_pkl, "rb") as f:
        state = pickle.load(f)
    weights = state["weights"]

    # Infer obs_dim and n_actions from the saved weight shapes instead of
    # hardcoding them. mlp.0.weight shape = (256, embed*2 + rest_dim).
    # rest_dim = total_obs_dim - queue_dim  where queue_dim = 32*7 = 224.
    mlp0_in   = weights["mlp.0.weight"].shape[1]   # e.g. 294
    rest_dim  = mlp0_in - 64 * 6                   # subtract embed_dim * 2
    obs_dim   = 224 + 128 + rest_dim                      # add back queue_dim
    n_actions = weights["logits_layer.weight"].shape[0]

    print(f"  Inferred obs_dim={obs_dim}, n_actions={n_actions} from checkpoint weights")

    obs_space_inner = gym.spaces.Box(0.0, 1.0, (obs_dim,), dtype=np.float32)
    obs_space = gym.spaces.Dict({
        "obs":         obs_space_inner,
        "action_mask": gym.spaces.Box(0.0, 1.0, (n_actions,), dtype=np.float32),
    })
    obs_space.original_space = obs_space
    action_space = gym.spaces.Discrete(n_actions)

    model = SetTransformerScheduler(
        obs_space, action_space, n_actions, {}, "set_transformer_eval"
    )

    model_weights = {k: torch.FloatTensor(v) for k, v in weights.items()}
    model.load_state_dict(model_weights)
    model.eval()
    print(f"  ✓ SetTransformer loaded (obs_dim={obs_dim}, n_actions={n_actions})")

    def action_fn(obs_dict: dict) -> int:
        import torch as _t
        obs  = _t.FloatTensor(obs_dict["obs"]).unsqueeze(0)
        mask = _t.FloatTensor(obs_dict["action_mask"]).unsqueeze(0)
        input_dict = {"obs": {"obs": obs, "action_mask": mask}}
        with _t.no_grad():
            logits, _ = model.forward(input_dict, [], None)
        return int(logits[0].argmax().item())

    return action_fn, obs_dim


# ── PPO evaluation ────────────────────────────────────────────────────────────

def run_ppo_on_window(action_fn, env: EagleHPCEnvCoalloc,
                      render_path=None) -> dict:
    """
    Roll out the PPO policy on one evaluation window.

    Handles the defer action (DEFER_ACTION = 8) explicitly so that
    ACTION_TO_POOL_SLOT is never accessed with an out-of-range key.
    """
    obs, _ = env.reset()
    done   = False
    steps         = 0
    invalid_count = 0
    half_count    = 0
    coloc_count   = 0
    defer_count   = 0
    action_counts = {i: 0 for i in range(N_ACTIONS)}

    total_inference_time = 0.0
    inference_times = [] 

    render_file = open(render_path, "w", encoding="utf-8") if render_path else None

    try:
        while not done:
            t0 = time.perf_counter()
            action = action_fn(obs)
            t1 = time.perf_counter()
            
            step_time = t1 - t0
            total_inference_time += step_time
            inference_times.append(step_time)
            mask   = obs["action_mask"]

            # Safety net: if the model chose a masked action, override it.
            if mask[action] == 0:
                invalid_count += 1
                valid  = np.where(mask > 0)[0]
                action = int(valid[0]) if len(valid) > 0 else action

            action_counts[action] = action_counts.get(action, 0) + 1

            # Defer action does not map to a (pool, slot) pair - handle separately.
            if action == DEFER_ACTION:
                defer_count += 1
            else:
                # action is guaranteed to be in ACTION_TO_POOL_SLOT (0-7) here.
                pool, slot = ACTION_TO_POOL_SLOT[action]
                if slot == "half":
                    half_count += 1
                    # Count as co-location only if a mixed node already existed.
                    if env.pool_nodes_mixed.get(pool, 0) > 0:
                        coloc_count += 1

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
    m["half_slot_rate"]       = half_count  / max(steps, 1)
    m["colocation_rate"]      = coloc_count / max(half_count, 1)
    m["defer_rate"]           = defer_count / max(steps, 1)
    m["action_counts"]        = action_counts
    
    m["total_inference_time_s"] = total_inference_time
    m["avg_inference_time_ms"]  = (total_inference_time / max(steps, 1)) * 1000.0
    
    if inference_times:
        m["p50_inference_time_ms"] = float(np.percentile(inference_times, 50) * 1000.0)
        m["p95_inference_time_ms"] = float(np.percentile(inference_times, 95) * 1000.0)
        m["p99_inference_time_ms"] = float(np.percentile(inference_times, 99) * 1000.0)
    else:
        m["p50_inference_time_ms"] = 0.0
        m["p95_inference_time_ms"] = 0.0
        m["p99_inference_time_ms"] = 0.0

    return m


# ── Results helpers ───────────────────────────────────────────────────────────

SCALAR_KEYS = [
    "jobs_completed", "jobs_started",
    "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
    "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
    "half_slot_rate", "colocation_rate", "defer_rate",
    "invalid_action_count", "invalid_action_rate", "total_inference_time_s",
    "avg_inference_time_ms", "p50_inference_time_ms", "p95_inference_time_ms",
    "p99_inference_time_ms",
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
        # Aggregate action counts across all windows (sum, not average)
        total_counts = {}
        for wr in all_results:
            if method in wr and "action_counts" in wr[method]:
                for a, c in wr[method]["action_counts"].items():
                    total_counts[a] = total_counts.get(a, 0) + c
        if total_counts:
            averaged[method]["action_counts"] = total_counts
    return averaged


def print_results(averaged: dict):
    methods = list(averaged.keys())
    col_w   = 10

    print(f"\n{'=' * 115}")
    print("RESULTS")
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
        ]:
            if key in ppo and key in fcfs and fcfs[key] != 0:
                diff  = (fcfs[key] - ppo[key]) / abs(fcfs[key]) * 100
                arrow = "↓ better" if diff > 0 else "↑ worse"
                print(f"  {label}: {diff:+.1f}%  ({fcfs[key]:.3f} → {ppo[key]:.3f})  {arrow}")
        print(f"\n  PPO half-slot rate : {ppo.get('half_slot_rate', 0)*100:.1f}%")
        print(f"  PPO colocation rate: {ppo.get('colocation_rate', 0)*100:.1f}%  "
              f"(of half-slot steps)")
        print(f"  PPO defer rate     : {ppo.get('defer_rate', 0)*100:.1f}%  "
              f"(of all steps)")

    if "PPO" in averaged:
        ppo = averaged["PPO"]
        print(f"\n{'=' * 65}")
        print("PPO Inference Latency")
        print(f"{'=' * 65}")
        print(f"  Total inference time : {ppo.get('total_inference_time_s', 0.0):.2f} s")
        print(f"  Avg per step         : {ppo.get('avg_inference_time_ms', 0.0):.3f} ms")
        print(f"  P50 (median)         : {ppo.get('p50_inference_time_ms', 0.0):.3f} ms")
        print(f"  P95                  : {ppo.get('p95_inference_time_ms', 0.0):.3f} ms")
        print(f"  P99                  : {ppo.get('p99_inference_time_ms', 0.0):.3f} ms")


# ── obs_dim compatibility probe ───────────────────────────────────────────────

def probe_obs_dim(action_fn, ckpt_obs_dim: int, data_ref, env_config: dict):
    """Verify that the checkpoint obs_dim matches the live environment."""
    probe_cfg = {**env_config, "max_jobs_episode": 10, "eval_start_idx": 0}
    probe_env = EagleHPCEnvCoalloc(probe_cfg)
    obs_d, _  = probe_env.reset()
    env_obs_dim = len(obs_d["obs"])

    print(f"\n  Checkpoint obs_dim  = {ckpt_obs_dim}")
    print(f"  Environment obs_dim = {env_obs_dim}")

    if ckpt_obs_dim == env_obs_dim:
        print("  ✓ obs_dim matched\n")
    else:
        print(f"  ⚠ Mismatch: diff={ckpt_obs_dim - env_obs_dim:+d}\n")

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

    if "PPO" not in averaged or "action_counts" not in averaged["PPO"]:
        return

    counts = averaged["PPO"]["action_counts"]

    # Build labels: actions 0-7 are (pool, slot) pairs; action 8 is defer.
    labels = []
    for i in range(N_ACTIONS):
        if i == DEFER_ACTION:
            labels.append("defer")
        else:
            pool, slot = ACTION_TO_POOL_SLOT[i]
            labels.append(f"{pool}\n/{slot}")

    vals  = [counts.get(i, 0) for i in range(N_ACTIONS)]
    total = max(sum(vals), 1)

    # Colour by slot type: full=blue, half=red, defer=grey
    def _bar_color(i):
        if i == DEFER_ACTION:
            return "#95a5a6"
        return "#3498db" if ACTION_TO_POOL_SLOT[i][1] == "full" else "#e74c3c"

    acols = [_bar_color(i) for i in range(N_ACTIONS)]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("PPO Action Distribution (aggregated across all windows)",
                 fontsize=13, fontweight="bold")

    # Left: bar chart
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

    # Right: pie chart (full / half / defer)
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
    p = output_dir / "eval_ppo_action_dist.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot → {p}")


# ── Per-window wait time plot ──────────────────────────────────────────────────

def _plot_per_window_wait(averaged: dict, all_window_results: list,
                          starts: list, output_dir: Path):
    """Grouped bar chart of avg wait time per evaluation window."""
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
    print("EAGLE EVALUATION - Co-allocation (SetTransformer)")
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
        "data_ref":          data_ref,
        "window_size":       32,
        "max_jobs_episode":  args.episode_jobs,
        "backfill_enabled":  True,
    }

    action_fn    = None
    ckpt_obs_dim = None
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path)
            print("\nLoading PPO policy (once, reused across all windows)...")
            action_fn, ckpt_obs_dim = load_policy_once(checkpoint)
            probe_obs_dim(action_fn, ckpt_obs_dim, data_ref, base_env_config)
        except Exception as e:
            print(f"WARNING: Could not load PPO - {e}\nRunning baselines only.\n")

    baselines = {
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "MemoryFitBest": evaluate_memory_fit_best,
        "WorstFit":      evaluate_worstfit,
        "Random":        evaluate_random,
        "GreedyCoalloc": evaluate_greedy_coalloc,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_window_results = []

    for w_idx, start in enumerate(starts):
        print(f"\n{'─' * 76}")
        print(f"WINDOW {w_idx+1}/{len(starts)}  -  "
              f"jobs [{start:,} → {start+args.episode_jobs:,}]")
        print(f"{'─' * 76}")

        env_config     = {**base_env_config, "eval_start_idx": start}
        window_results = {}

        if action_fn is not None:
            print("  [1] PPO (SetTransformer co-alloc)...")
            env         = EagleHPCEnvCoalloc(dict(env_config))
            render_path = RESULTS_DIR / f"render_ppo_win{w_idx+1}.txt"
            m           = run_ppo_on_window(action_fn, env, render_path=render_path)
            window_results["PPO"] = m
            print(f"    ✓ {m['jobs_completed']} jobs · "
                  f"wait={m['avg_wait_time_h']:.2f}h · "
                  f"half={m['half_slot_rate']*100:.1f}% · "
                  f"coloc={m['colocation_rate']*100:.1f}% · "
                  f"defer={m['defer_rate']*100:.1f}% · "
                  f"invalids={m['invalid_action_count']}  ({m['steps']} steps)")
            print(f"    Render → {render_path}")

        start_n = 2 if action_fn else 1
        for i, (name, fn) in enumerate(baselines.items(), start_n):
            print(f"  [{i}] {name}...")
            env = EagleHPCEnvCoalloc(dict(env_config))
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
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Main comparison plots via shared visualizations.py
    # Strip coalloc-only keys that visualizations.py doesn't know about
    viz_metrics = {
        method: {k: v for k, v in m.items() if k not in ("action_counts",)}
        for method, m in averaged.items()
    }
    plot_comparison(viz_metrics, RESULTS_DIR)
    save_metrics(viz_metrics, RESULTS_DIR / f"eval_averaged_{timestamp}.json")

    # Co-alloc specific plots
    _plot_coalloc_action_dist(averaged, RESULTS_DIR)
    _plot_per_window_wait(averaged, all_window_results, starts, RESULTS_DIR)

    # ── Save per-window JSON ───────────────────────────────────────────────────
    per_win_path = RESULTS_DIR / f"eval_per_window_{timestamp}.json"
    with open(per_win_path, "w") as f:
        json.dump([{
            "window":    i + 1,
            "start_idx": s,
            "results": {
                method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
                for method, m in wr.items()
            }
        } for i, (s, wr) in enumerate(zip(starts, all_window_results))],
            f, indent=2)

    print(f"\n  Per-window : {per_win_path}")
    print("\n" + "=" * 76)
    print("EVALUATION COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()