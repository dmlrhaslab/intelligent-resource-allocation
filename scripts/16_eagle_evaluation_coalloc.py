"""
16_eagle_evaluation_coalloc.py
================================
Evaluate trained PPO co-allocation agent vs baselines on the Eagle test set.

Uses EagleHPCEnvCoalloc v2 (7 actions, obs_dim variable, explicit node-state counters).

Changes vs previous version:
  - load_policy_once updated for ActionMaskingModel checkpoint layout:
      weights are under "internal_model._hidden_layers.*" and
      "internal_model._logits._model.0.*" instead of the bare keys
      produced by a plain FullyConnectedNetwork checkpoint.
  - Mask is applied inside the model at training time; at eval we apply it
      again on raw logits for safety (zero-cost, keeps baselines comparable).
  - obs_dim probe compares env obs only (no mask concatenation) because the
      ActionMaskingModel receives obs and mask as separate inputs.
  - action_counts tracked per window and aggregated for action distribution plot.
  - Plots: averaged bar chart, per-window wait, PPO action distribution, radar.

Usage:
    python scripts/16_eagle_evaluation_coalloc.py
    python scripts/16_eagle_evaluation_coalloc.py --eval-starts "170256,223400,683496"
    python scripts/16_eagle_evaluation_coalloc.py --baselines-only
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

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.envs.eagle_env_coalloc import EagleHPCEnvCoalloc, ACTION_TO_POOL_SLOT, N_ACTIONS

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

PROJECT_ROOT   = Path(__file__).parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "Eagle" / "processed" / "split_infoEagle_coalloc.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "eagle" / "evaluation_coalloc" / f"plots_{timestamp}"

POOL_PRIORITY_FIRSTFIT = ["standard", "large", "huge", "gpu"]
POOL_TO_FULL_ACTION    = {"standard": 0, "large": 2, "huge": 4, "gpu": 6}

COLORS = {
    "PPO":           "#2ecc71",
    "FCFS+FirstFit": "#3498db",
    "MemoryFitBest": "#9b59b6",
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
    m["invalid_action_count"] = 0
    m["invalid_action_rate"]  = 0.0
    m["action_counts"]        = {i: 0 for i in range(N_ACTIONS)}
    return m


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episode-jobs",   type=int,  default=10_000)
    p.add_argument("--n-windows",      type=int,  default=3)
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
    Reconstruct the trained MLP from a checkpoint produced by ActionMaskingModel.

    ActionMaskingModel wraps RLlib's FullyConnectedNetwork as self.internal_model,
    so all weight keys in the pickle are prefixed with "internal_model.":

        internal_model._hidden_layers.0._model.0.weight   ← layer 0 weights
        internal_model._hidden_layers.0._model.0.bias
        internal_model._hidden_layers.1._model.0.weight   ← layer 1 weights  (if exists)
        internal_model._logits._model.0.weight             ← output logits
        internal_model._logits._model.0.bias
        internal_model._value_branch._model.0.weight       ← value head (unused at eval)

    The function also handles the older checkpoint layout (no "internal_model."
    prefix) so the script stays backward-compatible with checkpoints trained
    before the ActionMaskingModel was introduced.
    """
    import pickle
    import torch
    import torch.nn as nn

    policy_pkl = checkpoint_path / "policies" / "default_policy" / "policy_state.pkl"
    print(f"  Loading: {policy_pkl.relative_to(checkpoint_path.parent.parent.parent)}")
    with open(policy_pkl, "rb") as f:
        state = pickle.load(f)
    weights = state["weights"]

    # ── Detect checkpoint layout ──────────────────────────────────────────────
    # New layout (ActionMaskingModel):  keys start with "internal_model."
    # Old layout (plain FullyConnected): keys start with "_hidden_layers."
    has_internal = any(k.startswith("internal_model.") for k in weights)
    prefix = "internal_model." if has_internal else ""

    if has_internal:
        print("  Checkpoint layout: ActionMaskingModel (internal_model.* prefix)")
    else:
        print("  Checkpoint layout: plain FullyConnectedNetwork (no prefix)")

    # ── Discover hidden layer keys ────────────────────────────────────────────
    # RLlib's FullyConnectedNetwork stores each hidden layer as a Sequential:
    #   _hidden_layers.{i}._model.0.weight
    # We sort by layer index to preserve order.
    hidden_weight_pattern = f"{prefix}_hidden_layers."
    hidden_keys = sorted(
        [k for k in weights
         if k.startswith(hidden_weight_pattern) and k.endswith("._model.0.weight")],
        key=lambda k: int(k.split(".")[1 if has_internal else 0].split("_hidden_layers.")[-1]
                          if not has_internal
                          else k.replace("internal_model._hidden_layers.", "").split(".")[0])
    )

    # Fallback: if RLlib used a different sub-key (e.g. just ".weight" not "._model.0.weight")
    if not hidden_keys:
        hidden_keys = sorted(
            [k for k in weights
             if k.startswith(hidden_weight_pattern) and k.endswith(".weight")],
            key=lambda k: k
        )

    logits_key = f"{prefix}_logits._model.0.weight"
    logits_bias_key = f"{prefix}_logits._model.0.bias"

    obs_dim     = weights[hidden_keys[0]].shape[1]
    hidden_dims = [weights[k].shape[0] for k in hidden_keys]
    n_actions   = weights[logits_key].shape[0]

    print(f"  Architecture: obs={obs_dim} → {hidden_dims} → {n_actions} actions")

    # ── Reconstruct MLP ───────────────────────────────────────────────────────
    class FCNet(nn.Module):
        def __init__(self):
            super().__init__()
            layers, in_dim = [], obs_dim
            for h in hidden_dims:
                layers += [nn.Linear(in_dim, h), nn.Tanh()]
                in_dim = h
            self.hidden = nn.Sequential(*layers)
            self.logits = nn.Linear(in_dim, n_actions)

        def forward(self, x):
            return self.logits(self.hidden(x))

    net    = FCNet()
    new_sd = {}

    for i, k in enumerate(hidden_keys):
        bias_k = k.replace(".weight", ".bias")
        new_sd[f"hidden.{i*2}.weight"] = torch.FloatTensor(weights[k])
        new_sd[f"hidden.{i*2}.bias"]   = torch.FloatTensor(weights[bias_k])

    new_sd["logits.weight"] = torch.FloatTensor(weights[logits_key])
    new_sd["logits.bias"]   = torch.FloatTensor(weights[logits_bias_key])

    net.load_state_dict(new_sd)
    net.eval()
    print(f"  ✓ MLP loaded (obs_dim={obs_dim}, n_actions={n_actions})")

    # ── Inference closure ─────────────────────────────────────────────────────
    # The ActionMaskingModel applies the mask inside the network during training.
    # At eval we replicate the same masking on the raw logits so that the
    # policy never samples a masked action, regardless of checkpoint layout.
    def action_fn(obs_dict: dict) -> int:
        import torch as _t
        obs  = obs_dict["obs"]                             # flat feature vector
        mask = obs_dict.get("action_mask", None)           # shape (N_ACTIONS,)

        with _t.no_grad():
            logits = net(_t.FloatTensor(obs).unsqueeze(0))[0]
            if mask is not None:
                # Same formula used inside ActionMaskingModel:
                #   masked_logits = logits + clamp(log(mask), min=-1e10)
                # Avoids -inf for mask==0; clamp keeps numerics stable.
                inf_mask = _t.clamp(_t.log(_t.FloatTensor(mask)), min=-1e10)
                logits   = logits + inf_mask

        return int(logits.argmax().item())

    return action_fn, obs_dim


# ── PPO evaluation ────────────────────────────────────────────────────────────

def run_ppo_on_window(action_fn, env: EagleHPCEnvCoalloc,
                      render_path=None) -> dict:
    obs, _ = env.reset()
    done   = False
    steps  = 0
    invalid_count = 0
    half_count    = 0
    coloc_count   = 0
    action_counts = {i: 0 for i in range(N_ACTIONS)}

    render_file = open(render_path, "w", encoding="utf-8") if render_path else None

    try:
        while not done:
            action = action_fn(obs)
            mask   = obs["action_mask"]

            # Safety net: ActionMaskingModel guarantees valid actions during
            # training, but inference runs outside the model so we double-check.
            if mask[action] == 0:
                invalid_count += 1
                valid  = np.where(mask > 0)[0]
                action = int(valid[0]) if len(valid) > 0 else action

            pool, slot = ACTION_TO_POOL_SLOT[action]
            action_counts[action] += 1

            if slot == "half":
                half_count += 1
                # Use pool_nodes_mixed directly (v2 fix - no pool_slots_half_free)
                if env.pool_nodes_mixed[pool] > 0:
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
    m["half_slot_rate"]       = half_count / max(steps, 1)
    m["colocation_rate"]      = coloc_count / max(half_count, 1)
    m["action_counts"]        = action_counts
    return m


# ── Results helpers ───────────────────────────────────────────────────────────

SCALAR_KEYS = [
    "jobs_completed", "jobs_started", "avg_wait_time_h", "avg_turnaround_h",
    "avg_slowdown", "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
    "half_slot_rate", "colocation_rate", "invalid_action_count", "invalid_action_rate",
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
        # Aggregate action counts across windows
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

    print(f"\n{'=' * 105}")
    print("RESULTS")
    print(f"{'=' * 105}")
    print(f"{'Method':<22} {'Wait(h)':>{col_w}} {'Slowdown':>{col_w}} "
          f"{'CoreW%':>{col_w}} {'MemW%':>{col_w}} "
          f"{'Half%':>{col_w}} {'ColocR%':>{col_w}} {'Invalids':>{col_w}}")
    print("-" * 105)

    for method, m in averaged.items():
        wait  = m.get("avg_wait_time_h",    0.0)
        slow  = m.get("avg_slowdown",        0.0)
        core  = m.get("avg_core_waste_pct",  0.0)
        mem   = m.get("avg_mem_waste_pct",   0.0)
        half  = m.get("half_slot_rate",      0.0) * 100
        coloc = m.get("colocation_rate",     0.0) * 100
        inv   = int(m.get("invalid_action_count", 0))
        print(f"{method:<22} {wait:>{col_w}.2f} {slow:>{col_w}.3f} "
              f"{core:>{col_w}.1f} {mem:>{col_w}.1f} "
              f"{half:>{col_w}.1f} {coloc:>{col_w}.1f} {inv:>{col_w}}")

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
        ]:
            if key in ppo and key in fcfs and fcfs[key] != 0:
                diff  = (fcfs[key] - ppo[key]) / abs(fcfs[key]) * 100
                arrow = "↓ better" if diff > 0 else "↑ worse"
                print(f"  {label}: {diff:+.1f}%  ({fcfs[key]:.3f} → {ppo[key]:.3f})  {arrow}")
        print(f"\n  PPO half-slot rate : {ppo.get('half_slot_rate', 0)*100:.1f}%")
        print(f"  PPO colocation rate: {ppo.get('colocation_rate', 0)*100:.1f}%  "
              f"(of half-slot steps)")


# ── obs_dim compatibility probe ───────────────────────────────────────────────

def probe_obs_dim(action_fn, ckpt_obs_dim: int, data_ref, env_config: dict):
    """
    Verify that the checkpoint's obs_dim matches the environment's obs vector.

    With ActionMaskingModel the checkpoint obs_dim corresponds to the flat
    'obs' sub-vector only (not obs+mask concatenated as in the old eval).
    """
    probe_cfg = {**env_config, "max_jobs_episode": 10, "eval_start_idx": 0}
    probe_env = EagleHPCEnvCoalloc(probe_cfg)
    obs_d, _  = probe_env.reset()
    env_obs_dim = len(obs_d["obs"])   # just the feature vector, not mask

    print(f"\n  Checkpoint obs_dim  = {ckpt_obs_dim}")
    print(f"  Environment obs_dim = {env_obs_dim}  (obs only, mask handled separately)")

    if ckpt_obs_dim == env_obs_dim:
        print("  ✓ obs_dim matched\n")
    else:
        diff = ckpt_obs_dim - env_obs_dim
        print(f"  ⚠ Mismatch: diff={diff:+d}. Evaluation may be unreliable.\n")

    return env_obs_dim


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_results(averaged: dict, all_window_results: list,
                 starts: list, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    output_dir.mkdir(parents=True, exist_ok=True)
    methods   = list(averaged.keys())
    n_methods = len(methods)
    n_windows = len(starts)
    bar_cols  = [COLORS.get(m, "#888888") for m in methods]

    # ── Fig 1: Averaged metrics (2×3 bar charts) ──────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Eagle Co-allocation - Averaged Evaluation Metrics",
                 fontsize=14, fontweight="bold")

    metrics_def = [
        ("avg_wait_time_h",    "Avg Wait Time (h)",   False),
        ("avg_slowdown",       "Avg Slowdown",         False),
        ("avg_core_waste_pct", "Core Waste (%)",       False),
        ("avg_mem_waste_pct",  "Memory Waste (%)",     False),
        ("half_slot_rate",     "Half-Slot Rate (%)",   True),
        ("colocation_rate",    "Colocation Rate (%)",  True),
    ]

    x = np.arange(n_methods)
    for ax, (key, label, is_pct) in zip(axes.flat, metrics_def):
        vals = [averaged[m].get(key, 0.0) * (100 if is_pct else 1) for m in methods]
        bars = ax.bar(x, vals, color=bar_cols, edgecolor="white", linewidth=0.8)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        max_val = max(vals) if vals else 1
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max_val * 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    p = output_dir / "eval_averaged_metrics.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot → {p}")

    # ── Fig 2: Per-window wait time (grouped bars) ────────────────────────────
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

    # ── Fig 3: PPO action distribution ───────────────────────────────────────
    if "PPO" in averaged and "action_counts" in averaged["PPO"]:
        counts = averaged["PPO"]["action_counts"]
        labels = [f"{ACTION_TO_POOL_SLOT[i][0]}\n/{ACTION_TO_POOL_SLOT[i][1]}"
                  for i in range(N_ACTIONS)]
        vals   = [counts.get(i, 0) for i in range(N_ACTIONS)]
        total  = max(sum(vals), 1)
        acols  = ["#3498db" if ACTION_TO_POOL_SLOT[i][1] == "full"
                  else "#e74c3c" for i in range(N_ACTIONS)]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("PPO Action Distribution (aggregated across all windows)",
                     fontsize=13, fontweight="bold")

        ax = axes[0]
        bars = ax.bar(range(N_ACTIONS), vals, color=acols, edgecolor="white")
        ax.set_xticks(range(N_ACTIONS))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Number of assignments")
        ax.set_title("Assignments per action")
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + total * 0.003,
                        f"{val/total*100:.1f}%", ha="center", va="bottom", fontsize=8)
        legend_patches = [
            mpatches.Patch(color="#3498db", label="Full slot"),
            mpatches.Patch(color="#e74c3c", label="Half slot"),
        ]
        ax.legend(handles=legend_patches, fontsize=9)

        ax = axes[1]
        full_t = sum(vals[i] for i in range(N_ACTIONS)
                     if ACTION_TO_POOL_SLOT[i][1] == "full")
        half_t = sum(vals[i] for i in range(N_ACTIONS)
                     if ACTION_TO_POOL_SLOT[i][1] == "half")
        wedge_labels = [f"Full slots\n({full_t/total*100:.1f}%)",
                        f"Half slots\n({half_t/total*100:.1f}%)"]
        ax.pie([full_t, half_t], labels=wedge_labels,
               colors=["#3498db", "#e74c3c"],
               autopct="%1.1f%%", startangle=90,
               textprops={"fontsize": 10})
        ax.set_title("Full vs Half slot usage")

        plt.tight_layout()
        p = output_dir / "eval_ppo_action_dist.png"
        plt.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Plot → {p}")

    # ── Fig 4: Radar chart ────────────────────────────────────────────────────
    try:
        radar_keys   = [
            "avg_wait_time_h",
            "avg_slowdown",
            "avg_core_waste_pct",
            "avg_mem_waste_pct",
        ]
        radar_labels = ["Wait\ntime", "Slow-\ndown", "Core\nwaste", "Mem\nwaste"]
        N      = len(radar_keys)
        angles = [n / N * 2 * np.pi for n in range(N)]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
        fig.suptitle("Performance radar\n(smaller area = worse)",
                     fontsize=12, fontweight="bold")

        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(radar_labels, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7, color="grey")
        ax.grid(color="grey", linestyle="--", linewidth=0.5, alpha=0.5)

        raw     = {m: [averaged[m].get(k, 0.0) for k in radar_keys] for m in methods}
        col_max = [max(raw[m][i] for m in methods) for i in range(N)]
        col_max = [v if v > 0 else 1.0 for v in col_max]
        norm    = {m: [raw[m][i] / col_max[i] for i in range(N)] for m in methods}

        for method in methods:
            values = norm[method] + norm[method][:1]
            ax.plot(angles, values, linewidth=2,
                    color=COLORS.get(method, "#888888"), label=method)
            ax.fill(angles, values, alpha=0.08,
                    color=COLORS.get(method, "#888888"))

        ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
        plt.tight_layout()
        p = output_dir / "eval_radar.png"
        plt.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Plot → {p}")
    except Exception as e:
        print(f"  Radar chart skipped: {e}")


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
    print("EAGLE EVALUATION - Co-allocation v2 (ActionMaskingModel)")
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
        "FCFS+FirstFit": lambda env: _run_baseline(env, POOL_PRIORITY_FIRSTFIT),
        "MemoryFitBest": lambda env: _run_baseline(env, POOL_PRIORITY_FIRSTFIT),
        "WorstFit":      lambda env: _run_baseline(env, POOL_PRIORITY_FIRSTFIT,
                                                    worst_fit=True),
        "Random":        lambda env: _run_baseline(env, POOL_PRIORITY_FIRSTFIT,
                                                    random_fit=True),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_window_results = []

    for w_idx, start in enumerate(starts):
        print(f"\n{'─' * 76}")
        print(f"WINDOW {w_idx+1}/{len(starts)}  -  "
              f"jobs [{start:,} → {start+args.episode_jobs:,}]")
        print(f"{'─' * 76}")

        env_config = {**base_env_config, "eval_start_idx": start}
        window_results = {}

        if action_fn is not None:
            print("  [1] PPO (ActionMaskingModel co-alloc v2)...")
            env         = EagleHPCEnvCoalloc(dict(env_config))
            render_path = RESULTS_DIR / f"render_ppo_win{w_idx+1}.txt"
            m           = run_ppo_on_window(action_fn, env, render_path=render_path)
            window_results["PPO"] = m
            print(f"    ✓ {m['jobs_completed']} jobs · "
                  f"wait={m['avg_wait_time_h']:.2f}h · "
                  f"half={m['half_slot_rate']*100:.1f}% · "
                  f"coloc={m['colocation_rate']*100:.1f}% · "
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
    plot_results(averaged, all_window_results, starts, RESULTS_DIR)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    avg_path = RESULTS_DIR / f"eval_averaged_{ts}.json"
    with open(avg_path, "w") as f:
        json.dump({method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
                   for method, m in averaged.items()}, f, indent=2)

    per_win_path = RESULTS_DIR / f"eval_per_window_{ts}.json"
    with open(per_win_path, "w") as f:
        json.dump([{
            "window": i + 1, "start_idx": s,
            "results": {method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
                        for method, m in wr.items()}
        } for i, (s, wr) in enumerate(zip(starts, all_window_results))], f, indent=2)

    print(f"\n  Averaged   : {avg_path}")
    print(f"  Per-window : {per_win_path}")
    print("\n" + "=" * 76)
    print("EVALUATION COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()