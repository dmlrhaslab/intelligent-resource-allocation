"""
17_eagle_analyse_train_coalloc.py
==================================
Analyse training convergence for the Eagle co-allocation experiment.

Searches for ppo_eagle_coalloc* experiments under checkpoints/.
Produces:
  - training_diagnostics_coalloc.png  (6-panel health diagnostics)
  - training_convergence_coalloc.png  (return curve + distribution + slope)
  - training_metrics_coalloc_<ts>.csv (full metrics CSV)

Usage:
    python scripts/17_eagle_analyse_train_coalloc.py
"""

from datetime import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

timestamp      = datetime.now().strftime("%Y%m%d_%H%M%S")
PROJECT_ROOT   = Path(__file__).parent.parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = (PROJECT_ROOT / "results" / "eagle" / "training"
                  / f"training_analysis_coalloc_{timestamp}")


# ── Experiment discovery ──────────────────────────────────────────────────────

def find_latest_experiment(checkpoint_dir: Path) -> Path:
    ppo_dirs = sorted(
        [p for p in checkpoint_dir.glob("ppo_eagle_coalloc*/PPO_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    if not ppo_dirs:
        ppo_dirs = sorted(
            [p for p in checkpoint_dir.glob("*/PPO_*") if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
        )
    if not ppo_dirs:
        raise FileNotFoundError(f"No PPO experiment found under {checkpoint_dir}")
    latest = ppo_dirs[-1]
    print(f"  Experiment: {latest.name}")
    print(f"  Full path:  {latest}")
    return latest


def load_training_results(exp_dir: Path) -> pd.DataFrame:
    progress_file = exp_dir / "progress.csv"
    result_file   = exp_dir / "result.json"
    if progress_file.exists():
        print(f"  Loading: {progress_file.name}")
        return pd.read_csv(progress_file)
    if result_file.exists():
        print(f"  Loading: {result_file.name}")
        rows = []
        with open(result_file) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)
    raise FileNotFoundError(f"No progress.csv or result.json in {exp_dir}")


def _find_col(df: pd.DataFrame, candidates: list) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


# ── Plot 1: Diagnostic panels ─────────────────────────────────────────────────

def plot_diagnostics(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    reward_col  = _find_col(df, ["env_runners/episode_return_mean",
                                  "env_runners/episode_reward_mean",
                                  "episode_reward_mean", "episode_return_mean"])
    len_col     = _find_col(df, ["env_runners/episode_len_mean", "episode_len_mean"])
    pl_col      = _find_col(df, [c for c in df.columns if "policy_loss" in c.lower()])
    vf_loss_col = _find_col(df, [c for c in df.columns if "vf_loss" in c.lower()])
    tot_col     = _find_col(df, [c for c in df.columns if "total_loss" in c.lower()])
    ent_col     = _find_col(df, [c for c in df.columns
                                  if "entropy" in c.lower() and "coeff" not in c.lower()])
    kl_coef_col = _find_col(df, [c for c in df.columns if "cur_kl_coeff" in c])
    vf_exp_col  = _find_col(df, [c for c in df.columns if "vf_explained" in c.lower()])
    kl_col      = _find_col(df, ["info/learner/default_policy/learner_stats/kl", "kl"])
    grad_col    = _find_col(df, ["info/learner/default_policy/learner_stats/grad_gnorm",
                                  "grad_gnorm", "grad_norm"])

    x = df["training_iteration"] if "training_iteration" in df.columns else df.index

    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle("Eagle PPO Training Diagnostics - Co-allocation",
                 fontsize=15, fontweight="bold")

    # 1. Episode Return
    ax = axes[0, 0]
    if reward_col and df[reward_col].notna().any():
        valid  = df[reward_col].dropna()
        xi     = x[:len(valid)]
        smooth = valid.rolling(15, min_periods=1).mean()
        ax.plot(xi, valid,  color="#2ecc71", alpha=0.4, linewidth=1.0, label="Raw")
        ax.plot(xi, smooth, color="#27ae60", linewidth=2.5, label="Smoothed (15)")
        ax.fill_between(xi,
                        valid.rolling(15, min_periods=1).min(),
                        valid.rolling(15, min_periods=1).max(),
                        alpha=0.1, color="#27ae60")
        ax.set_title("Episode Return", fontweight="bold")
        ax.set_ylabel("Return")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No reward data", ha="center", va="center")
        ax.axis("off")

    # 2. Episode Length
    ax = axes[0, 1]
    if len_col and df[len_col].notna().any():
        valid = df[len_col].dropna()
        ax.plot(x[:len(valid)], valid, color="#3498db", linewidth=1.5)
        ax.set_title("Episode Length (steps)", fontweight="bold")
        ax.set_ylabel("Steps")
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No episode length data", ha="center", va="center")
        ax.axis("off")

    # 3. Losses
    ax = axes[1, 0]
    if vf_loss_col and pl_col and df[vf_loss_col].notna().any():
        ax.plot(x, df[vf_loss_col], label="VF Loss",     color="#e74c3c", linewidth=1.5)
        ax.plot(x, df[pl_col],      label="Policy Loss", color="#3498db", linewidth=1.5)
        if tot_col and df[tot_col].notna().any():
            ax.plot(x, df[tot_col], label="Total Loss", color="#9b59b6",
                    linestyle="--", linewidth=1.5)
        ax.set_title("Losses (log scale)", fontweight="bold")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No loss data", ha="center", va="center")
        ax.axis("off")

    # 4. Entropy
    ax = axes[1, 1]
    if ent_col and df[ent_col].notna().any():
        ax.plot(x, df[ent_col], label="Entropy", color="#9b59b6", linewidth=1.8)
        ax.axhline(0.3, color="red",    linestyle="--", alpha=0.7, label="Critical (0.3)")
        ax.axhline(0.5, color="orange", linestyle="--", alpha=0.7, label="Target  (0.5)")
        ax.set_title("Policy Entropy", fontweight="bold")
        ax.set_ylabel("Entropy")
        ax.grid(alpha=0.3)
        if kl_coef_col and df[kl_coef_col].notna().any():
            ax2 = ax.twinx()
            kv  = df[kl_coef_col].apply(lambda v: max(float(str(v)), 1e-10))
            ax2.semilogy(x, kv, color="#f39c12", linewidth=1.5, label="KL coeff")
            ax2.set_ylabel("KL coeff (log)")
            ax2.legend(loc="upper right", fontsize=8)
        ax.legend(loc="upper left", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No entropy data", ha="center", va="center")
        ax.axis("off")

    # 5. VF Explained Variance
    ax = axes[2, 0]
    if vf_exp_col and df[vf_exp_col].notna().any():
        ax.plot(x, df[vf_exp_col], color="#1abc9c", linewidth=2)
        ax.axhline(0.5, color="orange", linestyle="--", label="Acceptable (0.5)")
        ax.axhline(0.8, color="green",  linestyle="--", label="Good (0.8)")
        ax.set_title("VF Explained Variance", fontweight="bold")
        ax.set_ylabel("Explained Variance")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No VF explained variance", ha="center", va="center")
        ax.axis("off")

    # 6. Policy Stability
    ax      = axes[2, 1]
    plotted = False
    if kl_col and df[kl_col].notna().any():
        ax.plot(x, df[kl_col], label="KL Divergence", color="#e67e22", linewidth=1.8)
        plotted = True
    if grad_col and df[grad_col].notna().any():
        ax.plot(x, df[grad_col], label="Grad Norm", color="#34495e", linewidth=1.8)
        plotted = True
    if plotted:
        ax.set_title("Policy Stability (KL & Grad Norm)", fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_yscale("log")
    else:
        ax.text(0.5, 0.5, "No stability data", ha="center", va="center")
        ax.axis("off")

    for ax_row in axes:
        for ax in ax_row:
            ax.set_xlabel("Training Iteration", fontsize=9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = output_dir / "training_diagnostics_coalloc.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot → {path}")


# ── Plot 2: Convergence detail ────────────────────────────────────────────────

def plot_convergence_detail(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    reward_col = _find_col(df, ["env_runners/episode_return_mean",
                                 "env_runners/episode_reward_mean",
                                 "episode_reward_mean", "episode_return_mean"])
    if not reward_col or not df[reward_col].notna().any():
        print("  Convergence detail skipped: no reward column.")
        return

    valid = df[reward_col].dropna()
    x     = (df["training_iteration"] if "training_iteration" in df.columns
              else df.index)[:len(valid)]
    n     = len(valid)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Eagle PPO - Convergence Detail (Co-allocation)",
                 fontsize=13, fontweight="bold")

    # Panel 1: Full return curve
    ax     = axes[0]
    smooth = valid.rolling(15, min_periods=1).mean()
    ax.plot(x, valid,  color="#2ecc71", alpha=0.3, linewidth=1.0, label="Raw")
    ax.plot(x, smooth, color="#27ae60", linewidth=2.5, label="Smoothed (15)")
    ax.fill_between(x,
                    valid.rolling(15, min_periods=1).min(),
                    valid.rolling(15, min_periods=1).max(),
                    alpha=0.1, color="#27ae60", label="Min-Max band")
    ax.set_title("Return over Training", fontweight="bold")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Return")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 2: Early vs Late histogram
    ax     = axes[1]
    n_side = max(10, n // 5)
    early  = valid.iloc[:n_side].values
    late   = valid.iloc[-n_side:].values
    bins   = np.linspace(valid.min(), valid.max(), 30)
    ax.hist(early, bins=bins, alpha=0.6, color="#e74c3c",
            label=f"Early ({n_side} iters,  μ={np.mean(early):.3f})")
    ax.hist(late,  bins=bins, alpha=0.6, color="#2ecc71",
            label=f"Late  ({n_side} iters,  μ={np.mean(late):.3f})")
    ax.axvline(np.mean(early), color="#e74c3c", linestyle="--", linewidth=1.5)
    ax.axvline(np.mean(late),  color="#2ecc71", linestyle="--", linewidth=1.5)
    ax.set_title("Return Distribution: Early vs Late", fontweight="bold")
    ax.set_xlabel("Return")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 3: Rolling improvement slope
    ax     = axes[2]
    window = max(5, n // 10)
    slopes, xi_s = [], []
    for i in range(window, n):
        seg   = valid.iloc[i - window:i].values
        slope = np.polyfit(range(window), seg, 1)[0]
        slopes.append(slope)
        xi_s.append(x.iloc[i] if hasattr(x, "iloc") else x[i])
    if slopes:
        ax.plot(xi_s, slopes, color="#3498db", linewidth=1.5)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.fill_between(xi_s, slopes, 0,
                        where=[s > 0 for s in slopes],
                        alpha=0.2, color="#2ecc71", label="Improving")
        ax.fill_between(xi_s, slopes, 0,
                        where=[s <= 0 for s in slopes],
                        alpha=0.2, color="#e74c3c", label="Declining")
        ax.set_title(f"Rolling Improvement Rate\n(slope, {window}-iter window)",
                     fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Slope (return/iter)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = output_dir / "training_convergence_coalloc.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot → {path}")


# ── Console diagnostics ───────────────────────────────────────────────────────

def print_console_diagnostics(df: pd.DataFrame):
    reward_col  = _find_col(df, ["env_runners/episode_return_mean",
                                  "env_runners/episode_reward_mean",
                                  "episode_reward_mean", "episode_return_mean"])
    vf_exp_col  = _find_col(df, [c for c in df.columns if "vf_explained" in c.lower()])
    ent_col     = _find_col(df, [c for c in df.columns
                                  if "entropy" in c.lower() and "coeff" not in c.lower()])
    vf_loss_col = _find_col(df, [c for c in df.columns if "vf_loss" in c.lower()])
    pl_col      = _find_col(df, [c for c in df.columns if "policy_loss" in c.lower()])
    grad_col    = _find_col(df, ["info/learner/default_policy/learner_stats/grad_gnorm",
                                  "grad_gnorm", "grad_norm"])

    print(f"\n{'CONVERGENCE ASSESSMENT':─<60}")
    if reward_col and len(df) >= 20:
        valid  = df[reward_col].dropna()
        n_side = max(10, len(valid) // 5)
        early  = valid.iloc[:n_side].mean()
        late   = valid.iloc[-n_side:].mean()
        late_s = valid.iloc[-n_side:].std()
        last_n = min(30, len(valid))
        slope  = np.polyfit(range(last_n), valid.iloc[-last_n:], 1)[0]
        print(f"  Trend:     {'IMPROVING ↑' if late > early else 'NOT improving ↓'}"
              f"  (early={early:.3f} → late={late:.3f})")
        print(f"  Stability: {'STABILISING' if late_s < valid.iloc[:n_side].std() else 'UNSTABLE'}"
              f"  (late std={late_s:.3f})")
        print(f"  Plateau:   {'YES - consider stopping' if abs(slope) < 0.5 else 'NO - still learning'}")
        print(f"  Slope (last {last_n} iters): {slope:+.4f} return/iter")

    print(f"\n{'PPO HEALTH (last iteration)':─<60}")
    if ent_col and df[ent_col].notna().any():
        v = df[ent_col].iloc[-1]
        print(f"  Entropy (last):       {v:.4f}   "
              f"{'✓ healthy' if v > 0.5 else '⚠ LOW - increase entropy_coeff'}")

    if vf_exp_col and df[vf_exp_col].notna().any():
        v = df[vf_exp_col].iloc[-1]
        print(f"  VF Explained (last):  {v:.3f}   "
              f"{'✓ Good' if v > 0.7 else ('⚠ Weak' if v > 0.4 else '✗ Very weak')}")

    if vf_loss_col and pl_col:
        ratio = abs(df[vf_loss_col].iloc[-1]) / max(abs(df[pl_col].iloc[-1]), 1e-8)
        print(f"  VF/Policy loss ratio: {ratio:.0f}x   "
              f"{'⚠ VF dominates - reduce vf_clip_param' if ratio > 20 else '✓ Balanced'}")

    if grad_col and df[grad_col].notna().any():
        v = df[grad_col].iloc[-1]
        print(f"  Grad norm (last):     {v:.3f}   "
              f"{'✓ OK' if v < 2.0 else '⚠ HIGH - reduce grad_clip'}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 80)
    print("EAGLE TRAINING ANALYSIS - Co-allocation")
    print("=" * 80 + "\n")

    exp_dir = find_latest_experiment(CHECKPOINT_DIR)
    df      = load_training_results(exp_dir)

    print(f"\n  Iterations loaded: {len(df)}")

    metric_cols = [c for c in df.columns if any(k in c.lower() for k in
                   ["reward", "return", "loss", "len", "entropy", "kl", "vf", "grad"])]
    print(f"\n  Key metrics available:")
    for c in sorted(metric_cols):
        print(f"    {c}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'─' * 60}")
    print("Generating plots...")
    plot_diagnostics(df, RESULTS_DIR)
    plot_convergence_detail(df, RESULTS_DIR)

    print_console_diagnostics(df)

    csv_path = RESULTS_DIR / f"training_metrics_coalloc_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Metrics CSV: {csv_path}")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()