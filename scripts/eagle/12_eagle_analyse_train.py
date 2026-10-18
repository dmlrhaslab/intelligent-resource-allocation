"""
12_eagle_analyse_training.py
============================
Analyse training convergence from Ray Tune logs.

Reads progress.csv from the latest PPO experiment across all subdirs of checkpoints/

Produces detailed diagnostics:
  - Episode return and length
  - Losses (Policy vs VF vs Total) on log scale
  - Entropy
  - VF Explained Variance
  - Policy stability (VF Loss / Policy Loss ratio)
  - Return distribution: early vs late training

Console output includes convergence assessment and detailed PPO health check.
"""

from datetime import datetime
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.training_analysis_common import (
    find_latest_experiment, load_training_results, find_col,
    find_reward_and_length_cols, plot_episode_return, plot_episode_length,
    print_convergence_assessment, print_available_metrics,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
timestamp      = datetime.now().strftime("%Y%m%d_%H%M%S")
PROJECT_ROOT   = Path(__file__).parent.parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "eagle" / "training" / f"training_analysis_{timestamp}"

PLOT_TITLE = "Eagle Co-allocation PPO Training Analysis"


def plot_convergence(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Font sizes ────────────────────────────────────────────────────────────
    SCALE = 1.6
    plt.rcParams.update({
        "font.size":         11 * SCALE,
        "axes.titlesize":    14 * SCALE,
        "axes.labelsize":    12 * SCALE,
        "xtick.labelsize":   11 * SCALE,
        "ytick.labelsize":   11 * SCALE,
        "legend.fontsize":    10 * SCALE,
        "figure.titlesize":  15 * SCALE,
    })

    # ── Identify important columns ────────────────────────────────────────────
    reward_col, len_col = find_reward_and_length_cols(df)
    policy_loss_col = find_col(df, [c for c in df.columns if "policy_loss" in c.lower()])
    vf_loss_col     = find_col(df, [c for c in df.columns if "vf_loss" in c.lower()])
    total_loss_col  = find_col(df, [c for c in df.columns if "total_loss" in c.lower()])
    entropy_col     = find_col(df, [c for c in df.columns if "entropy" in c.lower() and "coeff" not in c.lower()])
    approx_kl_col   = find_col(df, ["info/learner/default_policy/learner_stats/kl", "kl"])
    vf_exp_col      = find_col(df, [c for c in df.columns if "vf_explained" in c.lower()])
    grad_norm_col   = find_col(df, ["info/learner/default_policy/learner_stats/grad_gnorm", "grad_gnorm", "grad_norm"])

    x = df["training_iteration"] if "training_iteration" in df.columns else df.index

    fig, axes = plt.subplots(3, 2, figsize=(14, 11.5))
    fig.suptitle(PLOT_TITLE, fontweight="bold")

    # 1. Episode Return / 2. Episode Length (shared panels)
    plot_episode_return(axes[0, 0], df, x, reward_col)
    plot_episode_length(axes[0, 1], df, x, len_col)

    # 3. Losses (Policy vs VF vs Total)
    ax = axes[1, 0]
    if vf_loss_col and policy_loss_col and df[vf_loss_col].notna().any():
        ax.plot(x, df[vf_loss_col], label="VF Loss", color="#e74c3c", linewidth=1.5)
        ax.plot(x, df[policy_loss_col], label="Policy Loss", color="#3498db", linewidth=1.5)
        if total_loss_col and df[total_loss_col].notna().any():
            ax.plot(x, df[total_loss_col], label="Total Loss", color="#9b59b6", linestyle="--", linewidth=1.5)
        ax.set_title("Training Losses")
        ax.set_ylabel("Loss (log scale)")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Loss data not found", ha="center", va="center")
        ax.axis("off")

    # 4. Entropy
    ax = axes[2, 0]
    if entropy_col and df[entropy_col].notna().any():
        ax.plot(x, df[entropy_col], color="#9b59b6", linewidth=1.8)
        ax.set_ylabel("Entropy")
        ax.set_title("Entropy")
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Entropy data not found", ha="center", va="center")
        ax.axis("off")

    # 5. VF Explained Variance
    ax = axes[1, 1]
    if vf_exp_col and df[vf_exp_col].notna().any():
        ax.plot(x, df[vf_exp_col], color="#1abc9c", linewidth=2)
        ax.axhline(0.5, color="orange", linestyle="--", label="Acceptable")
        ax.axhline(0.8, color="green", linestyle="--", label="Good")
        ax.set_title("VF Explained Variance")
        ax.set_ylabel("Explained Variance")
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "VF Explained Variance not found", ha="center", va="center")
        ax.axis("off")

    # 6. Policy Stability (VF Loss / Policy Loss ratio)
    ax = axes[2, 1]
    if vf_loss_col and policy_loss_col and df[vf_loss_col].notna().any():
        ratio = df[vf_loss_col].abs() / df[policy_loss_col].abs().clip(lower=1e-8)
        ax.plot(x, ratio, color="#e67e22", linewidth=1.8)
        ax.axhline(20, color="orange", linestyle="--", alpha=0.5, label="VF starts to dominate")
        ax.axhline(50, color="red",    linestyle="--", alpha=0.5, label="VF dominates strongly")
        ax.set_title("Policy Stability")
        ax.set_ylabel("Ratio")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Loss data not found", ha="center", va="center")
        ax.axis("off")

    plt.tight_layout()
    path = output_dir / "training_diagnostics.pdf"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Detailed diagnostics plot saved: {path}")

    # ── Console Diagnostics ───────────────────────────────────────────────────
    print_convergence_assessment(df, reward_col)

    # ── PPO Health Summary ────────────────────────────────────────────────────
    print(f"\n{'PPO HEALTH (last iteration)':<60}")

    if entropy_col and df[entropy_col].notna().any():
        last_ent = df[entropy_col].iloc[-1]
        status = "✓ healthy" if last_ent > 0.5 else "Low: increase entropy_coeff"
        print(f"  entropy (last):      {last_ent:.4f}   {status}")

    if vf_exp_col and df[vf_exp_col].notna().any():
        last_vf = df[vf_exp_col].iloc[-1]
        status = "✓ Good" if last_vf > 0.7 else "Weak: increase batch size or epochs" if last_vf > 0.4 else "Very weak"
        print(f"  vf_explained (last): {last_vf:.3f}   {status}")

    if vf_loss_col and policy_loss_col:
        last_vfl = abs(df[vf_loss_col].iloc[-1])
        last_pl  = abs(df[policy_loss_col].iloc[-1])
        ratio    = last_vfl / max(last_pl, 1e-8)
        status   = "VF dominates strongly: reduce vf_clip_param" if ratio > 50 else \
                   "VF dominates: reduce vf_clip_param" if ratio > 20 else "✓ Balanced"
        print(f"  vf_loss / policy_loss: {ratio:.0f}x   {status}")

    if approx_kl_col and df[approx_kl_col].notna().any():
        print(f"  approx_kl (last):    {df[approx_kl_col].iloc[-1]:.4f}")

    if grad_norm_col and df[grad_norm_col].notna().any():
        print(f"  grad_norm (last):    {df[grad_norm_col].iloc[-1]:.2f}")


def main():
    print("\n" + "=" * 80)
    print("EAGLE TRAINING ANALYSIS")
    print("=" * 80 + "\n")

    # PPO_eagle-coalloc and PPO_eagle-scheduler
    exp_dir = find_latest_experiment(CHECKPOINT_DIR, "PPO_eagle-coalloc*", "PPO")
    df      = load_training_results(exp_dir)

    print(f"\n  Iterations loaded: {len(df)}")

    print_available_metrics(df, ["reward", "return", "loss", "len", "entropy", "kl", "vf", "grad"])

    plot_convergence(df, RESULTS_DIR)

    csv_path = RESULTS_DIR / f"training_metrics_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Full metrics CSV: {csv_path}")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()