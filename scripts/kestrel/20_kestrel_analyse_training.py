"""
20_kestrel_analyse_training.py
============================
Analyse training convergence from Ray Tune logs.

Reads progress.csv from the LATEST PPO experiment across all subdirs
of checkpoints/

Produces detailed diagnostics:
  - Episode return and length
  - Losses (Policy vs VF vs Total) on log scale
  - Entropy + KL coefficient
  - VF Explained Variance
  - Policy stability (Approx KL + Grad Norm)
  - Return distribution: early vs late training

Console output includes convergence assessment and detailed PPO health check.
"""

from datetime import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# ── Paths ─────────────────────────────────────────────────────────────────────
timestamp      = datetime.now().strftime("%Y%m%d_%H%M%S")
PROJECT_ROOT   = Path(__file__).parent.parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "kestrel" /"training" / f"training_analysis_{timestamp}"


def find_latest_experiment(checkpoint_dir: Path) -> Path:
    """
    Find the most recently modified PPO experiment across all subdirs.
    Searches checkpoints/*/PPO_* and checkpoints/PPO_* for backwards compat.
    """
    ppo_dirs = sorted(
        [p for p in checkpoint_dir.glob("*/PPO_kestrel-scheduler_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    ppo_dirs += sorted(
        [p for p in checkpoint_dir.glob("PPO_kestrel-scheduler_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    if not ppo_dirs:
        raise FileNotFoundError(f"No PPO experiment found under {checkpoint_dir}")
    latest = ppo_dirs[-1]
    print(f"  Experiment: {latest.name}")
    print(f"  Full path:  {latest}")
    return latest


def load_training_results(exp_dir: Path) -> pd.DataFrame:
    """Try progress.csv first, then result.json (one JSON per line)."""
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


def plot_convergence(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Identify important columns ────────────────────────────────────────────
    reward_col      = _find_col(df, ["env_runners/episode_return_mean", "env_runners/episode_reward_mean",
                                     "episode_reward_mean", "episode_return_mean"])
    len_col         = _find_col(df, ["env_runners/episode_len_mean", "episode_len_mean"])
    policy_loss_col = _find_col(df, [c for c in df.columns if "policy_loss" in c.lower()])
    vf_loss_col     = _find_col(df, [c for c in df.columns if "vf_loss" in c.lower()])
    total_loss_col  = _find_col(df, [c for c in df.columns if "total_loss" in c.lower()])
    entropy_col     = _find_col(df, [c for c in df.columns if "entropy" in c.lower() and "coeff" not in c.lower()])
    kl_coeff_col    = _find_col(df, [c for c in df.columns if "cur_kl_coeff" in c])
    approx_kl_col   = _find_col(df, [c for c in df.columns if any(k in c.lower() for k in ["mean_kl", "approx_kl"])])
    vf_exp_col      = _find_col(df, [c for c in df.columns if "vf_explained" in c.lower()])
    grad_norm_col   = _find_col(df, [c for c in df.columns if "grad_norm" in c.lower()])

    x = df["training_iteration"] if "training_iteration" in df.columns else df.index

    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle("Kestrel PPO Training Analysis - Detailed Diagnostics", fontsize=16, fontweight="bold")

    # 1. Episode Return
    ax = axes[0, 0]
    if reward_col and df[reward_col].notna().any():
        valid = df[reward_col].dropna()
        ax.plot(x[:len(valid)], valid, linewidth=1.2, color="#2ecc71", alpha=0.7)
        smooth = valid.rolling(15, min_periods=1).mean()
        ax.plot(x[:len(smooth)], smooth, linewidth=2.5, color="#27ae60", label="Smoothed (15 iters)")
        ax.set_title("Episode Return")
        ax.set_ylabel("Return")
        ax.legend()
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Episode return data not found", ha="center", va="center")
        ax.axis("off")

    # 2. Episode Length
    ax = axes[0, 1]
    if len_col and df[len_col].notna().any():
        valid = df[len_col].dropna()
        ax.plot(x[:len(valid)], valid, color="#3498db")
        ax.set_title("Episode Length")
        ax.set_ylabel("Steps")
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Episode length data not found", ha="center", va="center")
        ax.axis("off")

    # 3. Losses (Policy vs VF vs Total)
    ax = axes[1, 0]
    if vf_loss_col and policy_loss_col and df[vf_loss_col].notna().any():
        ax.plot(x, df[vf_loss_col], label="VF Loss", color="#e74c3c", linewidth=1.5)
        ax.plot(x, df[policy_loss_col], label="Policy Loss", color="#3498db", linewidth=1.5)
        if total_loss_col and df[total_loss_col].notna().any():
            ax.plot(x, df[total_loss_col], label="Total Loss", color="#9b59b6", linestyle="--", linewidth=1.5)
        ax.set_title("Losses (log scale)")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Loss data not found", ha="center", va="center")
        ax.axis("off")

    # 4. Entropy + KL Coefficient
    ax = axes[1, 1]
    if entropy_col and df[entropy_col].notna().any():
        ax.plot(x, df[entropy_col], label="Entropy", color="#9b59b6", linewidth=1.8)
        ax.axhline(0.3, color="red", linestyle="--", alpha=0.6, label="Critical (0.3)")
        ax.set_ylabel("Entropy")
        ax.set_title("Entropy & KL Coefficient")
        ax.grid(alpha=0.3)

        if kl_coeff_col and df[kl_coeff_col].notna().any():
            ax2 = ax.twinx()
            kl_vals = df[kl_coeff_col].apply(lambda v: max(float(str(v)), 1e-10))
            ax2.semilogy(x, kl_vals, label="KL coeff", color="#f39c12", linewidth=1.8)
            ax2.set_ylabel("KL coeff (log scale)")
            ax2.axhline(0.2, color="#f39c12", linestyle="--", alpha=0.5)
            ax2.legend(loc="upper right")
        ax.legend(loc="upper left")
    else:
        ax.text(0.5, 0.5, "Entropy/KL data not found", ha="center", va="center")
        ax.axis("off")

    # 5. VF Explained Variance
    ax = axes[2, 0]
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

    # 6. Policy Stability (Approx KL + Grad Norm)
    # 6. Policy Stability (KL & Grad Norm) - versão melhorada
    ax = axes[2, 1]
    plotted = False

    kl_col = _find_col(df, ["info/learner/default_policy/learner_stats/kl", "kl"])
    if kl_col and df[kl_col].notna().any():
        ax.plot(x, df[kl_col], label="KL Divergence", color="#e67e22", linewidth=1.8)
        plotted = True

    # Procura Grad Norm
    grad_col = _find_col(df, ["info/learner/default_policy/learner_stats/grad_gnorm", "grad_gnorm", "grad_norm"])
    if grad_col and df[grad_col].notna().any():
        ax.plot(x, df[grad_col], label="Grad Norm", color="#34495e", linewidth=1.8)
        plotted = True

    if plotted:
        ax.set_title("Policy Stability (KL & Grad Norm)")
        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_yscale('log')   
    else:
        ax.text(0.5, 0.5, "Policy stability metrics not found\n(kl / grad_gnorm)", 
                ha="center", va="center")
        ax.axis("off")

    plt.tight_layout()
    path = output_dir / "training_diagnostics.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Detailed diagnostics plot saved: {path}")

    # ── Console Diagnostics ───────────────────────────────────────────────────
    print(f"\n{'CONVERGENCE ASSESSMENT':─<60}")
    if reward_col and len(df) >= 30:
        valid = df[reward_col].dropna()
        n = min(20, len(valid) // 5)
        early_r = valid.iloc[:n].mean()
        late_r  = valid.iloc[-n:].mean()
        late_std = valid.iloc[-n:].std()

        print(f"  Trend:      {'IMPROVING ↑' if late_r > early_r else 'NOT improving ↓'}")
        print(f"  Stability:  {'STABILISING' if late_std < valid.iloc[:n].std() else 'UNSTABLE'}")

        last_n = min(30, len(valid))
        slope = np.polyfit(range(last_n), valid.iloc[-last_n:], 1)[0]
        print(f"  Plateau:    {'YES - consider stopping' if abs(slope) < 1.0 else 'NO - still progressing'}")
        print(f"  Slope (last {last_n} iters): {slope:+.2f} per iteration")

    # ── PPO Health Summary ────────────────────────────────────────────────────
    print(f"\n{'PPO HEALTH (last iteration)':─<60}")

    if kl_coeff_col and df[kl_coeff_col].notna().any():
        last_kl = float(str(df[kl_coeff_col].iloc[-1]))
        status = "✓ OK" if last_kl > 0.01 else "✗ COLLAPSED - use_kl_loss=False recommended"
        print(f"  kl_coeff (last):     {last_kl:.2e}   {status}")

    if entropy_col and df[entropy_col].notna().any():
        last_ent = df[entropy_col].iloc[-1]
        status = "✓ healthy" if last_ent > 0.5 else "⚠ LOW - increase entropy_coeff"
        print(f"  entropy (last):      {last_ent:.4f}   {status}")

    if vf_exp_col and df[vf_exp_col].notna().any():
        last_vf = df[vf_exp_col].iloc[-1]
        status = "✓ Good" if last_vf > 0.7 else "⚠ Weak - increase batch size or epochs" if last_vf > 0.4 else "✗ Very weak"
        print(f"  vf_explained (last): {last_vf:.3f}   {status}")

    if vf_loss_col and policy_loss_col:
        last_vfl = abs(df[vf_loss_col].iloc[-1])
        last_pl  = abs(df[policy_loss_col].iloc[-1])
        ratio    = last_vfl / max(last_pl, 1e-8)
        status   = "⚠ VF dominates strongly - reduce vf_clip_param" if ratio > 50 else \
                   "⚠ VF dominates - reduce vf_clip_param" if ratio > 20 else "✓ Balanced"
        print(f"  vf_loss / policy_loss: {ratio:.0f}x   {status}")

    if approx_kl_col and df[approx_kl_col].notna().any():
        print(f"  approx_kl (last):    {df[approx_kl_col].iloc[-1]:.4f}")

    if grad_norm_col and df[grad_norm_col].notna().any():
        print(f"  grad_norm (last):    {df[grad_norm_col].iloc[-1]:.2f}")


def main():
    print("\n" + "=" * 80)
    print("KESTREL TRAINING ANALYSIS")
    print("=" * 80 + "\n")

    exp_dir = find_latest_experiment(CHECKPOINT_DIR)
    df      = load_training_results(exp_dir)

    print(f"\n  Iterations loaded: {len(df)}")

    metric_cols = [c for c in df.columns if any(k in c.lower() for k in
                  ["reward", "return", "loss", "len", "entropy", "kl", "vf", "grad"])]
    print(f"\n  Key metrics available:")
    for c in sorted(metric_cols):
        print(f"    {c}")

    plot_convergence(df, RESULTS_DIR)

    csv_path = RESULTS_DIR / f"training_metrics_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Full metrics CSV: {csv_path}")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()