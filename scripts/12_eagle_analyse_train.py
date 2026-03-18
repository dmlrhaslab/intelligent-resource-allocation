"""
12_eagle_analyse_training.py
============================
Analyse training convergence from Ray Tune logs.

Reads progress.csv from the LATEST PPO experiment across all subdirs
of checkpoints/

Produces 4 panels:
  1. Episode return over iterations (with smoothing)
  2. Episode length over iterations
  3. Entropy + KL coeff - key PPO health indicators
  4. Return distribution: early vs late training

Console output includes convergence assessment and PPO health check
(kl_coeff collapse, entropy, vf_explained_var).
"""

from datetime import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── Paths ─────────────────────────────────────────────────────────────────────
timestamp      = datetime.now().strftime("%Y%m%d_%H%M%S")
PROJECT_ROOT   = Path(__file__).parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "eagle" / f"training_analysis_{timestamp}"


def find_latest_experiment(checkpoint_dir: Path) -> Path:
    """
    Find the most recently modified PPO experiment across all subdirs.
    Searches checkpoints/*/PPO_* and checkpoints/PPO_* for backwards compat.
    """
    ppo_dirs = sorted(
        [p for p in checkpoint_dir.glob("*/PPO_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    ppo_dirs += sorted(
        [p for p in checkpoint_dir.glob("PPO_*") if p.is_dir()],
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

    # ── Identify columns ──────────────────────────────────────────────────────
    reward_col = _find_col(df, [
        "env_runners/episode_return_mean",
        "env_runners/episode_reward_mean",
        "episode_reward_mean",
        "episode_return_mean",
    ])
    len_col = _find_col(df, [
        "env_runners/episode_len_mean",
        "episode_len_mean",
    ])
    loss_col = _find_col(df, [c for c in df.columns
                               if "policy_loss" in c.lower()])
    vf_loss_col  = _find_col(df, [c for c in df.columns if "vf_loss" in c.lower()])
    entropy_col  = _find_col(df, [c for c in df.columns
                                   if "entropy" in c.lower() and "coeff" not in c.lower()])
    kl_coeff_col = _find_col(df, [c for c in df.columns if "cur_kl_coeff" in c])
    vf_exp_col   = _find_col(df, [c for c in df.columns if "vf_explained" in c.lower()])

    iter_col = "training_iteration" if "training_iteration" in df.columns else None
    x = df[iter_col] if iter_col else df.index

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Eagle PPO - Training Convergence", fontsize=15, fontweight="bold")

    # ── Panel 1: Episode return ───────────────────────────────────────────────
    ax = axes[0, 0]
    if reward_col:
        valid = df[reward_col].dropna()
        ax.plot(x[:len(valid)], valid, linewidth=1.5, color="#2ecc71", alpha=0.8)
        window = max(10, len(df) // 20)
        smooth = valid.rolling(window, min_periods=1).mean()
        ax.plot(x[:len(smooth)], smooth, linewidth=2, color="#1a7a44",
                label=f"Rolling mean ({window} iters)")
        ax.set_title("Episode Return", fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Return")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        early = valid.iloc[:min(10, len(valid))].mean()
        late  = valid.iloc[-min(10, len(valid)):].mean()
        best  = valid.max()
        print(f"\n{'EPISODE RETURN':─<50}")
        print(f"  Initial (first 10):  {early:>12.2f}")
        print(f"  Final (last 10):     {late:>12.2f}")
        print(f"  Best:                {best:>12.2f}")
        if abs(early) > 0:
            print(f"  Improvement:         {(late-early)/abs(early)*100:>+11.1f}%")
    else:
        ax.text(0.5, 0.5, "Episode return not found", ha="center", va="center")
        ax.axis("off")

    # ── Panel 2: Episode length ───────────────────────────────────────────────
    ax = axes[0, 1]
    if len_col:
        valid = df[len_col].dropna()
        ax.plot(x[:len(valid)], valid, linewidth=1.5, color="#3498db", alpha=0.8)
        smooth = valid.rolling(max(10, len(df)//20), min_periods=1).mean()
        ax.plot(x[:len(smooth)], smooth, linewidth=2, color="#1a5276")
        ax.set_title("Episode Length (steps)", fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Steps per episode")
        ax.grid(alpha=0.3)

        early = valid.iloc[:min(10, len(valid))].mean()
        late  = valid.iloc[-min(10, len(valid)):].mean()
        print(f"\n{'EPISODE LENGTH':─<50}")
        print(f"  Initial: {early:.0f}  →  Final: {late:.0f}  "
              f"(Δ {late-early:+.0f} steps)")
    else:
        ax.text(0.5, 0.5, "Episode length not found", ha="center", va="center")
        ax.axis("off")

    # ── Panel 3: Entropy + KL coeff (PPO health) ──────────────────────────────
    ax = axes[1, 0]
    plotted = False

    if entropy_col and df[entropy_col].notna().any():
        valid_ent = df[entropy_col].dropna()
        ax.plot(x[:len(valid_ent)], valid_ent, linewidth=1.5,
                color="#9b59b6", alpha=0.8, label="Entropy")
        ax.set_ylabel("Entropy", color="#9b59b6")
        ax.tick_params(axis="y", labelcolor="#9b59b6")
        # Red zone below 0.3 - entropy is dangerously low
        ax.axhline(0.3, color="#9b59b6", linestyle="--", alpha=0.4, linewidth=1)
        ax.text(x.iloc[0], 0.32, "min healthy (0.3)",
                color="#9b59b6", fontsize=8)
        plotted = True

        if kl_coeff_col and df[kl_coeff_col].notna().any():
            ax2 = ax.twinx()
            # kl_coeff can collapse to ~0 - use log scale to show collapse
            kl_vals = df[kl_coeff_col].apply(lambda v: max(float(str(v)), 1e-10))
            ax2.semilogy(x, kl_vals, linewidth=1.5, color="#e67e22",
                         alpha=0.8, label="kl_coeff")
            ax2.set_ylabel("kl_coeff (log scale)", color="#e67e22")
            ax2.tick_params(axis="y", labelcolor="#e67e22")
            # Expected value if fixed at 0.2
            ax2.axhline(0.2, color="#e67e22", linestyle="--", alpha=0.4, linewidth=1)
            ax2.text(x.iloc[-1], 0.22, "target (0.2)",
                     color="#e67e22", fontsize=8, ha="right")

        ax.set_title("Entropy & KL coeff - PPO health", fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.grid(alpha=0.3)

        early = valid_ent.iloc[:min(10, len(valid_ent))].mean()
        late  = valid_ent.iloc[-min(10, len(valid_ent)):].mean()
        print(f"\n{'ENTROPY':─<50}")
        print(f"  Initial: {early:.4f}  →  Final: {late:.4f}  "
              f"{'✓ healthy' if late > 0.5 else '⚠  LOW - increase entropy_coeff'}")

    if not plotted and loss_col:
        valid = df[loss_col].dropna()
        ax.plot(x[:len(valid)], valid, linewidth=1.5, color="#e74c3c", alpha=0.8)
        ax.set_title("Policy Loss", fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)
    elif not plotted:
        ax.text(0.5, 0.5, "Entropy/KL data not found", ha="center", va="center")
        ax.axis("off")

    # ── Panel 4: Return distribution ─────────────────────────────────────────
    ax = axes[1, 1]
    if reward_col and len(df) >= 20:
        valid = df[reward_col].dropna()
        n = min(50, len(valid) // 4)
        ax.hist(valid.iloc[:n], bins=25, alpha=0.6,
                color="#e67e22", label=f"First {n} iters")
        ax.hist(valid.iloc[-n:], bins=25, alpha=0.6,
                color="#2ecc71", label=f"Last {n} iters")
        ax.set_title("Return Distribution: Early vs Late Training", fontweight="bold")
        ax.set_xlabel("Episode return")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center")
        ax.axis("off")

    plt.tight_layout()
    path = output_dir / "training_convergence.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n  Plot saved: {path}")

    # ── Convergence assessment ────────────────────────────────────────────────
    print(f"\n{'CONVERGENCE ASSESSMENT':─<50}")
    if reward_col and len(df) >= 40:
        valid    = df[reward_col].dropna()
        n        = min(20, len(valid) // 5)
        early_r  = valid.iloc[:n].mean()
        late_r   = valid.iloc[-n:].mean()
        late_std = valid.iloc[-n:].std()
        early_std = valid.iloc[:n].std()

        print(f"  Trend:      {'IMPROVING ↑' if late_r > early_r else 'NOT improving ↓'}")
        print(f"  Stability:  {'STABILISING (variance ↓)' if late_std < early_std else 'UNSTABLE (variance ↑)'}")

        last_n = min(30, len(valid))
        slope  = np.polyfit(range(last_n), valid.iloc[-last_n:], 1)[0]
        print(f"  Plateau:    {'YES - consider stopping' if abs(slope) < 1.0 else 'NO - still progressing'}")
        print(f"  Slope (last {last_n} iters): {slope:+.2f} per iteration")

    # ── PPO health summary ────────────────────────────────────────────────────
    print(f"\n{'PPO HEALTH (last iteration)':─<50}")

    if kl_coeff_col and df[kl_coeff_col].notna().any():
        last_kl = float(str(df[kl_coeff_col].iloc[-1]))
        status  = "✓ OK" if last_kl > 0.01 else "✗ COLLAPSED - use_kl_loss=False recommended"
        print(f"  kl_coeff (last):     {last_kl:.2e}  {status}")

    if entropy_col and df[entropy_col].notna().any():
        last_ent = df[entropy_col].iloc[-1]
        status   = "✓ healthy" if last_ent > 0.5 else "⚠  LOW - increase entropy_coeff"
        print(f"  entropy (last):      {last_ent:.4f}  {status}")

    if vf_exp_col and df[vf_exp_col].notna().any():
        last_vf = df[vf_exp_col].iloc[-1]
        status  = "✓ OK" if last_vf > 0.5 else "⚠  WEAK - increase train_batch or epochs"
        print(f"  vf_explained (last): {last_vf:.3f}  {status}")

    if vf_loss_col and loss_col:
        last_vfl = abs(df[vf_loss_col].iloc[-1])
        last_pl  = abs(df[loss_col].iloc[-1])
        ratio    = last_vfl / max(last_pl, 1e-6)
        status   = "⚠  VF dominates - reduce vf_clip_param" if ratio > 20 else "✓ balanced"
        print(f"  vf_loss/policy_loss: {ratio:.0f}x  {status}")


def main():
    print("\n" + "=" * 70)
    print("EAGLE TRAINING ANALYSIS")
    print("=" * 70 + "\n")

    exp_dir = find_latest_experiment(CHECKPOINT_DIR)
    df      = load_training_results(exp_dir)

    print(f"\n  Iterations loaded: {len(df)}")

    metric_cols = [c for c in df.columns
                   if any(k in c.lower() for k in
                          ["reward", "return", "loss", "len", "entropy", "kl_coeff"])]
    print(f"\n  Key metrics available:")
    for c in sorted(metric_cols):
        print(f"    {c}")

    plot_convergence(df, RESULTS_DIR)

    csv_path = RESULTS_DIR / f"training_metrics_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Full metrics CSV: {csv_path}")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()