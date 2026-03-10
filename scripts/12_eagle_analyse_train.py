"""
12_eagle_analyse_training.py
============================
Analyse training convergence from Ray Tune logs.

Reads progress.csv from the LATEST PPO experiment across all subdirs
of checkpoints/ — works for ppo_eagle_v3, v4, etc. automatically.

Produces:
  - Episode return over iterations
  - Episode length over iterations
  - Policy loss over iterations
  - Convergence assessment (improving / plateauing / unstable)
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
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"   # searches all subdirs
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
                               if "policy_loss" in c.lower() or "total_loss" in c.lower()])
    iter_col = "training_iteration" if "training_iteration" in df.columns else None
    x = df[iter_col] if iter_col else df.index

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Eagle PPO — Training Convergence", fontsize=15, fontweight="bold")

    # 1. Episode return
    ax = axes[0, 0]
    if reward_col:
        ax.plot(x, df[reward_col], linewidth=1.5, color="#2ecc71", alpha=0.8)
        window = max(10, len(df) // 20)
        smooth = df[reward_col].rolling(window, min_periods=1).mean()
        ax.plot(x, smooth, linewidth=2, color="#1a7a44",
                label=f"Rolling mean ({window} iters)")
        ax.set_title("Episode Return", fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Return")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        early = df[reward_col].iloc[:min(10, len(df))].mean()
        late  = df[reward_col].iloc[-min(10, len(df)):].mean()
        best  = df[reward_col].max()
        print(f"\n{'EPISODE RETURN':─<50}")
        print(f"  Initial (first 10):  {early:>12.2f}")
        print(f"  Final (last 10):     {late:>12.2f}")
        print(f"  Best:                {best:>12.2f}")
        if abs(early) > 0:
            print(f"  Improvement:         {(late-early)/abs(early)*100:>+11.1f}%")
    else:
        ax.text(0.5, 0.5, "Episode return not found", ha="center", va="center")
        ax.axis("off")

    # 2. Episode length
    ax = axes[0, 1]
    if len_col:
        ax.plot(x, df[len_col], linewidth=1.5, color="#3498db", alpha=0.8)
        smooth = df[len_col].rolling(max(10, len(df)//20), min_periods=1).mean()
        ax.plot(x, smooth, linewidth=2, color="#1a5276")
        ax.set_title("Episode Length (steps)", fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Steps per episode")
        ax.grid(alpha=0.3)

        early = df[len_col].iloc[:min(10, len(df))].mean()
        late  = df[len_col].iloc[-min(10, len(df)):].mean()
        print(f"\n{'EPISODE LENGTH':─<50}")
        print(f"  Initial: {early:.0f}  →  Final: {late:.0f}  "
              f"(Δ {late-early:+.0f} steps)")
    else:
        ax.text(0.5, 0.5, "Episode length not found", ha="center", va="center")
        ax.axis("off")

    # 3. Policy loss
    ax = axes[1, 0]
    if loss_col:
        ax.plot(x, df[loss_col], linewidth=1.5, color="#e74c3c", alpha=0.8)
        smooth = df[loss_col].rolling(max(10, len(df)//20), min_periods=1).mean()
        ax.plot(x, smooth, linewidth=2, color="#922b21")
        ax.set_title("Policy Loss", fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)

        early = df[loss_col].iloc[:min(10, len(df))].mean()
        late  = df[loss_col].iloc[-min(10, len(df)):].mean()
        print(f"\n{'POLICY LOSS':─<50}")
        print(f"  Initial: {early:.4f}  →  Final: {late:.4f}")
    else:
        ax.text(0.5, 0.5, "Policy loss not found\n(check column names below)",
                ha="center", va="center", fontsize=10)
        ax.axis("off")

    # 4. Return distribution: first 50 vs last 50 iterations
    ax = axes[1, 1]
    if reward_col and len(df) >= 20:
        n = min(50, len(df) // 4)
        ax.hist(df[reward_col].iloc[:n], bins=25, alpha=0.6,
                color="#e67e22", label=f"First {n} iters")
        ax.hist(df[reward_col].iloc[-n:], bins=25, alpha=0.6,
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
        n        = min(20, len(df) // 5)
        early_r  = df[reward_col].iloc[:n].mean()
        late_r   = df[reward_col].iloc[-n:].mean()
        late_std = df[reward_col].iloc[-n:].std()
        early_std = df[reward_col].iloc[:n].std()

        print(f"  Trend:      {'IMPROVING ↑' if late_r > early_r else 'NOT improving ↓'}")
        print(f"  Stability:  {'STABILISING (variance ↓)' if late_std < early_std else 'UNSTABLE (variance ↑)'}")

        last_n = min(30, len(df))
        slope  = np.polyfit(range(last_n), df[reward_col].iloc[-last_n:], 1)[0]
        print(f"  Plateau:    {'YES — consider stopping' if abs(slope) < 1.0 else 'NO — still progressing'}")
        print(f"  Slope (last {last_n} iters): {slope:+.2f} per iteration")

    # ── vf_clip_param warning ─────────────────────────────────────────────────
    if reward_col:
        max_r = df[reward_col].max()
        if max_r > 150:
            print(f"\n  ⚠ WARNING: max return={max_r:.0f} > vf_clip_param=200")
            print(f"    Consider raising vf_clip_param to {int(max_r * 1.5)} in next run")


def main():
    print("\n" + "=" * 70)
    print("EAGLE TRAINING ANALYSIS")
    print("=" * 70 + "\n")

    exp_dir = find_latest_experiment(CHECKPOINT_DIR)
    df      = load_training_results(exp_dir)

    print(f"\n  Iterations loaded: {len(df)}")

    metric_cols = [c for c in df.columns
                   if any(k in c.lower() for k in
                          ["reward", "return", "loss", "len", "lr", "entropy"])]
    print(f"\n  Key metrics available:")
    for c in metric_cols:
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