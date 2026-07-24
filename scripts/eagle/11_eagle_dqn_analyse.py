"""
11_eagle_dqn_analyse.py
==================================
Analyse DQN (Rainbow-lite) training convergence from Ray Tune logs.

Reads progress.csv from the LATEST DQN experiment across all subdirs
of checkpoints/

Produces diagnostics specific to DQN (not PPO):
  - Episode return and length
  - Q-values (mean / min / max) over training
  - TD-error magnitude
  - Gradient norm
  - Estimated epsilon-greedy exploration decay (from schedule config,
    since epsilon itself isn't logged by RLlib in progress.csv)

Console output includes convergence assessment and a DQN health check,
including an explicit warning if epsilon hasn't decayed enough by the
last logged iteration (the exact miscalibration issue we've been
tracking - training conclusions aren't meaningful while epsilon is
still high).
"""

import argparse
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
RESULTS_DIR    = PROJECT_ROOT / "results" / "eagle" / "training" / f"training_analysis_dqn_{timestamp}"


def find_latest_experiment(checkpoint_dir: Path) -> Path:
    """
    Find the most recently modified DQN experiment across all subdirs.
    Searches checkpoints/*/DQN_* and checkpoints/DQN_* for backwards compat.
    """
    dqn_dirs = sorted(
        [p for p in checkpoint_dir.glob("*/DQN_eagle-*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    dqn_dirs += sorted(
        [p for p in checkpoint_dir.glob("DQN_eagle-*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    if not dqn_dirs:
        raise FileNotFoundError(f"No DQN experiment found under {checkpoint_dir}")
    latest = dqn_dirs[-1]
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


def estimate_epsilon(env_steps: pd.Series, initial_epsilon: float,
                      final_epsilon: float, epsilon_timesteps: int) -> pd.Series:
    """
    RLlib's EpsilonGreedy uses a linear PiecewiseSchedule from
    (0, initial_epsilon) to (epsilon_timesteps, final_epsilon), constant
    afterwards. progress.csv doesn't log the live epsilon value, so we
    recompute it here from num_env_steps_sampled_lifetime + the same
    schedule config passed to DQNConfig.env_runners(exploration_config=...).
    """
    frac = (env_steps / epsilon_timesteps).clip(upper=1.0)
    return initial_epsilon + (final_epsilon - initial_epsilon) * frac


def plot_dqn_diagnostics(df: pd.DataFrame, output_dir: Path,
                          initial_epsilon: float, final_epsilon: float,
                          epsilon_timesteps: int):
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Identify important columns ────────────────────────────────────────────
    reward_col     = _find_col(df, ["env_runners/episode_return_mean", "env_runners/episode_reward_mean",
                                     "episode_reward_mean", "episode_return_mean"])
    return_max_col = _find_col(df, ["env_runners/episode_return_max", "env_runners/episode_reward_max"])
    return_min_col = _find_col(df, ["env_runners/episode_return_min", "env_runners/episode_reward_min"])
    len_col        = _find_col(df, ["env_runners/episode_len_mean", "episode_len_mean"])

    mean_q_col = _find_col(df, [c for c in df.columns if c.endswith("learner_stats/mean_q")])
    min_q_col  = _find_col(df, [c for c in df.columns if c.endswith("learner_stats/min_q")])
    max_q_col  = _find_col(df, [c for c in df.columns if c.endswith("learner_stats/max_q")])
    td_col     = _find_col(df, [c for c in df.columns if c.endswith("mean_td_error")])
    grad_col   = _find_col(df, [c for c in df.columns if c.endswith("learner_stats/grad_gnorm")])
    steps_col  = _find_col(df, ["num_env_steps_sampled_lifetime", "timesteps_total"])
    target_upd_col = _find_col(df, ["info/num_target_updates", "counters/num_target_updates"])

    x = df["training_iteration"] if "training_iteration" in df.columns else df.index

    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle("Eagle DQN Training Analysis - Detailed Diagnostics", fontsize=16, fontweight="bold")

    # 1. Episode Return
    ax = axes[0, 0]
    if reward_col and df[reward_col].notna().any():
        valid = df[reward_col].dropna()
        ax.plot(x[:len(valid)], valid, linewidth=1.2, color="#2ecc71", alpha=0.7)

        if return_max_col and return_min_col:
            rmax = df[return_max_col].loc[valid.index]
            rmin = df[return_min_col].loc[valid.index]
            ax.fill_between(x[:len(valid)], rmin, rmax, color="#2ecc71", alpha=0.15,
                             label="Min-Max spread")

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

    # 3. Q-values (mean / min / max)
    ax = axes[1, 0]
    if mean_q_col and df[mean_q_col].notna().any():
        ax.plot(x, df[mean_q_col], label="mean_q", color="#2980b9", linewidth=1.8)
        if min_q_col and max_q_col:
            ax.fill_between(x, df[min_q_col], df[max_q_col], color="#2980b9", alpha=0.15,
                             label="min_q – max_q")
        ax.axhline(0, color="grey", linestyle=":", linewidth=1)
        ax.set_title("Q-values")
        ax.set_ylabel("Q")
        ax.legend()
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Q-value data not found", ha="center", va="center")
        ax.axis("off")

    # 4. TD-Error
    ax = axes[1, 1]
    if td_col and df[td_col].notna().any():
        ax.plot(x, df[td_col], color="#e74c3c", linewidth=1.5)
        ax.axhline(0, color="grey", linestyle=":", linewidth=1)
        ax.set_title("Mean TD-Error")
        ax.set_ylabel("TD-error")
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "TD-error data not found", ha="center", va="center")
        ax.axis("off")

    # 5. Gradient Norm
    ax = axes[2, 0]
    if grad_col and df[grad_col].notna().any():
        ax.plot(x, df[grad_col], color="#e67e22", linewidth=1.5)
        ax.set_title("Gradient Norm")
        ax.set_ylabel("grad_gnorm")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        if target_upd_col and df[target_upd_col].notna().any():
            upd = df[target_upd_col]
            jumps = x[upd.diff().fillna(0) > 0]
            for j in jumps:
                ax.axvline(j, color="purple", alpha=0.08, linewidth=1)
    else:
        ax.text(0.5, 0.5, "Gradient norm data not found", ha="center", va="center")
        ax.axis("off")

    # 6. Estimated epsilon-greedy decay
    ax = axes[2, 1]
    if steps_col and df[steps_col].notna().any():
        eps = estimate_epsilon(df[steps_col], initial_epsilon, final_epsilon, epsilon_timesteps)
        ax.plot(x, eps, color="#8e44ad", linewidth=2)
        ax.axhline(final_epsilon, color="green", linestyle="--", alpha=0.6, label="final_epsilon")
        ax.set_title("Estimated ε (exploration)")
        ax.set_ylabel("epsilon")
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "num_env_steps_sampled_lifetime not found", ha="center", va="center")
        ax.axis("off")

    plt.tight_layout()
    path = output_dir / "training_diagnostics_dqn.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Detailed diagnostics plot saved: {path}")

    # ── Console Diagnostics ───────────────────────────────────────────────────
    print(f"\n{'CONVERGENCE ASSESSMENT':─<60}")
    if reward_col and len(df) >= 30:
        valid = df[reward_col].dropna()
        n = min(20, len(valid) // 5)
        early_r  = valid.iloc[:n].mean()
        late_r   = valid.iloc[-n:].mean()
        late_std = valid.iloc[-n:].std()

        print(f"  Trend:      {'IMPROVING ↑' if late_r > early_r else 'NOT improving ↓'}")
        print(f"  Stability:  {'STABILISING' if late_std < valid.iloc[:n].std() else 'UNSTABLE'}")

        last_n = min(30, len(valid))
        slope = np.polyfit(range(last_n), valid.iloc[-last_n:], 1)[0]
        print(f"  Plateau:    {'YES - consider stopping' if abs(slope) < 1.0 else 'NO - still progressing'}")
        print(f"  Slope (last {last_n} iters): {slope:+.2f} per iteration")

    # ── DQN Health Summary ────────────────────────────────────────────────────
    print(f"\n{'DQN HEALTH (last iteration)':─<60}")

    if mean_q_col and df[mean_q_col].notna().any():
        last_mean_q = df[mean_q_col].iloc[-1]
        last_min_q  = df[min_q_col].iloc[-1] if min_q_col else float("nan")
        last_max_q  = df[max_q_col].iloc[-1] if max_q_col else float("nan")
        status = "✓ bounded" if abs(last_mean_q) < 1e3 and abs(last_min_q) < 1e6 else \
                 "✗ EXPLODING - check mask sentinel vs FLOAT_MIN"
        print(f"  mean_q (last):       {last_mean_q:.4f}   [{last_min_q:.3f}, {last_max_q:.3f}]   {status}")

    if td_col and df[td_col].notna().any():
        print(f"  mean_td_error (last): {df[td_col].iloc[-1]:.5f}")

    if grad_col and df[grad_col].notna().any():
        print(f"  grad_gnorm (last):   {df[grad_col].iloc[-1]:.5f}")

    if steps_col and df[steps_col].notna().any():
        last_steps = df[steps_col].iloc[-1]
        last_eps   = estimate_epsilon(pd.Series([last_steps]), initial_epsilon,
                                       final_epsilon, epsilon_timesteps).iloc[0]
        frac_done  = min(last_steps / epsilon_timesteps, 1.0)
        status = "✓ near final_epsilon - results are exploitation-representative" if last_eps < final_epsilon * 3 else \
                 "⚠ STILL EXPLORING HEAVILY - episode_return_mean at this point is NOT representative of the exploited policy"
        print(f"  env_steps_sampled:   {last_steps:,.0f}   ({frac_done:.0%} of epsilon_timesteps={epsilon_timesteps:,})")
        print(f"  estimated epsilon:   {last_eps:.3f}   {status}")


def main():
    parser = argparse.ArgumentParser(description="Analyse Eagle DQN training convergence")
    parser.add_argument("--initial-epsilon",   type=float, default=1.0,
                         help="Must match the exploration_config used in training (default: 1.0)")
    parser.add_argument("--final-epsilon",     type=float, default=0.02,
                         help="Must match the exploration_config used in training (default: 0.02)")
    parser.add_argument("--epsilon-timesteps", type=int,   default=500_000,
                         help="Must match the exploration_config used in training (default: 500000)")
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("EAGLE DQN TRAINING ANALYSIS")
    print("=" * 80 + "\n")

    exp_dir = find_latest_experiment(CHECKPOINT_DIR)
    df      = load_training_results(exp_dir)

    print(f"\n  Iterations loaded: {len(df)}")

    metric_cols = [c for c in df.columns if any(k in c.lower() for k in
                  ["reward", "return", "len", "mean_q", "min_q", "max_q", "td_error", "grad"])]
    print(f"\n  Key metrics available:")
    for c in sorted(metric_cols):
        print(f"    {c}")

    plot_dqn_diagnostics(df, RESULTS_DIR, args.initial_epsilon,
                         args.final_epsilon, args.epsilon_timesteps)

    csv_path = RESULTS_DIR / f"training_metrics_dqn_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Full metrics CSV: {csv_path}")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()