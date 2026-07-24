"""
training_analysis_common.py
=============================
Shared harness for the training-log analysis scripts: 11 (Eagle DQN),
12 (Eagle PPO), 20 (Kestrel PPO) - and any future one (e.g. a Kestrel DQN
analysis script, mirroring 11).
"""

import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd


# ── Checkpoint/experiment discovery ───────────────────────────────────────────

def find_latest_experiment(checkpoint_dir: Path, glob_pattern: str,
                            algo_label: Optional[str] = None) -> Path:
    """
    Find the most recently modified experiment directory matching
    glob_pattern, searching both checkpoint_dir/*/<glob_pattern> and
    checkpoint_dir/<glob_pattern> (backwards compat with a flatter layout).

    glob_pattern: e.g. "DQN_eagle-*", "PPO_eagle-*", "PPO_kestrel-coalloc*",
                  "PPO_kestrel-scheduler*".
    algo_label: optional tag for error messages / nothing else - purely
                cosmetic, safe to omit.
    """
    dirs = sorted(
        [p for p in checkpoint_dir.glob(f"*/{glob_pattern}") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    dirs += sorted(
        [p for p in checkpoint_dir.glob(glob_pattern) if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    if not dirs:
        label = f"{algo_label} " if algo_label else ""
        raise FileNotFoundError(f"No {label}experiment found under {checkpoint_dir} "
                                 f"(pattern={glob_pattern!r})")
    latest = dirs[-1]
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


def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def find_reward_and_length_cols(df: pd.DataFrame):
    reward_col = find_col(df, ["env_runners/episode_return_mean", "env_runners/episode_reward_mean",
                                "episode_reward_mean", "episode_return_mean"])
    len_col    = find_col(df, ["env_runners/episode_len_mean", "episode_len_mean"])
    return reward_col, len_col


# ── Shared plot panels (Episode Return / Length are identical regardless ────
def plot_episode_return(ax, df: pd.DataFrame, x, reward_col: Optional[str]):
    if reward_col and df[reward_col].notna().any():
        valid = df[reward_col].dropna()
        ax.plot(x[:len(valid)], valid, linewidth=1.2, color="#2ecc71", alpha=0.7)

        return_max_col = find_col(df, ["env_runners/episode_return_max", "env_runners/episode_reward_max"])
        return_min_col = find_col(df, ["env_runners/episode_return_min", "env_runners/episode_reward_min"])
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


def plot_episode_length(ax, df: pd.DataFrame, x, len_col: Optional[str]):
    if len_col and df[len_col].notna().any():
        valid = df[len_col].dropna()
        ax.plot(x[:len(valid)], valid, color="#3498db")
        ax.set_title("Episode Length")
        ax.set_ylabel("Steps")
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Episode length data not found", ha="center", va="center")
        ax.axis("off")


# ── Reporting ────────────────────────────────

def print_convergence_assessment(df: pd.DataFrame, reward_col: Optional[str]):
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


def print_available_metrics(df: pd.DataFrame, keywords: List[str]):
    metric_cols = [c for c in df.columns if any(k in c.lower() for k in keywords)]
    print(f"\n  Key metrics available:")
    for c in sorted(metric_cols):
        print(f"    {c}")