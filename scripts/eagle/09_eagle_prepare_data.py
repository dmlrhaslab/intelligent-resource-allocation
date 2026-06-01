"""
01_prepare_data.py
==================
Prepares train/test split for Eagle workload (run once).

Split strategy: TEMPORAL
  - Train: jobs submitted before cutoff date
  - Test:  jobs submitted after cutoff date (temporally unseen)

This mirrors real deployment: the scheduler is trained on historical
workload and evaluated on future, unseen jobs.

Cutoff: last 10% of the timeline (configurable via --test-ratio)
"""

import sys
import json
import argparse
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR       = Path("./data")
RAW_PARQUET    = DATA_DIR / "Eagle/raw/eagle_cleaned_mem_coalloc.parquet"
TRAIN_PARQUET  = DATA_DIR / "Eagle/processed/eagle_train_coalloc.parquet"
TEST_PARQUET   = DATA_DIR / "Eagle/processed/eagle_test_coalloc.parquet"
SPLIT_INFO     = DATA_DIR / "Eagle/processed/split_infoEagle_coalloc.json"


def create_temporal_split(
    test_ratio: float = 0.10,
    force: bool = False,
    episode_jobs: int = 5000,
) -> dict:
    """
    Split the Eagle dataset temporally.

    Args:
        test_ratio:    Fraction of the timeline reserved for test (from the end).
        force:         Recreate split even if files already exist.
        episode_jobs:  Approximate number of jobs per training episode
                       (stored in split_info for train.py to use).
    """
    if not force and SPLIT_INFO.exists():
        print("Split already exists. Loading info...")
        with open(SPLIT_INFO) as f:
            info = json.load(f)
        print(f"  Train: {info['n_train']:,} jobs  "
              f"({info['train_start']} → {info['train_end']})")
        print(f"  Test:  {info['n_test']:,} jobs   "
              f"({info['test_start']} → {info['test_end']})")
        return info

    print("Loading Eagle dataset...")
    df = pd.read_parquet(RAW_PARQUET)
    print(f"  Total jobs: {len(df):,}")

    # Sort by submit_time - critical for temporal split integrity
    df = df.sort_values("submit_time").reset_index(drop=True)

    # Temporal cutoff: last test_ratio of the timeline
    t_min = df["submit_time"].min()
    t_max = df["submit_time"].max()
    timeline_duration = t_max - t_min
    cutoff = t_min + timeline_duration * (1 - test_ratio)

    train_df = df[df["submit_time"] < cutoff].copy()
    test_df  = df[df["submit_time"] >= cutoff].copy()

    print(f"\nTemporal split at {test_ratio*100:.0f}% from end:")
    print(f"  Cutoff: {cutoff}")
    print(f"  Train:  {len(train_df):,} jobs  "
          f"({train_df['submit_time'].min()} → {train_df['submit_time'].max()})")
    print(f"  Test:   {len(test_df):,} jobs   "
          f"({test_df['submit_time'].min()} → {test_df['submit_time'].max()})")

    # Sanity: check no data leakage
    assert train_df["submit_time"].max() < test_df["submit_time"].min(), \
        "ERROR: temporal leakage detected - train/test overlap"

    # Episode count estimates
    n_train_episodes = len(train_df) // episode_jobs
    n_test_episodes  = len(test_df)  // episode_jobs

    print(f"\n  Episode size:          {episode_jobs:,} jobs")
    print(f"  Approx train episodes: {n_train_episodes:,}")
    print(f"  Approx test episodes:  {n_test_episodes:,}")

    # State distribution across splits (sanity check)
    for split_name, split_df in [("Train", train_df), ("Test", test_df)]:
        state_dist = split_df["state"].value_counts(normalize=True) * 100
        print(f"\n  {split_name} state distribution:")
        for state, pct in state_dist.items():
            print(f"    {state}: {pct:.1f}%")

    # Save
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(TRAIN_PARQUET, index=False)
    test_df.to_parquet(TEST_PARQUET,   index=False)
    print(f"\n  Saved: {TRAIN_PARQUET}")
    print(f"  Saved: {TEST_PARQUET}")

    info = {
        "n_total":        len(df),
        "n_train":        len(train_df),
        "n_test":         len(test_df),
        "test_ratio":     test_ratio,
        "cutoff":         str(cutoff),
        "train_start":    str(train_df["submit_time"].min()),
        "train_end":      str(train_df["submit_time"].max()),
        "test_start":     str(test_df["submit_time"].min()),
        "test_end":       str(test_df["submit_time"].max()),
        "episode_jobs":   episode_jobs,
        "train_parquet":  str(TRAIN_PARQUET),
        "test_parquet":   str(TEST_PARQUET),
    }

    with open(SPLIT_INFO, "w") as f:
        json.dump(info, f, indent=2)
    print(f"  Saved: {SPLIT_INFO}")

    return info


def main():
    parser = argparse.ArgumentParser(description="Prepare Eagle train/test split")
    parser.add_argument("--test-ratio",   type=float, default=0.10,
                        help="Fraction of timeline for test set (default: 0.10)")
    parser.add_argument("--episode-jobs", type=int,   default=5000,
                        help="Jobs per training episode (default: 5000)")
    parser.add_argument("--force",        action="store_true",
                        help="Recreate split even if it already exists")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("EAGLE DATA PREPARATION")
    print("=" * 70)
    print()

    info = create_temporal_split(
        test_ratio=args.test_ratio,
        force=args.force,
        episode_jobs=args.episode_jobs,
    )

    print("\nData preparation complete!")
    print(f"  Train: {info['n_train']:,} jobs")
    print(f"  Test:  {info['n_test']:,} jobs")
    print()
    print("Next step: python scripts/10_eagle_train.py")
    print("=" * 70)


if __name__ == "__main__":
    main()