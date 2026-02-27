"""
Script to prepare train/test split (run once)
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.data_preparation import DataPreparation


def main():
    print("\n" + "=" * 70)
    print("DATA PREPARATION SCRIPT")
    print("=" * 70)
    print()
    
    # Initialize data preparation
    data_prep = DataPreparation(data_dir="./data")
    
    # Create split (or load existing)
    train_path, test_path, info = data_prep.create_temporal_split(
        raw_csv_name="BW_data_training.csv",
        test_ratio=0.1,
        force=False  # Set to True to recreate split
    )
    
    print("Data preparation complete!")
    print(f"  Train: {info['n_train']:,} jobs")
    print(f"  Test:  {info['n_test']:,} jobs")
    print()
    print("Next step: Run 02_train.py")
    print("=" * 70)


if __name__ == "__main__":
    main()