"""
Data preparation and splitting utilities
"""

import pandas as pd
import json
from pathlib import Path
from typing import Tuple


class DataPreparation:
    """Handle dataset loading and temporal splitting"""
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Create directories
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def split_exists(self) -> bool:
        """Check if train/test split already exists"""
        train_path = self.processed_dir / "BW_train.csv"
        test_path = self.processed_dir / "BW_test.csv"
        info_path = self.processed_dir / "split_info.json"
        
        return train_path.exists() and test_path.exists() and info_path.exists()
    
    def get_split_paths(self) -> Tuple[Path, Path]:
        """Get paths to train/test splits"""
        return (
            self.processed_dir / "BW_train.csv",
            self.processed_dir / "BW_test.csv"
        )
    
    def create_temporal_split(
        self, 
        raw_csv_name: str = "BW_data_training.csv",
        test_ratio: float = 0.1,
        force: bool = False
    ) -> Tuple[Path, Path, dict]:
        """
        Create temporal train/test split
        
        Args:
            raw_csv_name: Name of raw CSV file
            test_ratio: Fraction of data for test (last jobs)
            force: Force re-split even if exists
            
        Returns:
            (train_path, test_path, info_dict)
        """
        
        # Check if split already exists
        if self.split_exists() and not force:
            print("=" * 70)
            print("SPLIT ALREADY EXISTS")
            print("=" * 70)
            
            with open(self.processed_dir / "split_info.json", 'r') as f:
                info = json.load(f)
            
            train_path, test_path = self.get_split_paths()
            
            print(f"Train: {train_path} ({info['n_train']:,} jobs)")
            print(f"Test:  {test_path} ({info['n_test']:,} jobs)")
            print("Use force=True to recreate split")
            print("=" * 70)
            print()
            
            return train_path, test_path, info
        
        # Create new split
        print("=" * 70)
        print("CREATING TEMPORAL DATA SPLIT")
        print("=" * 70)
        
        raw_path = self.raw_dir / raw_csv_name
        
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Raw data not found: {raw_path}\n"
                f"Please place {raw_csv_name} in {self.raw_dir}/"
            )
        
        # Load data
        df = pd.read_csv(raw_path)
        total_jobs = len(df)
        
        # Temporal split
        split_point = int(total_jobs * (1 - test_ratio))
        df_train = df.iloc[:split_point].copy()
        df_test = df.iloc[split_point:].copy()
        
        # Save splits
        train_path = self.processed_dir / "BW_train.csv"
        test_path = self.processed_dir / "BW_test.csv"
        
        df_train.to_csv(train_path, index=False)
        df_test.to_csv(test_path, index=False)
        
        # Save metadata
        info = {
            'source_file': raw_csv_name,
            'total_jobs': total_jobs,
            'n_train': len(df_train),
            'n_test': len(df_test),
            'test_ratio': test_ratio,
            'split_point': split_point,
            'train_path': str(train_path),
            'test_path': str(test_path),
        }
        
        with open(self.processed_dir / "split_info.json", 'w') as f:
            json.dump(info, f, indent=2)
        
        print(f"Source: {raw_path}")
        print(f"  Total jobs: {total_jobs:,}")
        print()
        print(f"Split created:")
        print(f"  Train: {len(df_train):,} jobs ({len(df_train)/total_jobs*100:.1f}%)")
        print(f"  Test:  {len(df_test):,} jobs ({len(df_test)/total_jobs*100:.1f}%)")
        print()
        print(f"Saved to:")
        print(f"  {train_path}")
        print(f"  {test_path}")
        print("=" * 70)
        print()
        
        return train_path, test_path, info
    
    def load_split_info(self) -> dict:
        """Load split metadata"""
        info_path = self.processed_dir / "split_info.json"
        
        if not info_path.exists():
            raise FileNotFoundError(
                f"Split info not found: {info_path}\n"
                "Run prepare_data.py first"
            )
        
        with open(info_path, 'r') as f:
            return json.load(f)