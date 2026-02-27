"""
Evaluation script - compare baselines vs trained agent
"""

import sys
from pathlib import Path
import torch
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.data_preparation import DataPreparation
from src.envs.metrics_env import SimpleHPCEnvWithMetrics
from src.evaluation.baselines import evaluate_fcfs, evaluate_sjf, evaluate_ljf
from src.evaluation.simple_evaluator import evaluate_with_simple_policy  # ✅ MUDANÇA
from src.evaluation.visualizations import plot_comparison, save_metrics


def find_latest_checkpoint(checkpoint_dir: Path) -> Path:
    """Find the most recent checkpoint in the directory"""
    
    # Find PPO experiment directory
    ppo_dirs = list(checkpoint_dir.glob("ppo_hpc_scheduler/PPO_*"))
    
    if not ppo_dirs:
        raise FileNotFoundError(
            f"No PPO experiment found in {checkpoint_dir}\n"
            "Expected pattern: ppo_hpc_scheduler/PPO_*"
        )
    
    # Get most recent experiment
    latest_exp = max(ppo_dirs, key=lambda p: p.stat().st_mtime)
    
    # Find checkpoints in this experiment
    checkpoints = list(latest_exp.glob("checkpoint_*"))
    
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoints found in {latest_exp}\n"
            "Expected pattern: checkpoint_*"
        )
    
    # Get checkpoint with highest number
    def get_checkpoint_number(path):
        try:
            return int(path.name.split("_")[-1])
        except:
            return 0
    
    latest_checkpoint = max(checkpoints, key=get_checkpoint_number)
    
    return latest_checkpoint


def main():
    print("\n" + "=" * 70)
    print("EVALUATION SCRIPT")
    print("=" * 70)
    print()
    
    # Check checkpoint directory
    checkpoint_dir = Path("./checkpoints").resolve()
    
    if not checkpoint_dir.exists():
        print("ERROR: Checkpoint directory not found!")
        print(f"  Expected: {checkpoint_dir}")
        print("Please run 02_train.py first")
        return
    
    try:
        latest_checkpoint = find_latest_checkpoint(checkpoint_dir)
        print(f"Found checkpoint: {latest_checkpoint}")
        print()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return
    
    # Load data split info
    data_prep = DataPreparation(data_dir="./data")
    
    if not data_prep.split_exists():
        print("ERROR: Train/test split not found!")
        print("Please run 01_prepare_data.py first")
        return
    
    train_path, test_path = data_prep.get_split_paths()
    info = data_prep.load_split_info()
    
    print(f"Test dataset: {test_path}")
    print(f"  Jobs: {info['n_test']:,}")
    print()
    
    # Environment config
    env_config = {
        "csv_path": str(test_path),
        "total_nodes": 10000,
        "window_size": 60,
        "max_jobs_per_episode": info['n_test'],
    }
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print()
    
    # Run evaluations
    results = {}
    
    print("=" * 70)
    print("RUNNING EVALUATIONS")
    print("=" * 70)
    print()
    
    print("1. FCFS (First Come First Served)...")
    env = SimpleHPCEnvWithMetrics(env_config)
    results['FCFS'] = evaluate_fcfs(env)
    print(f"   ✓ {results['FCFS']['jobs_completed']} jobs completed")
    print()
    
    print("2. SJF (Shortest Job First)...")
    env = SimpleHPCEnvWithMetrics(env_config)
    results['SJF'] = evaluate_sjf(env)
    print(f"   ✓ {results['SJF']['jobs_completed']} jobs completed")
    print()
    
    print("3. LJF (Longest Job First)...")
    env = SimpleHPCEnvWithMetrics(env_config)
    results['LJF'] = evaluate_ljf(env)
    print(f"   ✓ {results['LJF']['jobs_completed']} jobs completed")
    print()
    
    print("4. RL Agent (PPO)...")
    results['RL Agent'] = evaluate_with_simple_policy(  # ✅ MUDANÇA
        str(latest_checkpoint),
        env_config,
        device
    )
    print(f"   ✓ {results['RL Agent']['jobs_completed']} jobs completed")
    print()
    
    # Print comparison table
    print("=" * 70)
    print("RESULTS COMPARISON")
    print("=" * 70)
    print()
    print(f"{'Method':<15} {'Wait (h)':<12} {'Slowdown':<12} {'Util (%)':<12}")
    print("-" * 70)
    
    for method in ['FCFS', 'SJF', 'LJF', 'RL Agent']:
        m = results[method]
        print(f"{method:<15} "
              f"{m['avg_wait_time']/3600:<12.2f} "
              f"{m['avg_slowdown']:<12.2f} "
              f"{m['resource_utilization']*100:<12.2f}")
    
    print()
    
    # Calculate improvements
    print("=" * 70)
    print("RL AGENT IMPROVEMENTS vs BASELINES")
    print("=" * 70)
    
    for baseline in ['FCFS', 'SJF', 'LJF']:
        print(f"\nvs {baseline}:")
        
        wait_imp = ((results[baseline]['avg_wait_time'] - results['RL Agent']['avg_wait_time']) 
                    / results[baseline]['avg_wait_time'] * 100)
        print(f"  • Wait Time: {wait_imp:+.1f}%")
        
        slow_imp = ((results[baseline]['avg_slowdown'] - results['RL Agent']['avg_slowdown']) 
                    / results[baseline]['avg_slowdown'] * 100)
        print(f"  • Slowdown: {slow_imp:+.1f}%")
        
        util_imp = ((results['RL Agent']['resource_utilization'] - results[baseline]['resource_utilization']) 
                    / results[baseline]['resource_utilization'] * 100)
        print(f"  • Utilization: {util_imp:+.1f}%")
    
    print()
    
    # Save results
    results_dir = Path("./results").resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    metrics_path = results_dir / "metrics" / f"eval_{timestamp}.json"
    plots_dir = results_dir / "plots" / f"eval_{timestamp}"
    
    save_metrics(results, metrics_path)
    plot_comparison(results, plots_dir)
    
    print("=" * 70)
    print("EVALUATION COMPLETE")
    print(f"  Metrics: {metrics_path}")
    print(f"  Plots: {plots_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()