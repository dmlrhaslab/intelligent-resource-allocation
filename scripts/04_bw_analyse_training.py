"""
Analyze training convergence from Ray logs
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np


def load_training_results(checkpoint_dir: Path):
    """Load training metrics from Ray Tune results"""
    
    # Find the experiment directory
    ppo_dirs = list(checkpoint_dir.glob("ppo_hpc_scheduler/PPO_*"))
    
    if not ppo_dirs:
        print("ERROR: No training results found!")
        return None
    
    latest_exp = max(ppo_dirs, key=lambda p: p.stat().st_mtime)
    print(f"Analyzing: {latest_exp}")
    
    # Find result.json or progress.csv
    result_file = latest_exp / "result.json"
    progress_file = latest_exp / "progress.csv"
    
    if progress_file.exists():
        print(f"Loading from: {progress_file}")
        df = pd.read_csv(progress_file)
        return df
    
    elif result_file.exists():
        print(f"Loading from: {result_file}")
        # Ray saves one JSON per line
        results = []
        with open(result_file, 'r') as f:
            for line in f:
                if line.strip():
                    results.append(json.loads(line))
        
        df = pd.DataFrame(results)
        return df
    
    else:
        print("ERROR: No progress.csv or result.json found!")
        return None


def plot_convergence(df: pd.DataFrame, output_dir: Path):
    """Create convergence plots"""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine which columns exist
    reward_col = None
    for col in ['env_runners/episode_return_mean', 'episode_reward_mean', 'episode_return_mean']:
        if col in df.columns:
            reward_col = col
            break
    
    len_col = None
    for col in ['env_runners/episode_len_mean', 'episode_len_mean']:
        if col in df.columns:
            len_col = col
            break
    
    iter_col = 'training_iteration' if 'training_iteration' in df.columns else df.index
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Convergence Analysis', fontsize=16, fontweight='bold')
    
    # 1. Episode Return (Reward)
    if reward_col:
        ax = axes[0, 0]
        ax.plot(df[iter_col], df[reward_col], linewidth=2, color='#2ecc71')
        ax.set_xlabel('Iteration', fontweight='bold')
        ax.set_ylabel('Episode Return', fontweight='bold')
        ax.set_title('Episode Return Over Time', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(df[iter_col], df[reward_col], 3)
        p = np.poly1d(z)
        ax.plot(df[iter_col], p(df[iter_col]), "--", color='red', 
                linewidth=2, label='Trend', alpha=0.7)
        ax.legend()
        
        # Print statistics
        print("\n" + "=" * 70)
        print("EPISODE RETURN STATISTICS")
        print("=" * 70)
        print(f"Initial (iter 1-10):    {df[reward_col].iloc[:10].mean():.2f}")
        print(f"Final (last 10 iters):  {df[reward_col].iloc[-10:].mean():.2f}")
        print(f"Best:                   {df[reward_col].max():.2f}")
        print(f"Improvement:            {((df[reward_col].iloc[-10:].mean() - df[reward_col].iloc[:10].mean()) / abs(df[reward_col].iloc[:10].mean()) * 100):+.1f}%")
    
    # 2. Episode Length
    if len_col:
        ax = axes[0, 1]
        ax.plot(df[iter_col], df[len_col], linewidth=2, color='#3498db')
        ax.set_xlabel('Iteration', fontweight='bold')
        ax.set_ylabel('Episode Length', fontweight='bold')
        ax.set_title('Episode Length Over Time', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        print("\n" + "=" * 70)
        print("EPISODE LENGTH STATISTICS")
        print("=" * 70)
        print(f"Initial:  {df[len_col].iloc[:10].mean():.2f}")
        print(f"Final:    {df[len_col].iloc[-10:].mean():.2f}")
    
    # 3. Learning Rate (if available)
    lr_col = None
    for col in ['info/learner/default_policy/learner_stats/cur_lr', 'cur_lr']:
        if col in df.columns:
            lr_col = col
            break
    
    if lr_col:
        ax = axes[1, 0]
        ax.plot(df[iter_col], df[lr_col], linewidth=2, color='#e74c3c')
        ax.set_xlabel('Iteration', fontweight='bold')
        ax.set_ylabel('Learning Rate', fontweight='bold')
        ax.set_title('Learning Rate Schedule', fontweight='bold')
        ax.grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'Learning Rate Not Available', 
                        ha='center', va='center', fontsize=12)
        axes[1, 0].axis('off')
    
    # 4. Policy Loss (if available)
    loss_col = None
    for col in df.columns:
        if 'policy_loss' in col.lower() or 'total_loss' in col.lower():
            loss_col = col
            break
    
    if loss_col:
        ax = axes[1, 1]
        ax.plot(df[iter_col], df[loss_col], linewidth=2, color='#9b59b6')
        ax.set_xlabel('Iteration', fontweight='bold')
        ax.set_ylabel('Policy Loss', fontweight='bold')
        ax.set_title('Policy Loss Over Time', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        print("\n" + "=" * 70)
        print("POLICY LOSS STATISTICS")
        print("=" * 70)
        print(f"Initial:  {df[loss_col].iloc[:10].mean():.4f}")
        print(f"Final:    {df[loss_col].iloc[-10:].mean():.4f}")
    else:
        axes[1, 1].text(0.5, 0.5, 'Policy Loss Not Available', 
                        ha='center', va='center', fontsize=12)
        axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    # Save plot
    plot_path = output_dir / 'training_convergence.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved: {plot_path}")
    plt.close()
    
    # Convergence assessment
    print("\n" + "=" * 70)
    print("CONVERGENCE ASSESSMENT")
    print("=" * 70)
    
    if reward_col:
        # Check if improving
        early_reward = df[reward_col].iloc[:20].mean()
        late_reward = df[reward_col].iloc[-20:].mean()
        improvement = late_reward - early_reward
        
        if improvement > 0:
            print("Model is IMPROVING (reward increasing)")
        else:
            print("Model may NOT be improving (reward not increasing)")
        
        # Check stability
        recent_std = df[reward_col].iloc[-20:].std()
        early_std = df[reward_col].iloc[:20].std()
        
        if recent_std < early_std:
            print("Training is STABILIZING (variance decreasing)")
        else:
            print("Training may be UNSTABLE (high variance)")
        
        # Check for plateau
        last_30_trend = np.polyfit(range(30), df[reward_col].iloc[-30:], 1)[0]
        
        if abs(last_30_trend) < 1.0:
            print("Training may have PLATEAUED (flat trend)")
        else:
            print("Training is still PROGRESSING")
    
    print("=" * 70)


def main():
    print("\n" + "=" * 70)
    print("TRAINING CONVERGENCE ANALYSIS")
    print("=" * 70)
    print()
    
    checkpoint_dir = Path("./checkpoints").resolve()
    
    # Load training data
    df = load_training_results(checkpoint_dir)
    
    if df is None:
        print("Could not load training results!")
        return
    
    print(f"\nLoaded {len(df)} training iterations")
    print()
    
    # Available columns
    print("Available metrics:")
    for col in sorted(df.columns):
        print(f"  - {col}")
    print()
    
    # Create plots
    output_dir = Path("./results/training_analysis")
    plot_convergence(df, output_dir)
    
    # Save detailed CSV for manual inspection
    csv_path = output_dir / 'training_metrics.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nDetailed metrics saved: {csv_path}")
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()