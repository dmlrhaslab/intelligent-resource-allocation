"""
Analyze results from best config training
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def analyze_training():
    print("\n" + "=" * 70)
    print("ANALYZING BEST CONFIG TRAINING RESULTS")
    print("=" * 70)
    print()
    
    # Find training results
    training_dir = Path("./checkpoints/best_config_training/ppo_best_config")
    
    if not training_dir.exists():
        print(f"ERROR: Training directory not found: {training_dir}")
        return
    
    # Find experiment directory
    exp_dirs = list(training_dir.glob("PPO_*"))
    
    if not exp_dirs:
        print("ERROR: No experiment directories found!")
        return
    
    latest_exp = max(exp_dirs, key=lambda p: p.stat().st_mtime)
    progress_file = latest_exp / "progress.csv"
    
    if not progress_file.exists():
        print(f"ERROR: progress.csv not found in {latest_exp}")
        return
    
    print(f"Loading: {progress_file}")
    df = pd.read_csv(progress_file)
    
    print(f"Training iterations: {len(df)}")
    print()
    
    # Find reward column
    reward_col = None
    for col in ['env_runners/episode_return_mean', 'episode_reward_mean', 'episode_return_mean']:
        if col in df.columns:
            reward_col = col
            break
    
    if not reward_col:
        print("ERROR: Could not find reward column!")
        return
    
    # Statistics
    print("=" * 70)
    print("TRAINING STATISTICS")
    print("=" * 70)
    print()
    print(f"Total iterations:       {len(df)}")
    print(f"Total time:             {df['time_total_s'].iloc[-1] / 3600:.1f} hours")
    print()
    print(f"Initial reward (1-10):  {df[reward_col].iloc[:10].mean():.2f}")
    print(f"Mid reward (145-155):   {df[reward_col].iloc[145:155].mean():.2f}")
    print(f"Final reward (290-300): {df[reward_col].iloc[290:].mean():.2f}")
    print(f"Best reward ever:       {df[reward_col].max():.2f}")
    print()
    
    initial = df[reward_col].iloc[:10].mean()
    final = df[reward_col].iloc[290:].mean()
    improvement = ((final - initial) / abs(initial)) * 100
    
    print(f"Improvement:            {improvement:+.1f}%")
    print()
    
    # Comparison with baseline
    print("=" * 70)
    print("COMPARISON WITH BASELINE")
    print("=" * 70)
    baseline_150 = 6566.65  # Your baseline at 150 iterations
    tuned_final = final
    
    print(f"Baseline (150 iter, manual config):  {baseline_150:.2f}")
    print(f"Tuned (300 iter, best config):       {tuned_final:.2f}")
    print(f"Improvement:                          {((tuned_final - baseline_150) / baseline_150 * 100):+.1f}%")
    print()
    
    # Convergence assessment
    print("=" * 70)
    print("CONVERGENCE ASSESSMENT")
    print("=" * 70)
    print()
    
    last_50_trend = np.polyfit(range(50), df[reward_col].iloc[-50:], 1)[0]
    last_50_std = df[reward_col].iloc[-50:].std()
    
    if abs(last_50_trend) < 1.0:
        print("⚠️  Training has PLATEAUED (flat trend in last 50 iterations)")
    else:
        print("✅ Training is still PROGRESSING")
    
    if last_50_std < 50:
        print("✅ Training is STABLE (low variance)")
    else:
        print("⚠️  Training is still UNSTABLE (high variance)")
    
    print()
    
    # Create plots
    output_dir = Path("./results/best_config_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Best Config Training Analysis (300 Iterations)', fontsize=16, fontweight='bold')
    
    # 1. Reward over time
    ax = axes[0, 0]
    ax.plot(df['training_iteration'], df[reward_col], linewidth=2, color='#2ecc71', alpha=0.7)
    
    # Add trend line
    z = np.polyfit(df['training_iteration'], df[reward_col], 3)
    p = np.poly1d(z)
    ax.plot(df['training_iteration'], p(df['training_iteration']), "--", 
            color='red', linewidth=2, label='Trend', alpha=0.8)
    
    # Add baseline comparison
    ax.axhline(y=baseline_150, color='blue', linestyle=':', linewidth=2, 
               label=f'Baseline (150 iter): {baseline_150:.0f}', alpha=0.7)
    
    ax.set_xlabel('Iteration', fontweight='bold')
    ax.set_ylabel('Episode Return', fontweight='bold')
    ax.set_title('Episode Return Over Time', fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 2. Episode length
    len_col = None
    for col in ['env_runners/episode_len_mean', 'episode_len_mean']:
        if col in df.columns:
            len_col = col
            break
    
    if len_col:
        ax = axes[0, 1]
        ax.plot(df['training_iteration'], df[len_col], linewidth=2, color='#3498db')
        ax.set_xlabel('Iteration', fontweight='bold')
        ax.set_ylabel('Episode Length', fontweight='bold')
        ax.set_title('Episode Length Over Time', fontweight='bold')
        ax.grid(True, alpha=0.3)
    else:
        axes[0, 1].text(0.5, 0.5, 'Episode Length Not Available', 
                        ha='center', va='center', fontsize=12)
        axes[0, 1].axis('off')
    
    # 3. Moving average (smoothed)
    ax = axes[1, 0]
    window = 20
    smoothed = df[reward_col].rolling(window=window, center=True).mean()
    ax.plot(df['training_iteration'], smoothed, linewidth=3, color='#e74c3c', label=f'{window}-iter MA')
    ax.fill_between(df['training_iteration'], 
                     df[reward_col].rolling(window=window, center=True).min(),
                     df[reward_col].rolling(window=window, center=True).max(),
                     alpha=0.2, color='#e74c3c')
    ax.set_xlabel('Iteration', fontweight='bold')
    ax.set_ylabel('Episode Return', fontweight='bold')
    ax.set_title(f'Smoothed Reward ({window}-iteration Moving Average)', fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 4. Variance over time
    ax = axes[1, 1]
    variance = df[reward_col].rolling(window=20).std()
    ax.plot(df['training_iteration'], variance, linewidth=2, color='#9b59b6')
    ax.set_xlabel('Iteration', fontweight='bold')
    ax.set_ylabel('Reward Std Dev (20-iter window)', fontweight='bold')
    ax.set_title('Training Stability (Lower = More Stable)', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_path = output_dir / 'best_config_training.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved: {plot_path}")
    plt.close()
    
    # Save summary
    summary = {
        'total_iterations': int(len(df)),
        'total_time_hours': float(df['time_total_s'].iloc[-1] / 3600),
        'initial_reward': float(df[reward_col].iloc[:10].mean()),
        'final_reward': float(df[reward_col].iloc[290:].mean()),
        'best_reward': float(df[reward_col].max()),
        'improvement_pct': float(improvement),
        'vs_baseline_pct': float((tuned_final - baseline_150) / baseline_150 * 100),
    }
    
    import json
    summary_path = output_dir / 'training_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Summary saved: {summary_path}")
    print()
    
    print("=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    
    return summary


if __name__ == "__main__":
    analyze_training()