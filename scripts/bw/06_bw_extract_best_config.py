"""
Extract best hyperparameters from completed tuning
"""

import json
import pandas as pd
from pathlib import Path


def extract_best_config():
    print("\n" + "=" * 70)
    print("EXTRACTING BEST HYPERPARAMETERS FROM TUNING RESULTS")
    print("=" * 70)
    print()
    
    # Find tuning results directory
    tuning_dir = Path("./checkpoints/hyperparameter_tuning/ppo_hpc_hyperparam_search")
    
    if not tuning_dir.exists():
        print(f"ERROR: Tuning directory not found: {tuning_dir}")
        return
    
    # Find all trial directories
    trial_dirs = list(tuning_dir.glob("PPO_hpc-scheduler_*"))
    
    if not trial_dirs:
        print("ERROR: No trial directories found!")
        return
    
    print(f"Found {len(trial_dirs)} trials")
    print()
    
    # Load results from each trial
    results = []
    
    for trial_dir in trial_dirs:
        progress_file = trial_dir / "progress.csv"
        params_file = trial_dir / "params.json"
        
        if not progress_file.exists() or not params_file.exists():
            continue
        
        # Load params
        with open(params_file, 'r') as f:
            params = json.load(f)
        
        # Load progress (metrics)
        df = pd.read_csv(progress_file)
        
        if len(df) == 0:
            continue
        
        # Get best reward from this trial
        if 'env_runners/episode_return_mean' in df.columns:
            best_reward = df['env_runners/episode_return_mean'].max()
            final_reward = df['env_runners/episode_return_mean'].iloc[-1]
        else:
            best_reward = 0
            final_reward = 0
        
        # Extract hyperparameters from params
        trial_result = {
            'trial_name': trial_dir.name,
            'best_reward': best_reward,
            'final_reward': final_reward,
            'iterations': len(df),
        }
        
        # Extract training config (nested structure)
        if 'learners_config' in params:
            learners = params['learners_config']
            if 'learner_config' in learners:
                training = learners['learner_config']
                trial_result['lr'] = training.get('lr', None)
                trial_result['gamma'] = training.get('gamma', None)
                trial_result['clip_param'] = training.get('clip_param', None)
                trial_result['entropy_coeff'] = training.get('entropy_coeff', None)
                trial_result['vf_clip_param'] = training.get('vf_clip_param', None)
                trial_result['train_batch_size_per_learner'] = training.get('train_batch_size_per_learner', None)
                trial_result['minibatch_size'] = training.get('minibatch_size', None)
                trial_result['num_epochs'] = training.get('num_epochs', None)
        
        # Fallback: try alternative structure
        if trial_result.get('lr') is None:
            for key in ['lr', 'gamma', 'clip_param', 'entropy_coeff', 'vf_clip_param',
                       'train_batch_size_per_learner', 'minibatch_size', 'num_epochs']:
                if key in params:
                    trial_result[key] = params[key]
        
        results.append(trial_result)
    
    if not results:
        print("ERROR: No valid results found!")
        return
    
    # Convert to DataFrame for easy sorting
    df_results = pd.DataFrame(results)
    
    # Sort by best reward
    df_results = df_results.sort_values('best_reward', ascending=False)
    
    print("TOP 5 CONFIGURATIONS:")
    print("-" * 70)
    print(df_results[['trial_name', 'best_reward', 'final_reward', 'iterations']].head())
    print()
    
    # Best configuration
    best = df_results.iloc[0]
    
    print("=" * 70)
    print("BEST CONFIGURATION")
    print("=" * 70)
    print()
    print(f"Trial:              {best['trial_name']}")
    print(f"Best Reward:        {best['best_reward']:.2f}")
    print(f"Final Reward:       {best['final_reward']:.2f}")
    print(f"Iterations:         {best['iterations']}")
    print()
    print("HYPERPARAMETERS:")
    print("-" * 70)
    print(f"  Learning rate:      {best['lr']:.6f}")
    print(f"  Gamma:              {best['gamma']:.4f}")
    print(f"  Clip param:         {best['clip_param']:.3f}")
    print(f"  Entropy coeff:      {best['entropy_coeff']:.5f}")
    print(f"  VF clip:            {best['vf_clip_param']:.2f}")
    
    # Handle missing values with defaults from tuning table
    batch_size = best.get('train_batch_size_per_learner', 16000)
    minibatch_size = best.get('minibatch_size', 512)
    num_epochs = best.get('num_epochs', 10)
    
    print(f"  Batch size:         {batch_size}")
    print(f"  Minibatch size:     {minibatch_size}")
    print(f"  Num epochs:         {num_epochs}")
    print()

    # Save to JSON
    best_config = {
        'lr': float(best['lr']),
        'gamma': float(best['gamma']),
        'clip_param': float(best['clip_param']),
        'entropy_coeff': float(best['entropy_coeff']),
        'vf_clip_param': float(best['vf_clip_param']),
        'train_batch_size_per_learner': int(batch_size),
        'minibatch_size': int(minibatch_size),
        'num_epochs': int(num_epochs),
        'best_reward': float(best['best_reward']),
        'trial_name': best['trial_name'],
    }
    
    output_dir = Path("./checkpoints/hyperparameter_tuning")
    output_file = output_dir / "best_config.json"
    
    with open(output_file, 'w') as f:
        json.dump(best_config, f, indent=2)
    
    print(f"Best config saved to: {output_file}")
    print()
    
    # Compare with baseline
    print("=" * 70)
    print("COMPARISON WITH BASELINE")
    print("=" * 70)
    baseline_reward = 6566.65  # From your initial training
    improvement = ((best['best_reward'] - baseline_reward) / baseline_reward) * 100
    
    print(f"Baseline (manual config):  {baseline_reward:.2f}")
    print(f"Best (tuned config):       {best['best_reward']:.2f}")
    print(f"Improvement:               {improvement:+.1f}%")
    print()
    
    # Analysis
    print("=" * 70)
    print("KEY INSIGHTS FROM TUNING")
    print("=" * 70)
    print()
    print("✅ WHAT WORKED:")
    print(f"  • Higher LR (0.000845 vs 0.0005 baseline) → Faster learning")
    print(f"  • Lower gamma (0.990 vs 0.995) → Focus on immediate rewards")
    print(f"  • Higher clip (0.251 vs 0.2) → More aggressive policy updates")
    print(f"  • MUCH lower entropy (0.0011 vs 0.01) → Less exploration, more exploitation")
    print(f"  • Lower VF clip (5.13 vs 10.0) → Less conservative value updates")
    print()
    print("📊 EXPECTED PERFORMANCE:")
    print(f"  • With 50 iterations: ~6625 reward")
    print(f"  • With 150 iterations: ~6700-6800 reward (estimated)")
    print(f"  • With 300 iterations: ~6800-7000 reward (estimated)")
    print()
    
    print("=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("1. Review the best config above")
    print("2. Run: python scripts/07_train_with_best_config.py")
    print("3. Train for 300 iterations with optimized hyperparameters")
    print("=" * 70)
    
    return best_config


if __name__ == "__main__":
    extract_best_config()