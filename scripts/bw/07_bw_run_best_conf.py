"""
Train with best hyperparameters from tuning
"""

import sys
from pathlib import Path
import torch
import json
import ray
from ray import tune
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.envs.base_bw_env import SimpleHPCEnv
from src.data.data_preparation import DataPreparation


def main():
    print("\n" + "=" * 70)
    print("TRAINING WITH BEST HYPERPARAMETERS")
    print("=" * 70)
    print()
    
    # Load best config
    config_file = Path("./checkpoints/hyperparameter_tuning/best_config.json")
    
    if not config_file.exists():
        print("ERROR: best_config.json not found!")
        print("Run: python scripts/06_extract_best_config.py first")
        return
    
    with open(config_file, 'r') as f:
        best = json.load(f)
    
    print("BEST HYPERPARAMETERS:")
    print("-" * 70)
    for key, value in best.items():
        if key != 'trial_name':
            print(f"  {key:<30} {value}")
    print()
    
    # Load data
    data_prep = DataPreparation(data_dir="./data")
    train_path, _ = data_prep.get_split_paths()
    
    # Initialize Ray
    ray.init(ignore_reinit_error=True)
    register_env("hpc-scheduler", lambda config: SimpleHPCEnv(config))
    
    # Configure PPO with best params
    config = (
        PPOConfig()
        .environment(
            env="hpc-scheduler",
            env_config={
                "csv_path": str(train_path),
                "total_nodes": 10000,
                "window_size": 60,
                "max_jobs_per_episode": 500,
            }
        )
        .env_runners(
            num_env_runners=8,
            num_envs_per_env_runner=1,
        )
        .framework("torch")
        .training(
            lr=best['lr'],
            gamma=best['gamma'],
            clip_param=best['clip_param'],
            entropy_coeff=best['entropy_coeff'],
            vf_clip_param=best['vf_clip_param'],
            train_batch_size_per_learner=best['train_batch_size_per_learner'],
            minibatch_size=best['minibatch_size'],
            num_epochs=best['num_epochs'],
        )
        .learners(
            num_learners=1,
            num_gpus_per_learner=1 if torch.cuda.is_available() else 0,
        )
        .debugging(log_level="WARN")
        .reporting(
            min_sample_timesteps_per_iteration=4000,
        )
    )
    
    print("Starting training with best config...")
    print(f"  Iterations: 300 (2× baseline)")
    print("=" * 70)
    print()
    
    checkpoint_dir = Path("./checkpoints/best_config_training").resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    tuner = tune.Tuner(
        "PPO",
        param_space=config.to_dict(),
        run_config=tune.RunConfig(
            stop={"training_iteration": 300},
            checkpoint_config=tune.CheckpointConfig(
                checkpoint_frequency=10,
                num_to_keep=3,
            ),
            storage_path=str(checkpoint_dir),
            name="ppo_best_config",
            verbose=1,
        ),
    )
    
    results = tuner.fit()
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)
    
    best_result = results.get_best_result(
        metric="env_runners/episode_return_mean",
        mode="max"
    )
    
    print(f"Final reward: {best_result.metrics['env_runners/episode_return_mean']:.2f}")
    print(f"Checkpoint: {best_result.checkpoint}")
    print()
    
    ray.shutdown()


if __name__ == "__main__":
    main()