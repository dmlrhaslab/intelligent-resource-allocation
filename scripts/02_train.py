"""
Training script
"""

import sys
from pathlib import Path
import torch
import ray
from ray import tune
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.envs.base_env import SimpleHPCEnv
from src.data.data_preparation import DataPreparation


def main():
    print("\n" + "=" * 70)
    print("PPO TRAINING SCRIPT")
    print("=" * 70)
    print()
    
    # Load split info
    data_prep = DataPreparation(data_dir="./data")
    
    if not data_prep.split_exists():
        print("ERROR: Train/test split not found!")
        print("Please run: python scripts/01_prepare_data.py")
        return
    
    train_path, test_path = data_prep.get_split_paths()
    info = data_prep.load_split_info()
    
    print(f"Training dataset: {train_path}")
    print(f"  Jobs: {info['n_train']:,}")
    print()
    
    # Initialize Ray
    ray.init(ignore_reinit_error=True)
    register_env("hpc-scheduler", lambda config: SimpleHPCEnv(config))

    # Configure PPO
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
            lr=5e-4,
            gamma=0.995,
            train_batch_size_per_learner=8000,
            minibatch_size=256,
            num_epochs=15,
            entropy_coeff=0.01,
            clip_param=0.2,
            vf_clip_param=10.0,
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

    print("Starting training...")
    print(f"  Iterations: 150")
    print(f"  Workers: 8")
    print(f"  Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 70)
    print()
    
    # Prepare checkpoint directory (ABSOLUTE PATH)
    checkpoint_dir = Path("./checkpoints").resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Checkpoints will be saved to: {checkpoint_dir}")
    print()
    
    # Train
    tuner = tune.Tuner(
        "PPO",
        param_space=config.to_dict(),
        run_config=tune.RunConfig(
            stop={"training_iteration": 150},
            checkpoint_config=tune.CheckpointConfig(
                checkpoint_frequency=5,
                num_to_keep=3,
            ),
            storage_path=str(checkpoint_dir),  # ✅ ABSOLUTE PATH
            name="ppo_hpc_scheduler",
            verbose=1,
        ),
    )

    results = tuner.fit()

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)
    
    # Get best checkpoint
    try:
        best_result = results.get_best_result(
            metric="env_runners/episode_return_mean", 
            mode="max"
        )
        reward_key = "env_runners/episode_return_mean"
    except:
        best_result = results.get_best_result(
            metric="episode_reward_mean", 
            mode="max"
        )
        reward_key = "episode_reward_mean"
    
    print(f"Best reward: {best_result.metrics.get(reward_key, 'N/A')}")
    print(f"Checkpoint: {best_result.checkpoint}")
    print()
    print("Next step: Run 03_evaluate.py")
    print("=" * 70)
    
    ray.shutdown()


if __name__ == "__main__":
    main()