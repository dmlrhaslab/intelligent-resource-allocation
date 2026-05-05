"""
Hyperparameter tuning using Ray Tune
"""

import sys
from pathlib import Path
import torch
import ray
from ray import tune
from ray.tune.registry import register_env
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch
from ray.rllib.algorithms.ppo import PPOConfig

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.envs.base_bw_env import SimpleHPCEnv
from src.data.data_preparation import DataPreparation


def main():
    print("\n" + "=" * 70)
    print("HYPERPARAMETER TUNING WITH RAY TUNE")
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
    ray.init(ignore_reinit_error=True, num_gpus=1 if torch.cuda.is_available() else 0)
    register_env("hpc-scheduler", lambda config: SimpleHPCEnv(config))
    
    # Define search space
    search_space = {
        # Learning rate: muito importante!
        "lr": tune.loguniform(1e-5, 1e-3),
        
        # Discount factor
        "gamma": tune.uniform(0.99, 0.999),
        
        # PPO clip parameter
        "clip_param": tune.uniform(0.1, 0.3),
        
        # Entropy coefficient (exploração)
        "entropy_coeff": tune.loguniform(0.001, 0.05),
        
        # Value function clip
        "vf_clip_param": tune.uniform(5.0, 20.0),
        
        # Training batch size
        "train_batch_size_per_learner": tune.choice([4000, 8000, 16000]),
        
        # Mini-batch size
        "minibatch_size": tune.choice([128, 256, 512]),
        
        # Number of SGD epochs
        "num_epochs": tune.choice([10, 15, 20]),
    }
    
    # Base config (params que não variam)
    def get_config(config_dict):
        return (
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
                num_env_runners=4,  # Reduzido para tuning rápido
                num_envs_per_env_runner=1,
            )
            .framework("torch")
            .training(
                lr=config_dict["lr"],
                gamma=config_dict["gamma"],
                clip_param=config_dict["clip_param"],
                entropy_coeff=config_dict["entropy_coeff"],
                vf_clip_param=config_dict["vf_clip_param"],
                train_batch_size_per_learner=config_dict["train_batch_size_per_learner"],
                minibatch_size=config_dict["minibatch_size"],
                num_epochs=config_dict["num_epochs"],
            )
            .learners(
                num_learners=1,
                num_gpus_per_learner=1 if torch.cuda.is_available() else 0,
            )
            .debugging(log_level="ERROR")  # Menos verbose
            .reporting(
                min_sample_timesteps_per_iteration=2000,
            )
        )
    
    # Scheduler: para early stopping de configs ruins
    scheduler = ASHAScheduler(
        time_attr="training_iteration",
        max_t=50,
        grace_period=10,
        reduction_factor=3,
    )
    
    # Search algorithm: Optuna (Bayesian optimization)
    search_alg = OptunaSearch()
    
    print("SEARCH SPACE:")
    print(f"  Learning rate:      1e-5 to 1e-3 (log scale)")
    print(f"  Gamma:              0.99 to 0.999")
    print(f"  Clip param:         0.1 to 0.3")
    print(f"  Entropy coeff:      0.001 to 0.05 (log scale)")
    print(f"  VF clip:            5.0 to 20.0")
    print(f"  Batch size:         [4000, 8000, 16000]")
    print(f"  Minibatch size:     [128, 256, 512]")
    print(f"  Num epochs:         [10, 15, 20]")
    print()
    print("TUNING STRATEGY:")
    print(f"  Trials:             20 different configs")
    print(f"  Max iter/trial:     50 (early stopping enabled)")
    print(f"  Scheduler:          ASHA (stops bad configs early)")
    print(f"  Search:             Optuna (Bayesian optimization)")
    print()
    print("=" * 70)
    print("STARTING HYPERPARAMETER SEARCH...")
    print("This will take several hours!")
    print("=" * 70)
    print()
    
    # Prepare checkpoint directory
    checkpoint_dir = Path("./checkpoints/hyperparameter_tuning").resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Run tuning
    tuner = tune.Tuner(
        "PPO",
        param_space=get_config(search_space).to_dict(),
        tune_config=tune.TuneConfig(
            metric="env_runners/episode_return_mean",
            mode="max",
            scheduler=scheduler,
            search_alg=search_alg,
            num_samples=20,
        ),
        run_config=tune.RunConfig(
            name="ppo_hpc_hyperparam_search",
            storage_path=str(checkpoint_dir),
            stop={"training_iteration": 50},
            checkpoint_config=tune.CheckpointConfig(
                checkpoint_frequency=10,
                num_to_keep=1,
            ),
            verbose=1,
        ),
    )
    
    results = tuner.fit()
    
    print("\n" + "=" * 70)
    print("HYPERPARAMETER TUNING COMPLETED")
    print("=" * 70)
    
    # Get best result
    best_result = results.get_best_result(
        metric="env_runners/episode_return_mean",
        mode="max"
    )
    
    print("\nBEST CONFIGURATION FOUND:")
    print("-" * 70)
    best_config = best_result.config
    print(f"  Learning rate:      {best_config['lr']:.6f}")
    print(f"  Gamma:              {best_config['gamma']:.4f}")
    print(f"  Clip param:         {best_config['clip_param']:.3f}")
    print(f"  Entropy coeff:      {best_config['entropy_coeff']:.5f}")
    print(f"  VF clip:            {best_config['vf_clip_param']:.2f}")
    print(f"  Batch size:         {best_config['train_batch_size_per_learner']}")
    print(f"  Minibatch size:     {best_config['minibatch_size']}")
    print(f"  Num epochs:         {best_config['num_epochs']}")
    print()
    print(f"BEST REWARD:          {best_result.metrics['env_runners/episode_return_mean']:.2f}")
    print(f"Checkpoint:           {best_result.checkpoint}")
    print()
    
    # Save best config to file
    import json
    config_path = checkpoint_dir / "best_config.json"
    with open(config_path, 'w') as f:
        json.dump({
            'lr': float(best_config['lr']),
            'gamma': float(best_config['gamma']),
            'clip_param': float(best_config['clip_param']),
            'entropy_coeff': float(best_config['entropy_coeff']),
            'vf_clip_param': float(best_config['vf_clip_param']),
            'train_batch_size_per_learner': int(best_config['train_batch_size_per_learner']),
            'minibatch_size': int(best_config['minibatch_size']),
            'num_epochs': int(best_config['num_epochs']),
            'best_reward': float(best_result.metrics['env_runners/episode_return_mean']),
        }, f, indent=2)
    
    print(f"Best config saved to: {config_path}")
    print()
    print("=" * 70)
    print("Next step: Use best config to train final model")
    print("=" * 70)
    
    ray.shutdown()


if __name__ == "__main__":
    main()