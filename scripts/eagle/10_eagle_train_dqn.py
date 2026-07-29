"""
10_eagle_train_dqn.py
=================
DQN training script for the Eagle HPC scheduler.

Uses RLlib with event-driven EagleHPCEnv.
Episodes are defined by a fixed number of jobs (default: 5000),
sampled randomly from the training set to ensure diverse coverage
of the 2018-2022 workload patterns.

"""

import os
import sys
import json
import argparse
from pathlib import Path

import torch
import ray
from ray import tune
from ray.tune.registry import register_env
from ray.rllib.algorithms.dqn import DQNConfig
from ray.rllib.models import ModelCatalog

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.eagle_env import EagleHPCEnv
from src.models.set_transformer_eagle_dqn import SetTransformerSchedulerDQN

import ray.rllib.algorithms.algorithm as _algo_mod

_original_create_buf = _algo_mod.Algorithm._create_local_replay_buffer_if_necessary

def _patched_create_buf(self, config, *args, **kwargs):
    rbc = config["replay_buffer_config"] if isinstance(config, dict) else config.replay_buffer_config
    original_type = rbc["type"]
    if not isinstance(original_type, str):
        rbc["type"] = original_type.__name__
    try:
        return _original_create_buf(self, config, *args, **kwargs)
    finally:
        rbc["type"] = original_type

_algo_mod.Algorithm._create_local_replay_buffer_if_necessary = _patched_create_buf

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR       = Path("./data/Eagle/processed")
SPLIT_INFO     = DATA_DIR / "split_infoEagle.json"
CHECKPOINT_DIR = Path("./checkpoints").resolve()


def load_split_info() -> dict:
    if not SPLIT_INFO.exists():
        print("ERROR: Split info not found.")
        sys.exit(1)
    with open(SPLIT_INFO) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Train PPO scheduler on Eagle workload")
    parser.add_argument("--iterations",      type=int,   default=150,
                        help="Training iterations (default: 150)")
    parser.add_argument("--workers",         type=int,   default=6,
                        help="Parallel env runners (default: 6)")
    parser.add_argument("--envs-per-worker", type=int,   default=1,
                        help="Envs per runner (default: 1, CPU-only)")
    parser.add_argument("--episode-jobs",    type=int,   default=5000,
                        help="Jobs per episode (default: 5000)")
    parser.add_argument("--window-size",     type=int,   default=32,
                        help="Queue observation window (default: 32)")
    parser.add_argument("--sample-timeout",  type=float, default=600.0,
                        help="Seconds to wait for samples from workers (default: 600)")
    parser.add_argument("--ray-address",     type=str,   default=None,
                        help="Ray cluster address (e.g. ray://10.0.0.1:10001). "
                             "If omitted, starts a local Ray instance.")
    # Reward weights
    parser.add_argument("--alpha",    type=float, default=0.50) #0.45 #0.4
    parser.add_argument("--beta",     type=float, default=0.05) #0.1 #0.08
    parser.add_argument("--gamma",    type=float, default=0.25) #0.25 #0.3
    parser.add_argument("--delta",    type=float, default=0.20) #0.25 #0.2
    parser.add_argument("--eps",      type=float, default=0.00) #0.3 #0.35
    parser.add_argument("--eps-look", type=float, default=0.20) #0.3 #0.25
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for RLlib, torch and the env's "
                             "training-window sampler (default: 0)")
    args = parser.parse_args()

    n_runners       = args.workers
    envs_per_runner = args.envs_per_worker
    episode_steps   = args.episode_jobs

    train_batch      = n_runners * episode_steps       # 6 * 5000 = 30000 steps
    minibatch        = max(500, train_batch // 8)      # 3750 steps
    rollout_fragment = episode_steps                   # 1 episode per rollout

    print("\n" + "=" * 70)
    print("EAGLE PPO TRAINING")
    print("=" * 70)

    info         = load_split_info()
    episode_jobs = args.episode_jobs or info.get("episode_jobs", 5000)
    train_path   = info["train_parquet"]

    print(f"\n  Train dataset:    {train_path}")
    print(f"  Train jobs:       {info['n_train']:,}")
    print(f"  Period:           {info['train_start']} → {info['train_end']}")
    print(f"\n  Episode jobs:     {episode_jobs:,}")
    print(f"  Window size:      {args.window_size}")
    print(f"  Iterations:       {args.iterations}")
    print(f"  Workers:          {n_runners}  x  {envs_per_runner} envs = "
          f"{n_runners * envs_per_runner} total envs")
    print(f"  Train batch:      {train_batch:,} steps")
    print(f"  Minibatch:        {minibatch:,} steps")
    print(f"  Rollout fragment: {rollout_fragment:,} steps")
    print(f"  Sample timeout:   {args.sample_timeout:.0f}s")
    print(f"  Device:           {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print(f"\n  Reward weights:   α={args.alpha} β={args.beta} "
          f"γ={args.gamma} δ={args.delta} ε={args.eps} ε_look={args.eps_look} "
          f"wait_cost_norm={args.wait_cost_norm}")
    print("=" * 70 + "\n")

    # ── Ray init ──────────────────────────────────────────────────────────────
    def _register_models():
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent.parent))

        from ray.rllib.models import ModelCatalog
        from src.models.set_transformer_eagle_dqn import SetTransformerSchedulerDQN
        ModelCatalog.register_custom_model("set_transformer_dqn", SetTransformerSchedulerDQN)

    if args.ray_address:
        ray.init(address=args.ray_address, ignore_reinit_error=True,
                runtime_env={"worker_process_setup_hook": _register_models})
    else:
        ray.init(ignore_reinit_error=True,
                runtime_env={"worker_process_setup_hook": _register_models})

    _register_models()

    print(f"Ray cluster resources: {ray.cluster_resources()}\n")

    # Load dataset ONCE in driver; workers receive a zero-copy reference.
    print("Loading dataset into Ray object store (once)...")
    import pandas as pd
    import numpy as np

    # Only job-intrinsic features - no user/account/partition to avoid leakage.
    NEEDED_COLS = [
        "submit_time", "wallclock_req", "nodes_req", "processors_req",
        "gpus_req", "mem_req", "qos", "run_time",
    ]
    df = pd.read_parquet(train_path, columns=NEEDED_COLS)
    df = df.sort_values("submit_time").reset_index(drop=True)

    # QoS: ordinal encoding standby(0) < normal(1) < high(2)
    qos_order     = {"standby": 0, "normal": 1, "high": 2}
    df["qos_enc"] = df["qos"].map(qos_order).fillna(1).astype("float32")

    # Submit time: seconds relative to dataset start
    t0 = df["submit_time"].min()
    df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")

    df = df.drop(columns=["qos", "submit_time"])
    for col in ["wallclock_req", "nodes_req", "processors_req",
                "gpus_req", "mem_req", "run_time"]:
        df[col] = df[col].astype("float32")

    col_index  = {c: i for i, c in enumerate(df.columns)}
    data_array = df.to_numpy(dtype="float32")

    # Note: n_partitions removed - partition_enc no longer in observation space.
    data_ref = ray.put({"data": data_array, "col_index": col_index})
    print(f"  Dataset in object store: {data_array.nbytes / 1e9:.2f} GB "
          f"({len(data_array):,} jobs, shared across all workers)")
    del df, data_array

    env_config = {
        "data_ref":         data_ref,
        "window_size":      args.window_size,
        "max_jobs_episode": episode_jobs,
        "backfill_enabled": True,
        "alpha":            args.alpha,
        "beta":             args.beta,
        "gamma":            args.gamma,
        "delta":            args.delta,
        "eps":              args.eps,
        "eps_look":         args.eps_look,
        "wait_cost_norm":   args.wait_cost_norm,
    }

    register_env("eagle-scheduler", lambda cfg: EagleHPCEnv(cfg))

    # ── DQN config ────────────────────────────────────────────────────────────
    config = (
        DQNConfig()
        .api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
        .environment(env="eagle-scheduler", env_config=env_config)
        .env_runners(
            num_env_runners=n_runners,
            num_envs_per_env_runner=envs_per_runner,
            sample_timeout_s=args.sample_timeout,
            rollout_fragment_length=500,
            explore=True,
            exploration_config={
                "type": "EpsilonGreedy",
                "initial_epsilon": 1.0,
                "final_epsilon": 0.02,
                "epsilon_timesteps": 150_000,
            },
        )
        .framework("torch")
        .training(
            lr=5e-5,
            gamma=0.98,
            hiddens=[],
            dueling=False,
            double_q=True,
            n_step=3,
            target_network_update_freq=2000,
            replay_buffer_config={
                "type": "MultiAgentPrioritizedReplayBuffer",
                "capacity": 200_000,
                "prioritized_replay_alpha": 0.4,
            },
            train_batch_size_per_learner=512,
            model={"custom_model": "set_transformer_dqn"},
        )
        .resources(num_gpus=1 if torch.cuda.is_available() else 0)
        .learners(num_learners=1, num_gpus_per_learner=1 if torch.cuda.is_available() else 0)
        .debugging(log_level="WARN", seed=args.seed)
        .reporting(min_sample_timesteps_per_iteration=2000)
    )


    # ── Checkpoint dir ────────────────────────────────────────────────────────
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints → {CHECKPOINT_DIR}\n")

    # ── Train ─────────────────────────────────────────────────────────────────
    tuner = tune.Tuner(
        "DQN",
        param_space=config.to_dict(),
        run_config=tune.RunConfig(
            stop={"training_iteration": args.iterations},
            checkpoint_config=tune.CheckpointConfig(
                checkpoint_frequency=10,
                num_to_keep=5,
            ),
            storage_path=str(CHECKPOINT_DIR),
            name="dqn_eagle_v3",
            verbose=1,
        ),
    )

    results = tuner.fit()

    # ── Best checkpoint ───────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    try:
        best = results.get_best_result(
            metric="env_runners/episode_return_mean", mode="max"
        )
        reward_key = "env_runners/episode_return_mean"
    except Exception:
        best = results.get_best_result(
            metric="episode_reward_mean", mode="max"
        )
        reward_key = "episode_reward_mean"

    best_reward = best.metrics.get(reward_key, None)
    print(f"  Best reward:    {best_reward:.4f}" if best_reward is not None
          else "  Best reward:    N/A")
    print(f"  Checkpoint:     {best.checkpoint}")
    print()
    print("Next step: python scripts/14_eagle_evaluation_transformer.py or 14.1_eagle_evaluate_stratified.py")
    print("=" * 70)

    ray.shutdown()


if __name__ == "__main__":
    main()