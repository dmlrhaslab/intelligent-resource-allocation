"""
02_train.py
===========
PPO training script for the Eagle HPC scheduler.

Uses RLlib with event-driven EagleHPCEnv.
Episodes are defined by a fixed number of jobs (default: 5000),
sampled randomly from the training set to ensure diverse coverage
of the 2018–2022 workload patterns.

Random episode sampling avoids the temporal-gap problem seen with BW
(where fixed time windows could yield near-empty episodes).
"""

import sys
import json
import argparse
from pathlib import Path

import torch
import ray
from ray import tune
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.envs.eagle_env import EagleHPCEnv

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR       = Path("./data")
SPLIT_INFO     = DATA_DIR / "split_info.json"
CHECKPOINT_DIR = Path("./checkpoints").resolve()


def load_split_info() -> dict:
    if not SPLIT_INFO.exists():
        print("ERROR: Split info not found.")
        print("Please run: python scripts/01_prepare_data.py")
        sys.exit(1)
    with open(SPLIT_INFO) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Train PPO scheduler on Eagle workload")
    parser.add_argument("--iterations",   type=int,   default=300,
                        help="Training iterations (default: 300)")
    parser.add_argument("--workers",      type=int,   default=2,
                        help="Parallel env runners (default: 2 — increase only if RAM allows)")
    parser.add_argument("--episode-jobs", type=int,   default=None,
                        help="Jobs per episode (default: from split_info)")
    parser.add_argument("--window-size",  type=int,   default=32,
                        help="Queue observation window (default: 32)")
    # Reward weights — ablation-ready
    parser.add_argument("--alpha", type=float, default=0.4,
                        help="Wait-time penalty weight (default: 0.4)")
    parser.add_argument("--beta",  type=float, default=0.2,
                        help="Core waste penalty weight (default: 0.2)")
    parser.add_argument("--gamma", type=float, default=0.2,
                        help="Memory waste penalty weight (default: 0.2)")
    parser.add_argument("--delta", type=float, default=0.1,
                        help="GPU waste penalty weight (default: 0.1)")
    parser.add_argument("--eps",   type=float, default=0.1,
                        help="Throughput bonus weight (default: 0.1)")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("EAGLE PPO TRAINING")
    print("=" * 70)

    info = load_split_info()
    episode_jobs = args.episode_jobs or info.get("episode_jobs", 5000)
    train_path   = info["train_parquet"]

    print(f"\n  Train dataset:  {train_path}")
    print(f"  Train jobs:     {info['n_train']:,}")
    print(f"  Period:         {info['train_start']} → {info['train_end']}")
    print(f"\n  Episode jobs:   {episode_jobs:,}")
    print(f"  Window size:    {args.window_size}")
    print(f"  Iterations:     {args.iterations}")
    print(f"  Workers:        {args.workers}")
    print(f"  Device:         {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print(f"\n  Reward weights: α={args.alpha} β={args.beta} "
          f"γ={args.gamma} δ={args.delta} ε={args.eps}")
    print("=" * 70 + "\n")

    # ── Ray init ──────────────────────────────────────────────────────────────
    ray.init(ignore_reinit_error=True)

    # Load dataset ONCE in the driver process and store in Ray object store.
    # All workers receive a reference — Ray serves the data via shared memory
    # so there is only ONE copy in RAM regardless of worker count.
    print("Loading dataset into Ray object store (once)...")
    import pandas as pd
    import numpy as np

    NEEDED_COLS = [
        "submit_time", "wallclock_req", "nodes_req", "processors_req",
        "gpus_req", "mem_req", "qos", "run_time",
        "user", "account", "partition",
    ]
    df = pd.read_parquet(train_path, columns=NEEDED_COLS)
    df = df.sort_values("submit_time").reset_index(drop=True)

    qos_order = {"standby": 0, "normal": 1, "high": 2}
    df["qos_enc"]      = df["qos"].map(qos_order).fillna(1).astype("float32")
    n = len(df)
    df["user_freq"]    = (df["user"].map(df["user"].value_counts()) / n).astype("float32")
    df["account_freq"] = (df["account"].map(df["account"].value_counts()) / n).astype("float32")
    partition_cats     = pd.Categorical(df["partition"])
    df["partition_enc"] = partition_cats.codes.astype("float32")
    n_partitions       = float(max(partition_cats.codes.max(), 1))
    t0 = df["submit_time"].min()
    df["submit_sec"]   = (df["submit_time"] - t0).dt.total_seconds().astype("float32")
    df = df.drop(columns=["user", "account", "partition", "qos", "submit_time"])
    for col in ["wallclock_req", "nodes_req", "processors_req",
                "gpus_req", "mem_req", "run_time"]:
        df[col] = df[col].astype("float32")

    col_index  = {c: i for i, c in enumerate(df.columns)}
    data_array = df.to_numpy(dtype="float32")

    # Put into Ray object store — workers access via zero-copy shared memory
    data_ref = ray.put({"data": data_array, "col_index": col_index, "n_partitions": n_partitions})
    print(f"  Dataset in object store: {data_array.nbytes / 1e9:.2f} GB "
          f"({len(data_array):,} jobs, shared across all workers)")
    del df, data_array  # free driver-side copy

    env_config = {
        "data_ref":        data_ref,   # workers resolve this reference
        "window_size":     args.window_size,
        "max_jobs_episode": episode_jobs,
        "backfill_enabled": True,
        "alpha": args.alpha,
        "beta":  args.beta,
        "gamma": args.gamma,
        "delta": args.delta,
        "eps":   args.eps,
    }

    register_env("eagle-scheduler", lambda cfg: EagleHPCEnv(cfg))

    # ── PPO config ────────────────────────────────────────────────────────────
    # Observation dim = window_size * JOB_FEATS(10) + N_POOLS*2(8) + 3 = 331
    # Action dim = 5 (defer, standard, large, huge, gpu)
    config = (
        PPOConfig()
        # ── Disable new API stack — avoids DeprecationWarnings and
        #    model config incompatibilities with current RLlib version
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment(
            env="eagle-scheduler",
            env_config=env_config,
        )
        .env_runners(
            # Keep workers low — each loads the dataset into RAM.
            # With 12 CPUs: 2 workers + 1 learner + 1 driver = safe margin.
            # Increase only if RAM > 32 GB free.
            num_env_runners=args.workers,
            num_envs_per_env_runner=1,
        )
        .framework("torch")
        .training(
            lr=3e-4,
            gamma=0.99,
            train_batch_size_per_learner=4_000,
            minibatch_size=256,
            num_epochs=10,
            entropy_coeff=0.01,
            clip_param=0.2,
            # vf_clip_param must be >> max observed episode return.
            # Previous run reached ~540k with wrong time offset.
            # With the time bug fixed, rewards are small (each step ≈ -1 to +0.1),
            # so episode return over ~3600 steps ≈ ±3600 at most.
            # Set conservatively high to never clip value function learning.
            vf_clip_param=500.0,
            model={
                "fcnet_hiddens": [256, 128],
                "fcnet_activation": "tanh",
            },
        )
        .learners(
            num_learners=1,
            num_gpus_per_learner=1 if torch.cuda.is_available() else 0,
        )
        .debugging(log_level="WARN")
        .reporting(
            min_sample_timesteps_per_iteration=2_000,   # reduced — first iteration faster
        )
    )

    # ── Checkpoint dir ────────────────────────────────────────────────────────
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints → {CHECKPOINT_DIR}\n")

    # ── Train ─────────────────────────────────────────────────────────────────
    tuner = tune.Tuner(
        "PPO",
        param_space=config.to_dict(),
        run_config=tune.RunConfig(
            stop={"training_iteration": args.iterations},
            checkpoint_config=tune.CheckpointConfig(
                checkpoint_frequency=10,
                num_to_keep=5,
            ),
            storage_path=str(CHECKPOINT_DIR),
            name="ppo_eagle_scheduler",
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
    print(f"  Best reward:    {best_reward:.4f}" if best_reward is not None else "  Best reward:    N/A")
    print(f"  Checkpoint:     {best.checkpoint}")
    print()
    print("Next step: python scripts/03_evaluate.py")
    print("=" * 70)

    ray.shutdown()


if __name__ == "__main__":
    main()