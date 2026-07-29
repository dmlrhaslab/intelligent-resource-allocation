"""
15.1_eagle_train_dqn_coalloc.py
=================================
DQN (Rainbow-lite) training script for the Eagle HPC scheduler with
co-allocation support. Same env, same dataset loading, same Ray/Tuner scaffolding as 15;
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

from src.envs.eagle_env_coalloc import EagleHPCEnvCoalloc
from src.models.set_transformer_eagle_dqn import SetTransformerSchedulerDQN as EagleSchedulerDQN

import ray.rllib.algorithms.algorithm as _algo_mod

# ── Replay-buffer `type`-serialization workaround ─────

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
SPLIT_INFO     = DATA_DIR / "split_infoEagle_coalloc.json"
CHECKPOINT_DIR = Path("./checkpoints").resolve()


def load_split_info() -> dict:
    if not SPLIT_INFO.exists():
        print("ERROR: Split info not found at", SPLIT_INFO)
        sys.exit(1)
    with open(SPLIT_INFO) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Train DQN co-allocation scheduler on Eagle workload"
    )
    parser.add_argument("--iterations",      type=int,   default=150)
    parser.add_argument("--workers",         type=int,   default=6)
    parser.add_argument("--envs-per-worker", type=int,   default=1)
    parser.add_argument("--episode-jobs",    type=int,   default=5000)
    parser.add_argument("--window-size",     type=int,   default=32)
    parser.add_argument("--sample-timeout",  type=float, default=600.0)
    parser.add_argument("--ray-address",     type=str,   default=None)
    # Standard reward weights (same meaning as 15_eagle_train_coalloc.py -
    # these configure the ENV, not the algorithm)
    parser.add_argument("--alpha",    type=float, default=0.50)
    parser.add_argument("--beta",     type=float, default=0.05)
    parser.add_argument("--gamma",    type=float, default=0.50)
    parser.add_argument("--delta",    type=float, default=0.60)
    parser.add_argument("--eps",      type=float, default=0.00)
    parser.add_argument("--eps-look", type=float, default=0.15)
    # Co-allocation reward shaping
    parser.add_argument("--r-opportunity", type=float, default=0.50,
                        help="Opportunity cost penalty for half-slot in scarce pool")
    parser.add_argument("--r-colocation",  type=float, default=0.15,
                        help="Co-location bonus for filling a mixed node")
    parser.add_argument("--r_half_choice",   type=float, default=0.40)
    parser.add_argument("--wait_cost_norm",  type=float, default=50.0)

    parser.add_argument("--lr",                        type=float, default=5e-5)
    parser.add_argument("--discount-gamma",             type=float, default=0.98,
                        help="RL discount factor (kept separate from the env's "
                             "--gamma reward-weight arg above - same name in "
                             "RLlib, different thing)")
    parser.add_argument("--n-step",                     type=int,   default=3)
    parser.add_argument("--target-network-update-freq", type=int,   default=2000)
    parser.add_argument("--replay-buffer-capacity",     type=int,   default=200_000)
    parser.add_argument("--prioritized-replay-alpha",   type=float, default=0.4)
    parser.add_argument("--train-batch-size",           type=int,   default=512,
                        help="DQN SGD minibatch size sampled from the replay "
                             "buffer per gradient step ")
    parser.add_argument("--rollout-fragment-length",    type=int,   default=500)
    parser.add_argument("--min-sample-timesteps",       type=int,   default=2000,
                        help="min_sample_timesteps_per_iteration")
    parser.add_argument("--grad-clip",                  type=float, default=None,
                        help="Not set in 10_eagle_train_dqn.py (so grad_gnorm "
                             "isn't logged there either)")
    parser.add_argument("--initial-epsilon",   type=float, default=1.0)
    parser.add_argument("--final-epsilon",     type=float, default=0.02)
    parser.add_argument("--epsilon-timesteps", type=int,   default=150_000)
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for RLlib, torch and the env's "
                             "training-window sampler (default: 0)")
    args = parser.parse_args()

    n_runners       = args.workers
    envs_per_runner = args.envs_per_worker
    episode_steps   = args.episode_jobs

    print("\n" + "=" * 70)
    print("EAGLE DQN TRAINING - Co-allocation")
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
    print(f"  Workers:          {n_runners} x {envs_per_runner} = "
          f"{n_runners * envs_per_runner} total envs")
    print(f"  Rollout fragment: {args.rollout_fragment_length:,} steps")
    print(f"  DQN minibatch:    {args.train_batch_size:,} steps  (SGD batch, not rollout size)")
    print(f"  Min sample/iter:  {args.min_sample_timesteps:,} steps")
    print(f"  Sample timeout:   {args.sample_timeout:.0f}s")
    print(f"  Device:           {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print(f"\n  Reward weights:   α={args.alpha} β={args.beta} "
          f"γ={args.gamma} δ={args.delta} ε={args.eps} ε_look={args.eps_look}")
    print(f"  Co-alloc shaping: r_opportunity={args.r_opportunity} r_colocation={args.r_colocation} "
          f"r_half_choice={args.r_half_choice} wait_cost_norm={args.wait_cost_norm}")
    print(f"\n  DQN: lr={args.lr} discount_gamma={args.discount_gamma} n_step={args.n_step} "
          f"target_update_freq={args.target_network_update_freq}")
    print(f"  Replay buffer:    capacity={args.replay_buffer_capacity:,} "
          f"alpha={args.prioritized_replay_alpha}")
    print(f"  Exploration:      initial_epsilon={args.initial_epsilon} "
          f"final_epsilon={args.final_epsilon} epsilon_timesteps={args.epsilon_timesteps:,}")
    if args.grad_clip is not None:
        print(f"  grad_clip:        {args.grad_clip}  (opted in - untested)")
    print("=" * 70 + "\n")

    # ── Ray init ──────────────────────────────────────────────────────────────
    # Registers the custom model in every worker process; without this, remote env_runners may 
    # not have "eagle_scheduler_dqn" registered when RLlib tries to build the model there.
    def _register_models():
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent.parent))

        from ray.rllib.models import ModelCatalog
        from src.models.set_transformer_eagle_dqn import SetTransformerSchedulerDQN
        ModelCatalog.register_custom_model("eagle_scheduler_dqn", SetTransformerSchedulerDQN)

    if args.ray_address:
        ray.init(address=args.ray_address, ignore_reinit_error=True,
                 runtime_env={"worker_process_setup_hook": _register_models})
    else:
        ray.init(ignore_reinit_error=True,
                 runtime_env={"worker_process_setup_hook": _register_models})

    _register_models()

    print(f"Ray cluster resources: {ray.cluster_resources()}\n")

    # ── Load dataset once into Ray object store ───────────────────────────────
    print("Loading dataset into Ray object store (once)...")
    import pandas as pd

    NEEDED_COLS = [
        "submit_time", "wallclock_req", "nodes_req", "processors_req",
        "gpus_req", "mem_req", "qos", "run_time",
    ]
    df = pd.read_parquet(train_path, columns=NEEDED_COLS)
    df = df.sort_values("submit_time").reset_index(drop=True)

    qos_order     = {"standby": 0, "normal": 1, "high": 2}
    df["qos_enc"] = df["qos"].map(qos_order).fillna(1).astype("float32")

    t0 = df["submit_time"].min()
    df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")
    df = df.drop(columns=["qos", "submit_time"])

    for col in ["wallclock_req", "nodes_req", "processors_req",
                "gpus_req", "mem_req", "run_time"]:
        df[col] = df[col].astype("float32")

    col_index  = {c: i for i, c in enumerate(df.columns)}
    data_array = df.to_numpy(dtype="float32")

    data_ref = ray.put({"data": data_array, "col_index": col_index})
    print(f"  Dataset in object store: {data_array.nbytes / 1e9:.2f} GB "
          f"({len(data_array):,} jobs, shared across all workers)")
    del df, data_array

    env_config = {
        "data_ref":              data_ref,
        "window_size":           args.window_size,
        "max_jobs_episode":      episode_jobs,
        "backfill_enabled":      True,
        "alpha":                 args.alpha,
        "beta":                  args.beta,
        "gamma":                 args.gamma,
        "delta":                 args.delta,
        "eps":                   args.eps,
        "eps_look":              args.eps_look,
        "r_opportunity_penalty": args.r_opportunity,
        "r_colocation_bonus":    args.r_colocation,
        "r_half_choice":         args.r_half_choice,
        "wait_cost_norm":        args.wait_cost_norm,
    }

    register_env("eagle-coalloc", lambda cfg: EagleHPCEnvCoalloc(cfg))

    # ── DQN config (Rainbow-lite) ─────────────────────────────────────────────
    replay_buffer_config = {
        "type":                     "MultiAgentPrioritizedReplayBuffer",
        "capacity":                 args.replay_buffer_capacity,
        "prioritized_replay_alpha": args.prioritized_replay_alpha,
    }

    training_kwargs = dict(
        lr=args.lr,
        gamma=args.discount_gamma,
        hiddens=[],         
        dueling=False,      
        double_q=True,
        n_step=args.n_step,
        target_network_update_freq=args.target_network_update_freq,
        replay_buffer_config=replay_buffer_config,
        train_batch_size_per_learner=args.train_batch_size,
        model={
            "custom_model": "eagle_scheduler_dqn",
        },
    )
    if args.grad_clip is not None:
        training_kwargs["grad_clip"] = args.grad_clip

    config = (
        DQNConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment(
            env="eagle-coalloc",
            env_config=env_config,
        )
        .env_runners(
            num_env_runners=n_runners,
            num_envs_per_env_runner=envs_per_runner,
            sample_timeout_s=args.sample_timeout,
            rollout_fragment_length=args.rollout_fragment_length,
            explore=True,
            exploration_config={
                "type":              "EpsilonGreedy",
                "initial_epsilon":   args.initial_epsilon,
                "final_epsilon":     args.final_epsilon,
                "epsilon_timesteps": args.epsilon_timesteps,
            },
        )
        .framework("torch")
        .training(**training_kwargs)
        .resources(num_gpus=1 if torch.cuda.is_available() else 0)
        .learners(
            num_learners=1,
            num_gpus_per_learner=1 if torch.cuda.is_available() else 0,
        )
        .debugging(log_level="WARN", seed=args.seed)
        .reporting(
            min_sample_timesteps_per_iteration=args.min_sample_timesteps,
        )
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints → {CHECKPOINT_DIR}\n")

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
            name="dqn_eagle_coalloc_v1",
            verbose=1,
        ),
    )

    results = tuner.fit()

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
    print("Next steps:")
    print("  python scripts/11_eagle_dqn_analyse.py "
          f"--initial-epsilon {args.initial_epsilon} "
          f"--final-epsilon {args.final_epsilon} "
          f"--epsilon-timesteps {args.epsilon_timesteps}")
    print("  python scripts/16.1_eagle_evaluation_coalloc_transformers.py --dqn")
    print("=" * 70)

    ray.shutdown()


if __name__ == "__main__":
    main()