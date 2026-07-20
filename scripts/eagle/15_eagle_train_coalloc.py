"""
15_eagle_train_coalloc.py
=========================
PPO training script for the Eagle HPC scheduler with co-allocation support.

Uses EagleHPCEnvCoalloc with a standard MLP policy. 
The co-allocation environment adds half-slot actions for intra-node job sharing.

"""

import os
import sys
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import ray
from ray import tune
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.models.torch.fcnet import FullyConnectedNetwork
from ray.rllib.utils.annotations import override

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.eagle_env_coalloc import EagleHPCEnvCoalloc
from src.models.set_transformer_eaglev2 import SetTransformerScheduler as EagleScheduler
from src.utils.curriculum_callback import CurriculumCallback

# ── Action-Masking Model ───────────────────────────────────────────────────────
# The standard MLP policy ignores the action_mask in the observation dict -
# it treats it as just another feature. This model applies the mask directly
# to the output logits (sets masked logits to -1e10) so that the policy's
# softmax never samples an invalid action, regardless of training progress.

class ActionMaskingModel(TorchModelV2, nn.Module):
    """Wraps a standard FC network and applies action_mask to logits."""

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(
            self, obs_space, action_space, num_outputs, model_config, name
        )
        nn.Module.__init__(self)

        # The "true" obs sub-space (excludes the action_mask key)
        true_obs_space = obs_space.original_space["obs"]

        self.internal_model = FullyConnectedNetwork(
            true_obs_space,
            action_space,
            num_outputs,
            model_config,
            name + "_internal",
        )

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        # input_dict["obs"] is the flat observation (RLlib flattens Dict spaces)
        # We need to recover obs and action_mask from the original dict.
        obs_flat       = input_dict["obs_flat"]
        original       = input_dict["obs"]          
        action_mask    = original["action_mask"]    # shape (B, N_ACTIONS)

        # Run the FC network on the true obs features only
        logits, state = self.internal_model(
            {"obs": original["obs"], "obs_flat": original["obs"]},
            state, seq_lens
        )

        # Apply mask: set logits of invalid actions to a large negative number
        # so softmax assigns them ~0 probability.
        inf_mask = torch.clamp(torch.log(action_mask), min=-1e10)
        masked_logits = logits + inf_mask

        return masked_logits, state

    @override(TorchModelV2)
    def value_function(self):
        return self.internal_model.value_function()


#ModelCatalog.register_custom_model("action_masking_model", ActionMaskingModel)
ModelCatalog.register_custom_model("eagle_scheduler", EagleScheduler)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR       = Path("./data/Eagle/processed")
# Dataset with reduced memory for better co-allocation
SPLIT_INFO     = DATA_DIR / "split_infoEagle_coalloc.json"
#SPLIT_INFO     = DATA_DIR / "split_infoEagle.json"
CHECKPOINT_DIR = Path("./checkpoints").resolve()


def load_split_info() -> dict:
    if not SPLIT_INFO.exists():
        print("ERROR: Split info not found at", SPLIT_INFO)
        sys.exit(1)
    with open(SPLIT_INFO) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Train PPO co-allocation scheduler on Eagle workload"
    )
    parser.add_argument("--iterations",      type=int,   default=150)
    parser.add_argument("--workers",         type=int,   default=6)
    parser.add_argument("--envs-per-worker", type=int,   default=1)
    parser.add_argument("--episode-jobs",    type=int,   default=5000)
    parser.add_argument("--window-size",     type=int,   default=32)
    parser.add_argument("--sample-timeout",  type=float, default=600.0)
    parser.add_argument("--ray-address",     type=str,   default=None)
    # Standard reward weights
    parser.add_argument("--alpha",    type=float, default=0.50) #0.40
    parser.add_argument("--beta",     type=float, default=0.05)
    parser.add_argument("--gamma",    type=float, default=0.50)
    parser.add_argument("--delta",    type=float, default=0.60)
    parser.add_argument("--eps",      type=float, default=0.00) #0.40
    parser.add_argument("--eps-look", type=float, default=0.15)
    # Co-allocation reward shaping
    parser.add_argument("--r-opportunity", type=float, default=0.50,
                        help="Opportunity cost penalty for half-slot in scarce pool")
    parser.add_argument("--r-colocation",  type=float, default=0.15,
                        help="Co-location bonus for filling a mixed node")
    parser.add_argument("--r_half_choice",  type=float, default=0.40)
    parser.add_argument("--wait_cost_norm",  type=float, default=50.0)                
    args = parser.parse_args()

    n_runners       = args.workers
    envs_per_runner = args.envs_per_worker
    episode_steps   = args.episode_jobs

    train_batch      = n_runners * episode_steps
    minibatch        = max(500, train_batch // 8)
    rollout_fragment = episode_steps

    print("\n" + "=" * 70)
    print("EAGLE PPO TRAINING - Co-allocation")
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
    print(f"  Train batch:      {train_batch:,} steps")
    print(f"  Minibatch:        {minibatch:,} steps")
    print(f"  Rollout fragment: {rollout_fragment:,} steps")
    print(f"  Sample timeout:   {args.sample_timeout:.0f}s")
    print(f"  Device:           {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print(f"\n  Reward weights:   α={args.alpha} β={args.beta} "
          f"γ={args.gamma} δ={args.delta} ε={args.eps} ε_look={args.eps_look}")
    print(f"  Co-alloc shaping: r_opportunity={args.r_opportunity} r_colocation={args.r_colocation} r_half_choice={args.r_half_choice} wait_cost_norm={args.wait_cost_norm}")
    print("=" * 70 + "\n")

    # ── Ray init ──────────────────────────────────────────────────────────────
   
    ray.init(address=None, ignore_reinit_error=True)
   

    print(f"Ray cluster resources: {ray.cluster_resources()}\n")

    # ── Load dataset once into Ray object store ───────────────────────────────
    print("Loading dataset into Ray object store (once)...")
    import pandas as pd
    import numpy as np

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

    # ── PPO config - MLP policy ───────────────────────────────────────────────
    config = (
        PPOConfig()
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
            rollout_fragment_length=rollout_fragment,
        )
        .framework("torch")
        .training(
            lr=2e-4,
            gamma=0.998,
            train_batch_size_per_learner=train_batch,
            minibatch_size=minibatch,
            num_epochs=10,
            entropy_coeff=0.02,
            clip_param=0.3,
            vf_clip_param=10000,
            lambda_=0.95,
            vf_loss_coeff=0.8,
            grad_clip=0.6,
            use_kl_loss=False,
            kl_coeff=0.0,
            kl_target=0.01,
            model={
                #"custom_model":     "action_masking_model",
                "custom_model":     "eagle_scheduler",
                #"fcnet_hiddens":    [256, 256],
                "fcnet_activation": "tanh",
                "vf_share_layers":  False,
            },
        )
        .resources(num_gpus=1 if torch.cuda.is_available() else 0)
        .learners(
            num_learners=1,
            num_gpus_per_learner=1 if torch.cuda.is_available() else 0,
        )
        #.callbacks(CurriculumCallback)
        .debugging(log_level="WARN")
        .reporting(
            min_sample_timesteps_per_iteration=train_batch * 2,
        )
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints → {CHECKPOINT_DIR}\n")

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
            name="ppo_eagle_coalloc_v5",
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
    print("Next step: python scripts/16_eagle_evaluation_coalloc.py")
    print("=" * 70)

    ray.shutdown()


if __name__ == "__main__":
    main()