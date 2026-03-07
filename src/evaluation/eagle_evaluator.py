"""
eagle_evaluator.py
==================
Loads a trained PPO checkpoint and runs evaluation episodes
on the Eagle test set (temporally held-out data).

Returns the same metrics dict as EagleHPCEnvWithMetrics.get_metrics(),
compatible with the baselines comparison in 03_evaluate.py.
"""

import sys
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.envs.eagle_metrics_env import EagleHPCEnvWithMetrics


def evaluate_ppo_checkpoint(
    checkpoint_path: str,
    env_config: Dict,
    device: Optional[torch.device] = None,
    n_episodes: int = 5,
    verbose: bool = True,
) -> Dict:
    """
    Load a trained PPO checkpoint and evaluate on the Eagle test set.

    Args:
        checkpoint_path:  Path to RLlib checkpoint directory.
        env_config:       Environment config dict (must point to test parquet).
        device:           Torch device. Auto-detected if None.
        n_episodes:       Number of test episodes to average over.
        verbose:          Print progress.

    Returns:
        Averaged metrics dict across n_episodes.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load policy from RLlib checkpoint ────────────────────────────────────
    try:
        import ray
        from ray.rllib.algorithms.ppo import PPO as PPOAlgo

        ray.init(ignore_reinit_error=True)

        from src.envs.eagle_env import EagleHPCEnv
        from ray.tune.registry import register_env
        register_env("eagle-scheduler", lambda cfg: EagleHPCEnv(cfg))

        algo = PPOAlgo.from_checkpoint(checkpoint_path)
        use_rllib = True

        if verbose:
            print(f"  Loaded RLlib checkpoint: {checkpoint_path}")

    except Exception as e:
        print(f"WARNING: Could not load RLlib checkpoint ({e})")
        print("         Falling back to random policy for testing.")
        use_rllib = False

    # ── Run evaluation episodes ───────────────────────────────────────────────
    all_metrics = []

    for ep in range(n_episodes):
        env = EagleHPCEnvWithMetrics(env_config)
        obs, _ = env.reset()
        done = False
        step_count = 0

        while not done:
            if use_rllib:
                action = algo.compute_single_action(obs, explore=False)
            else:
                action = env.action_space.sample()

            obs, _, done, _, info = env.step(action)
            step_count += 1

            if verbose and step_count % 500 == 0:
                print(f"    Episode {ep+1}/{n_episodes} | "
                      f"step={step_count} | "
                      f"completed={info['jobs_completed']} | "
                      f"pending={info['pending_jobs']} | "
                      f"day={info['current_time_days']:.1f}")

        metrics = env.get_metrics()
        all_metrics.append(metrics)

        if verbose:
            print(f"  Episode {ep+1} done: "
                  f"{metrics['jobs_completed']} jobs | "
                  f"wait={metrics['avg_wait_time_h']:.2f}h | "
                  f"core_waste={metrics['avg_core_waste_pct']:.1f}%")

    if use_rllib:
        ray.shutdown()

    # ── Average scalar metrics across episodes ────────────────────────────────
    scalar_keys = [
        "jobs_completed", "jobs_started",
        "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
        "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
        "util_standard", "util_large", "util_huge", "util_gpu",
        "action_defer", "action_standard", "action_large",
        "action_huge", "action_gpu",
        "total_time_days",
    ]

    averaged = {}
    for key in scalar_keys:
        vals = [m[key] for m in all_metrics if key in m]
        if vals:
            averaged[key] = float(np.mean(vals))
            averaged[f"{key}_std"] = float(np.std(vals))

    # Keep last episode's detailed records for plotting
    averaged["completed_jobs_details"]  = all_metrics[-1].get("completed_jobs_details", [])
    averaged["utilisation_snapshots"]   = all_metrics[-1].get("utilisation_snapshots", [])

    return averaged