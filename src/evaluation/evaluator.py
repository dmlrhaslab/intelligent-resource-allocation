"""
Trained agent evaluation
"""

import torch
from typing import Dict
from pathlib import Path
from ray.rllib.algorithms.ppo import PPO
from ..envs.metrics_env import SimpleHPCEnvWithMetrics


def evaluate_trained_agent(
    checkpoint_path: str,
    env_config: Dict,
    device: torch.device
) -> Dict:
    """
    Evaluate the trained PPO agent
    
    Args:
        checkpoint_path: Path to Ray checkpoint
        env_config: Environment configuration
        device: PyTorch device (cuda/cpu)
        
    Returns:
        Dictionary with evaluation metrics
    """
    print(f"Loading agent from: {checkpoint_path}")
    
    # Load algorithm from checkpoint
    algo = PPO.from_checkpoint(checkpoint_path)
    
    print("Agent loaded successfully")
    print("Running evaluation episode...")
    print()
    
    # Create environment
    env = SimpleHPCEnvWithMetrics(env_config)
    
    obs, _ = env.reset()
    done = False
    step_count = 0
    
    # Run episode
    while not done:
        # Get action from agent using the compute_single_action API
        action = algo.compute_single_action(obs, explore=False)
        
        # Ensure action is a scalar integer
        if isinstance(action, (list, tuple)):
            action = action[0]
        if isinstance(action, torch.Tensor):
            action = int(action.item())
        if isinstance(action, float):
            action = int(action)
        
        # Step environment
        obs, reward, done, truncated, info = env.step(action)
        step_count += 1
        
        # Progress feedback
        if step_count % 100 == 0:
            print(f"   Step {step_count}: "
                  f"{info['jobs_completed']} jobs completed, "
                  f"{info['pending_jobs']} pending, "
                  f"{info['running_jobs']} running")
    
    print()
    print(f"Evaluation complete: {step_count} steps, "
          f"{info['jobs_completed']} jobs processed")
    print()
    
    # Stop algorithm
    algo.stop()
    
    # Return metrics
    return env.get_metrics()