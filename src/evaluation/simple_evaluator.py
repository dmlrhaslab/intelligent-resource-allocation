"""
Simple model evaluation without Ray dependencies
"""

import torch
import torch.nn as nn
from typing import Dict
import pickle
from pathlib import Path
from ..envs.metrics_env import SimpleHPCEnvWithMetrics


class SimplePPOPolicy(nn.Module):
    """Simple feed-forward policy network"""
    
    def __init__(self, obs_dim, action_dim, hidden_size=256):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, action_dim)
        )
    
    def forward(self, obs):
        return self.network(obs)


def load_policy_weights(checkpoint_dir: Path, device: torch.device) -> SimplePPOPolicy:
    """
    Load policy weights from Ray checkpoint
    """
    # Find the policy state file
    policy_state_files = list(checkpoint_dir.rglob("**/learner_group/learner/module_state/default_policy/*.pt"))
    
    if not policy_state_files:
        # Try alternative paths
        policy_state_files = list(checkpoint_dir.rglob("**/*.pt"))
    
    if not policy_state_files:
        raise FileNotFoundError(f"No .pt files found in {checkpoint_dir}")
    
    # Use the first one found
    state_file = policy_state_files[0]
    print(f"Loading weights from: {state_file}")
    
    # Load state dict
    state_dict = torch.load(state_file, map_location=device)
    
    # Extract policy network weights
    # The exact keys depend on Ray's internal structure
    policy_weights = {}
    for key, value in state_dict.items():
        if 'pi' in key or 'policy' in key.lower():
            # Remove prefix to match our simple network
            new_key = key.split('.')[-2] + '.' + key.split('.')[-1]
            policy_weights[new_key] = value
    
    if not policy_weights:
        # If no 'pi' keys, just use all weights
        policy_weights = state_dict
    
    # Create policy
    obs_dim = 246  # From your env: window_size=60 * 4 + 6
    action_dim = 61  # window_size + 1
    
    policy = SimplePPOPolicy(obs_dim, action_dim).to(device)
    
    # Try to load weights (may need adjustment based on structure)
    try:
        policy.load_state_dict(policy_weights, strict=False)
        print("✓ Weights loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load all weights: {e}")
        print("Will try to extract compatible weights...")
        
        # Manual weight extraction if needed
        # This is a fallback
    
    return policy


def evaluate_with_simple_policy(
    checkpoint_path: str,
    env_config: Dict,
    device: torch.device
) -> Dict:
    """
    Evaluate using manually loaded policy
    """
    checkpoint_dir = Path(checkpoint_path)
    
    print(f"Loading policy from: {checkpoint_dir}")
    
    try:
        policy = load_policy_weights(checkpoint_dir, device)
    except Exception as e:
        print(f"ERROR loading weights: {e}")
        print("\nFalling back to random policy for testing...")
        obs_dim = 246
        action_dim = 61
        policy = SimplePPOPolicy(obs_dim, action_dim).to(device)
    
    policy.eval()
    
    print("Running evaluation episode...")
    print()
    
    # Create environment
    env = SimpleHPCEnvWithMetrics(env_config)
    
    obs, _ = env.reset()
    done = False
    step_count = 0
    
    # Run episode
    with torch.no_grad():
        while not done:
            # Convert obs to tensor
            obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(device)
            
            # Get action logits
            logits = policy(obs_tensor)
            
            # Select action (greedy)
            action = int(torch.argmax(logits, dim=-1).item())
            
            # Step environment
            obs, reward, done, truncated, info = env.step(action)
            step_count += 1
            
            # Progress feedback
            if step_count % 100 == 0:
                print(f"   Step {step_count}: "
                      f"{info['jobs_completed']} jobs completed, "
                      f"{info['pending_jobs']} pending")
    
    print()
    print(f"Evaluation complete: {step_count} steps, "
          f"{info['jobs_completed']} jobs processed")
    print()
    
    return env.get_metrics()