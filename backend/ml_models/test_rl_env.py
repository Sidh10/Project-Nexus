import os
import sys
import torch
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rl_env import RerouteEnv
from gnn_model import RipplePredictor
from train_gnn import load_dataset

def main():
    print("="*50)
    print("TESTING RL ENVIRONMENT")
    print("="*50)
    
    # 1. Load Dummy GNN Model
    print("1. Initializing GNN Backbone...")
    gnn_model = RipplePredictor(node_feature_dim=10, edge_feature_dim=4, hidden_dim=64, num_heads=4, num_layers=3)
    
    # Try to load best_model if exists
    ckpt_path = os.path.join(os.path.dirname(__file__), "..", "..", "checkpoints", "best_model.pt")
    if os.path.exists(ckpt_path):
        gnn_model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location="cpu"))
        print(f"   -> Loaded trained weights from {ckpt_path}")
    gnn_model.eval()
    
    # 2. Load Dataset
    print("2. Loading Snapshots...")
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    try:
        splits = load_dataset(data_dir)
        snapshots = splits["train"]
        print(f"   -> Loaded {len(snapshots)} snapshots.")
    except Exception as e:
        print(f"   -> Error loading dataset: {e}. Cannot run test without data.")
        return

    # 3. Init Env
    print("3. Initializing RerouteEnv...")
    env_config = {
        "gnn_model": gnn_model,
        "snapshots": snapshots,
        "risk_threshold": 0.0, # Lower to ensure we get agents in the mock
        "weights": [0.5, 0.2, 0.1, 0.2]
    }
    
    env = RerouteEnv(env_config)
    
    # 4. Test Episode
    print("\n--- Running Random Policy Episode ---")
    obs, info = env.reset()
    
    print(f"Initial Observation keys (active agents): {list(obs.keys())}")
    if obs:
        sample_agent = list(obs.keys())[0]
        print(f"Sample Observation Shape: {obs[sample_agent].shape}")
        
    step_count = 0
    total_rewards = 0.0
    
    while True:
        # Random Action for each active agent
        actions = {}
        for agent_id in env.active_agents:
            actions[agent_id] = env.action_space.sample()
            
        next_obs, rewards, terminated, truncated, infos = env.step(actions)
        
        # Accumulate rewards
        step_reward = sum(rewards.values())
        total_rewards += step_reward
        
        if step_count == 0 and actions:
            sample_agent = list(actions.keys())[0]
            print(f"Step {step_count}: Agent {sample_agent} took action {actions[sample_agent]}")
            print(f"Step {step_count}: Agent {sample_agent} received reward {rewards[sample_agent]:.4f}")
            
        step_count += 1
        
        if terminated.get("__all__", False) or truncated.get("__all__", False):
            break
            
    print(f"\nEpisode finished after {step_count} steps.")
    print(f"Total Cumulative Reward across all agents: {total_rewards:.2f}")
    print("Environment test passed successfully!")

if __name__ == "__main__":
    main()
