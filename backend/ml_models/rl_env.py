import numpy as np
import torch
import logging

try:
    import gymnasium as gym
    from gymnasium.spaces import Discrete, Box
except ImportError:
    import gym
    from gym.spaces import Discrete, Box

try:
    from ray.rllib.env.multi_agent_env import MultiAgentEnv
except ImportError:
    # Fallback mock for testing if ray is not installed (e.g., Python 3.13 on Windows)
    logging.warning("ray.rllib not found. Using gym.Env fallback for MultiAgentEnv.")
    class MultiAgentEnv(gym.Env):
        pass

class RerouteEnv(MultiAgentEnv):
    """
    Multi-agent environment for supply chain rerouting.
    Agents are shipments whose GNN risk score > threshold.
    """
    def __init__(self, config):
        super().__init__()
        self.digital_twin = config.get("digital_twin")
        self.gnn_model = config.get("gnn_model")
        self.snapshots = config.get("snapshots", [])
        self.risk_threshold = config.get("risk_threshold", 0.7)
        self.weights = config.get("weights", [0.5, 0.2, 0.1, 0.2])
        
        # Action space: select one of 5 alternative outgoing legs
        self.action_space = Discrete(5)
        
        # Observation space: Node embedding (64) + Dest embedding (64) + Risk (1) + Edge Features (5x4) = 149
        self.observation_space = Box(low=-100.0, high=100.0, shape=(149,), dtype=np.float32)
        
        self.current_step = 0
        self.active_agents = set()
        
    def reset(self, *, seed=None, options=None):
        """Initializes a simulation episode to a fresh historical snapshot."""
        if hasattr(super(), "reset") and "seed" in super().reset.__code__.co_varnames:
            super().reset(seed=seed)
            
        self.current_step = 0
        self.active_agents = set()
        return self._get_current_obs(), {}

    def _get_current_obs(self):
        obs_dict = {}
        if not self.snapshots or self.current_step >= len(self.snapshots):
            return obs_dict
            
        data = self.snapshots[self.current_step]
        
        if self.gnn_model is None:
            return obs_dict
            
        with torch.no_grad():
            risk_logits, _ = self.gnn_model(data)
            risks = torch.sigmoid(risk_logits).squeeze(-1)
            
            # Extract feature embeddings correctly mimicking RipplePredictor's forward pass
            x = data.x
            edge_emb = self.gnn_model.edge_encoder(data.edge_attr)
            
            # Layer 1
            x_res = self.gnn_model.residual_proj(x)
            x = self.gnn_model.convs[0](x, data.edge_index, edge_attr=edge_emb)
            x = self.gnn_model.batch_norms[0](x)
            x = self.gnn_model.activation(x)
            x = x + x_res
            
            # We take the first 64 dims of the 256-dim concatenated multi-head output
            # to match our configured 149-dim Box space
            embeddings = x[:, :64] # Shape: [N, 64]
            
        # For our mock environment, shipments are masked nodes
        active_indices = torch.nonzero(data.label_mask).squeeze(-1)
        if active_indices.dim() == 0:
            active_indices = active_indices.unsqueeze(0)
            
        for i, idx in enumerate(active_indices):
            risk = risks[i].item()
            if risk >= self.risk_threshold:
                agent_id = f"shipment_{idx.item()}"
                self.active_agents.add(agent_id)
                
                # Mock extracting actual embeddings and features
                # Real implementation would query `data.edge_index` to find exact connected nodes
                emb = embeddings[idx].numpy()
                dest_emb = embeddings[idx].numpy() # Simplified
                leg_feats = np.zeros(20, dtype=np.float32) # Simplified 5 legs x 4 features
                
                obs = np.concatenate([emb, dest_emb, [risk], leg_feats]).astype(np.float32)
                
                # Pad or truncate to ensure strict 149-dim compliance
                if len(obs) < 149:
                    obs = np.pad(obs, (0, 149 - len(obs)))
                else:
                    obs = obs[:149]
                    
                obs_dict[agent_id] = obs
                
        return obs_dict

    def step(self, action_dict):
        """
        Applies routing actions, advances time, computes rewards.
        """
        rewards = {}
        
        # 1. Compute rewards for the actions taken by agents
        for agent_id, action in action_dict.items():
            # In a full simulation, we'd alter `digital_twin` state and calculate exact metrics
            # Here we simulate the effect probabilistically based on action choice
            delay = np.random.uniform(0, 10) if action == 0 else np.random.uniform(10, 30)
            fuel = np.random.uniform(5, 15)
            co2 = fuel * 0.8
            risk_of_chosen = np.random.uniform(0.1, 0.5)
            
            w1, w2, w3, w4 = self.weights
            reward = -(w1 * delay) - (w2 * fuel) - (w3 * co2) - (w4 * risk_of_chosen)
            rewards[agent_id] = reward
            
        # 2. Advance simulation clock (move to next snapshot)
        self.current_step += 1
        
        done = self.current_step >= len(self.snapshots) - 1
        terminated = {"__all__": done}
        truncated = {"__all__": False}
        
        # 3. Compute new observations
        obs_dict = self._get_current_obs() if not done else {}
        infos = {}
        
        # Handle exiting agents: RLlib requires terminating agents that disappear
        for agent_id in list(self.active_agents):
            if agent_id not in obs_dict and not done:
                terminated[agent_id] = True
                obs_dict[agent_id] = np.zeros(149, dtype=np.float32)
            infos[agent_id] = {}
            
        self.active_agents = set(obs_dict.keys())
        
        return obs_dict, rewards, terminated, truncated, infos
