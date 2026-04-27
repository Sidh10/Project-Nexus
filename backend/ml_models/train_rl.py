import os
import argparse
import logging
import torch

# Setup basic logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

try:
    import ray
    from ray import tune
    from ray.rllib.algorithms.ppo import PPOConfig
    RAY_AVAILABLE = True
except ImportError:
    logger.warning("Ray RLlib is not installed. Training script will not run fully.")
    RAY_AVAILABLE = False

from rl_env import RerouteEnv
from gnn_model import RipplePredictor
from train_gnn import load_dataset

def main(args):
    logger.info("Initializing RL Environment and GNN backbone...")
    
    # 1. Load Pretrained GNN Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gnn_model = RipplePredictor(node_feature_dim=10, edge_feature_dim=4, hidden_dim=64, num_heads=4, num_layers=3)
    
    if os.path.exists(args.gnn_checkpoint):
        try:
            gnn_model.load_state_dict(torch.load(args.gnn_checkpoint, map_location=device, weights_only=True))
            logger.info(f"Loaded GNN checkpoint from {args.gnn_checkpoint}")
        except Exception as e:
            logger.error(f"Failed to load GNN checkpoint: {e}")
    else:
        logger.warning(f"GNN checkpoint not found at {args.gnn_checkpoint}. Using untrained model.")
        
    gnn_model.eval()
    
    # 2. Load Validation Snapshots for Training the RL Agent
    splits = load_dataset(args.data_dir)
    train_snapshots = splits["train"]
    logger.info(f"Loaded {len(train_snapshots)} snapshots for RL environment.")
    
    # 3. Setup Ray RLlib
    if not RAY_AVAILABLE:
        logger.error("Cannot proceed with PPO training without ray[rllib]. Please install it.")
        return
        
    ray.init(ignore_reinit_error=True)
    
    env_config = {
        "gnn_model": gnn_model,
        "snapshots": train_snapshots,
        "risk_threshold": 0.7,
        "weights": [0.5, 0.2, 0.1, 0.2]
    }
    
    # RLlib configuration
    config = (
        PPOConfig()
        .environment(env=RerouteEnv, env_config=env_config)
        .framework("torch")
        .multi_agent(
            policies={"shared_policy"},
            policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
        )
        .training(
            gamma=0.99,
            lr=args.lr,
            train_batch_size=args.train_batch_size,
            sgd_minibatch_size=args.sgd_minibatch_size,
            model={"use_lstm": False} # Feed-forward policy
        )
        .env_runners(num_env_runners=args.num_workers) # Replaces deprecated rollouts(num_rollout_workers=...)
    )
    
    logger.info("Starting Ray Tune PPO training...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    tune.run(
        "PPO",
        config=config.to_dict(),
        stop={"training_iteration": args.iterations},
        checkpoint_freq=5,
        local_dir=args.output_dir,
        name="ppo_reroute"
    )
    
    logger.info(f"Training completed. Checkpoints saved to {args.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL Rerouting Agent")
    parser.add_argument("--gnn_checkpoint", type=str, default="./checkpoints/best_model.pt", help="Path to trained GNN")
    parser.add_argument("--data_dir", type=str, default="./data", help="Path to PyG dataset splits")
    parser.add_argument("--output_dir", type=str, default="./rl_checkpoints", help="Output directory for RL policy")
    parser.add_argument("--iterations", type=int, default=100, help="Number of training iterations")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of Ray workers")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--train_batch_size", type=int, default=4000)
    parser.add_argument("--sgd_minibatch_size", type=int, default=128)
    
    args = parser.parse_args()
    main(args)
