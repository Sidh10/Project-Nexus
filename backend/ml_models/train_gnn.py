"""
Training Script for RipplePredictor GNN

Loads a prepared PyG dataset, trains the GATv2 model with multi-task loss,
logs metrics to TensorBoard, and saves the best checkpoint.

See gnn_design.md for architecture and training details.

Usage:
    python train_gnn.py --data_dir ./dataset --epochs 100 --batch_size 32
"""

import os
import argparse
import logging
from datetime import datetime

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader

from gnn_model import RipplePredictor, RippleLoss

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ---------------------------------------------------------------------------
# Dataset Helpers
# ---------------------------------------------------------------------------

def load_dataset(data_dir: str) -> dict:
    """Load train/val/test splits if they exist as lists of Data objects, else load individual .pt files."""
    splits = {"train": [], "val": [], "test": []}
    
    # Check if pre-split files exist
    if os.path.exists(os.path.join(data_dir, "train.pt")):
        splits["train"] = torch.load(os.path.join(data_dir, "train.pt"), weights_only=False)
        splits["val"] = torch.load(os.path.join(data_dir, "val.pt"), weights_only=False) if os.path.exists(os.path.join(data_dir, "val.pt")) else []
        splits["test"] = torch.load(os.path.join(data_dir, "test.pt"), weights_only=False) if os.path.exists(os.path.join(data_dir, "test.pt")) else []
        logger.info(f"Loaded pre-split dataset from {data_dir}.")
        return splits
        
    # Check if pre-split directories exist
    if os.path.isdir(os.path.join(data_dir, "train")):
        for split_name in splits:
            split_dir = os.path.join(data_dir, split_name)
            if os.path.exists(split_dir):
                files = sorted(f for f in os.listdir(split_dir) if f.endswith(".pt"))
                splits[split_name] = [torch.load(os.path.join(split_dir, f), weights_only=False) for f in files]
        logger.info(f"Loaded split directories from {data_dir}.")
        return splits
        
    # Fallback to single directory of files
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".pt"))
    dataset = [torch.load(os.path.join(data_dir, f), weights_only=False) for f in files]
    logger.info(f"Loaded {len(dataset)} snapshots from {data_dir}. Temporal split required.")
    
    # Do temporal split
    splits["train"], splits["val"], splits["test"] = temporal_split(dataset)
    return splits


def temporal_split(dataset: list, train_ratio=0.70, val_ratio=0.15):
    """
    Split dataset into train/val/test by temporal order (no shuffling).

    Args:
        dataset: List of Data objects ordered by time.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.

    Returns:
        (train_set, val_set, test_set)
    """
    n = len(dataset)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return dataset[:train_end], dataset[train_end:val_end], dataset[val_end:]


def compute_pos_weight(dataset: list) -> torch.Tensor:
    """
    Compute positive class weight for BCEWithLogitsLoss from training set.

    Returns:
        Scalar tensor: N_negative / N_positive.
    """
    pos, total = 0, 0
    for data in dataset:
        mask = data.label_mask
        labels = data.y[mask, 0]
        pos += labels.sum().item()
        total += labels.numel()
    neg = total - pos
    weight = neg / max(pos, 1)
    logger.info(f"Class balance — positive: {pos:.0f}, negative: {neg:.0f}, pos_weight: {weight:.2f}")
    return torch.tensor([weight])


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch, return average losses."""
    model.train()
    total_loss, total_cls, total_reg, n_batches = 0, 0, 0, 0

    for data in loader:
        data = data.to(device)
        mask = data.label_mask

        # Skip batches with no active shipments
        if mask.sum() == 0:
            continue

        optimizer.zero_grad()
        risk_logits, delay_delta = model(data)
        y_masked = data.y[mask]

        loss, cls_loss, reg_loss = criterion(risk_logits, delay_delta, y_masked)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        total_cls += cls_loss.item()
        total_reg += reg_loss.item()
        n_batches += 1

    n = max(n_batches, 1)
    return total_loss / n, total_cls / n, total_reg / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate on a dataset, return average losses and collected predictions."""
    model.eval()
    total_loss, total_cls, total_reg, n_batches = 0, 0, 0, 0
    all_preds, all_labels, all_delay_pred, all_delay_true = [], [], [], []

    for data in loader:
        data = data.to(device)
        mask = data.label_mask

        if mask.sum() == 0:
            continue

        risk_logits, delay_delta = model(data)
        y_masked = data.y[mask]

        loss, cls_loss, reg_loss = criterion(risk_logits, delay_delta, y_masked)
        total_loss += loss.item()
        total_cls += cls_loss.item()
        total_reg += reg_loss.item()
        n_batches += 1

        all_preds.append(torch.sigmoid(risk_logits).cpu())
        all_labels.append(y_masked[:, 0].cpu())
        all_delay_pred.append(delay_delta.cpu())
        all_delay_true.append(y_masked[:, 1].cpu())

    n = max(n_batches, 1)
    avg_losses = (total_loss / n, total_cls / n, total_reg / n)

    if all_preds:
        preds = torch.cat(all_preds).squeeze()
        labels = torch.cat(all_labels)
        d_pred = torch.cat(all_delay_pred).squeeze()
        d_true = torch.cat(all_delay_true)
    else:
        preds = labels = d_pred = d_true = torch.tensor([])

    return avg_losses, preds, labels, d_pred, d_true


def compute_metrics(preds, labels, delay_pred, delay_true):
    """
    Compute classification and regression metrics.

    Returns:
        dict with keys: accuracy, precision, recall, f1, roc_auc, mae, rmse, within_15min
    """
    metrics = {}

    if len(preds) == 0:
        return metrics

    # Classification
    binary_preds = (preds >= 0.5).float()
    metrics["accuracy"] = (binary_preds == labels).float().mean().item()

    # True positives, false positives, false negatives
    tp = ((binary_preds == 1) & (labels == 1)).sum().item()
    fp = ((binary_preds == 1) & (labels == 0)).sum().item()
    fn = ((binary_preds == 0) & (labels == 1)).sum().item()

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    metrics["precision"] = precision
    metrics["recall"] = recall
    metrics["f1"] = f1

    # ROC-AUC (requires sklearn)
    try:
        from sklearn.metrics import roc_auc_score
        if len(labels.unique()) > 1:
            metrics["roc_auc"] = roc_auc_score(labels.numpy(), preds.numpy())
    except ImportError:
        pass

    # Regression
    errors = (delay_pred - delay_true).abs()
    metrics["mae"] = errors.mean().item()
    metrics["rmse"] = (errors ** 2).mean().sqrt().item()
    metrics["within_15min"] = (errors <= 15.0).float().mean().item()

    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # --- Load and split dataset ---
    splits = load_dataset(args.data_dir)
    train_set, val_set, test_set = splits["train"], splits["val"], splits["test"]
    logger.info(f"Split — train: {len(train_set)}, val: {len(val_set)}, test: {len(test_set)}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    # --- Initialize model, loss, optimizer ---
    model = RipplePredictor(
        node_feature_dim=10,
        edge_feature_dim=4,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
    ).to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    pos_weight = compute_pos_weight(train_set).to(device)
    criterion = RippleLoss(cls_weight=0.7, reg_weight=0.3, pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    # --- TensorBoard (optional) ---
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        log_dir = os.path.join(args.output_dir, "runs", datetime.now().strftime("%Y%m%d_%H%M%S"))
        writer = SummaryWriter(log_dir)
        logger.info(f"TensorBoard logging to {log_dir}")
    except ImportError:
        logger.warning("TensorBoard not available. Skipping logging.")

    # --- Training loop ---
    best_val_loss = float("inf")
    patience_counter = 0
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_cls, train_reg = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_losses, val_preds, val_labels, val_dp, val_dt = evaluate(
            model, val_loader, criterion, device
        )
        val_loss, val_cls, val_reg = val_losses
        val_metrics = compute_metrics(val_preds, val_labels, val_dp, val_dt)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # Log
        logger.info(
            f"Epoch {epoch:03d} | "
            f"Train Loss: {train_loss:.4f} (cls={train_cls:.4f}, reg={train_reg:.4f}) | "
            f"Val Loss: {val_loss:.4f} | "
            f"F1: {val_metrics.get('f1', 0):.3f} | "
            f"MAE: {val_metrics.get('mae', 0):.1f}min | "
            f"LR: {current_lr:.2e}"
        )

        if writer:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Loss/train_cls", train_cls, epoch)
            writer.add_scalar("Loss/train_reg", train_reg, epoch)
            for k, v in val_metrics.items():
                writer.add_scalar(f"Val/{k}", v, epoch)
            writer.add_scalar("LR", current_lr, epoch)

        # Early stopping + checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            ckpt_path = os.path.join(args.output_dir, "best_model.pt")
            torch.save(model.state_dict(), ckpt_path)
            logger.info(f"  ✓ New best model saved (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info(f"Early stopping at epoch {epoch} (patience={args.patience})")
                break

    # --- Final test evaluation ---
    logger.info("Loading best model for test evaluation...")
    model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_model.pt")))
    test_losses, test_preds, test_labels, test_dp, test_dt = evaluate(
        model, test_loader, criterion, device
    )
    test_metrics = compute_metrics(test_preds, test_labels, test_dp, test_dt)

    logger.info("=" * 60)
    logger.info("TEST RESULTS")
    logger.info("=" * 60)
    logger.info(f"  Loss:       {test_losses[0]:.4f}")
    for k, v in test_metrics.items():
        logger.info(f"  {k:15s}: {v:.4f}")

    # Save TorchScript model for deployment
    try:
        from torch_geometric.data import Data
        sample = Data(
            x=torch.randn(6, 10),
            edge_index=torch.randint(0, 6, (2, 8)),
            edge_attr=torch.randn(8, 4),
            label_mask=torch.tensor([False, True, False, True, False, True]),
        )
        model.eval()
        scripted = torch.jit.trace(model, (sample,))
        script_path = os.path.join(args.output_dir, "ripple_predictor_v1.pt")
        scripted.save(script_path)
        logger.info(f"TorchScript model saved to {script_path}")
    except Exception as e:
        logger.warning(f"TorchScript export failed (expected with PyG): {e}")
        # Fallback: save state_dict only
        logger.info("Saved state_dict as best_model.pt instead.")

    if writer:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RipplePredictor GNN")
    parser.add_argument("--data_dir", type=str, default="./dataset", help="Path to PyG dataset directory")
    parser.add_argument("--output_dir", type=str, default="./checkpoints", help="Output directory for models and logs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default="", help="Device to use (e.g. cuda, cpu)")
    args = parser.parse_args()
    main(args)
