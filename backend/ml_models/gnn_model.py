"""
RipplePredictor — Graph Attention Network for Disruption Propagation

A 3-layer GATv2 model that predicts per-shipment risk scores (delay >30 min)
and expected delay deltas from supply chain graph snapshots.

See gnn_design.md for the full architecture design document.

Dependencies: torch, torch-geometric (GATv2Conv)
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, BatchNorm


class RipplePredictor(nn.Module):
    """
    Multi-task Graph Attention Network for supply chain disruption prediction.

    Architecture:
        Edge Encoder (Linear 4→H) → 3× GATv2Conv (with residuals) → Dual MLP heads

    Outputs (for label_mask-selected nodes only):
        - risk_logits: [M, 1] — raw logits for P(delay > 30 min)
        - delay_delta: [M, 1] — predicted additional delay in minutes
    """

    def __init__(
        self,
        node_feature_dim: int = 10,
        edge_feature_dim: int = 4,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.2,
        mlp_hidden: int = 32,
    ):
        """
        Initialize the RipplePredictor.

        Args:
            node_feature_dim: Dimensionality of input node features (default 10).
            edge_feature_dim: Dimensionality of input edge features (default 4).
            hidden_dim: Hidden dimension per attention head (default 64).
            num_heads: Number of attention heads (default 4).
            num_layers: Number of GATv2Conv layers (default 3).
            dropout: Dropout rate between GNN layers (default 0.2).
            mlp_hidden: Hidden dimension for readout MLP heads (default 32).
        """
        super().__init__()

        self.num_layers = num_layers
        self.dropout = dropout
        concat_dim = hidden_dim * num_heads  # 64 × 4 = 256

        # --- Edge Feature Encoder ---
        # Transforms raw 4-dim edge attributes into hidden_dim for GATv2Conv's edge_dim
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_feature_dim, hidden_dim),
            nn.ReLU(),
        )

        # --- GATv2Conv Layers ---
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        # Layer 1: node_feature_dim → hidden_dim × num_heads
        self.convs.append(
            GATv2Conv(
                in_channels=node_feature_dim,
                out_channels=hidden_dim,
                heads=num_heads,
                edge_dim=hidden_dim,  # Encoded edge features
                dropout=dropout,
                concat=True,  # Output is hidden_dim × num_heads
            )
        )
        self.batch_norms.append(BatchNorm(concat_dim))

        # Layers 2..N: concat_dim → hidden_dim × num_heads (with residual)
        for _ in range(1, num_layers):
            self.convs.append(
                GATv2Conv(
                    in_channels=concat_dim,
                    out_channels=hidden_dim,
                    heads=num_heads,
                    edge_dim=hidden_dim,
                    dropout=dropout,
                    concat=True,
                )
            )
            self.batch_norms.append(BatchNorm(concat_dim))

        # --- Residual projection for Layer 1 (input dim ≠ output dim) ---
        self.residual_proj = nn.Linear(node_feature_dim, concat_dim)

        # --- Classification Head (binary: delayed or not) ---
        self.cls_head = nn.Sequential(
            nn.Linear(concat_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden, 1),
        )

        # --- Regression Head (delay in minutes) ---
        self.reg_head = nn.Sequential(
            nn.Linear(concat_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden, 1),
        )

        self.activation = nn.ELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, data):
        """
        Forward pass through the GNN and readout heads.

        Args:
            data: torch_geometric.data.Data with x, edge_index, edge_attr, label_mask.

        Returns:
            risk_logits: [M, 1] — raw logits (apply sigmoid externally for probabilities).
            delay_delta: [M, 1] — predicted delay in minutes.
            Where M = number of True values in data.label_mask.
        """
        x = data.x                    # [N, 10]
        edge_index = data.edge_index  # [2, E]
        edge_attr = data.edge_attr    # [E, 4]
        mask = data.label_mask         # [N]

        # Encode edge features: [E, 4] → [E, hidden_dim]
        edge_emb = self.edge_encoder(edge_attr)

        # --- GATv2Conv Layer 1 (no residual — dimension changes) ---
        x_res = self.residual_proj(x)  # [N, 10] → [N, 256]
        x = self.convs[0](x, edge_index, edge_attr=edge_emb)
        x = self.batch_norms[0](x)
        x = self.activation(x)
        x = self.drop(x)
        x = x + x_res  # Residual

        # --- GATv2Conv Layers 2..N (with residual — same dimensions) ---
        for i in range(1, self.num_layers):
            x_res = x
            x = self.convs[i](x, edge_index, edge_attr=edge_emb)
            x = self.batch_norms[i](x)
            x = self.activation(x)
            if i < self.num_layers - 1:
                x = self.drop(x)
            x = x + x_res  # Residual

        # --- Select active shipment nodes ---
        # mask shape: [N], boolean
        x_masked = x[mask]  # [M, 256]

        # --- Dual readout heads ---
        risk_logits = self.cls_head(x_masked)   # [M, 1]
        delay_delta = self.reg_head(x_masked)   # [M, 1]

        return risk_logits, delay_delta

    @staticmethod
    def get_active_node_mask(data):
        """
        Extract the label_mask from a Data object indicating active shipment nodes.

        Args:
            data: torch_geometric.data.Data object.

        Returns:
            torch.BoolTensor of shape [N].
        """
        return data.label_mask


class RippleLoss(nn.Module):
    """
    Combined multi-task loss for RipplePredictor.

    L = λ₁ · BCEWithLogits(risk, is_delayed) + λ₂ · MSE(delay_pred, delay_actual)
    """

    def __init__(self, cls_weight: float = 0.7, reg_weight: float = 0.3, pos_weight=None):
        """
        Args:
            cls_weight: Weight for classification loss (λ₁).
            reg_weight: Weight for regression loss (λ₂).
            pos_weight: Positive class weight for BCEWithLogitsLoss (scalar tensor).
        """
        super().__init__()
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.mse = nn.MSELoss()

    def forward(self, risk_logits, delay_pred, y_masked):
        """
        Compute the combined loss.

        Args:
            risk_logits: [M, 1] from model.
            delay_pred: [M, 1] from model.
            y_masked: [M, 2] ground truth ([:, 0]=binary, [:, 1]=delay_minutes).

        Returns:
            total_loss, cls_loss, reg_loss (for logging).
        """
        cls_loss = self.bce(risk_logits.squeeze(-1), y_masked[:, 0])
        reg_loss = self.mse(delay_pred.squeeze(-1), y_masked[:, 1])
        total = self.cls_weight * cls_loss + self.reg_weight * reg_loss
        return total, cls_loss, reg_loss


# ---------------------------------------------------------------------------
# Smoke Test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from torch_geometric.data import Data

    # Create a synthetic graph: 6 nodes, 8 edges
    N, E = 6, 8
    data = Data(
        x=torch.randn(N, 10),
        edge_index=torch.randint(0, N, (2, E)),
        edge_attr=torch.randn(E, 4),
        label_mask=torch.tensor([False, True, False, True, False, True]),
        y=torch.randn(N, 2),
    )

    model = RipplePredictor()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    risk, delay = model(data)
    print(f"Risk logits shape: {risk.shape}")   # Expected: [3, 1]
    print(f"Delay delta shape: {delay.shape}")  # Expected: [3, 1]

    # Test loss
    mask = data.label_mask
    criterion = RippleLoss(pos_weight=torch.tensor([3.0]))
    total, cls, reg = criterion(risk, delay, data.y[mask])
    print(f"Loss — total: {total:.4f}, cls: {cls:.4f}, reg: {reg:.4f}")
