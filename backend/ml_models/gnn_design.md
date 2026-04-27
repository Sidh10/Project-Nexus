# GNN Model Design — RipplePredictor (GAT)

> **Goal**: A Graph Attention Network that consumes temporal graph snapshots from the data prep pipeline and predicts disruption propagation — per-node risk scores and expected delay deltas.

> **Dependencies**: `torch`, `torch-geometric` (GATv2Conv), `numpy`, `scikit-learn`, `tensorboard`

---

## 1. Input / Output Specification

### Input: PyTorch Geometric `Data` Object

| Field | Shape | Dtype | Source |
|---|---|---|---|
| `x` | `[N, 10]` | float32 | Node features (facility or leg, 10-dim vectors from `data_prep.py`) |
| `edge_index` | `[2, E]` | int64 | COO adjacency: `Facility→Leg` and `Leg→Facility` edges |
| `edge_attr` | `[E, 4]` | float32 | `[distance_km, traffic_delay_hrs, weather_severity, rel_type]` |
| `label_mask` | `[N]` | bool | `True` for nodes that are active shipment destinations |
| `batch` | `[N]` | int64 | Graph membership index (auto-added by PyG DataLoader) |

### Output (per masked node)

| Field | Shape | Dtype | Description |
|---|---|---|---|
| `risk_score` | `[M, 1]` | float32 | Probability of delay >30 min (sigmoid output), M = masked node count |
| `delay_delta` | `[M, 1]` | float32 | Expected additional delay in minutes (linear output) |

---

## 2. Model Architecture

### 2.1 Why GATv2Conv

Standard `GATConv` computes attention as `a^T [Wh_i || Wh_j]` — a **static** ranking that cannot distinguish certain neighbor configurations. `GATv2Conv` uses `a^T LeakyReLU(W [h_i || h_j])`, enabling **dynamic** attention, and natively accepts `edge_attr` as an additive bias in the attention mechanism.

### 2.2 Hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| GNN layers | 3 | Captures 3-hop disruption propagation (Facility→Leg→Facility→Leg) |
| Hidden dim | 64 | Balance between expressiveness and memory on mid-size graphs |
| Attention heads | 4 | Multi-head attention captures diverse edge importance patterns |
| Edge feature dim | 4 | From data prep pipeline |
| Dropout | 0.2 | Regularization between GNN layers |
| MLP hidden | 32 | Readout head — small since node embeddings are already rich |

### 2.3 Forward Pass (ASCII Diagram)

```
Input Data
    │
    ▼
┌─────────────────────────────────────────────┐
│  Edge Feature Encoder                       │
│  Linear(4 → 64) + ReLU                     │
│  Transforms edge_attr for attention bias    │
└──────────────────┬──────────────────────────┘
                   │ edge_embeddings [E, 64]
                   ▼
┌─────────────────────────────────────────────┐
│  GATv2Conv Layer 1                          │
│  in=10, out=64, heads=4, edge_dim=64       │
│  Output: [N, 64×4=256] → concat heads      │
│  + BatchNorm + ELU + Dropout(0.2)          │
└──────────────────┬──────────────────────────┘
                   │ [N, 256]
                   ▼
┌─────────────────────────────────────────────┐
│  GATv2Conv Layer 2                          │
│  in=256, out=64, heads=4, edge_dim=64      │
│  Output: [N, 256]                           │
│  + BatchNorm + ELU + Dropout(0.2)          │
│  + Residual connection (project if needed)  │
└──────────────────┬──────────────────────────┘
                   │ [N, 256]
                   ▼
┌─────────────────────────────────────────────┐
│  GATv2Conv Layer 3                          │
│  in=256, out=64, heads=4, edge_dim=64      │
│  Output: [N, 256]                           │
│  + BatchNorm + ELU                         │
│  + Residual connection                     │
└──────────────────┬──────────────────────────┘
                   │ [N, 256]
                   ▼
┌─────────────────────────────────────────────┐
│  Mask: Select active shipment nodes         │
│  node_embeddings[label_mask]                │
│  → [M, 256]  (M = active shipment count)   │
└──────────────────┬──────────────────────────┘
                   │ [M, 256]
                   ▼
┌─────────────────────────────────────────────┐
│  Classification Head (MLP)                  │
│  Linear(256 → 32) + ReLU + Dropout(0.1)   │
│  Linear(32 → 1)                            │
│  → risk_logits [M, 1]                      │
│  (sigmoid applied in loss, not forward)     │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│  Regression Head (MLP)                      │
│  Linear(256 → 32) + ReLU + Dropout(0.1)   │
│  Linear(32 → 1)                            │
│  → delay_delta [M, 1]                      │
│  (raw minutes, no activation)               │
└─────────────────────────────────────────────┘
```

### 2.4 Key Design Decisions

1. **No global pooling**: We need per-node predictions, not graph-level. The `label_mask` selects which nodes get predictions.
2. **Residual connections**: Layers 2 and 3 add residual shortcuts to stabilize gradient flow in deeper GNNs.
3. **Dual heads**: Classification and regression share the GNN backbone but have separate MLP heads — this multi-task setup acts as a regularizer.
4. **Edge features as attention bias**: `GATv2Conv(edge_dim=64)` adds edge embeddings into the attention coefficient computation, letting the model weigh traffic-delayed or weather-impacted edges differently.

---

## 3. Training Details

### 3.1 Loss Function

Combined multi-task loss:

```
L = λ₁ · BCE(risk_logits, is_delayed) + λ₂ · MSE(delay_delta, actual_delay)
```

| Parameter | Value | Notes |
|---|---|---|
| λ₁ (classification weight) | 0.7 | Primary task — binary delay prediction |
| λ₂ (regression weight) | 0.3 | Secondary — delay magnitude |
| Classification loss | `BCEWithLogitsLoss(pos_weight=w)` | `w = N_neg / N_pos` from training set |
| Regression loss | `MSELoss` | Applied only to masked nodes |

### 3.2 Optimizer

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-5 |
| LR scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |

### 3.3 Training Loop

| Parameter | Value |
|---|---|
| Batch size | 32 (graphs per batch via PyG DataLoader) |
| Max epochs | 100 |
| Early stopping | Patience 10 on validation loss |
| Gradient clipping | max_norm=1.0 |

### 3.4 Data Split (Temporal)

```
[──────── Train 70% ────────|── Val 15% ──|── Test 15% ──]
t_min                                                  t_max
```

No shuffling. Each split is a contiguous temporal block.

### 3.5 Class Imbalance

Primary: class-weighted BCE. Fallback: Focal Loss.

```python
pos_count = sum(d.y[d.label_mask, 0].sum().item() for d in train_set)
total = sum(d.label_mask.sum().item() for d in train_set)
pos_weight = torch.tensor([(total - pos_count) / max(pos_count, 1)])
criterion_cls = BCEWithLogitsLoss(pos_weight=pos_weight)
```

---

## 4. Evaluation Metrics

### Classification (on test set)

| Metric | Target | Notes |
|---|---|---|
| ROC-AUC | > 0.85 | Primary ranking metric |
| F1 Score | > 0.70 | Harmonic mean of precision/recall |
| Precision | > 0.65 | Avoid false alarms to dispatchers |
| Recall | > 0.80 | Catch most actual delays |
| Accuracy | Reported | Less useful due to class imbalance |

### Regression (on test set)

| Metric | Target | Notes |
|---|---|---|
| MAE | < 15 min | Average absolute error on delay prediction |
| RMSE | < 25 min | Penalizes large errors |
| Within-±15min accuracy | > 70% | Business metric: % predictions within 15 min of actual |

### Evaluation Code Pattern

```python
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels, all_delays_pred, all_delays_true = [], [], [], []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            risk_logits, delay_delta = model(data)
            mask = data.label_mask
            all_preds.append(torch.sigmoid(risk_logits).cpu())
            all_labels.append(data.y[mask, 0].cpu())
            all_delays_pred.append(delay_delta.cpu())
            all_delays_true.append(data.y[mask, 1].cpu())
    # Concatenate and compute metrics...
```

---

## 5. Inference & Deployment

### 5.1 Export Format

**TorchScript** via `torch.jit.script` or `torch.jit.trace`:
```python
scripted = torch.jit.script(model)
scripted.save("ripple_predictor_v1.pt")
```

Note: PyG's `MessagePassing` layers require `torch.jit.trace` with a sample input rather than `torch.jit.script`.

### 5.2 Vertex AI Deployment

```
┌──────────────┐     ┌──────────────┐     ┌──────────────────┐
│  Pub/Sub      │────▶│  Data Prep   │────▶│  Vertex AI       │
│  Events       │     │  Pipeline    │     │  Prediction      │
│               │     │  (snapshot)  │     │  Endpoint        │
└──────────────┘     └──────────────┘     └────────┬─────────┘
                                                    │
                                          ┌────────▼─────────┐
                                          │  Flask API        │
                                          │  /predict         │
                                          │  Returns:         │
                                          │  - risk_scores    │
                                          │  - delay_deltas   │
                                          └──────────────────┘
```

**Steps**:
1. Upload TorchScript model to GCS.
2. Create Vertex AI Model resource with custom PyTorch serving container.
3. Deploy to endpoint with autoscaling (min 1, max 4 replicas).
4. Flask API calls endpoint with serialized PyG Data.

### 5.3 Real-time Inference Path

```python
# In Flask API handler:
snapshot = dtm.get_current_snapshot()           # From DigitalTwinManager
pyg_data = data_prep.snapshot_to_pyg_data(snapshot)
risk_scores, delay_deltas = model(pyg_data)     # Local or Vertex AI call
```

---

## 6. Implementation Skeleton

### 6.1 Model Class: `RipplePredictor`

See `gnn_model.py` — full PyTorch module with:
- `__init__`: edge encoder, 3× GATv2Conv layers, batch norms, dual MLP heads
- `forward(data)`: returns `(risk_logits, delay_delta)` for masked nodes
- `get_active_node_mask(data)`: extracts label_mask from Data object

### 6.2 Training Script: `train_gnn.py`

See `train_gnn.py` — complete training loop with:
- Temporal dataset splitting
- Multi-task loss computation
- TensorBoard logging
- Early stopping and LR scheduling
- Model checkpointing (best val loss)
- Final test set evaluation with all metrics

---

## Appendix: Model Size Estimate

| Component | Parameters |
|---|---|
| Edge encoder | 4 × 64 + 64 = 320 |
| GATv2Conv L1 | (10 + 64) × 64 × 4 + biases ≈ 19K |
| GATv2Conv L2 | (256 + 64) × 64 × 4 ≈ 82K |
| GATv2Conv L3 | (256 + 64) × 64 × 4 ≈ 82K |
| BatchNorms | 3 × 256 × 2 = 1.5K |
| MLP cls head | 256 × 32 + 32 × 1 ≈ 8.2K |
| MLP reg head | 256 × 32 + 32 × 1 ≈ 8.2K |
| **Total** | **~201K parameters** |

Lightweight model suitable for real-time inference (~1ms per graph on GPU).
