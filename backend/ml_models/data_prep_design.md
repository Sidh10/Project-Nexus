# GNN Data Preparation Pipeline — Design Document

> **Goal**: Transform raw supply chain event logs into temporal graph snapshots for training a GNN that predicts disruption propagation (shipments delayed >30 min).

> **Dependencies**: `torch`, `torch-geometric`, `networkx`, `numpy`, `scikit-learn`

---

## 1. Input Event Schema

Three event types from `mock_data_generator.py`:

### `shipment_created`
- Fields: `id`, `origin`, `destination`, `start_time`, `planned_route`
- Derived: `planned_duration_hrs`, `planned_arrival_time`, `origin_facility_id`, `destination_facility_id`

### `waypoint_update`
- Fields: `timestamp`, `shipment_id`, `location_lat_lon`, `speed`, `status`
- Derived: `current_delay_min` (actual vs planned progress), `is_delayed` (delay > 30 min)

### `disruption`
- Fields: `type` (weather/traffic/port_congestion), `severity`, `affected_shipments`, `timestamp`
- Derived: `severity_numeric` → `{ low: 0.25, medium: 0.5, high: 0.75, critical: 1.0 }`

---

## 2. Time Window Aggregation

**Sliding window**: `window_size=30min`, `step_size=15min` (50% overlap → 2× augmentation).

Per window `[t_start, t_end]`:
1. **Active shipments**: started before `t_end`, no `arrived` before `t_start`.
2. **Waypoint state**: latest update per shipment with `timestamp ≤ t_end`.
3. **Active disruptions**: disruptions in window; prior ones decay: `severity × 0.5^(windows_elapsed)`.
4. **Facility state**: aggregated from active shipments at each facility.

---

## 3. Graph Snapshot Construction

### 3.1 Nodes
- **Facility nodes** (indices `[0, N_fac)`) — from digital twin `f:{id}` keys.
- **Transport leg nodes** (indices `[N_fac, N_fac + N_leg)`) — from `l:{id}` keys.

### 3.2 Node Features (`x`) — 10-dim per node

**Facility**: `[type_onehot(4), active_shipment_count, cumulative_delay_min, utilization, disruption_severity, lat_norm, lon_norm]`

**Leg**: `[mode_onehot(4), active_shipments, traffic_delay_hrs, weather_severity, distance_km, expected_time_hrs, carbon_intensity]`

### 3.3 Edge Index (`edge_index`) — COO `[2, E]`
Bipartite: `Facility →(origin_of)→ Leg →(delivers_to)→ Facility`

### 3.4 Edge Attributes (`edge_attr`) — 4-dim
`[distance_km, current_traffic_delay_hrs, weather_severity, relationship_type (0=origin, 1=delivers)]`

### 3.5 Labels (`y`) — `[N_nodes, 2]`
- `y[:, 0]`: binary `is_delayed` (delay > 30 min)
- `y[:, 1]`: regression `delay_minutes`
- `label_mask`: boolean `[N]` — `True` only for destination facility nodes of active shipments.

---

## 4. Feature Normalization & Missing Values

### Normalization
| Feature | Method |
|---|---|
| One-hot encodings | None (already binary) |
| `active_shipment_count` | MinMaxScaler |
| `cumulative_delay_min` | RobustScaler (outlier-heavy) |
| `distance_km`, `expected_time_hrs` | Log-transform + MinMaxScaler |
| `lat/lon` | MinMaxScaler to [0, 1] |
| `weather_severity` | None (already [0, 1]) |

Fit scalers on **training split only**. Serialize with `joblib.dump()`.

### Missing Value Imputation
| Field | Default |
|---|---|
| `weather_impact` | `"none"` → 0.0 |
| `current_traffic_delay_hrs` | 0.0 |
| `speed` | Forward-fill; if first, use mode average |
| `current_utilization` | 0.5 |
| `carbon_intensity` | By mode: road=0.1, rail=0.04, sea=0.012, air=0.5 |

---

## 5. Data Extraction from Digital Twin

### Load Events (pseudo-code)
```python
def load_events(source, from_date, to_date):
    if source == "jsonl":
        # Read mock_events.jsonl, filter by date range, sort by timestamp
    elif source == "bigquery":
        # SELECT * FROM events WHERE timestamp BETWEEN ... ORDER BY timestamp
```

### Build Snapshots (pseudo-code)
```python
def build_snapshots(events, window_min=30, step_min=15):
    # Slide window across sorted events
    # For each window: replay events to build facility/leg/shipment state
    # Pull base attributes from DigitalTwinManager
```

### Snapshot → PyG Data (pseudo-code)
```python
def snapshot_to_pyg_data(snapshot, node_index_map, scaler):
    # Build x: [N, 10] node features
    # Build edge_index: [2, E] from CONNECTS_TO edges
    # Build edge_attr: [E, 4]
    # Build y: [N, 2] labels + label_mask
    # Return torch_geometric.data.Data(x, edge_index, edge_attr, y, label_mask)
```

---

## 6. Sampling & Class Balancing

Delays >30 min are rare (~10-15% positive). Strategies:

| Strategy | Description |
|---|---|
| Sliding overlap | 50% overlap gives 2× data augmentation (built-in) |
| Temporal oversampling | Duplicate disruption-containing snapshots with small noise |
| Class-weighted loss | `pos_weight = N_neg / N_pos` in `BCEWithLogitsLoss` |
| Focal loss | `FL = -α(1-p)^γ log(p)`, γ=2, α=0.25 (alternative) |

**Train/Val/Test split**: Temporal (contiguous) — 70% / 15% / 15%. Never shuffle across time.

---

## 7. Implementation Skeleton

See `data_prep.py` for the `DataPreparator` class with method stubs:

```
DataPreparator
├── __init__(config)
├── load_events(from_date, to_date) → List[dict]
├── build_snapshots(events, window_min, step_min) → List[WindowSnapshot]
├── snapshot_to_pyg_data(snapshot) → Data
├── build_dataset(from_date, to_date) → List[Data]
├── save_dataset(dataset, output_dir)
└── load_dataset(input_dir) → List[Data]
```

Supporting classes: `WindowSnapshot`, `ShipmentState`, `FacilityState`, `LegState`.

---

## 8. Testing Plan

### Unit Tests (500 mock events, seed=42)
| Test | Assertion |
|---|---|
| `test_load_events_count` | `len(events) == 500` |
| `test_pyg_data_shapes` | `data.x.shape == [N, 10]` |
| `test_edge_index_valid` | All indices in `[0, N)` |
| `test_edge_attr_shape` | `data.edge_attr.shape[1] == 4` |
| `test_label_shape` | `data.y.shape == [N, 2]` |
| `test_no_nan` | `torch.isnan(data.x).sum() == 0` |
| `test_label_distribution` | `0.01 < positive_rate < 0.99` |
| `test_temporal_split` | Train `t_end < val_t_start` |

### Integration Test
Full pipeline: events → snapshots → PyG dataset → save → reload → verify equality.

### Visual Validation
Render one snapshot graph with `networkx` + `matplotlib`, red=delayed, green=on-time.

---

## Appendix: Output Tensor Summary

| Tensor | Shape | Dtype |
|---|---|---|
| `x` | `[N, 10]` | float32 |
| `edge_index` | `[2, E]` | int64 |
| `edge_attr` | `[E, 4]` | float32 |
| `y` | `[N, 2]` | float32 |
| `label_mask` | `[N]` | bool |
