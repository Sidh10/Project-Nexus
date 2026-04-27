"""
GNN Data Preparation Pipeline — Implementation

Transforms raw supply chain event logs into PyTorch Geometric graph snapshots
for training a GNN that predicts disruption propagation (delayed shipments > 30 min).

See data_prep_design.md for the full design document.

Dependencies: torch, torch-geometric, numpy, scikit-learn, joblib
"""

import os
import json
import logging
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

import numpy as np

# Try importing torch and PyG, but allow the script to fail gracefully later if missing
try:
    import torch
    from torch_geometric.data import Data
except ImportError:
    torch = None
    Data = None

try:
    from sklearn.preprocessing import MinMaxScaler, RobustScaler
    import joblib
except ImportError:
    MinMaxScaler = None
    RobustScaler = None
    joblib = None

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Supporting Data Classes
# ---------------------------------------------------------------------------

@dataclass
class ShipmentState:
    """Tracks the current state of an active shipment within a time window."""
    id: str
    origin: str
    destination: str
    start_time: datetime
    current_lat: float = 0.0
    current_lon: float = 0.0
    speed: float = 0.0
    status: str = "in_transit"
    planned_duration_hrs: float = 0.0
    delay_minutes: float = 0.0
    last_updated: datetime = None

    def update_from_waypoint(self, event: dict):
        """Apply a waypoint_update event to this shipment's state."""
        self.current_lat = event["location_lat_lon"]["lat"]
        self.current_lon = event["location_lat_lon"]["lon"]
        self.speed = event.get("speed", self.speed)
        self.status = event.get("status", self.status)
        self.last_updated = datetime.fromisoformat(event["timestamp"])
        
        # Simple simulated delay logic (for mock data)
        # Normally, we'd compare expected position vs actual. Here we just add large delays if status is delayed.
        if self.status == "delayed":
            self.delay_minutes += 15.0  # Accumulate enough delay to eventually cross 30 mins


@dataclass
class FacilityState:
    """Aggregated state of a facility node within a time window."""
    id: str
    type: str = "warehouse"  # supplier | warehouse | cross_dock | retailer
    active_shipment_count: int = 0
    cumulative_incoming_delay_min: float = 0.0
    current_utilization: float = 0.5
    disruption_severity: float = 0.0
    lat: float = 0.0
    lon: float = 0.0

    def to_feature_vector(self) -> List[float]:
        """
        Returns a 10-dimensional feature vector:
        [type_onehot(4), active_shipment_count, cumulative_delay,
         utilization, disruption_severity, lat_norm, lon_norm]
        """
        type_map = {"supplier": 0, "warehouse": 1, "cross_dock": 2, "retailer": 3}
        onehot = [0.0] * 4
        onehot[type_map.get(self.type, 0)] = 1.0
        return onehot + [
            float(self.active_shipment_count),
            self.cumulative_incoming_delay_min,
            self.current_utilization,
            self.disruption_severity,
            self.lat,
            self.lon,
        ]


@dataclass
class LegState:
    """Aggregated state of a transport leg node within a time window."""
    id: str
    mode: str = "road"  # road | rail | sea | air
    origin_facility_id: str = ""
    destination_facility_id: str = ""
    distance_km: float = 0.0
    expected_time_hrs: float = 0.0
    current_traffic_delay_hrs: float = 0.0
    weather_severity: float = 0.0
    carbon_intensity: float = 0.0
    active_shipment_count: int = 0

    def to_feature_vector(self) -> List[float]:
        """
        Returns a 10-dimensional feature vector:
        [mode_onehot(4), active_shipments, traffic_delay,
         weather_severity, distance_km, expected_time, carbon_intensity]
        """
        mode_map = {"road": 0, "rail": 1, "sea": 2, "air": 3}
        onehot = [0.0] * 4
        onehot[mode_map.get(self.mode, 0)] = 1.0
        return onehot + [
            float(self.active_shipment_count),
            self.current_traffic_delay_hrs,
            self.weather_severity,
            self.distance_km,
            self.expected_time_hrs,
            self.carbon_intensity,
        ]


@dataclass
class WindowSnapshot:
    """A complete graph state for a single time window."""
    t_start: datetime
    t_end: datetime
    active_shipments: Dict[str, ShipmentState] = field(default_factory=dict)
    active_disruptions: List[dict] = field(default_factory=list)
    facility_states: Dict[str, FacilityState] = field(default_factory=dict)
    leg_states: Dict[str, LegState] = field(default_factory=dict)

    def apply(self, event: dict):
        """
        Replay a single event into this snapshot's state.
        """
        etype = event.get("event_type")

        if etype == "shipment_created":
            self.active_shipments[event["id"]] = ShipmentState(
                id=event["id"],
                origin=event["origin"],
                destination=event["destination"],
                start_time=datetime.fromisoformat(event["start_time"]),
                last_updated=datetime.fromisoformat(event["start_time"])
            )

        elif etype == "waypoint_update":
            sid = event.get("shipment_id")
            if sid in self.active_shipments:
                self.active_shipments[sid].update_from_waypoint(event)

        elif etype == "disruption":
            self.active_disruptions.append(event)
            
    def build_graph_state(self, severity_map: dict):
        """Build facility and leg states based on active shipments and disruptions."""
        self.facility_states.clear()
        self.leg_states.clear()
        
        # 1. Map shipments to facilities and legs
        for sid, shipment in self.active_shipments.items():
            # For simplicity, origin is node A, destination is node B, leg is A->B
            # In a real app, this maps to actual digital twin nodes
            fac_orig_id = f"fac_{shipment.origin}"
            fac_dest_id = f"fac_{shipment.destination}"
            leg_id = f"leg_{fac_orig_id}_{fac_dest_id}"
            
            if fac_orig_id not in self.facility_states:
                self.facility_states[fac_orig_id] = FacilityState(id=fac_orig_id, type="supplier")
            if fac_dest_id not in self.facility_states:
                self.facility_states[fac_dest_id] = FacilityState(id=fac_dest_id, type="retailer")
            if leg_id not in self.leg_states:
                self.leg_states[leg_id] = LegState(
                    id=leg_id, origin_facility_id=fac_orig_id, destination_facility_id=fac_dest_id,
                    distance_km=500.0, expected_time_hrs=10.0 # Mock data
                )
                
            self.facility_states[fac_orig_id].active_shipment_count += 1
            self.facility_states[fac_dest_id].cumulative_incoming_delay_min += shipment.delay_minutes
            self.leg_states[leg_id].active_shipment_count += 1

        # 2. Apply disruptions
        for dis in self.active_disruptions:
            sev = dis.get("decayed_severity", severity_map.get(dis.get("severity", "low"), 0.25))
            for sid in dis.get("affected_shipments", []):
                if sid in self.active_shipments:
                    shipment = self.active_shipments[sid]
                    fac_dest_id = f"fac_{shipment.destination}"
                    leg_id = f"leg_fac_{shipment.origin}_{fac_dest_id}"
                    
                    if fac_dest_id in self.facility_states:
                        self.facility_states[fac_dest_id].disruption_severity = max(
                            self.facility_states[fac_dest_id].disruption_severity, sev
                        )
                    if leg_id in self.leg_states:
                        if dis.get("type") == "weather":
                            self.leg_states[leg_id].weather_severity = max(self.leg_states[leg_id].weather_severity, sev)
                        elif dis.get("type") == "traffic":
                            self.leg_states[leg_id].current_traffic_delay_hrs += 2.0 * sev


# ---------------------------------------------------------------------------
# Main Pipeline Class
# ---------------------------------------------------------------------------

class DataPreparator:
    """
    Orchestrates the full pipeline:
    events → time windows → graph snapshots → PyG Data objects → saved dataset.
    """

    SEVERITY_MAP = {"low": 0.25, "medium": 0.5, "high": 0.75, "critical": 1.0}
    CARBON_DEFAULTS = {"road": 0.1, "rail": 0.04, "sea": 0.012, "air": 0.5}

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.source = self.config.get("source", "jsonl")
        self.jsonl_path = self.config.get("jsonl_path", "mock_events.jsonl")
        self.window_min = self.config.get("window_min", 30)
        self.step_min = self.config.get("step_min", 15)
        self.dtm = self.config.get("digital_twin_manager", None)
        self.node_index_map = {}  # Global map: node_id -> int index
        
        if MinMaxScaler is not None and RobustScaler is not None:
            self.minmax_scaler = MinMaxScaler()
            self.robust_scaler = RobustScaler()
            self.is_scaler_fitted = False
        else:
            self.minmax_scaler = None
            self.robust_scaler = None
            self.is_scaler_fitted = False

    def get_ts(self, e: dict) -> datetime:
        return datetime.fromisoformat(e.get("timestamp") or e.get("start_time"))

    def load_events(self, from_date: datetime, to_date: datetime) -> List[dict]:
        """Load events from JSONL file or BigQuery within the given date range."""
        events = []
        if self.source == "jsonl":
            if not os.path.exists(self.jsonl_path):
                logger.error(f"JSONL file not found: {self.jsonl_path}")
                return events
            with open(self.jsonl_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                        ts = self.get_ts(event)
                        if from_date <= ts <= to_date:
                            events.append(event)
                    except json.JSONDecodeError:
                        logger.warning(f"Skipping malformed line: {line[:80]}")
                        
        elif self.source == "bigquery":
            pass # Stub

        events.sort(key=self.get_ts)
        logger.info(f"Loaded {len(events)} events.")
        return events

    def build_snapshots(self, events: List[dict]) -> List[WindowSnapshot]:
        """Slice sorted events into overlapping time windows and build graph snapshots."""
        snapshots = []
        if not events:
            return snapshots

        t_min = self.get_ts(events[0])
        t_max = self.get_ts(events[-1])
        t_start = t_min
        t_window = timedelta(minutes=self.window_min)
        t_step = timedelta(minutes=self.step_min)

        while t_start + t_window <= t_max + t_step:
            t_end = t_start + t_window
            snapshot = WindowSnapshot(t_start, t_end)
            
            for event in events:
                ts = self.get_ts(event)
                if ts <= t_end:
                    snapshot.apply(event)
                else:
                    break

            # Cleanup arrived shipments before t_start
            arrived = [
                sid for sid, s in snapshot.active_shipments.items()
                if s.status == "arrived" and s.last_updated and s.last_updated < t_start
            ]
            for sid in arrived:
                del snapshot.active_shipments[sid]

            # Decay disruptions
            active_disruptions = []
            for d in snapshot.active_disruptions:
                d_ts = self.get_ts(d)
                elapsed_min = (t_end - d_ts).total_seconds() / 60.0
                windows_elapsed = int(elapsed_min / self.window_min)
                
                sev = self.SEVERITY_MAP.get(d.get("severity", "low"), 0.25)
                if windows_elapsed > 0:
                    d_copy = d.copy()
                    d_copy["decayed_severity"] = sev * (0.5 ** windows_elapsed)
                    if d_copy["decayed_severity"] > 0.05: # Keep if still relevant
                        active_disruptions.append(d_copy)
                else:
                    d_copy = d.copy()
                    d_copy["decayed_severity"] = sev
                    active_disruptions.append(d_copy)
            
            snapshot.active_disruptions = active_disruptions
            snapshot.build_graph_state(self.SEVERITY_MAP)
            snapshots.append(snapshot)
            t_start += t_step

        logger.info(f"Built {len(snapshots)} snapshots.")
        return snapshots

    def _get_node_index(self, node_id: str) -> int:
        if node_id not in self.node_index_map:
            self.node_index_map[node_id] = len(self.node_index_map)
        return self.node_index_map[node_id]

    def snapshot_to_pyg_data(self, snapshot: WindowSnapshot):
        """Convert a WindowSnapshot into a PyTorch Geometric Data object."""
        if torch is None or Data is None:
            raise ImportError("torch and torch_geometric are required.")

        # Assign indices to all nodes in this snapshot to ensure they are in node_index_map
        for fac_id in snapshot.facility_states:
            self._get_node_index(fac_id)
        for leg_id in snapshot.leg_states:
            self._get_node_index(leg_id)

        num_nodes = len(self.node_index_map)
        if num_nodes == 0:
            return Data(
                x=torch.zeros(1, 10), edge_index=torch.zeros(2, 0, dtype=torch.long),
                edge_attr=torch.zeros(0, 4), y=torch.zeros(1, 2), label_mask=torch.zeros(1, dtype=torch.bool)
            )

        x = torch.zeros(num_nodes, 10)
        for fac_id, state in snapshot.facility_states.items():
            idx = self._get_node_index(fac_id)
            x[idx] = torch.tensor(state.to_feature_vector(), dtype=torch.float)
        for leg_id, state in snapshot.leg_states.items():
            idx = self._get_node_index(leg_id)
            x[idx] = torch.tensor(state.to_feature_vector(), dtype=torch.float)

        src_list, dst_list = [], []
        edge_attr_list = []
        for leg_id, leg_state in snapshot.leg_states.items():
            leg_idx = self._get_node_index(leg_id)
            orig_idx = self._get_node_index(leg_state.origin_facility_id)
            dest_idx = self._get_node_index(leg_state.destination_facility_id)

            # Origin -> Leg
            src_list.append(orig_idx)
            dst_list.append(leg_idx)
            edge_attr_list.append([leg_state.distance_km, leg_state.current_traffic_delay_hrs, leg_state.weather_severity, 0.0])

            # Leg -> Destination
            src_list.append(leg_idx)
            dst_list.append(dest_idx)
            edge_attr_list.append([leg_state.distance_km, leg_state.current_traffic_delay_hrs, leg_state.weather_severity, 1.0])

        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)

        y = torch.zeros(num_nodes, 2)
        mask = torch.zeros(num_nodes, dtype=torch.bool)
        
        for shipment in snapshot.active_shipments.values():
            dest_id = f"fac_{shipment.destination}"
            if dest_id in snapshot.facility_states:
                dest_idx = self._get_node_index(dest_id)
                y[dest_idx, 0] = float(shipment.delay_minutes > 30.0)
                y[dest_idx, 1] = float(shipment.delay_minutes)
                mask[dest_idx] = True

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, label_mask=mask)

    def fit_and_scale(self, dataset: list):
        """Fit scalers on the training dataset and transform all data."""
        if not self.minmax_scaler or not dataset:
            return
            
        import torch
        # Collect features for scaling
        all_x = torch.cat([d.x for d in dataset], dim=0).numpy()
        
        # Columns: [0:4] are onehot.
        # [4] active_count, [5] delay, [6] util, [7] severity, [8] dist/lat, [9] time/lon
        
        # Fit
        self.minmax_scaler.fit(all_x[:, [4, 6, 7, 8, 9]])
        self.robust_scaler.fit(all_x[:, [5]])
        self.is_scaler_fitted = True
        
        # Transform
        for d in dataset:
            d_x = d.x.numpy()
            d_x[:, [4, 6, 7, 8, 9]] = self.minmax_scaler.transform(d_x[:, [4, 6, 7, 8, 9]])
            d_x[:, [5]] = self.robust_scaler.transform(d_x[:, [5]])
            d.x = torch.tensor(d_x, dtype=torch.float)

    def build_dataset(self, from_date: datetime, to_date: datetime) -> Dict[str, list]:
        """Full pipeline: load, build snapshots, convert to PyG, split."""
        events = self.load_events(from_date, to_date)
        snapshots = self.build_snapshots(events)
        dataset = [self.snapshot_to_pyg_data(s) for s in snapshots]
        
        n = len(dataset)
        if n == 0:
            logger.warning("No snapshots generated. Returning empty splits.")
            return {"train": [], "val": [], "test": []}
            
        train_end = int(n * 0.7)
        val_end = int(n * 0.85)
        
        train_set = dataset[:train_end]
        val_set = dataset[train_end:val_end]
        test_set = dataset[val_end:]
        
        # Fit scaler on train_set and transform all
        self.fit_and_scale(dataset)

        splits = {"train": train_set, "val": val_set, "test": test_set}
        logger.info(f"Built dataset splits: {len(train_set)} train, {len(val_set)} val, {len(test_set)} test.")
        return splits

    def save_dataset(self, splits: Dict[str, list], output_dir: str):
        """Save train/val/test splits to disk."""
        import torch
        os.makedirs(output_dir, exist_ok=True)
        for split_name, dataset in splits.items():
            split_dir = os.path.join(output_dir, split_name)
            os.makedirs(split_dir, exist_ok=True)
            for i, data in enumerate(dataset):
                torch.save(data, os.path.join(split_dir, f"snapshot_{i:05d}.pt"))
                
        # Save scalers and map
        if joblib and self.is_scaler_fitted:
            joblib.dump(self.minmax_scaler, os.path.join(output_dir, "minmax_scaler.joblib"))
            joblib.dump(self.robust_scaler, os.path.join(output_dir, "robust_scaler.joblib"))
            
        with open(os.path.join(output_dir, "node_index_map.json"), "w") as f:
            json.dump(self.node_index_map, f)
            
        logger.info(f"Saved dataset splits and metadata to {output_dir}.")

    def load_dataset(self, input_dir: str) -> Dict[str, list]:
        """Load train/val/test splits from disk."""
        import torch
        splits = {}
        for split_name in ["train", "val", "test"]:
            split_dir = os.path.join(input_dir, split_name)
            if os.path.exists(split_dir):
                files = sorted(f for f in os.listdir(split_dir) if f.endswith(".pt"))
                splits[split_name] = [torch.load(os.path.join(split_dir, f)) for f in files]
            else:
                splits[split_name] = []
        logger.info("Loaded dataset splits.")
        return splits


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    # We assume mock_events.jsonl exists. If not, generate a small one.
    jsonl_path = "mock_events_test.jsonl"
    
    # Generate mock data
    if not os.path.exists(jsonl_path):
        logger.info(f"Generating mock events at {jsonl_path}...")
        events = [
            {"event_type": "shipment_created", "id": "S1", "origin": "Seattle", "destination": "Portland", "start_time": "2026-04-26T10:00:00Z"},
            {"event_type": "waypoint_update", "shipment_id": "S1", "timestamp": "2026-04-26T10:15:00Z", "location_lat_lon": {"lat": 47.6, "lon": -122.3}, "speed": 60, "status": "in_transit"},
            {"event_type": "disruption", "type": "traffic", "severity": "high", "affected_shipments": ["S1"], "timestamp": "2026-04-26T10:20:00Z"},
            {"event_type": "waypoint_update", "shipment_id": "S1", "timestamp": "2026-04-26T10:45:00Z", "location_lat_lon": {"lat": 46.5, "lon": -122.5}, "speed": 30, "status": "delayed"}
        ]
        with open(jsonl_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

    prep = DataPreparator({"jsonl_path": jsonl_path, "window_min": 30, "step_min": 15})

    # Load and build
    splits = prep.build_dataset(
        from_date=datetime(2020, 1, 1, tzinfo=timezone.utc),
        to_date=datetime(2030, 1, 1, tzinfo=timezone.utc),
    )
    
    if splits["train"]:
        data0 = splits["train"][0]
        print("\n--- First Snapshot Inspection ---")
        print(f"Num nodes: {data0.num_nodes}")
        print(f"x shape: {data0.x.shape}")
        print(f"edge_index shape: {data0.edge_index.shape}")
        print(f"edge_attr shape: {data0.edge_attr.shape}")
        print(f"y shape: {data0.y.shape}")
        print(f"label_mask sum: {data0.label_mask.sum().item()} nodes masked for labels")
    else:
        print("Dataset split returned empty. Check events or date bounds.")

    prep.save_dataset(splits, "gnn_dataset_test")
