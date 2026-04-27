import os
import sys
import logging
from datetime import datetime, timezone

# Add parent directory to path so we can import data_prep
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_models.data_prep import DataPreparator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main():
    # Set paths relative to the project root
    # Since we run this from project root typically, or backend/ml_models
    # Let's use absolute paths to be safe
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    event_file = os.path.join(base_dir, "mock_events_large.jsonl")
    output_dir = os.path.join(base_dir, "backend", "ml_models", "data")

    logger.info(f"Starting data preparation pipeline...")
    logger.info(f"Input file: {event_file}")
    logger.info(f"Output dir: {output_dir}")

    prep = DataPreparator(config={
        "source": "jsonl",
        "jsonl_path": event_file,
        "window_min": 30,
        "step_min": 15
    })

    # Use a wide date range to cover all mock events
    from_date = datetime(2020, 1, 1, tzinfo=timezone.utc)
    to_date = datetime(2030, 1, 1, tzinfo=timezone.utc)

    # Build dataset splits
    splits = prep.build_dataset(from_date=from_date, to_date=to_date)

    # Save to disk
    prep.save_dataset(splits, output_dir=output_dir)

    # Print summary
    print("\n" + "="*50)
    print("DATASET SUMMARY")
    print("="*50)
    
    for split_name, data_list in splits.items():
        print(f"{split_name.capitalize()} graphs: {len(data_list)}")

    if splits["train"]:
        data0 = splits["train"][0]
        print("\n--- First Graph Details ---")
        print(f"Nodes: {data0.num_nodes}")
        print(f"Edges: {data0.edge_index.size(1) if data0.edge_index.dim() > 1 else 0}")
        print(f"Node feature shape: {data0.x.shape}")
        
        # Check delays
        # data0.y is shape [N, 2] -> [is_delayed, delay_minutes]
        mask = data0.label_mask
        if mask.sum() > 0:
            active_labels = data0.y[mask]
            print(f"Active shipments in first graph: {mask.sum().item()}")
            print(f"Sample labels (is_delayed, delay_min):")
            for i in range(min(5, len(active_labels))):
                is_del = active_labels[i, 0].item()
                del_min = active_labels[i, 1].item()
                print(f"  - Delayed >30m: {bool(is_del)}, Delay: {del_min:.1f} mins")
            
            # Global check across train
            total_shipments = 0
            delayed_shipments = 0
            for g in splits["train"]:
                m = g.label_mask
                if m.sum() > 0:
                    total_shipments += m.sum().item()
                    delayed_shipments += g.y[m, 0].sum().item()
            
            print(f"\nAcross TRAIN split:")
            print(f"Total active shipment node-steps: {total_shipments}")
            print(f"Total delayed shipment node-steps: {int(delayed_shipments)}")
            if total_shipments > 0:
                print(f"Positive class ratio: {delayed_shipments/total_shipments:.2%}")
        else:
            print("No active shipments in first graph to show labels.")
            
if __name__ == "__main__":
    main()
