import os
import json
import random
import argparse
from uuid import uuid4
from datetime import datetime, timedelta, timezone
from faker import Faker

try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm is not installed
    def tqdm(iterable, **kwargs):
        return iterable

fake = Faker()

# Pre-generate some cities for consistency
CITIES = [fake.city() for _ in range(50)]

def generate_shipment(sim_time):
    """Generate a new shipment_created event."""
    return {
        "event_type": "shipment_created",
        "id": str(uuid4()),
        "origin": random.choice(CITIES),
        "destination": random.choice(CITIES),
        "start_time": sim_time.isoformat(),
        "planned_route": [
            {"lat": float(fake.latitude()), "lon": float(fake.longitude())} 
            for _ in range(random.randint(3, 8))
        ]
    }

def generate_waypoint_update(shipment_id, sim_time, status="in_transit"):
    """Generate a waypoint_update event."""
    return {
        "event_type": "waypoint_update",
        "timestamp": sim_time.isoformat(),
        "shipment_id": shipment_id,
        "location_lat_lon": {"lat": float(fake.latitude()), "lon": float(fake.longitude())},
        "speed": round(random.uniform(10.0, 100.0), 2),
        "status": status
    }

def generate_disruption(active_shipment_ids, sim_time):
    """Generate a disruption event affecting random active shipments."""
    disruption_types = ["weather", "traffic", "port_congestion"]
    severity_levels = ["low", "medium", "high", "critical"]
    
    if not active_shipment_ids:
        affected = []
    else:
        num_affected = min(len(active_shipment_ids), random.randint(1, 3))
        affected = random.sample(list(active_shipment_ids), num_affected)
        
    return {
        "event_type": "disruption",
        "type": random.choice(disruption_types),
        "severity": random.choice(severity_levels),
        "affected_shipments": affected,
        "timestamp": sim_time.isoformat()
    }

def run_simulation(args):
    active_shipments = {}  # shipment_id -> dict with info like end_time
    event_count = 0
    
    # Start simulation from current time
    sim_time = datetime.now(timezone.utc)
    end_sim_time = sim_time + timedelta(days=args.simulation_days)
    
    print(f"Starting simulation...")
    print(f"Target events: {args.num_events}")
    print(f"Target duration: {args.simulation_days} days")
    print(f"Output file: {args.output_file}")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    
    with open(args.output_file, "w") as f:
        # Use tqdm for progress bar based on number of events
        with tqdm(total=args.num_events, desc="Generating Events") as pbar:
            while event_count < args.num_events and sim_time < end_sim_time:
                # Advance simulated time by 1-30 seconds
                sim_time += timedelta(seconds=random.randint(1, 30))
                
                # Determine what event to generate
                event = None
                
                # Maintain at least 20 active shipments, but add some randomness
                # Shipments take 2-10 hours
                if len(active_shipments) < 20 or random.random() < 0.05:
                    event = generate_shipment(sim_time)
                    duration_hrs = random.uniform(2, 10)
                    active_shipments[event["id"]] = {
                        "start_time": sim_time,
                        "end_time": sim_time + timedelta(hours=duration_hrs)
                    }
                else:
                    # Pick an active shipment to update
                    shipment_id = random.choice(list(active_shipments.keys()))
                    ship_info = active_shipments[shipment_id]
                    
                    if sim_time >= ship_info["end_time"]:
                        # Shipment arrived
                        event = generate_waypoint_update(shipment_id, sim_time, status="arrived")
                        del active_shipments[shipment_id]
                    else:
                        # 5% chance of delayed status if not arrived
                        status = "delayed" if random.random() < 0.05 else "in_transit"
                        event = generate_waypoint_update(shipment_id, sim_time, status=status)
                        
                        # 5% chance of a disruption event triggered by a waypoint update
                        if random.random() < 0.05:
                            # We write the waypoint update first, then follow up with a disruption
                            f.write(json.dumps(event) + "\n")
                            event_count += 1
                            pbar.update(1)
                            
                            if event_count >= args.num_events:
                                break
                                
                            sim_time += timedelta(seconds=random.randint(1, 5))
                            event = generate_disruption(active_shipments.keys(), sim_time)

                if event:
                    f.write(json.dumps(event) + "\n")
                    event_count += 1
                    pbar.update(1)
                    
    actual_days = (sim_time - (end_sim_time - timedelta(days=args.simulation_days))).total_seconds() / 86400.0
    print(f"\nSimulation complete!")
    print(f"Generated {event_count} events.")
    print(f"Simulated time span: {actual_days:.2f} days.")
    print(f"Events saved to {args.output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nexus Supply Chain Mock Data Generator")
    parser.add_argument("--num_events", type=int, default=10000, help="Maximum number of events to generate")
    parser.add_argument("--output_file", type=str, default="mock_events_large.jsonl", help="Output JSONL file path")
    parser.add_argument("--simulation_days", type=int, default=7, help="Maximum simulated days")
    args = parser.parse_args()
    
    run_simulation(args)
