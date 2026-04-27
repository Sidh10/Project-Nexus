import os
import json
import logging
import redis
from redis.exceptions import RedisError

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DigitalTwinManager:
    """Manager for the Digital Twin Graph using RedisJSON."""

    def __init__(self, redis_client=None):
        """
        Initialize the DigitalTwinManager.
        
        Args:
            redis_client: Optional redis client instance for dependency injection (e.g., fakeredis).
                          If None, connects to the URL in the REDIS_URL environment variable.
        """
        try:
            if redis_client is None:
                redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
                self.redis = redis.from_url(redis_url, decode_responses=True)
            else:
                self.redis = redis_client
            # Verify connection
            self.redis.ping()
            logger.info("Successfully connected to Redis.")
        except RedisError as e:
            logger.error(f"Failed to connect to Redis: {e}")
            self.redis = None

    def _set_json(self, key, path, data):
        """Helper to set JSON data with fallback for environments without RedisJSON."""
        try:
            return self.redis.json().set(key, path, data)
        except (AttributeError, RedisError):
            # Fallback to standard string storage if json() is not available
            return self.redis.set(key, json.dumps(data))

    def _get_json(self, key):
        """Helper to get JSON data with fallback for environments without RedisJSON."""
        try:
            return self.redis.json().get(key)
        except (AttributeError, RedisError):
            # Fallback to standard string storage if json() is not available
            data = self.redis.get(key)
            return json.loads(data) if data else None

    def add_facility_node(self, node_id, node_type, properties):
        """
        Stores a facility node as JSON at key f:{node_id}
        
        Args:
            node_id (str): Unique facility ID.
            node_type (str): Type of facility (e.g., 'supplier', 'warehouse').
            properties (dict): Facility properties.
        """
        if not self.redis: return False
        key = f"f:{node_id}"
        data = properties.copy()
        data['id'] = node_id
        data['type'] = node_type
        return self._set_json(key, "$", data)

    def add_transport_leg_node(self, leg_id, properties):
        """
        Stores a transport leg node as JSON at key l:{leg_id}
        
        Args:
            leg_id (str): Unique transport leg ID.
            properties (dict): Leg properties.
        """
        if not self.redis: return False
        key = f"l:{leg_id}"
        data = properties.copy()
        data['id'] = leg_id
        return self._set_json(key, "$", data)

    def add_connection_edge(self, from_node_id, to_node_id, leg_id, attributes):
        """
        Uses Redis Sets to store relationships and a JSON key for edge attributes.
        
        Args:
            from_node_id (str): Source facility ID.
            to_node_id (str): Destination facility ID.
            leg_id (str): Transportation leg ID associated with this edge.
            attributes (dict): Properties of this connection edge.
        """
        if not self.redis: return False
        out_key = f"conn:{from_node_id}:out"
        in_key = f"conn:{to_node_id}:in"
        edge_attr_key = f"edge:{from_node_id}:{to_node_id}:{leg_id}"
        try:
            # Add to adjacency sets
            self.redis.sadd(out_key, to_node_id)
            self.redis.sadd(in_key, from_node_id)
            
            # Store edge attributes
            attr_data = attributes.copy()
            attr_data['from'] = from_node_id
            attr_data['to'] = to_node_id
            attr_data['leg_id'] = leg_id
            return self._set_json(edge_attr_key, "$", attr_data)
        except RedisError as e:
            logger.error(f"Error adding connection edge {from_node_id}->{to_node_id}: {e}")
            return False

    def get_node(self, node_id, prefix="f"):
        """
        Returns the JSON object for a given node_id.
        
        Args:
            node_id (str): Node identifier.
            prefix (str): Node prefix ('f' for facility, 'l' for leg). Default 'f'.
            
        Returns:
            dict or None: The parsed JSON dictionary or None if not found/error.
        """
        if not self.redis: return None
        key = f"{prefix}:{node_id}"
        data = self._get_json(key)
        if not data:
            logger.warning(f"Node {key} not found.")
        return data

    def get_subgraph(self, start_node_id, hops=2):
        """
        Returns a dict with nodes and edges representing the neighborhood.
        Uses BFS over the facility connection Sets.
        
        Args:
            start_node_id (str): ID of the facility to start traversal.
            hops (int): Maximum depth to traverse.
            
        Returns:
            dict: {"nodes": [...], "edges": [...]}
        """
        if not self.redis: return {"nodes": [], "edges": []}
        visited_nodes = set()
        nodes_data = []
        edges_data = []
        
        queue = [(start_node_id, 0)]
        visited_nodes.add(start_node_id)
        
        try:
            while queue:
                current_id, current_hop = queue.pop(0)
                
                # Fetch node data
                node_data = self.get_node(current_id, prefix="f")
                if node_data:
                    # Handle potential list wrapper from RedisJSON
                    if isinstance(node_data, list) and len(node_data) > 0:
                        node_data = node_data[0]
                    nodes_data.append(node_data)
                    
                if current_hop < hops:
                    out_key = f"conn:{current_id}:out"
                    neighbors = self.redis.smembers(out_key)
                    for neighbor in neighbors:
                        edges_data.append({"from": current_id, "to": neighbor})
                        
                        if neighbor not in visited_nodes:
                            visited_nodes.add(neighbor)
                            queue.append((neighbor, current_hop + 1))
                            
            return {"nodes": nodes_data, "edges": edges_data}
        except RedisError as e:
            logger.error(f"Error retrieving subgraph from {start_node_id}: {e}")
            return {"nodes": [], "edges": []}

    def update_leg_status(self, leg_id, updates):
        """
        Partial update of a transport leg node's attributes.
        
        Args:
            leg_id (str): Leg ID.
            updates (dict): Key-value pairs to update in the JSON structure.
        """
        if not self.redis: return False
        key = f"l:{leg_id}"
        try:
            # Try atomic JSON update
            for k, v in updates.items():
                self.redis.json().set(key, f"$.{k}", v)
            return True
        except (AttributeError, RedisError):
            # Fallback: Read-Modify-Write
            data = self._get_json(key)
            if data:
                data.update(updates)
                return self._set_json(key, "$", data)
            return False

    def record_shipment_on_leg(self, shipment_id, leg_id):
        """
        Add shipment ID to a Redis Set to track active shipments.
        
        Args:
            shipment_id (str): The shipment identifier.
            leg_id (str): The leg identifier.
        """
        if not self.redis: return False
        key = f"leg:{leg_id}:shipments"
        try:
            self.redis.sadd(key, shipment_id)
            return True
        except RedisError as e:
            logger.error(f"Error recording shipment {shipment_id} on leg {leg_id}: {e}")
            return False

    def get_active_shipments_on_leg(self, leg_id):
        """
        Return all active shipment IDs on a transport leg.
        
        Args:
            leg_id (str): The leg identifier.
            
        Returns:
            list: List of shipment IDs.
        """
        if not self.redis: return []
        key = f"leg:{leg_id}:shipments"
        try:
            members = self.redis.smembers(key)
            return list(members)
        except RedisError as e:
            logger.error(f"Error getting active shipments on leg {leg_id}: {e}")
            return []


if __name__ == "__main__":
    import sys
    try:
        import fakeredis
        print("Using fakeredis for local testing...")
        test_client = fakeredis.FakeRedis(decode_responses=True)
    except ImportError:
        print("fakeredis not found. Attempting to use real Redis on localhost:6379...")
        test_client = None

    dtm = DigitalTwinManager(redis_client=test_client)
    
    if dtm.redis is None:
        print("Could not initialize DigitalTwinManager. Exiting test.")
        sys.exit(1)

    print("\n--- Adding Facility Nodes ---")
    dtm.add_facility_node("fac-sz", "supplier", {"name": "Shenzhen Electronics", "location": {"lat": 22.5, "lon": 114.0}})
    dtm.add_facility_node("fac-sg", "cross_dock", {"name": "Singapore Hub", "location": {"lat": 1.3, "lon": 103.8}})
    dtm.add_facility_node("fac-rt", "warehouse", {"name": "Rotterdam DC", "location": {"lat": 51.9, "lon": 4.4}})
    print("Facilities added.")
    
    print("\n--- Adding Transport Legs ---")
    dtm.add_transport_leg_node("leg-sea-1", {"mode": "sea", "expected_time_hrs": 120, "current_traffic_delay_hrs": 0})
    dtm.add_transport_leg_node("leg-sea-2", {"mode": "sea", "expected_time_hrs": 336, "current_traffic_delay_hrs": 12})
    print("Transport legs added.")
    
    print("\n--- Adding Connections (Edges) ---")
    dtm.add_connection_edge("fac-sz", "fac-sg", "leg-sea-1", {"relation": "CONNECTS_TO"})
    dtm.add_connection_edge("fac-sg", "fac-rt", "leg-sea-2", {"relation": "CONNECTS_TO"})
    print("Edges added.")
    
    print("\n--- Updating Leg Status ---")
    dtm.update_leg_status("leg-sea-1", {"current_traffic_delay_hrs": 48, "weather_impact": "severe"})
    updated_leg = dtm.get_node("leg-sea-1", prefix="l")
    print("Updated leg data:", updated_leg)
    
    print("\n--- Recording Shipment Activity ---")
    dtm.record_shipment_on_leg("shipment-999", "leg-sea-1")
    dtm.record_shipment_on_leg("shipment-1000", "leg-sea-1")
    active_shipments = dtm.get_active_shipments_on_leg("leg-sea-1")
    print(f"Active shipments on leg-sea-1: {active_shipments}")
    
    print("\n--- Retrieving 2-Hop Subgraph from Shenzhen ---")
    subgraph = dtm.get_subgraph("fac-sz", hops=2)
    print(json.dumps(subgraph, indent=2))
