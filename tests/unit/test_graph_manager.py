import pytest
import fakeredis
from backend.digital_twin.graph_manager import DigitalTwinManager

@pytest.fixture
def manager():
    """Provides a DigitalTwinManager instance initialized with FakeRedis."""
    fake_client = fakeredis.FakeRedis(decode_responses=True)
    return DigitalTwinManager(redis_client=fake_client)

def test_add_and_get_facility_node(manager):
    success = manager.add_facility_node("node-1", "warehouse", {"name": "Test Warehouse"})
    assert success is True
    
    node = manager.get_node("node-1", prefix="f")
    # fakeredis json.get might return a list containing the dict depending on version, 
    # but the manager logic unpacks it or we check directly.
    if isinstance(node, list):
        node = node[0]
        
    assert node["id"] == "node-1"
    assert node["type"] == "warehouse"
    assert node["name"] == "Test Warehouse"

def test_add_and_get_transport_leg(manager):
    success = manager.add_transport_leg_node("leg-1", {"mode": "air", "distance_km": 5000})
    assert success is True
    
    node = manager.get_node("leg-1", prefix="l")
    if isinstance(node, list):
        node = node[0]
        
    assert node["id"] == "leg-1"
    assert node["mode"] == "air"
    assert node["distance_km"] == 5000

def test_add_connection_edge(manager):
    success = manager.add_connection_edge("fac-a", "fac-b", "leg-1", {"capacity": 100})
    assert success is True
    
    # Check sets
    assert manager.redis.sismember("conn:fac-a:out", "fac-b")
    assert manager.redis.sismember("conn:fac-b:in", "fac-a")
    
    # Check edge attributes
    edge_attr = manager._get_json("edge:fac-a:fac-b:leg-1")
    if isinstance(edge_attr, list):
        edge_attr = edge_attr[0]
        
    assert edge_attr["from"] == "fac-a"
    assert edge_attr["to"] == "fac-b"
    assert edge_attr["capacity"] == 100

def test_get_subgraph(manager):
    # Setup chain: A -> B -> C
    manager.add_facility_node("A", "supplier", {"name": "Node A"})
    manager.add_facility_node("B", "warehouse", {"name": "Node B"})
    manager.add_facility_node("C", "retailer", {"name": "Node C"})
    
    manager.add_connection_edge("A", "B", "leg-AB", {})
    manager.add_connection_edge("B", "C", "leg-BC", {})
    
    # Query 1 hop
    subgraph_1 = manager.get_subgraph("A", hops=1)
    nodes_1 = {n["id"] if isinstance(n, dict) else n[0]["id"] for n in subgraph_1["nodes"]}
    assert "A" in nodes_1
    assert "B" in nodes_1
    assert "C" not in nodes_1
    
    # Query 2 hops
    subgraph_2 = manager.get_subgraph("A", hops=2)
    nodes_2 = {n["id"] if isinstance(n, dict) else n[0]["id"] for n in subgraph_2["nodes"]}
    assert "A" in nodes_2
    assert "B" in nodes_2
    assert "C" in nodes_2
    
    # Validate edges are returned
    edges = subgraph_2["edges"]
    assert {"from": "A", "to": "B"} in edges
    assert {"from": "B", "to": "C"} in edges

def test_update_leg_status(manager):
    manager.add_transport_leg_node("leg-2", {"delay": 0, "weather": "clear"})
    success = manager.update_leg_status("leg-2", {"delay": 15, "weather": "rain"})
    assert success is True
    
    node = manager.get_node("leg-2", prefix="l")
    if isinstance(node, list):
        node = node[0]
    assert node["delay"] == 15
    assert node["weather"] == "rain"

def test_active_shipments(manager):
    success1 = manager.record_shipment_on_leg("ship-X", "leg-route-1")
    success2 = manager.record_shipment_on_leg("ship-Y", "leg-route-1")
    assert success1 is True and success2 is True
    
    shipments = manager.get_active_shipments_on_leg("leg-route-1")
    assert len(shipments) == 2
    assert set(shipments) == {"ship-X", "ship-Y"}
