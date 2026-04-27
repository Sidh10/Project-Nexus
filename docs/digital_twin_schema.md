# Digital Twin Graph Schema — Project Nexus

> **Purpose**: Define the graph data model that powers the Nexus supply chain digital twin. The graph captures the physical topology of the supply network — facilities, transportation legs, and their real-time attributes — enabling disruption simulation, rerouting, and resilience scoring.

---

## Table of Contents

- [1. Node Types](#1-node-types)
  - [1.1 Facility Nodes](#11-facility-nodes)
  - [1.2 Transportation Leg Nodes](#12-transportation-leg-nodes)
- [2. Edge Types](#2-edge-types)
  - [2.1 CONNECTS_TO (Facility → Facility)](#21-connects_to-facility--facility)
  - [2.2 TRAVERSES (Shipment → Transportation Leg)](#22-traverses-shipment--transportation-leg)
  - [2.3 SUPPLIES (Supplier → Warehouse)](#23-supplies-supplier--warehouse)
  - [2.4 SERVES (Warehouse → Retailer)](#24-serves-warehouse--retailer)
- [3. Example JSON Representations](#3-example-json-representations)
  - [3.1 Facility Node](#31-facility-node)
  - [3.2 Transportation Leg Node](#32-transportation-leg-node)
  - [3.3 Edge — CONNECTS_TO](#33-edge--connects_to)
  - [3.4 Full Subgraph Example](#34-full-subgraph-example)
- [4. Querying the Graph](#4-querying-the-graph)
  - [4.1 2-Hop Neighborhood (RedisGraph / Cypher)](#41-2-hop-neighborhood-redisgraph--cypher)
  - [4.2 2-Hop Neighborhood (RedisJSON + Application Logic)](#42-2-hop-neighborhood-redisjson--application-logic)
- [5. Trade-offs: RedisGraph vs RedisJSON](#5-trade-offs-redisgraph-vs-redisjson)
- [6. Recommended Approach](#6-recommended-approach)

---

## 1. Node Types

### 1.1 Facility Nodes

Facilities are physical locations in the supply chain network. Each facility has a **type** that determines its role in the graph.

| Property | Type | Required | Description |
|---|---|---|---|
| `id` | `string` | ✅ | Unique identifier (UUID) |
| `type` | `enum` | ✅ | One of: `supplier`, `warehouse`, `cross_dock`, `retailer` |
| `name` | `string` | ✅ | Human-readable facility name |
| `location` | `object` | ✅ | `{ lat: float, lon: float }` |
| `country` | `string` | ✅ | ISO 3166-1 alpha-2 country code |
| `city` | `string` | ✅ | City name |
| `capacity` | `integer` | ❌ | Max throughput (units/day), null for retailers |
| `current_utilization` | `float` | ❌ | 0.0–1.0, updated in real time |
| `operational_status` | `enum` | ✅ | `operational`, `degraded`, `offline` |
| `risk_score` | `float` | ❌ | 0.0–1.0, ML-computed resilience risk |
| `last_updated` | `datetime` | ✅ | ISO 8601 timestamp of last telemetry |

#### Facility Type-Specific Properties

| Property | Applies To | Type | Description |
|---|---|---|---|
| `product_categories` | `supplier` | `string[]` | Categories of goods produced |
| `lead_time_days` | `supplier` | `integer` | Average manufacturing lead time |
| `storage_zones` | `warehouse` | `integer` | Number of distinct storage zones |
| `cold_chain_capable` | `warehouse`, `cross_dock` | `boolean` | Supports refrigerated goods |
| `avg_dwell_time_hrs` | `cross_dock` | `float` | Average time goods spend at dock |
| `daily_demand` | `retailer` | `integer` | Average daily demand in units |

---

### 1.2 Transportation Leg Nodes

A transportation leg represents a single segment of a route between two facilities. Legs are modeled as nodes (not edges) so they can carry rich, real-time telemetry.

| Property | Type | Required | Description |
|---|---|---|---|
| `id` | `string` | ✅ | Unique identifier (UUID) |
| `mode` | `enum` | ✅ | `road`, `rail`, `sea`, `air` |
| `origin_facility_id` | `string` | ✅ | FK → Facility node |
| `destination_facility_id` | `string` | ✅ | FK → Facility node |
| `distance_km` | `float` | ✅ | Total distance of this leg |
| `expected_time_hrs` | `float` | ✅ | Planned transit time (hours) |
| `current_traffic_delay_hrs` | `float` | ✅ | Real-time traffic delay (hours) |
| `weather_impact` | `enum` | ✅ | `none`, `low`, `moderate`, `severe` |
| `carbon_intensity_kg_per_km` | `float` | ✅ | CO₂ emissions factor |
| `cost_per_unit` | `float` | ❌ | Cost to ship one unit along this leg |
| `active_shipments` | `integer` | ❌ | Count of shipments currently on this leg |
| `last_updated` | `datetime` | ✅ | ISO 8601 timestamp |

---

## 2. Edge Types

### 2.1 CONNECTS_TO (Facility → Facility)

The primary structural edge, indicating that goods **can** flow between two facilities via one or more transportation legs.

| Property | Type | Description |
|---|---|---|
| `leg_ids` | `string[]` | Transportation leg IDs available for this connection |
| `min_expected_time_hrs` | `float` | Fastest available leg (hours) |
| `total_capacity_units_day` | `integer` | Combined throughput of all legs |
| `is_active` | `boolean` | Whether this link is currently operational |

### 2.2 TRAVERSES (Shipment → Transportation Leg)

Tracks which shipment is currently on which leg (temporal edge).

| Property | Type | Description |
|---|---|---|
| `shipment_id` | `string` | FK → Shipment event |
| `leg_id` | `string` | FK → Transportation Leg node |
| `entered_at` | `datetime` | When the shipment entered this leg |
| `expected_exit_at` | `datetime` | Predicted completion time |
| `progress_pct` | `float` | 0.0–1.0, real-time progress |

### 2.3 SUPPLIES (Supplier → Warehouse)

Represents an active procurement relationship.

| Property | Type | Description |
|---|---|---|
| `contract_id` | `string` | Procurement contract reference |
| `product_categories` | `string[]` | What goods flow along this edge |
| `avg_lead_time_days` | `integer` | Historical average lead time |
| `reliability_score` | `float` | 0.0–1.0, on-time delivery rate |

### 2.4 SERVES (Warehouse → Retailer)

Represents the distribution relationship from warehouse to retail endpoint.

| Property | Type | Description |
|---|---|---|
| `fulfillment_sla_hrs` | `float` | Committed delivery SLA (hours) |
| `avg_fill_rate` | `float` | 0.0–1.0, order fill rate |
| `priority` | `enum` | `standard`, `express`, `critical` |

---

## 3. Example JSON Representations

### 3.1 Facility Node

```json
{
  "id": "fac-001-supplier-shenzhen",
  "type": "supplier",
  "name": "Shenzhen Electronics Co.",
  "location": { "lat": 22.5431, "lon": 114.0579 },
  "country": "CN",
  "city": "Shenzhen",
  "capacity": 50000,
  "current_utilization": 0.82,
  "operational_status": "operational",
  "risk_score": 0.35,
  "product_categories": ["semiconductors", "pcb_assemblies"],
  "lead_time_days": 14,
  "last_updated": "2026-04-26T04:50:00Z"
}
```

### 3.2 Transportation Leg Node

```json
{
  "id": "leg-sea-001",
  "mode": "sea",
  "origin_facility_id": "fac-001-supplier-shenzhen",
  "destination_facility_id": "fac-003-warehouse-rotterdam",
  "distance_km": 19500.0,
  "expected_time_hrs": 720.0,
  "current_traffic_delay_hrs": 48.0,
  "weather_impact": "moderate",
  "carbon_intensity_kg_per_km": 0.012,
  "cost_per_unit": 2.45,
  "active_shipments": 3,
  "last_updated": "2026-04-26T04:50:00Z"
}
```

### 3.3 Edge — CONNECTS_TO

```json
{
  "from": "fac-001-supplier-shenzhen",
  "to": "fac-003-warehouse-rotterdam",
  "relation": "CONNECTS_TO",
  "leg_ids": ["leg-sea-001", "leg-rail-007"],
  "min_expected_time_hrs": 336.0,
  "total_capacity_units_day": 12000,
  "is_active": true
}
```

### 3.4 Full Subgraph Example

A small 4-node subgraph showing a supplier → cross-dock → warehouse → retailer chain:

```
[Shenzhen Electronics]──sea──▶[Singapore Cross-Dock]──rail──▶[Rotterdam Warehouse]──road──▶[Berlin Retailer]
       (supplier)                  (cross_dock)                  (warehouse)                (retailer)
```

```json
{
  "nodes": [
    { "id": "fac-001", "type": "supplier",   "name": "Shenzhen Electronics",  "city": "Shenzhen"  },
    { "id": "fac-002", "type": "cross_dock", "name": "Singapore Hub",         "city": "Singapore" },
    { "id": "fac-003", "type": "warehouse",  "name": "Rotterdam DC",          "city": "Rotterdam" },
    { "id": "fac-004", "type": "retailer",   "name": "Berlin TechMart",       "city": "Berlin"    }
  ],
  "legs": [
    { "id": "leg-001", "mode": "sea",  "origin": "fac-001", "destination": "fac-002", "expected_time_hrs": 120  },
    { "id": "leg-002", "mode": "rail", "origin": "fac-002", "destination": "fac-003", "expected_time_hrs": 336  },
    { "id": "leg-003", "mode": "road", "origin": "fac-003", "destination": "fac-004", "expected_time_hrs": 8    }
  ],
  "edges": [
    { "from": "fac-001", "to": "fac-002", "relation": "CONNECTS_TO", "leg_ids": ["leg-001"] },
    { "from": "fac-002", "to": "fac-003", "relation": "CONNECTS_TO", "leg_ids": ["leg-002"] },
    { "from": "fac-003", "to": "fac-004", "relation": "SERVES",      "fulfillment_sla_hrs": 12 }
  ]
}
```

---

## 4. Querying the Graph

### 4.1 2-Hop Neighborhood (RedisGraph / Cypher)

RedisGraph supports the openCypher query language. To find all nodes within 2 hops of a given shipment's current facility:

```cypher
-- Find the facility where shipment is currently located
MATCH (current:Facility {id: 'fac-003-warehouse-rotterdam'})

-- Expand 1-2 hops in any direction along CONNECTS_TO edges
MATCH path = (current)-[:CONNECTS_TO*1..2]-(neighbor:Facility)

-- Return distinct neighbors with the path details
RETURN DISTINCT neighbor.id    AS facility_id,
                neighbor.name  AS facility_name,
                neighbor.type  AS facility_type,
                length(path)   AS hops
ORDER BY hops ASC
```

**Including edge attributes** (e.g., to find only low-delay paths):

```cypher
MATCH path = (current:Facility {id: 'fac-003-warehouse-rotterdam'})
             -[e:CONNECTS_TO*1..2]-(neighbor:Facility)
WHERE ALL(edge IN e WHERE edge.is_active = true)
WITH neighbor, e, length(path) AS hops
RETURN neighbor.id,
       neighbor.name,
       hops,
       REDUCE(total = 0.0, edge IN e | total + edge.min_expected_time_hrs) AS total_time_hrs
ORDER BY total_time_hrs ASC
```

### 4.2 2-Hop Neighborhood (RedisJSON + Application Logic)

If using RedisJSON instead of RedisGraph, graph traversal is handled in application code. Store adjacency lists as JSON documents:

```
KEY: adjacency:fac-003
VALUE: {
  "facility_id": "fac-003",
  "neighbors": ["fac-002", "fac-004", "fac-009"]
}
```

Python traversal:

```python
import redis
import json

r = redis.Redis(host='localhost', port=6379, decode_responses=True)

def get_2hop_neighborhood(facility_id: str) -> dict:
    """BFS traversal to find all facilities within 2 hops."""
    visited = set()
    result = {"1_hop": [], "2_hop": []}

    # --- Hop 1 ---
    adj_raw = r.json().get(f"adjacency:{facility_id}")
    if not adj_raw:
        return result
    hop1_neighbors = adj_raw.get("neighbors", [])
    visited.add(facility_id)

    for nid in hop1_neighbors:
        if nid not in visited:
            visited.add(nid)
            facility_data = r.json().get(f"facility:{nid}")
            result["1_hop"].append(facility_data)

    # --- Hop 2 ---
    for nid in hop1_neighbors:
        adj_raw_2 = r.json().get(f"adjacency:{nid}")
        if not adj_raw_2:
            continue
        for nid2 in adj_raw_2.get("neighbors", []):
            if nid2 not in visited:
                visited.add(nid2)
                facility_data = r.json().get(f"facility:{nid2}")
                result["2_hop"].append(facility_data)

    return result
```

---

## 5. Trade-offs: RedisGraph vs RedisJSON

| Dimension | RedisGraph | RedisJSON |
|---|---|---|
| **Query Language** | Cypher (declarative, expressive) | None — traversal logic lives in application code |
| **Graph Traversal** | Native; optimized for multi-hop queries | Manual BFS/DFS in Python; `O(n)` key lookups per hop |
| **Latency (single hop)** | ~0.3–0.8ms | ~0.1–0.3ms per key fetch |
| **Latency (2-hop, 50 nodes)** | ~1–3ms (single Cypher query) | ~5–15ms (multiple round-trips) |
| **Schema Flexibility** | Semi-structured; property graph model | Fully schemaless; any JSON shape per key |
| **Real-time Updates** | Atomic property updates on nodes/edges | `JSON.SET` on specific paths — very fast partial updates |
| **Memory Overhead** | Higher (~2–3× vs raw JSON) due to adjacency matrix | Lower; just JSON blobs + adjacency key lists |
| **Module Status** | ⚠️ **Deprecated** — Redis Ltd. archived RedisGraph in 2023. Successor: [FalkorDB](https://www.falkordb.com/) (community fork) | ✅ Actively maintained, part of Redis Stack |
| **Ecosystem** | Smaller; migration risk | Large; well-integrated with Redis Stack, RedisSearch, etc. |
| **Complex Queries** | Shortest path, pattern matching, aggregations — all built in | Must be implemented manually or via an external graph engine |
| **Pub/Sub Integration** | No native integration | Can trigger keyspace notifications on JSON mutations |

---

## 6. Recommended Approach

### Hybrid: RedisJSON + FalkorDB

Given the deprecation of RedisGraph, we recommend a **hybrid architecture**:

```
┌──────────────────────────────────────────────────────────┐
│                      Redis Stack                         │
│                                                          │
│   ┌──────────────┐          ┌─────────────────────────┐  │
│   │  RedisJSON   │          │      RedisSearch        │  │
│   │              │          │                         │  │
│   │ • Facility   │  index   │ • Full-text search on   │  │
│   │   documents  │────────▶ │   facility names/cities │  │
│   │ • Leg docs   │          │ • Geospatial queries    │  │
│   │ • Adjacency  │          │   on lat/lon            │  │
│   │   lists      │          └─────────────────────────┘  │
│   └──────────────┘                                       │
│                                                          │
└──────────────────────────────────────────────────────────┘
              │
              │  sync / write-through
              ▼
┌──────────────────────────┐
│       FalkorDB            │
│  (RedisGraph successor)   │
│                           │
│  • Cypher queries         │
│  • Multi-hop traversal    │
│  • Shortest path          │
│  • Disruption simulation  │
└──────────────────────────┘
```

**Why this approach:**

1. **RedisJSON** handles the hot path — sub-millisecond reads of individual facility and leg documents. Waypoint updates from Pub/Sub land here first.
2. **FalkorDB** handles complex graph queries — 2-hop neighborhoods, shortest-path rerouting during disruptions, and "what-if" simulations. It syncs from RedisJSON on a write-through or periodic basis.
3. **RedisSearch** adds geospatial indexing (find all facilities within 500km of a disruption epicenter) and full-text search on facility metadata.

### Key Schema Naming Conventions

```
# RedisJSON keys
facility:{facility_id}          → Full facility document
leg:{leg_id}                    → Full transportation leg document
adjacency:{facility_id}         → Neighbor list for graph traversal
shipment:{shipment_id}:position → Current leg and progress

# FalkorDB graph name
nexus_supply_chain              → The main graph instance
```

### Write Path Example

```python
# When a waypoint update arrives from Pub/Sub:
# 1. Update the leg document in RedisJSON
r.json().set(f"leg:{leg_id}", "$.current_traffic_delay_hrs", new_delay)

# 2. Update FalkorDB edge property
graph.query("""
    MATCH (:Facility {id: $origin})-[e:CONNECTS_TO]->(:Facility {id: $dest})
    SET e.current_delay = $delay
""", params={"origin": origin_id, "dest": dest_id, "delay": new_delay})
```

---

> **Next Steps**: Implement `backend/digital_twin/graph_manager.py` to initialize the graph schema, load seed data, and expose query methods used by the API layer.
