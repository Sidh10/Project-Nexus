import requests
import json
import concurrent.futures

BASE = 'http://localhost:8080'
errors = []
results = []

# 1. Health check
try:
    r = requests.get(f'{BASE}/health', timeout=5)
    assert r.status_code == 200 and r.json()['status'] == 'ok'
    results.append('PASS  GET /health -> 200 OK')
except Exception as e:
    errors.append(f'FAIL  GET /health: {e}')

# 2. High-risk shipment (node1 in route triggers hardcoded 0.85 + reroute)
payload1 = {
    'shipment_id': 'SHP-1001',
    'current_node': 'Port of Los Angeles',
    'destination': 'Retail Hub Chicago',
    'planned_route': ['node1', 'node2', 'node3']
}
try:
    r = requests.post(f'{BASE}/predict', json=payload1, timeout=20)
    d = r.json()
    assert r.status_code == 200, f"Status {r.status_code}"
    assert d['risk_score'] == 0.85, f"Expected 0.85 got {d['risk_score']}"
    assert d['recommended_action'] != '', "Expected a reroute action"
    assert 'timestamp' in d
    results.append(f"PASS  POST /predict (high-risk) -> risk={d['risk_score']}, delay={d['expected_delay_minutes']}min")
    results.append(f"      action   : {d['recommended_action']}")
    results.append(f"      explain  : {d['explanation'][:90]}...")
    results.append(f"      timestamp: {d['timestamp']}")
except Exception as e:
    errors.append(f'FAIL  POST /predict (high-risk): {e}')

# 3. Low-risk shipment (no 'node1' in route → random risk from untrained model)
payload2 = {
    'shipment_id': 'SHP-1002',
    'current_node': 'Warehouse Dallas',
    'destination': 'Store Austin',
    'planned_route': ['hub_tx', 'local_a1']
}
try:
    r = requests.post(f'{BASE}/predict', json=payload2, timeout=20)
    d = r.json()
    assert r.status_code == 200
    results.append(f"PASS  POST /predict (low-risk)  -> risk={d['risk_score']}, action='{d['recommended_action']}'")
except Exception as e:
    errors.append(f'FAIL  POST /predict (low-risk): {e}')

# 4. Malformed payload → 422
try:
    r = requests.post(f'{BASE}/predict', json={'shipment_id': 'x'}, timeout=5)
    assert r.status_code == 422, f"Expected 422, got {r.status_code}"
    results.append('PASS  POST /predict (bad payload)  -> 422 Unprocessable Entity')
except Exception as e:
    errors.append(f'FAIL  POST /predict (bad payload): {e}')

# 5. Concurrency: 5 parallel requests
def call(i):
    r = requests.post(f'{BASE}/predict', json={
        'shipment_id': f'SHP-200{i}',
        'current_node': 'NodeA',
        'destination': 'NodeB',
        'planned_route': [f'leg_{i}']
    }, timeout=20)
    return r.status_code

try:
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        codes = list(ex.map(call, range(5)))
    assert all(c == 200 for c in codes), f"Got non-200: {codes}"
    results.append(f'PASS  Concurrency (5 parallel)      -> all {codes}')
except Exception as e:
    errors.append(f'FAIL  Concurrency test: {e}')

# Summary
print()
print('=' * 55)
print('  ORCHESTRATOR END-TO-END REPORT')
print('=' * 55)
for line in results:
    print(line)

if errors:
    print()
    print('ERRORS FOUND:')
    for e in errors:
        print(e)
    raise SystemExit(1)
else:
    print()
    print(f'All {len([r for r in results if r.startswith("PASS")])} assertions passed. No errors.')
