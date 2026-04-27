import requests
import json

def test_predict():
    url = "http://localhost:8080/predict"
    payload = {
        "shipment_id": "abc-123",
        "current_node": "warehouse_A",
        "destination": "retailer_Z",
        "planned_route": ["node1", "node2", "node3"]
    }
    
    print(f"Sending POST request to {url}")
    print("Payload:", json.dumps(payload, indent=2))
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        
        print("\nResponse Status:", response.status_code)
        print("Response JSON:")
        print(json.dumps(response.json(), indent=2))
        
    except requests.exceptions.ConnectionError:
        print("\nError: Could not connect to the orchestrator. Is the server running?")
    except requests.exceptions.HTTPError as e:
        print(f"\nHTTP Error: {e}")
        print("Response body:", response.text)
    except Exception as e:
        print(f"\nUnexpected error: {e}")

if __name__ == "__main__":
    test_predict()
