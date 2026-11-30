import json
import urllib.request

# 1. Start with 40 completely healthy WLCG sites
sites = [[0.40, 0.30, 0.05, 0.75, 0.02] for _ in range(40)]

# 2. Simulate a sudden server/network crash at Site 0 (Tier-0 Hub)
sites[0] = [0.98, 0.95, 0.90, 0.10, 0.80]

# 3. Send all 40 sites to your live FastAPI /predict endpoint
payload = json.dumps({"node_features": sites, "threshold": 0.5}).encode("utf-8")
req = urllib.request.Request(
    "http://127.0.0.1:8000/predict",
    data=payload,
    headers={"Content-Type": "application/json"},
)

with urllib.request.urlopen(req) as resp:
    result = json.loads(resp.read().decode("utf-8"))

print("Flagged High-Risk Sites:", result["flagged_site_ids"])
print("Site 0 (Crashed Hub) Risk:", result["site_fault_probabilities"][0])
print("Site 1 (Connected Neighbor) Risk:", result["site_fault_probabilities"][1])