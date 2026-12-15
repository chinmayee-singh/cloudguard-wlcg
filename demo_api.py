import json
import sys
import urllib.request
import urllib.error
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
BASE_URL = "http://127.0.0.1:8000"
OUTPUT_DIR = ROOT / "reports" / "api_demo"

def post(endpoint, payload):
    request = urllib.request.Request(
        BASE_URL + endpoint,
        data=json.dumps(payload, default=str).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
            print(f"PASS {endpoint}: HTTP {response.status}")
            return result
    except urllib.error.HTTPError as exc:
        print(f"FAIL {endpoint}: HTTP {exc.code}")
        print(exc.read().decode("utf-8", errors="replace")[:2000])
        raise

def save(name, result):
    path = OUTPUT_DIR / f"{name}.json"
    path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"Saved: {path.relative_to(ROOT)}")

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========== API HEALTH ==========")
    with urllib.request.urlopen(BASE_URL + "/health", timeout=30) as response:
        print(response.read().decode("utf-8"))

    print("\n========== 1. OPERATIONAL PREDICTION ==========")

    test_data = pd.read_parquet(
        ROOT / "data" / "processed" / "test_features.parquet"
    )

    model = XGBClassifier()
    model.load_model(str(
        ROOT / "models" / "xgboost" /
        "will_degrade_15m_xgboost.json"
    ))
    feature_columns = model.get_booster().feature_names

    missing = set(feature_columns) - set(test_data.columns)
    if missing:
        raise RuntimeError(f"Missing model features: {sorted(missing)}")

    # Score locally only to select representative high-risk records.
    probabilities = model.predict_proba(test_data[feature_columns])[:, 1]
    candidates = test_data.assign(
        _selection_score=probabilities
    ).nlargest(100, "_selection_score")

    identifier_columns = [
        "timestamp", "link_id", "source_site",
        "destination_site", "link_type",
    ]
    columns = identifier_columns + feature_columns
    columns = list(dict.fromkeys(columns))

    prediction_result = post("/predict", {
        "target": "will_degrade_15m",
        "features": candidates[columns].to_dict(orient="records"),
    })
    save("01_prediction", prediction_result)

    print("Records:", prediction_result["records_processed"])
    print("Alerts:", prediction_result["alerts_generated"])

    print("\n========== 2. SECURITY DETECTION ==========")

    security_data = pd.read_parquet(
        ROOT / "data" / "synthetic" /
        "integrated_security_events.parquet"
    )

    security_columns = [
        "timestamp", "event_id", "source_service",
        "destination_service", "auth_failures",
        "requests_per_minute", "bytes_sent_mb",
        "unique_destinations",
    ]

    security_result = post("/security/detect", {
        "events": security_data[security_columns].to_dict(orient="records")
    })
    save("02_security", security_result)

    print("Events:", security_result["events_processed"])
    print("Alerts:", security_result["alerts_generated"])

    print("\n========== 3. GRAPH IMPACT ==========")

    impact_result = post("/impact", {
        "affected_service": "storage_site_01",
        "max_hops": 2,
    })
    save("03_impact", impact_result)
    print(json.dumps(impact_result, indent=2, default=str)[:2500])

    print("\n========== 4. MITIGATION SIMULATION ==========")

    mitigation_result = post("/mitigation", {
        "affected_service": "storage_site_01",
        "strategy": "host_isolation",
        "max_hops": 2,
    })
    save("04_mitigation", mitigation_result)
    print(json.dumps(mitigation_result, indent=2, default=str)[:2500])

    print("\n========== 5. INCIDENT CORRELATION ==========")

    security_alerts = security_result["results"]
    operational_alerts = prediction_result["predictions"]

    if not security_alerts or not operational_alerts:
        print("Correlation skipped: one or both input result sets are empty.")
        print("No alerts will be fabricated to force a correlation.")
    else:
        correlation_result = post("/correlate", {
            "security_alerts": security_alerts,
            "operational_alerts": operational_alerts,
            "time_window_minutes": 5,
            "max_graph_hops": 2,
        })
        save("05_correlation", correlation_result)
        for key, value in correlation_result.items():
            if isinstance(value, list):
                print(f"{key}: {len(value)}")

    print("\n========== DEMO FINISHED ==========")
    print("Review reports/api_demo/ for saved endpoint responses.")
    print("All results are based on synthetic research data.")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nDEMO STOPPED: {type(exc).__name__}: {exc}")
        sys.exit(1)
