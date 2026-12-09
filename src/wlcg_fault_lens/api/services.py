
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
from sklearn.ensemble import IsolationForest

from wlcg_fault_lens.impact_analysis.graph_impact import (
    analyze_security_impact,
)
from wlcg_fault_lens.impact_analysis.mitigation import (
    simulate_mitigation,
)
from wlcg_fault_lens.incident_correlation.correlation import (
    correlate_incidents,
)
from wlcg_fault_lens.incident_correlation.operational_alerts import (
    generate_operational_alerts,
)
from wlcg_fault_lens.security.detection import (
    detect_security_events,
    train_detector,
)
from wlcg_fault_lens.security.event_generator import (
    generate_security_events,
)
from wlcg_fault_lens.topology.heterogeneous_generator import (
    generate_heterogeneous_topology,
)


# Resolve project root.
# Local development uses the package location.
# Docker explicitly sets WLCG_PROJECT_ROOT=/app.
PROJECT_ROOT = Path(
    os.environ.get(
        "WLCG_PROJECT_ROOT",
        Path(__file__).resolve().parents[3],
    )
).resolve()

MODEL_DIR = PROJECT_ROOT / "models" / "xgboost"

METRICS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "xgboost_baseline_metrics.csv"
)


def dataframe_records(
    dataframe: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Convert DataFrame records into JSON-safe dictionaries."""

    if dataframe.empty:
        return []

    return json.loads(
        dataframe.to_json(
            orient="records",
            date_format="iso",
        )
    )


def initialize_topology() -> nx.MultiDiGraph:
    """Create the synthetic infrastructure graph once."""

    return generate_heterogeneous_topology(seed=42)


def initialize_security_detector() -> IsolationForest:
    """
    Train the security detector once using normal-only
    synthetic training events.
    """

    training_events = generate_security_events(
        n_events=5000,
        anomaly_fraction=0.0,
        seed=42,
    )

    return train_detector(
        training_events=training_events,
        contamination=0.01,
        random_state=42,
    )


def predict_operational_degradation(
    features: list[dict],
    target: str,
) -> dict:
    """Generate operational predictions using saved XGBoost models."""

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"XGBoost model directory not found: {MODEL_DIR}"
        )

    if not METRICS_PATH.is_file():
        raise FileNotFoundError(
            f"XGBoost metrics file not found: {METRICS_PATH}"
        )

    dataframe = pd.DataFrame(features)

    predictions = generate_operational_alerts(
        features=dataframe,
        target=target,
        model_dir=MODEL_DIR,
        metrics_path=METRICS_PATH,
    )

    alerts = predictions.loc[
        predictions["operational_alert"]
    ]

    return {
        "target": target,
        "records_processed": len(predictions),
        "alerts_generated": len(alerts),
        "predictions": dataframe_records(predictions),
        "alerts": dataframe_records(alerts),
        "synthetic_data_notice": (
            "The model and infrastructure are evaluated using "
            "synthetic data. These predictions are not validated "
            "for production WLCG operations."
        ),
    }


def detect_security_anomalies(
    events: list[dict],
    detector: IsolationForest,
) -> dict:
    """Detect anomalies using the initialized security detector."""

    dataframe = pd.DataFrame(events)

    results = detect_security_events(
        events=dataframe,
        model=detector,
    )

    alerts = results.loc[
        results["detected_anomaly"]
    ]

    return {
        "events_processed": len(results),
        "alerts_generated": len(alerts),
        "alerts": dataframe_records(alerts),
        "results": dataframe_records(results),
        "training_data": "synthetic_normal_only",
        "synthetic_data_notice": (
            "This detector was trained on synthetic normal events "
            "and has not been validated against real WLCG security logs."
        ),
    }


def get_topology_summary(
    infrastructure: nx.MultiDiGraph,
) -> dict:
    """Return a compact summary of the infrastructure graph."""

    node_types: dict[str, int] = {}
    relationship_types: dict[str, int] = {}

    for _, attributes in infrastructure.nodes(data=True):
        node_type = attributes.get("node_type", "unknown")

        node_types[node_type] = (
            node_types.get(node_type, 0) + 1
        )

    for _, _, attributes in infrastructure.edges(data=True):
        relation = attributes.get("relation", "unknown")

        relationship_types[relation] = (
            relationship_types.get(relation, 0) + 1
        )

    return {
        "name": infrastructure.graph.get("name"),
        "seed": infrastructure.graph.get("seed"),
        "nodes": infrastructure.number_of_nodes(),
        "relationships": infrastructure.number_of_edges(),
        "node_types": node_types,
        "relationship_types": relationship_types,
        "synthetic": True,
    }


def analyze_impact(
    infrastructure: nx.MultiDiGraph,
    affected_service: str,
    max_hops: int,
) -> dict:
    """Analyze the graph impact of an affected service."""

    return analyze_security_impact(
        infrastructure=infrastructure,
        affected_service=affected_service,
        max_hops=max_hops,
    )


def run_mitigation(
    infrastructure: nx.MultiDiGraph,
    affected_service: str,
    strategy: str,
    max_hops: int,
) -> dict:
    """Run a graph-based mitigation simulation."""

    return simulate_mitigation(
        infrastructure=infrastructure,
        affected_service=affected_service,
        strategy=strategy,
        max_hops=max_hops,
    )


def correlate_alerts(
    security_alerts: list[dict],
    operational_alerts: list[dict],
    infrastructure: nx.MultiDiGraph,
    time_window_minutes: int,
    max_graph_hops: int,
) -> dict:
    """Correlate security and operational alerts."""

    result = correlate_incidents(
        security_alerts=pd.DataFrame(security_alerts),
        operational_alerts=pd.DataFrame(operational_alerts),
        infrastructure=infrastructure,
        time_window_minutes=time_window_minutes,
        max_graph_hops=max_graph_hops,
    )

    return {
        key: dataframe_records(value)
        for key, value in result.items()
    }
