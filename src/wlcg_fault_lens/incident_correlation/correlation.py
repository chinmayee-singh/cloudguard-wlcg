
from __future__ import annotations

import networkx as nx
import pandas as pd


SECURITY_REQUIRED = {
    "timestamp",
    "event_id",
    "source_service",
    "destination_service",
    "detected_anomaly",
    "severity",
    "anomaly_score",
    "risk_score",
}

OPERATIONAL_REQUIRED = {
    "timestamp",
    "link_id",
    "prediction_target",
    "predicted_probability",
    "decision_threshold",
    "operational_alert",
}


def validate_inputs(
    security_alerts: pd.DataFrame,
    operational_alerts: pd.DataFrame,
) -> None:
    if security_alerts.empty:
        raise ValueError("Security alerts dataset is empty.")

    if operational_alerts.empty:
        raise ValueError("Operational alerts dataset is empty.")

    missing_security = SECURITY_REQUIRED - set(security_alerts.columns)
    missing_operational = OPERATIONAL_REQUIRED - set(
        operational_alerts.columns
    )

    if missing_security:
        raise ValueError(
            f"Missing security columns: {sorted(missing_security)}"
        )

    if missing_operational:
        raise ValueError(
            f"Missing operational columns: {sorted(missing_operational)}"
        )


def build_service_link_mapping(
    infrastructure: nx.MultiDiGraph,
    max_hops: int = 2,
) -> dict[str, list[str]]:
    """
    Map synthetic services to reachable network links.

    Service placement is defined by the existing synthetic
    service dependency graph.

    Links are selected using shortest-path distance from
    the infrastructure host.
    """

    if max_hops < 0:
        raise ValueError("max_hops cannot be negative.")

    from wlcg_fault_lens.impact_analysis.graph_impact import (
        build_service_dependency_graph,
    )

    graph = build_service_dependency_graph(infrastructure)

    mapping = {}

    services = sorted(
        node
        for node, attributes in graph.nodes(data=True)
        if attributes.get("node_type") == "service"
    )

    for service in services:

        host = graph.nodes[service]["host_infrastructure_node"]

        distances = nx.single_source_shortest_path_length(
            graph,
            source=host,
            cutoff=max_hops,
        )

        links = sorted(
            node
            for node in distances
            if graph.nodes[node].get("node_type") == "network_link"
        )

        mapping[service] = links

    return mapping


def correlate_incidents(
    security_alerts: pd.DataFrame,
    operational_alerts: pd.DataFrame,
    infrastructure: nx.MultiDiGraph,
    time_window_minutes: int = 5,
    max_graph_hops: int = 2,
) -> dict[str, pd.DataFrame]:
    """
    Correlate security anomalies with operational degradation alerts.

    A match requires:
      1. A shared graph-relevant network link.
      2. Temporal proximity within the configured time window.

    Each operational alert is assigned to at most one security
    event in this initial one-to-one matching implementation.

    Correlations represent temporal and topological associations,
    not proven causal relationships.
    """

    validate_inputs(security_alerts, operational_alerts)

    if time_window_minutes < 0:
        raise ValueError("time_window_minutes cannot be negative.")

    security = security_alerts.copy()
    operational = operational_alerts.copy()

    # ---------------------------------------------------------
    # 1. Validate and normalize timestamps
    # ---------------------------------------------------------

    security["timestamp"] = pd.to_datetime(
        security["timestamp"],
        errors="coerce",
    )

    operational["timestamp"] = pd.to_datetime(
        operational["timestamp"],
        errors="coerce",
    )

    if security["timestamp"].isna().any():
        raise ValueError(
            "Security timestamps contain invalid values."
        )

    if operational["timestamp"].isna().any():
        raise ValueError(
            "Operational timestamps contain invalid values."
        )

    # Require consistent timezone handling.
    if (
        security["timestamp"].dt.tz != operational["timestamp"].dt.tz
    ):
        raise ValueError(
            "Security and operational timestamps must use "
            "the same timezone convention."
        )

    # ---------------------------------------------------------
    # 2. Keep detected alerts only
    # ---------------------------------------------------------

    security = security[
        security["detected_anomaly"].fillna(False).astype(bool)
    ].copy()

    operational = operational[
        operational["operational_alert"].fillna(False).astype(bool)
    ].copy()

    if security.empty or operational.empty:
        return {
            "matched_correlations": pd.DataFrame(),
            "unmatched_security_alerts": security.reset_index(drop=True),
            "unmatched_operational_alerts": operational.reset_index(
                drop=True
            ),
        }

    # An event ID should identify one security event.
    security = security.drop_duplicates(
        subset=["event_id"],
        keep="first",
    ).copy()

    # ---------------------------------------------------------
    # 3. Assign stable operational alert IDs
    # ---------------------------------------------------------

    operational = operational.reset_index(drop=True).copy()

    operational["operational_alert_id"] = [
        f"OP-{index:07d}"
        for index in range(len(operational))
    ]

    # ---------------------------------------------------------
    # 4. Build graph-based service-to-link mapping
    # ---------------------------------------------------------

    service_links = build_service_link_mapping(
        infrastructure=infrastructure,
        max_hops=max_graph_hops,
    )

    # ---------------------------------------------------------
    # 5. Expand security events by source/destination service
    # ---------------------------------------------------------

    candidate_frames = []

    for role, service_column in [
        ("source", "source_service"),
        ("destination", "destination_service"),
    ]:

        subset = security[
            [
                "timestamp",
                "event_id",
                service_column,
                "severity",
                "anomaly_score",
                "risk_score",
            ]
        ].copy()

        subset = subset.rename(
            columns={
                service_column: "related_service",
            }
        )

        subset["service_role"] = role

        subset["related_links"] = subset[
            "related_service"
        ].map(service_links)

        subset = subset.explode("related_links")

        subset = subset.dropna(
            subset=["related_links"]
        )

        subset = subset.rename(
            columns={
                "related_links": "link_id",
            }
        )

        candidate_frames.append(subset)

    candidates = pd.concat(
        candidate_frames,
        ignore_index=True,
    )

    # Avoid duplicate candidates for the same event/service/link.
    candidates = candidates.drop_duplicates(
        subset=[
            "event_id",
            "related_service",
            "link_id",
        ]
    )

    if candidates.empty:
        return {
            "matched_correlations": pd.DataFrame(),
            "unmatched_security_alerts": security.reset_index(drop=True),
            "unmatched_operational_alerts": operational.reset_index(
                drop=True
            ),
        }

    # ---------------------------------------------------------
    # 6. Prepare operational alert records
    # ---------------------------------------------------------

    operational_for_join = operational[
        [
            "operational_alert_id",
            "timestamp",
            "link_id",
            "prediction_target",
            "predicted_probability",
            "decision_threshold",
        ]
    ].copy()

    # Preserve both timestamps explicitly.
    candidates = candidates.rename(
        columns={
            "timestamp": "security_timestamp",
        }
    )

    operational_for_join = operational_for_join.rename(
        columns={
            "timestamp": "operational_timestamp",
        }
    )

    # merge_asof requires the same temporal join-column name.
    candidates = candidates.rename(
        columns={
            "security_timestamp": "timestamp",
        }
    )

    operational_for_join = operational_for_join.rename(
        columns={
            "operational_timestamp": "timestamp",
        }
    )

    candidates = candidates.sort_values(
        ["timestamp", "link_id", "event_id"]
    ).reset_index(drop=True)

    operational_for_join = operational_for_join.sort_values(
        ["timestamp", "link_id", "operational_alert_id"]
    ).reset_index(drop=True)

    # ---------------------------------------------------------
    # 7. Find nearest operational alert on the same link
    # ---------------------------------------------------------

    matched = pd.merge_asof(
        candidates,
        operational_for_join,
        on="timestamp",
        by="link_id",
        direction="nearest",
        tolerance=pd.Timedelta(
            minutes=time_window_minutes
        ),
        suffixes=("_security", "_operational"),
    )

    matched = matched.dropna(
        subset=["operational_alert_id"]
    ).copy()

    # Recover the actual operational timestamp.
    operational_time_lookup = operational.set_index(
        "operational_alert_id"
    )["timestamp"]

    matched["operational_timestamp"] = matched[
        "operational_alert_id"
    ].map(operational_time_lookup)

    matched["security_timestamp"] = matched["timestamp"]

    matched["time_difference_minutes"] = (
        matched["security_timestamp"]
        - matched["operational_timestamp"]
    ).dt.total_seconds() / 60.0

    # ---------------------------------------------------------
    # 8. Enforce one-to-one operational alert matching
    # ---------------------------------------------------------

    # A security event can have several candidate links.
    # An operational alert is assigned only once.
    matched["absolute_time_difference"] = (
        matched["time_difference_minutes"].abs()
    )

    matched = matched.sort_values(
        [
            "absolute_time_difference",
            "risk_score",
            "event_id",
        ],
        ascending=[True, False, True],
    )

    matched = matched.drop_duplicates(
        subset=["operational_alert_id"],
        keep="first",
    )

    # ---------------------------------------------------------
    # 9. Assign transparent combined severity
    # ---------------------------------------------------------

    matched["association_type"] = (
        "temporal_topological_association"
    )

    security_high = matched["severity"].eq("high")

    operational_high = (
        matched["predicted_probability"]
        >= matched["decision_threshold"]
    )

    matched["combined_severity"] = "medium"

    matched.loc[
        security_high | operational_high,
        "combined_severity",
    ] = "high"

    matched.loc[
        security_high & operational_high,
        "combined_severity",
    ] = "critical"

    matched = matched.drop(
        columns=["absolute_time_difference"]
    )

    # ---------------------------------------------------------
    # 10. Identify unmatched security alerts
    # ---------------------------------------------------------

    matched_security_ids = set(
        matched["event_id"]
    )

    unmatched_security = security[
        ~security["event_id"].isin(matched_security_ids)
    ].copy()

    # ---------------------------------------------------------
    # 11. Identify unmatched operational alerts
    # ---------------------------------------------------------

    matched_operational_ids = set(
        matched["operational_alert_id"]
    )

    unmatched_operational = operational[
        ~operational["operational_alert_id"].isin(
            matched_operational_ids
        )
    ].copy()

    # ---------------------------------------------------------
    # 12. Return all three datasets
    # ---------------------------------------------------------

    return {
        "matched_correlations": matched.reset_index(drop=True),
        "unmatched_security_alerts": unmatched_security.reset_index(
            drop=True
        ),
        "unmatched_operational_alerts": unmatched_operational.reset_index(
            drop=True
        ),
    }
