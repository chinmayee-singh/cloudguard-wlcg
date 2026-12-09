
import pandas as pd
import pytest

from wlcg_fault_lens.topology.heterogeneous_generator import (
    generate_heterogeneous_topology,
)
from wlcg_fault_lens.incident_correlation.correlation import (
    build_service_link_mapping,
    correlate_incidents,
    validate_inputs,
)


@pytest.fixture
def topology():
    return generate_heterogeneous_topology(seed=42)


@pytest.fixture
def service_and_link(topology):
    mapping = build_service_link_mapping(topology, max_hops=2)

    for service, links in mapping.items():
        if links:
            return service, links[0]

    pytest.fail("No service-to-link mapping was generated.")


def make_security_alert(
    service,
    timestamp="2026-01-01 12:00:00",
    event_id="SEC-001",
    risk_score=2.0,
    severity="high",
    detected=True,
):
    return pd.DataFrame([{
        "timestamp": timestamp,
        "event_id": event_id,
        "source_service": service,
        "destination_service": service,
        "detected_anomaly": detected,
        "severity": severity,
        "anomaly_score": 1.5,
        "risk_score": risk_score,
    }])


def make_operational_alert(
    link,
    timestamp="2026-01-01 12:00:00",
    probability=0.9,
    threshold=0.5,
    alert=True,
):
    return pd.DataFrame([{
        "timestamp": timestamp,
        "link_id": link,
        "prediction_target": "will_degrade_15m",
        "predicted_probability": probability,
        "decision_threshold": threshold,
        "operational_alert": alert,
    }])


def test_service_link_mapping_contains_all_services(topology):
    mapping = build_service_link_mapping(topology)

    assert mapping
    assert all(isinstance(links, list) for links in mapping.values())


def test_service_link_mapping_is_deterministic(topology):
    first = build_service_link_mapping(topology)
    second = build_service_link_mapping(topology)

    assert first == second


def test_service_link_mapping_rejects_negative_hops(topology):
    with pytest.raises(ValueError, match="max_hops"):
        build_service_link_mapping(topology, max_hops=-1)


def test_valid_inputs_are_accepted():
    security = make_security_alert("authentication")
    operational = make_operational_alert("link_001")

    validate_inputs(security, operational)


def test_empty_security_alerts_are_rejected():
    security = pd.DataFrame()
    operational = make_operational_alert("link_001")

    with pytest.raises(ValueError, match="Security alerts"):
        validate_inputs(security, operational)


def test_empty_operational_alerts_are_rejected():
    security = make_security_alert("authentication")
    operational = pd.DataFrame()

    with pytest.raises(ValueError, match="Operational alerts"):
        validate_inputs(security, operational)


def test_missing_security_columns_are_rejected():
    security = pd.DataFrame({"timestamp": ["2026-01-01"]})
    operational = make_operational_alert("link_001")

    with pytest.raises(ValueError, match="Missing security columns"):
        validate_inputs(security, operational)


def test_missing_operational_columns_are_rejected():
    security = make_security_alert("authentication")
    operational = pd.DataFrame({"timestamp": ["2026-01-01"]})

    with pytest.raises(ValueError, match="Missing operational columns"):
        validate_inputs(security, operational)


def test_matching_alerts_are_correlated(topology, service_and_link):
    service, link = service_and_link

    security = make_security_alert(service)
    operational = make_operational_alert(link)

    result = correlate_incidents(
        security,
        operational,
        topology,
    )

    matched = result["matched_correlations"]

    assert len(matched) == 1
    assert matched.iloc[0]["event_id"] == "SEC-001"
    assert matched.iloc[0]["link_id"] == link
    assert matched.iloc[0]["association_type"] == (
        "temporal_topological_association"
    )


def test_match_contains_time_difference(topology, service_and_link):
    service, link = service_and_link

    security = make_security_alert(
        service,
        timestamp="2026-01-01 12:00:00",
    )
    operational = make_operational_alert(
        link,
        timestamp="2026-01-01 12:03:00",
    )

    result = correlate_incidents(
        security,
        operational,
        topology,
        time_window_minutes=5,
    )

    matched = result["matched_correlations"]

    assert len(matched) == 1
    assert matched.iloc[0]["time_difference_minutes"] == -3.0


def test_alerts_outside_time_window_do_not_match(
    topology,
    service_and_link,
):
    service, link = service_and_link

    security = make_security_alert(
        service,
        timestamp="2026-01-01 12:00:00",
    )
    operational = make_operational_alert(
        link,
        timestamp="2026-01-01 12:10:00",
    )

    result = correlate_incidents(
        security,
        operational,
        topology,
        time_window_minutes=5,
    )

    assert result["matched_correlations"].empty
    assert len(result["unmatched_security_alerts"]) == 1
    assert len(result["unmatched_operational_alerts"]) == 1


def test_non_alert_rows_are_filtered(topology, service_and_link):
    service, link = service_and_link

    security = make_security_alert(service, detected=False)
    operational = make_operational_alert(link)

    result = correlate_incidents(
        security,
        operational,
        topology,
    )

    assert result["matched_correlations"].empty
    assert result["unmatched_security_alerts"].empty


def test_non_operational_alert_rows_are_filtered(
    topology,
    service_and_link,
):
    service, link = service_and_link

    security = make_security_alert(service)
    operational = make_operational_alert(link, alert=False)

    result = correlate_incidents(
        security,
        operational,
        topology,
    )

    assert result["matched_correlations"].empty
    assert result["unmatched_operational_alerts"].empty


def test_operational_alert_is_matched_at_most_once(
    topology,
    service_and_link,
):
    service, link = service_and_link

    security = pd.concat([
        make_security_alert(
            service,
            event_id="SEC-001",
            risk_score=1.0,
        ),
        make_security_alert(
            service,
            event_id="SEC-002",
            risk_score=3.0,
        ),
    ], ignore_index=True)

    operational = make_operational_alert(link)

    result = correlate_incidents(
        security,
        operational,
        topology,
    )

    matched = result["matched_correlations"]

    assert len(matched) == 1
    assert matched["operational_alert_id"].nunique() == 1
    assert len(result["unmatched_security_alerts"]) == 1


def test_high_security_and_operational_alerts_are_critical(
    topology,
    service_and_link,
):
    service, link = service_and_link

    security = make_security_alert(service, severity="high")
    operational = make_operational_alert(
        link,
        probability=0.9,
        threshold=0.5,
    )

    result = correlate_incidents(
        security,
        operational,
        topology,
    )

    assert result["matched_correlations"].iloc[0][
        "combined_severity"
    ] == "critical"


def test_high_security_alert_alone_is_high(
    topology,
    service_and_link,
):
    service, link = service_and_link

    security = make_security_alert(service, severity="high")
    operational = make_operational_alert(
        link,
        probability=0.4,
        threshold=0.5,
    )

    result = correlate_incidents(
        security,
        operational,
        topology,
    )

    assert result["matched_correlations"].iloc[0][
        "combined_severity"
    ] == "high"


def test_medium_combined_severity(topology, service_and_link):
    service, link = service_and_link

    security = make_security_alert(service, severity="medium")
    operational = make_operational_alert(
        link,
        probability=0.4,
        threshold=0.5,
    )

    result = correlate_incidents(
        security,
        operational,
        topology,
    )

    assert result["matched_correlations"].iloc[0][
        "combined_severity"
    ] == "medium"


def test_negative_time_window_is_rejected(
    topology,
    service_and_link,
):
    service, link = service_and_link

    with pytest.raises(ValueError, match="time_window_minutes"):
        correlate_incidents(
            make_security_alert(service),
            make_operational_alert(link),
            topology,
            time_window_minutes=-1,
        )


def test_invalid_security_timestamp_is_rejected(
    topology,
    service_and_link,
):
    service, link = service_and_link

    security = make_security_alert(service)
    security.loc[0, "timestamp"] = "not-a-date"

    with pytest.raises(ValueError, match="Security timestamps"):
        correlate_incidents(
            security,
            make_operational_alert(link),
            topology,
        )


def test_invalid_operational_timestamp_is_rejected(
    topology,
    service_and_link,
):
    service, link = service_and_link

    operational = make_operational_alert(link)
    operational.loc[0, "timestamp"] = "not-a-date"

    with pytest.raises(ValueError, match="Operational timestamps"):
        correlate_incidents(
            make_security_alert(service),
            operational,
            topology,
        )


def test_timezone_mismatch_is_rejected(
    topology,
    service_and_link,
):
    service, link = service_and_link

    security = make_security_alert(
        service,
        timestamp="2026-01-01T12:00:00+00:00",
    )
    operational = make_operational_alert(
        link,
        timestamp="2026-01-01T12:00:00",
    )

    with pytest.raises(ValueError, match="same timezone"):
        correlate_incidents(
            security,
            operational,
            topology,
        )


def test_duplicate_security_event_ids_are_deduplicated(
    topology,
    service_and_link,
):
    service, link = service_and_link

    security = pd.concat([
        make_security_alert(service, event_id="SEC-001"),
        make_security_alert(service, event_id="SEC-001"),
    ], ignore_index=True)

    result = correlate_incidents(
        security,
        make_operational_alert(link),
        topology,
    )

    assert result["matched_correlations"]["event_id"].nunique() <= 1


def test_unmatched_operational_alerts_are_returned(
    topology,
    service_and_link,
):
    service, link = service_and_link

    security = make_security_alert(service)

    operational = pd.concat([
        make_operational_alert(link),
        make_operational_alert(
            "unrelated_link",
            timestamp="2026-01-01 12:00:00",
        ),
    ], ignore_index=True)

    result = correlate_incidents(
        security,
        operational,
        topology,
    )

    assert len(result["unmatched_operational_alerts"]) >= 1
