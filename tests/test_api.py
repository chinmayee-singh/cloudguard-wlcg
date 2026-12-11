
import pytest
from fastapi.testclient import TestClient

from wlcg_fault_lens.api.main import app


@pytest.fixture(scope="module")
def client():
    """Start the application once for the API test module."""

    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["project"] == "CloudGuard-WLCG"
    assert data["status"] == "running"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["topology_initialized"] is True
    assert data["security_detector_initialized"] is True


def test_topology_endpoint(client):
    response = client.get("/topology")

    assert response.status_code == 200

    data = response.json()

    assert data["synthetic"] is True
    assert data["nodes"] > 0
    assert data["relationships"] > 0

    assert data["node_types"]["site"] == 150
    assert data["node_types"]["network_link"] == 298
    assert data["node_types"]["storage_endpoint"] == 150


def test_impact_endpoint(client):
    response = client.post(
        "/impact",
        json={
            "affected_service": "storage_site_01",
            "max_hops": 2,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["affected_service"] == "storage_site_01"
    assert "impacted_services" in data
    assert "impacted_infrastructure" in data
    assert "impacted_infrastructure_count" in data


def test_mitigation_endpoint(client):
    response = client.post(
        "/mitigation",
        json={
            "affected_service": "storage_site_01",
            "strategy": "host_isolation",
            "max_hops": 2,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["strategy"] == "host_isolation"
    assert "blast_radius_reduction_pct" in data
    assert "edges_removed" in data


def test_security_detection_endpoint(client):
    response = client.post(
        "/security/detect",
        json={
            "events": [
                {
                    "auth_failures": 1,
                    "requests_per_minute": 35,
                    "bytes_sent_mb": 20,
                    "unique_destinations": 2,
                },
                {
                    "auth_failures": 15,
                    "requests_per_minute": 90,
                    "bytes_sent_mb": 25,
                    "unique_destinations": 3,
                },
            ]
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["events_processed"] == 2
    assert "alerts_generated" in data
    assert "alerts" in data
    assert "results" in data
    assert data["training_data"] == "synthetic_normal_only"


def test_unknown_service_returns_422(client):
    response = client.post(
        "/impact",
        json={
            "affected_service": "unknown_service",
            "max_hops": 2,
        },
    )

    assert response.status_code == 422


def test_invalid_mitigation_strategy_returns_422(client):
    response = client.post(
        "/mitigation",
        json={
            "affected_service": "storage_site_01",
            "strategy": "invalid_strategy",
            "max_hops": 2,
        },
    )

    assert response.status_code == 422


def test_negative_hop_limit_returns_422(client):
    response = client.post(
        "/impact",
        json={
            "affected_service": "storage_site_01",
            "max_hops": -1,
        },
    )

    assert response.status_code == 422


def test_empty_security_events_returns_422(client):
    response = client.post(
        "/security/detect",
        json={"events": []},
    )

    assert response.status_code == 422


def test_empty_prediction_features_returns_422(client):
    response = client.post(
        "/predict",
        json={
            "target": "will_degrade_15m",
            "features": [],
        },
    )

    assert response.status_code == 422


def test_prometheus_metrics_endpoint(client):
    # Generate a request that should be recorded.
    health_response = client.get("/health")
    assert health_response.status_code == 200

    # Scrape the Prometheus endpoint.
    response = client.get("/metrics")

    assert response.status_code == 200

    metrics = response.text

    assert "cloudguard_http_requests_total" in metrics
    assert "cloudguard_http_request_duration_seconds" in metrics
    assert 'endpoint="/health"' in metrics