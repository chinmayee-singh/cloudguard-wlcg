
from copy import deepcopy

import pytest
import networkx as nx

from wlcg_fault_lens.topology.heterogeneous_generator import (
    generate_heterogeneous_topology,
)
from wlcg_fault_lens.impact_analysis.mitigation import (
    STRATEGIES,
    simulate_isolation,
    simulate_mitigation,
)


@pytest.fixture
def infrastructure():
    return generate_heterogeneous_topology(seed=42)


@pytest.fixture
def original_snapshot(infrastructure):
    return deepcopy(infrastructure)


def test_supported_strategies():
    assert STRATEGIES == (
        "no_mitigation",
        "host_isolation",
        "service_isolation",
    )


@pytest.mark.parametrize(
    "strategy",
    [
        "no_mitigation",
        "host_isolation",
        "service_isolation",
    ],
)
def test_mitigation_returns_expected_fields(infrastructure, strategy):
    result = simulate_mitigation(
        infrastructure,
        affected_service="storage_site_01",
        strategy=strategy,
    )

    expected_fields = {
        "affected_service",
        "host_infrastructure_node",
        "strategy",
        "max_hops",
        "baseline_infrastructure_count",
        "mitigated_infrastructure_count",
        "infrastructure_nodes_avoided",
        "blast_radius_reduction_pct",
        "edges_removed",
        "connected_components_after",
        "synthetic_mapping",
    }

    assert expected_fields.issubset(result.keys())
    assert result["strategy"] == strategy
    assert result["synthetic_mapping"] is True


def test_no_mitigation_does_not_remove_edges(infrastructure):
    result = simulate_mitigation(
        infrastructure,
        affected_service="storage_site_01",
        strategy="no_mitigation",
    )

    assert result["edges_removed"] == 0
    assert (
        result["original_edge_count"]
        == result["remaining_edge_count"]
    )

    assert (
        result["baseline_impacted_infrastructure"]
        == result["mitigated_impacted_infrastructure"]
    )


def test_host_isolation_removes_infrastructure_edges(infrastructure):
    result = simulate_mitigation(
        infrastructure,
        affected_service="storage_site_01",
        strategy="host_isolation",
    )

    assert result["edges_removed"] > 0
    assert (
        result["remaining_edge_count"]
        < result["original_edge_count"]
    )

    assert (
        result["mitigated_infrastructure_count"]
        <= result["baseline_infrastructure_count"]
    )


def test_service_isolation_removes_exactly_one_edge(infrastructure):
    result = simulate_mitigation(
        infrastructure,
        affected_service="storage_site_01",
        strategy="service_isolation",
    )

    assert result["edges_removed"] == 1
    assert (
        result["remaining_edge_count"]
        == result["original_edge_count"] - 1
    )


def test_host_isolation_preserves_service_host_relationships(
    infrastructure,
):
    result = simulate_mitigation(
        infrastructure,
        affected_service="storage_site_01",
        strategy="host_isolation",
    )

    assert "storage_site_01" not in (
        result["services_no_longer_reachable"]
    )



def test_service_isolation_leaves_affected_service_isolated(
    infrastructure,
):
    result = simulate_mitigation(
        infrastructure,
        affected_service="storage_site_01",
        strategy="service_isolation",
    )

    # The source service remains present at distance zero.
    assert (
        "storage_site_01"
        in result["mitigated_impacted_services"]
    )

    # But it cannot reach any infrastructure node.
    assert result["mitigated_infrastructure_count"] == 0

    # No other service should be reachable from the isolated source.
    assert result["mitigated_service_count"] == 1



def test_original_infrastructure_is_not_modified(
    infrastructure,
    original_snapshot,
):
    simulate_mitigation(
        infrastructure,
        affected_service="storage_site_01",
        strategy="host_isolation",
    )

    assert nx.utils.graphs_equal(
        infrastructure,
        original_snapshot,
    )


def test_simulate_isolation_uses_host_isolation(infrastructure):
    result = simulate_isolation(
        infrastructure,
        affected_service="storage_site_01",
    )

    assert result["strategy"] == "host_isolation"
    assert result["mitigation"] == "host_isolation"


def test_invalid_strategy_raises_error(infrastructure):
    with pytest.raises(ValueError, match="Unknown strategy"):
        simulate_mitigation(
            infrastructure,
            affected_service="storage_site_01",
            strategy="invalid_strategy",
        )


def test_invalid_service_raises_error(infrastructure):
    with pytest.raises((ValueError, KeyError)):
        simulate_mitigation(
            infrastructure,
            affected_service="unknown_service",
            strategy="host_isolation",
        )


def test_negative_max_hops_raises_error(infrastructure):
    with pytest.raises(ValueError):
        simulate_mitigation(
            infrastructure,
            affected_service="storage_site_01",
            strategy="host_isolation",
            max_hops=-1,
        )
