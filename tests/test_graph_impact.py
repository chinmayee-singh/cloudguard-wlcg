
import networkx as nx
import pytest

from wlcg_fault_lens.topology.heterogeneous_generator import (
    generate_heterogeneous_topology,
)
from wlcg_fault_lens.impact_analysis.graph_impact import (
    SERVICES,
    analyze_security_impact,
    build_service_dependency_graph,
)


@pytest.fixture
def infrastructure():
    return generate_heterogeneous_topology(seed=42)


def test_all_expected_services_are_created(infrastructure):
    graph = build_service_dependency_graph(infrastructure)

    service_nodes = sorted(
        node
        for node, attributes in graph.nodes(data=True)
        if attributes.get("node_type") == "service"
    )

    assert service_nodes == sorted(SERVICES)
    assert len(service_nodes) == 8


def test_service_nodes_have_host_relationships(infrastructure):
    graph = build_service_dependency_graph(infrastructure)

    for service in SERVICES:
        assert service in graph
        assert graph.nodes[service]["node_type"] == "service"

        host = graph.nodes[service]["host_infrastructure_node"]

        assert host in graph
        assert graph.has_edge(service, host)
        assert graph.edges[service, host]["relation"] == "HOSTED_ON"


def test_service_mapping_is_marked_synthetic(infrastructure):
    graph = build_service_dependency_graph(infrastructure)

    assert graph.graph["synthetic_service_mapping"] is True

    for service in SERVICES:
        assert graph.nodes[service]["synthetic"] is True


def test_dependency_graph_is_undirected(infrastructure):
    graph = build_service_dependency_graph(infrastructure)

    assert isinstance(graph, nx.Graph)
    assert not graph.is_directed()


def test_infrastructure_nodes_are_preserved(infrastructure):
    graph = build_service_dependency_graph(infrastructure)

    for node, attributes in infrastructure.nodes(data=True):
        assert node in graph

        for key, value in attributes.items():
            assert graph.nodes[node][key] == value


def test_infrastructure_edges_are_preserved(infrastructure):
    graph = build_service_dependency_graph(infrastructure)

    for source, destination in infrastructure.edges():
        assert graph.has_edge(source, destination)


def test_original_infrastructure_is_not_modified(infrastructure):
    original_nodes = list(infrastructure.nodes(data=True))
    original_edges = list(infrastructure.edges(data=True))
    original_graph_attributes = dict(infrastructure.graph)

    build_service_dependency_graph(infrastructure)

    assert list(infrastructure.nodes(data=True)) == original_nodes
    assert list(infrastructure.edges(data=True)) == original_edges
    assert infrastructure.graph == original_graph_attributes


def test_impact_analysis_returns_expected_fields(infrastructure):
    result = analyze_security_impact(
        infrastructure,
        affected_service="storage_site_01",
        max_hops=2,
    )

    expected_fields = {
        "affected_service",
        "host_infrastructure_node",
        "max_hops",
        "impacted_services",
        "impacted_infrastructure",
        "impacted_service_count",
        "impacted_infrastructure_count",
        "infrastructure_type_counts",
        "synthetic_mapping",
    }

    assert expected_fields.issubset(result.keys())
    assert result["affected_service"] == "storage_site_01"
    assert result["max_hops"] == 2
    assert result["synthetic_mapping"] is True


def test_impact_counts_match_returned_nodes(infrastructure):
    result = analyze_security_impact(
        infrastructure,
        affected_service="storage_site_01",
        max_hops=2,
    )

    assert (
        result["impacted_service_count"]
        == len(result["impacted_services"])
    )

    assert (
        result["impacted_infrastructure_count"]
        == len(result["impacted_infrastructure"])
    )


def test_affected_service_is_in_impacted_services(infrastructure):
    result = analyze_security_impact(
        infrastructure,
        affected_service="storage_site_01",
        max_hops=2,
    )

    # Impact traversal starts from the service's host.
    # The service itself is connected to that host.
    assert "storage_site_01" in result["impacted_services"]


def test_zero_hops_includes_only_host_infrastructure(infrastructure):
    result = analyze_security_impact(
        infrastructure,
        affected_service="storage_site_01",
        max_hops=0,
    )

    assert result["impacted_infrastructure_count"] == 1

    assert (
        result["impacted_infrastructure"]
        == [result["host_infrastructure_node"]]
    )

    assert result["impacted_services"] == []


def test_larger_hop_limit_does_not_reduce_impact(infrastructure):
    short_range = analyze_security_impact(
        infrastructure,
        affected_service="storage_site_01",
        max_hops=1,
    )

    long_range = analyze_security_impact(
        infrastructure,
        affected_service="storage_site_01",
        max_hops=3,
    )

    assert (
        set(short_range["impacted_infrastructure"])
        <= set(long_range["impacted_infrastructure"])
    )

    assert (
        set(short_range["impacted_services"])
        <= set(long_range["impacted_services"])
    )


def test_infrastructure_type_counts_are_consistent(infrastructure):
    result = analyze_security_impact(
        infrastructure,
        affected_service="storage_site_01",
        max_hops=2,
    )

    assert (
        sum(result["infrastructure_type_counts"].values())
        == result["impacted_infrastructure_count"]
    )


def test_unknown_service_raises_error(infrastructure):
    with pytest.raises(ValueError, match="Unknown service"):
        analyze_security_impact(
            infrastructure,
            affected_service="unknown_service",
        )


def test_infrastructure_node_cannot_be_used_as_service(infrastructure):
    graph = build_service_dependency_graph(infrastructure)

    site_node = next(
        node
        for node, attributes in graph.nodes(data=True)
        if attributes.get("node_type") == "site"
    )

    with pytest.raises(ValueError, match="is not a service node"):
        analyze_security_impact(
            infrastructure,
            affected_service=site_node,
        )


def test_negative_hop_limit_raises_error(infrastructure):
    with pytest.raises(ValueError, match="max_hops"):
        analyze_security_impact(
            infrastructure,
            affected_service="storage_site_01",
            max_hops=-1,
        )


def test_empty_infrastructure_raises_error():
    empty_graph = nx.MultiDiGraph()

    with pytest.raises(ValueError, match="must contain sites"):
        build_service_dependency_graph(empty_graph)


def test_missing_storage_endpoint_raises_error(infrastructure):
    graph = infrastructure.copy()

    endpoint_nodes = [
        node
        for node, attributes in graph.nodes(data=True)
        if attributes.get("node_type") == "storage_endpoint"
    ]

    graph.remove_nodes_from(endpoint_nodes)

    with pytest.raises(ValueError, match="storage endpoints"):
        build_service_dependency_graph(graph)
