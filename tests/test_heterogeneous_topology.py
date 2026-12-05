
import networkx as nx

from wlcg_fault_lens.topology.heterogeneous_generator import (
    generate_heterogeneous_topology,
)


def test_node_counts():
    graph = generate_heterogeneous_topology()

    node_types = [
        data["node_type"]
        for _, data in graph.nodes(data=True)
    ]

    assert node_types.count("site") == 150
    assert node_types.count("network_link") == 298
    assert node_types.count("storage_endpoint") == 150


def test_graph_is_weakly_connected():
    graph = generate_heterogeneous_topology()

    assert nx.is_weakly_connected(graph)


def test_every_site_has_storage_endpoint():
    graph = generate_heterogeneous_topology()

    for node, data in graph.nodes(data=True):
        if data["node_type"] == "site":
            endpoint = f"SE-{node}"

            assert endpoint in graph
            assert graph.nodes[endpoint]["node_type"] == "storage_endpoint"


def test_every_network_link_has_two_endpoints():
    graph = generate_heterogeneous_topology()

    for node, data in graph.nodes(data=True):
        if data["node_type"] == "network_link":
            source = data["source_site"]
            destination = data["destination_site"]

            assert graph.has_edge(source, node)
            assert graph.has_edge(destination, node)


def test_seed_reproducibility():
    graph1 = generate_heterogeneous_topology(seed=42)
    graph2 = generate_heterogeneous_topology(seed=42)

    assert list(graph1.nodes(data=True)) == list(graph2.nodes(data=True))
    assert list(graph1.edges(data=True)) == list(graph2.edges(data=True))
