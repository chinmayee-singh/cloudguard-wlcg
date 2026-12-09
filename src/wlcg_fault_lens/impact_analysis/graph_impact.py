
from __future__ import annotations

import networkx as nx


SERVICES = [
    "authentication",
    "scheduler",
    "compute_site_01",
    "compute_site_02",
    "storage_site_01",
    "storage_site_02",
    "data_transfer",
    "monitoring",
]


def build_service_dependency_graph(
    infrastructure: nx.MultiDiGraph,
) -> nx.Graph:
    """
    Build a service-level dependency overlay on the existing
    heterogeneous infrastructure topology.

    Service placement is synthetic and deterministic.
    It does not represent actual WLCG deployment locations.
    """

    site_nodes = sorted(
        node
        for node, attributes in infrastructure.nodes(data=True)
        if attributes.get("node_type") == "site"
    )

    link_nodes = sorted(
        node
        for node, attributes in infrastructure.nodes(data=True)
        if attributes.get("node_type") == "network_link"
    )

    endpoint_nodes = sorted(
        node
        for node, attributes in infrastructure.nodes(data=True)
        if attributes.get("node_type") == "storage_endpoint"
    )

    if not site_nodes or not link_nodes or not endpoint_nodes:
        raise ValueError(
            "Infrastructure must contain sites, network links "
            "and storage endpoints."
        )

    graph = nx.Graph()

    # Preserve the existing infrastructure entities.
    graph.add_nodes_from(
        infrastructure.nodes(data=True)
    )

    # Convert infrastructure relationships into an undirected
    # connectivity projection for reachability analysis.
    for source, destination in infrastructure.edges():
        graph.add_edge(source, destination)

    # Explicit synthetic service placement.
    service_hosts = {
        "authentication": site_nodes[0],
        "scheduler": site_nodes[1 % len(site_nodes)],
        "compute_site_01": site_nodes[2 % len(site_nodes)],
        "compute_site_02": site_nodes[3 % len(site_nodes)],
        "storage_site_01": endpoint_nodes[0],
        "storage_site_02": endpoint_nodes[
            1 % len(endpoint_nodes)
        ],
        "data_transfer": link_nodes[0],
        "monitoring": site_nodes[0],
    }

    for service, host in service_hosts.items():
        graph.add_node(
            service,
            node_type="service",
            synthetic=True,
            host_infrastructure_node=host,
        )

        graph.add_edge(
            service,
            host,
            relation="HOSTED_ON",
        )

    graph.graph["synthetic_service_mapping"] = True

    return graph


def analyze_security_impact(
    infrastructure: nx.MultiDiGraph,
    affected_service: str,
    max_hops: int = 2,
) -> dict:
    """
    Estimate the potential infrastructure blast radius
    of a security incident.

    Impact is estimated using shortest-path reachability.
    It is not a calibrated probability of real-world failure.
    """

    if max_hops < 0:
        raise ValueError("max_hops cannot be negative.")

    graph = build_service_dependency_graph(infrastructure)

    if affected_service not in graph:
        raise ValueError(
            f"Unknown service: {affected_service}"
        )

    if graph.nodes[affected_service].get("node_type") != "service":
        raise ValueError(
            f"{affected_service} is not a service node."
        )

    host = graph.nodes[affected_service][
        "host_infrastructure_node"
    ]

    # Find infrastructure reachable within the hop limit.
    distances = nx.single_source_shortest_path_length(
        graph,
        source=host,
        cutoff=max_hops,
    )

    impacted_infrastructure = sorted(
        node
        for node in distances
        if graph.nodes[node].get("node_type") != "service"
    )

    impacted_services = sorted(
        node
        for node in graph.nodes
        if graph.nodes[node].get("node_type") == "service"
        and node in distances
    )

    infrastructure_types = {}

    for node in impacted_infrastructure:
        node_type = graph.nodes[node].get("node_type", "unknown")
        infrastructure_types[node_type] = (
            infrastructure_types.get(node_type, 0) + 1
        )

    return {
        "affected_service": affected_service,
        "host_infrastructure_node": host,
        "max_hops": max_hops,
        "impacted_services": impacted_services,
        "impacted_infrastructure": impacted_infrastructure,
        "impacted_service_count": len(impacted_services),
        "impacted_infrastructure_count": len(
            impacted_infrastructure
        ),
        "infrastructure_type_counts": infrastructure_types,
        "synthetic_mapping": True,
    }


if __name__ == "__main__":
    from wlcg_fault_lens.topology.heterogeneous_generator import (
        generate_heterogeneous_topology,
    )

    topology = generate_heterogeneous_topology(
        seed=42,
    )

    result = analyze_security_impact(
        infrastructure=topology,
        affected_service="storage_site_01",
        max_hops=2,
    )

    print("GRAPH-BASED SECURITY IMPACT ANALYSIS")
    print("=" * 45)

    for key, value in result.items():
        print(f"{key}: {value}")
