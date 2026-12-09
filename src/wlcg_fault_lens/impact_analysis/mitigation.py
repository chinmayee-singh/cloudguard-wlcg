
from __future__ import annotations

import networkx as nx

from wlcg_fault_lens.impact_analysis.graph_impact import (
    analyze_security_impact,
    build_service_dependency_graph,
)


STRATEGIES = (
    "no_mitigation",
    "host_isolation",
    "service_isolation",
)


def _reachable_metrics(
    graph: nx.Graph,
    source: str,
    max_hops: int,
) -> dict:
    """Calculate reachable infrastructure and services."""

    distances = nx.single_source_shortest_path_length(
        graph,
        source=source,
        cutoff=max_hops,
    )

    reachable_nodes = list(distances)

    infrastructure_nodes = sorted(
        node
        for node in reachable_nodes
        if graph.nodes[node].get("node_type") != "service"
    )

    services = sorted(
        node
        for node in reachable_nodes
        if graph.nodes[node].get("node_type") == "service"
    )

    return {
        "impacted_infrastructure": infrastructure_nodes,
        "impacted_services": services,
        "infrastructure_count": len(infrastructure_nodes),
        "service_count": len(services),
    }


def simulate_mitigation(
    infrastructure: nx.MultiDiGraph,
    affected_service: str,
    strategy: str,
    max_hops: int = 2,
) -> dict:
    """
    Simulate a mitigation strategy on a separate dependency graph.

    Strategies:
      no_mitigation:
          Leave the graph unchanged.

      host_isolation:
          Disconnect the affected service's host from other
          infrastructure nodes. Hosted service relationships
          are preserved.

      service_isolation:
          Disconnect only the affected service from its host.

    The original infrastructure graph is never modified.

    All results are graph-based synthetic simulations.
    """

    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            f"Choose one of: {STRATEGIES}"
        )

    if max_hops < 0:
        raise ValueError("max_hops cannot be negative.")

    baseline = analyze_security_impact(
        infrastructure=infrastructure,
        affected_service=affected_service,
        max_hops=max_hops,
    )

    graph = build_service_dependency_graph(infrastructure)

    if affected_service not in graph:
        raise ValueError(
            f"Service '{affected_service}' not found in dependency graph."
        )

    host = baseline["host_infrastructure_node"]

    if host not in graph:
        raise ValueError(
            f"Host '{host}' not found in dependency graph."
        )

    # Use an undirected view for consistent reachability.
    if graph.is_directed():
        graph = graph.to_undirected(as_view=False)

    baseline_metrics = _reachable_metrics(
        graph,
        source=affected_service,
        max_hops=max_hops,
    )

    original_edge_count = graph.number_of_edges()

    removed_edges = []

    # --------------------------------------------------------
    # Strategy 1: Host isolation
    # --------------------------------------------------------

    if strategy == "host_isolation":

        host_neighbours = list(graph.neighbors(host))

        infrastructure_neighbours = [
            neighbour
            for neighbour in host_neighbours
            if graph.nodes[neighbour].get("node_type") != "service"
        ]

        for neighbour in infrastructure_neighbours:
            if graph.has_edge(host, neighbour):
                graph.remove_edge(host, neighbour)
                removed_edges.append((host, neighbour))

    # --------------------------------------------------------
    # Strategy 2: Service isolation
    # --------------------------------------------------------

    elif strategy == "service_isolation":

        if graph.has_edge(affected_service, host):
            graph.remove_edge(affected_service, host)
            removed_edges.append((affected_service, host))
        else:
            raise ValueError(
                f"No host dependency edge exists between "
                f"{affected_service} and {host}."
            )

    # no_mitigation intentionally leaves the graph unchanged.

    mitigated_metrics = _reachable_metrics(
        graph,
        source=affected_service,
        max_hops=max_hops,
    )

    baseline_infrastructure = baseline_metrics[
        "infrastructure_count"
    ]

    mitigated_infrastructure = mitigated_metrics[
        "infrastructure_count"
    ]

    infrastructure_avoided = (
        baseline_infrastructure - mitigated_infrastructure
    )

    reduction_pct = (
        infrastructure_avoided / baseline_infrastructure * 100
        if baseline_infrastructure > 0
        else 0.0
    )

    baseline_services = set(
        baseline_metrics["impacted_services"]
    )

    mitigated_services = set(
        mitigated_metrics["impacted_services"]
    )

    services_no_longer_reachable = sorted(
        baseline_services - mitigated_services
    )

    # Count graph connected components after mitigation.
    connected_components_after = nx.number_connected_components(
        graph
    )

    return {
        "affected_service": affected_service,
        "host_infrastructure_node": host,
        "strategy": strategy,
        "max_hops": max_hops,

        "baseline_impacted_infrastructure":
            baseline_metrics["impacted_infrastructure"],

        "mitigated_impacted_infrastructure":
            mitigated_metrics["impacted_infrastructure"],

        "baseline_impacted_services":
            baseline_metrics["impacted_services"],

        "mitigated_impacted_services":
            mitigated_metrics["impacted_services"],

        "baseline_infrastructure_count":
            baseline_infrastructure,

        "mitigated_infrastructure_count":
            mitigated_infrastructure,

        "infrastructure_nodes_avoided":
            infrastructure_avoided,

        "blast_radius_reduction_pct":
            reduction_pct,

        "baseline_service_count":
            baseline_metrics["service_count"],

        "mitigated_service_count":
            mitigated_metrics["service_count"],

        "services_no_longer_reachable":
            services_no_longer_reachable,

        "services_no_longer_reachable_count":
            len(services_no_longer_reachable),

        "edges_removed":
            len(removed_edges),

        "original_edge_count":
            original_edge_count,

        "remaining_edge_count":
            graph.number_of_edges(),

        "connected_components_after":
            connected_components_after,

        "mitigation":
            strategy,

        "synthetic_mapping":
            True,
    }


def simulate_isolation(
    infrastructure: nx.MultiDiGraph,
    affected_service: str,
    max_hops: int = 2,
) -> dict:
    """
    Backwards-compatible wrapper for the original host-isolation
    experiment.
    """

    return simulate_mitigation(
        infrastructure=infrastructure,
        affected_service=affected_service,
        strategy="host_isolation",
        max_hops=max_hops,
    )
