
from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd

from wlcg_fault_lens.impact_analysis.graph_impact import (
    SERVICES,
    build_service_dependency_graph,
)
from wlcg_fault_lens.topology.heterogeneous_generator import (
    generate_heterogeneous_topology,
)


SEEDS = [42, 43, 44, 45, 46]
MAX_HOPS = 2

STRATEGIES = [
    "no_mitigation",
    "host_isolation",
    "service_isolation",
]


def get_infrastructure_nodes(graph: nx.Graph) -> list[str]:
    return [
        node
        for node, attrs in graph.nodes(data=True)
        if attrs.get("node_type") != "service"
    ]


def get_reachable_infrastructure(
    graph: nx.Graph,
    root: str,
    max_hops: int,
) -> set[str]:

    distances = nx.single_source_shortest_path_length(
        graph,
        source=root,
        cutoff=max_hops,
    )

    return {
        node
        for node in distances
        if graph.nodes[node].get("node_type") != "service"
        and node != root
    }


def service_can_reach_healthy_infrastructure(
    graph: nx.Graph,
    service: str,
    compromised_host: str,
) -> bool:
    """
    A service is considered available if it can still reach
    at least one infrastructure node other than the compromised
    host.

    This is a graph-connectivity proxy, not real service health.
    """

    if service not in graph:
        return False

    healthy_infrastructure = [
        node
        for node in get_infrastructure_nodes(graph)
        if node != compromised_host
    ]

    for node in healthy_infrastructure:
        if nx.has_path(graph, service, node):
            return True

    return False


def run_scenario(
    infrastructure: nx.MultiDiGraph,
    affected_service: str,
    strategy: str,
    seed: int,
) -> dict:

    graph = build_service_dependency_graph(infrastructure)

    if affected_service not in graph:
        raise ValueError(
            f"Unknown service: {affected_service}"
        )

    host = graph.nodes[affected_service][
        "host_infrastructure_node"
    ]

    baseline_graph = graph.copy()

    # All services and infrastructure in the original graph.
    all_services = [
        node
        for node, attrs in graph.nodes(data=True)
        if attrs.get("node_type") == "service"
    ]

    # Baseline threat propagation from the compromised host.
    baseline_impact = get_reachable_infrastructure(
        baseline_graph,
        host,
        MAX_HOPS,
    )

    baseline_available = {
        service: service_can_reach_healthy_infrastructure(
            baseline_graph,
            service,
            host,
        )
        for service in all_services
    }

    edges_before = graph.number_of_edges()

    # --------------------------------------------------
    # Apply mitigation
    # --------------------------------------------------

    if strategy == "no_mitigation":
        pass

    elif strategy == "host_isolation":

        # Disconnect compromised host from other
        # infrastructure, preserving service attachments.
        neighbours = list(graph.neighbors(host))

        for neighbour in neighbours:
            if (
                graph.nodes[neighbour].get("node_type")
                != "service"
            ):
                graph.remove_edge(host, neighbour)

    elif strategy == "service_isolation":

        # Disconnect only the affected service.
        if graph.has_edge(affected_service, host):
            graph.remove_edge(affected_service, host)
        else:
            raise ValueError(
                f"Missing HOSTED_ON relationship: "
                f"{affected_service} -> {host}"
            )

    else:
        raise ValueError(
            f"Unknown strategy: {strategy}"
        )

    # --------------------------------------------------
    # Measure post-mitigation impact
    # --------------------------------------------------

    mitigated_impact = get_reachable_infrastructure(
        graph,
        host,
        MAX_HOPS,
    )

    infrastructure_avoided = (
        len(baseline_impact) - len(mitigated_impact)
    )

    blast_reduction_pct = (
        infrastructure_avoided / len(baseline_impact) * 100
        if baseline_impact
        else 0.0
    )

    # --------------------------------------------------
    # Measure service availability and collateral damage
    # --------------------------------------------------

    mitigated_available = {
        service: service_can_reach_healthy_infrastructure(
            graph,
            service,
            host,
        )
        for service in all_services
    }

    unavailable_services = sorted(
        service
        for service, available in mitigated_available.items()
        if baseline_available[service] and not available
    )

    collateral_outages = [
        service
        for service in unavailable_services
        if service != affected_service
    ]

    target_service_unavailable = (
        not mitigated_available[affected_service]
    )

    # --------------------------------------------------
    # Connectivity measurements
    # --------------------------------------------------

    components = list(nx.connected_components(graph))

    return {
        "seed": seed,
        "affected_service": affected_service,
        "compromised_host": host,
        "strategy": strategy,

        "baseline_impacted_infrastructure":
            len(baseline_impact),

        "mitigated_impacted_infrastructure":
            len(mitigated_impact),

        "infrastructure_nodes_avoided":
            infrastructure_avoided,

        "blast_radius_reduction_pct":
            blast_reduction_pct,

        "target_service_unavailable":
            target_service_unavailable,

        "unavailable_services_count":
            len(unavailable_services),

        "collateral_service_outages":
            len(collateral_outages),

        "unavailable_services":
            ",".join(unavailable_services),

        "collateral_services":
            ",".join(collateral_outages),

        "edges_removed":
            edges_before - graph.number_of_edges(),

        "connected_components_after":
            len(components),

        "synthetic_mapping":
            True,
    }


def main():

    print("\nFAILURE SCENARIO AND COLLATERAL DAMAGE BENCHMARK")
    print("=" * 75)

    results = []

    for seed in SEEDS:

        print(f"\nGenerating topology: seed {seed}")

        topology = generate_heterogeneous_topology(
            seed=seed,
        )

        for service in SERVICES:

            for strategy in STRATEGIES:

                result = run_scenario(
                    infrastructure=topology,
                    affected_service=service,
                    strategy=strategy,
                    seed=seed,
                )

                results.append(result)

                print(
                    f"{service:20s} | "
                    f"{strategy:18s} | "
                    f"blast reduction: "
                    f"{result['blast_radius_reduction_pct']:6.2f}% | "
                    f"collateral outages: "
                    f"{result['collateral_service_outages']}"
                )

    # --------------------------------------------------
    # Save raw results
    # --------------------------------------------------

    output_dir = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / "failure_scenario_benchmark"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.DataFrame(results)

    raw.to_csv(
        output_dir / "failure_scenario_results.csv",
        index=False,
    )

    # --------------------------------------------------
    # Strategy-level statistical summary
    # --------------------------------------------------

    metrics = [
        "blast_radius_reduction_pct",
        "infrastructure_nodes_avoided",
        "target_service_unavailable",
        "collateral_service_outages",
        "unavailable_services_count",
        "edges_removed",
        "connected_components_after",
    ]

    summary = (
        raw.groupby("strategy")[metrics]
        .agg(["mean", "std", "min", "max"])
    )

    summary.to_csv(
        output_dir / "failure_scenario_summary.csv"
    )

    # --------------------------------------------------
    # Per-service analysis
    # --------------------------------------------------

    service_summary = (
        raw.groupby(
            ["affected_service", "strategy"]
        )[
            [
                "blast_radius_reduction_pct",
                "collateral_service_outages",
                "target_service_unavailable",
                "edges_removed",
            ]
        ]
        .agg(["mean", "std"])
    )

    service_summary.to_csv(
        output_dir / "failure_scenario_by_service.csv"
    )

    # --------------------------------------------------
    # Print summary
    # --------------------------------------------------

    print("\n\nSTRATEGY COMPARISON")
    print("=" * 75)

    print(summary.round(3).to_string())

    print("\n\nCOLLATERAL DAMAGE")
    print("=" * 75)

    collateral_summary = (
        raw.groupby("strategy")[
            [
                "target_service_unavailable",
                "collateral_service_outages",
                "unavailable_services_count",
            ]
        ]
        .mean()
    )

    print(collateral_summary.round(3).to_string())

    print("\n\nBENCHMARK VALIDATION")
    print("=" * 75)

    print("Total evaluations:", len(raw))
    print("Topology seeds:", len(SEEDS))
    print("Services:", len(SERVICES))
    print("Strategies:", len(STRATEGIES))

    print("\nResults saved to:")
    print(output_dir)


if __name__ == "__main__":
    main()
