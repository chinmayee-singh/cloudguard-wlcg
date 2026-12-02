
from pathlib import Path

import networkx as nx
import pandas as pd

from wlcg_fault_lens.topology.generator import generate_topology
from wlcg_fault_lens.fault_injection.propagation import (
    simulate_fault_propagation,
)


TOPOLOGY_SEEDS = [42, 43, 44, 45, 46]
SIMULATION_SEEDS = range(10, 15)

PROBABILITIES = [0.20, 0.50]
MODES = ["independent", "degree_normalized"]

N_NODES = 150
TARGET_EDGES = 298
MAX_HOPS = 3

OUTPUT_DIR = Path("reports/multi_topology_benchmark")


def generate_scale_free(seed):
    """Generate a Barabasi-Albert scale-free network."""
    graph = nx.barabasi_albert_graph(
        n=N_NODES,
        m=2,
        seed=seed,
    )
    return graph


def generate_small_world(seed):
    """Generate a connected Watts-Strogatz small-world network."""
    graph = nx.connected_watts_strogatz_graph(
        n=N_NODES,
        k=4,
        p=0.10,
        tries=100,
        seed=seed,
    )
    return graph


def generate_random(seed):
    """Generate a connected random graph with approximately 298 edges."""
    for attempt in range(100):
        graph = nx.gnm_random_graph(
            n=N_NODES,
            m=TARGET_EDGES,
            seed=seed + attempt,
        )

        if nx.is_connected(graph):
            return graph

    raise RuntimeError(
        f"Could not generate a connected random graph for seed {seed}"
    )


def generate_topology_family(family, seed):
    if family == "wlcg_inspired":
        return generate_topology(seed=seed)

    if family == "scale_free":
        return generate_scale_free(seed)

    if family == "small_world":
        return generate_small_world(seed)

    if family == "random":
        return generate_random(seed)

    raise ValueError(f"Unknown topology family: {family}")


def get_link_type(topology, edge, family):
    if family == "wlcg_inspired":
        return topology.edges[edge[0], edge[1]].get(
            "link_type",
            "unknown",
        )

    return "synthetic"


def get_mean_degree(topology, edge):
    u, v = edge

    return (
        topology.degree(u) + topology.degree(v)
    ) / 2


def calculate_correlations(df):
    records = []

    grouping = [
        "topology_family",
        "topology_seed",
        "probability",
        "mode",
        "simulation_seed",
    ]

    for keys, group in df.groupby(grouping):

        correlation = group[
            [
                "root_mean_endpoint_degree",
                "total_affected_links",
            ]
        ].corr().iloc[0, 1]

        records.append({
            "topology_family": keys[0],
            "topology_seed": keys[1],
            "probability": keys[2],
            "mode": keys[3],
            "simulation_seed": keys[4],
            "degree_correlation": correlation,
        })

    return pd.DataFrame(records)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    families = [
        "wlcg_inspired",
        "scale_free",
        "small_world",
        "random",
    ]

    records = []

    print("=" * 70)
    print("MULTI-TOPOLOGY PROPAGATION BENCHMARK")
    print("=" * 70)

    for family in families:

        for topology_seed in TOPOLOGY_SEEDS:

            topology = generate_topology_family(
                family,
                topology_seed,
            )

            if topology.is_directed() or topology.is_multigraph():
                raise ValueError(
                    f"{family} must be a simple undirected graph"
                )

            if not nx.is_connected(topology):
                raise ValueError(
                    f"{family}, seed {topology_seed} is disconnected"
                )

            edges = list(topology.edges())

            print(
                f"\n{family} | seed={topology_seed} | "
                f"nodes={topology.number_of_nodes()} | "
                f"edges={len(edges)}"
            )

            for probability in PROBABILITIES:

                for mode in MODES:

                    print(
                        f"  p={probability}, mode={mode}"
                    )

                    for simulation_seed in SIMULATION_SEEDS:

                        for root_edge in edges:

                            result = simulate_fault_propagation(
                                topology=topology,
                                initial_faults=[root_edge],
                                propagation_probability=probability,
                                max_hops=MAX_HOPS,
                                seed=simulation_seed,
                                propagation_mode=mode,
                            )

                            records.append({
                                "topology_family": family,
                                "topology_seed": topology_seed,
                                "simulation_seed": simulation_seed,
                                "probability": probability,
                                "mode": mode,
                                "root_link_type": get_link_type(
                                    topology,
                                    root_edge,
                                    family,
                                ),
                                "root_mean_endpoint_degree": (
                                    get_mean_degree(
                                        topology,
                                        root_edge,
                                    )
                                ),
                                "total_affected_links": (
                                    result["total_affected_links"]
                                ),
                                "propagated_links": (
                                    result["propagated_links"]
                                ),
                            })

    df = pd.DataFrame(records)

    df.to_csv(
        OUTPUT_DIR / "raw_results.csv",
        index=False,
    )

    # Overall cascade statistics.
    overall = (
        df.groupby([
            "topology_family",
            "probability",
            "mode",
        ])
        .agg(
            runs=("total_affected_links", "count"),
            mean_cascade_size=("total_affected_links", "mean"),
            median_cascade_size=("total_affected_links", "median"),
            propagation_rate=(
                "propagated_links",
                lambda x: (x > 0).mean(),
            ),
        )
        .reset_index()
    )

    overall.to_csv(
        OUTPUT_DIR / "cascade_summary.csv",
        index=False,
    )

    # Correlations for each topology seed and simulation seed.
    correlation_df = calculate_correlations(df)

    correlation_df.to_csv(
        OUTPUT_DIR / "correlations_by_seed.csv",
        index=False,
    )

    correlation_summary = (
        correlation_df.groupby([
            "topology_family",
            "probability",
            "mode",
        ])["degree_correlation"]
        .agg(["mean", "std", "median"])
        .reset_index()
    )

    correlation_summary.to_csv(
        OUTPUT_DIR / "correlation_summary.csv",
        index=False,
    )

    # Cascade size by root link type.
    link_summary = (
        df.groupby([
            "topology_family",
            "probability",
            "mode",
            "root_link_type",
        ])["total_affected_links"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    link_summary.to_csv(
        OUTPUT_DIR / "link_type_summary.csv",
        index=False,
    )

    # Paired comparison of propagation modes.
    paired = correlation_df.pivot_table(
        index=[
            "topology_family",
            "topology_seed",
            "simulation_seed",
            "probability",
        ],
        columns="mode",
        values="degree_correlation",
    ).reset_index()

    paired["correlation_reduction"] = (
        paired["independent"]
        - paired["degree_normalized"]
    )

    paired_summary = (
        paired.groupby([
            "topology_family",
            "probability",
        ])["correlation_reduction"]
        .agg(["mean", "std", "median", "min", "max"])
        .reset_index()
    )

    paired_summary.to_csv(
        OUTPUT_DIR / "paired_correlation_reduction.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("CASCADE SUMMARY")
    print("=" * 70)
    print(overall.to_string(index=False))

    print("\n" + "=" * 70)
    print("DEGREE CORRELATION SUMMARY")
    print("=" * 70)
    print(correlation_summary.to_string(index=False))

    print("\n" + "=" * 70)
    print("PAIRED CORRELATION REDUCTION")
    print("=" * 70)
    print(paired_summary.to_string(index=False))

    print("\n" + "=" * 70)
    print("CASCADE SIZE BY ROOT LINK TYPE")
    print("=" * 70)
    print(link_summary.to_string(index=False))

    print("\nExperiment completed.")
    print("Total simulations:", len(df))
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
