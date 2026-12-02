
from pathlib import Path

import networkx as nx
import pandas as pd

from wlcg_fault_lens.topology.generator import generate_topology
from wlcg_fault_lens.fault_injection.propagation import (
    simulate_fault_propagation,
)


TOPOLOGY_SEED = 42
SEEDS = range(10, 20)

PROBABILITIES = [0.20, 0.35, 0.50, 0.65, 0.80, 0.95]

MAX_HOPS = 3
PROPAGATION_MODE = "degree_normalized"

OUTPUT_DIR = Path(
    "reports/normalized_probability_sweep"
)


def get_link_type(topology: nx.Graph, edge: tuple) -> str:
    u, v = edge
    return topology.edges[u, v].get("link_type", "unknown")


def get_mean_endpoint_degree(
    topology: nx.Graph,
    edge: tuple,
) -> float:
    u, v = edge
    return (topology.degree(u) + topology.degree(v)) / 2


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    topology = generate_topology(seed=TOPOLOGY_SEED)
    edges = list(topology.edges())

    results = []

    print("=" * 60)
    print("NORMALIZED PROPAGATION PROBABILITY SWEEP")
    print("=" * 60)

    print(f"Topology edges: {len(edges)}")
    print(f"Seeds: {len(SEEDS)}")
    print(f"Probabilities: {PROBABILITIES}")

    for probability in PROBABILITIES:

        print(f"\nTesting probability: {probability}")

        for seed in SEEDS:

            for root_edge in edges:

                result = simulate_fault_propagation(
                    topology=topology,
                    initial_faults=[root_edge],
                    propagation_probability=probability,
                    max_hops=MAX_HOPS,
                    seed=seed,
                    propagation_mode=PROPAGATION_MODE,
                )

                results.append({
                    "probability": probability,
                    "seed": seed,
                    "propagation_mode": PROPAGATION_MODE,
                    "root_source": root_edge[0],
                    "root_destination": root_edge[1],
                    "root_link_type": get_link_type(
                        topology,
                        root_edge,
                    ),
                    "root_mean_endpoint_degree": (
                        get_mean_endpoint_degree(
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
                    "max_hops_reached": (
                        result["max_hops_reached"]
                    ),
                })

    df = pd.DataFrame(results)

    raw_path = OUTPUT_DIR / "probability_sweep_results.csv"
    df.to_csv(raw_path, index=False)

    # Overall summary for each probability.
    summary = (
        df.groupby("probability")
        .agg(
            runs=("total_affected_links", "count"),
            mean_cascade_size=("total_affected_links", "mean"),
            median_cascade_size=("total_affected_links", "median"),
            std_cascade_size=("total_affected_links", "std"),
            mean_propagated_links=("propagated_links", "mean"),
            propagation_rate=(
                "propagated_links",
                lambda x: (x > 0).mean(),
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT_DIR / "probability_summary.csv",
        index=False,
    )

    # Summary by root link type.
    link_summary = (
        df.groupby(["probability", "root_link_type"])
        ["total_affected_links"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )

    link_summary.to_csv(
        OUTPUT_DIR / "probability_by_link_type.csv",
        index=False,
    )

    # Degree-cascade correlation for each probability and seed.
    correlations = []

    for (probability, seed), group in df.groupby(
        ["probability", "seed"]
    ):

        correlation = group[
            [
                "root_mean_endpoint_degree",
                "total_affected_links",
            ]
        ].corr().iloc[0, 1]

        correlations.append({
            "probability": probability,
            "seed": seed,
            "degree_cascade_correlation": correlation,
        })

    correlation_df = pd.DataFrame(correlations)

    correlation_df.to_csv(
        OUTPUT_DIR / "degree_correlations.csv",
        index=False,
    )

    correlation_summary = (
        correlation_df.groupby("probability")
        ["degree_cascade_correlation"]
        .agg(["mean", "std", "median"])
        .reset_index()
    )

    correlation_summary.to_csv(
        OUTPUT_DIR / "correlation_summary.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("CASCADE SIZE SUMMARY")
    print("=" * 60)
    print(summary.to_string(index=False))

    print("\n" + "=" * 60)
    print("DEGREE-CASCADE CORRELATION SUMMARY")
    print("=" * 60)
    print(correlation_summary.to_string(index=False))

    print("\n" + "=" * 60)
    print("CASCADE SIZE BY ROOT LINK TYPE")
    print("=" * 60)
    print(link_summary.to_string(index=False))

    print("\nExperiment completed.")
    print(f"Total simulations: {len(df)}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
