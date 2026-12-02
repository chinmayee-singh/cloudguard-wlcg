
from pathlib import Path

import networkx as nx
import pandas as pd

from wlcg_fault_lens.topology.generator import generate_topology
from wlcg_fault_lens.fault_injection.propagation import (
    simulate_fault_propagation,
)


TOPOLOGY_SEED = 42
SEEDS = range(10, 20)

PROBABILITIES = [0.20, 0.35, 0.50, 0.65, 0.80]

MODES = ["independent", "degree_normalized"]

MAX_HOPS = 3

OUTPUT_DIR = Path("reports/propagation_mode_comparison")


def get_link_type(topology: nx.Graph, edge: tuple) -> str:
    return topology.edges[edge[0], edge[1]].get(
        "link_type",
        "unknown",
    )


def mean_endpoint_degree(
    topology: nx.Graph,
    edge: tuple,
) -> float:
    u, v = edge
    return (topology.degree(u) + topology.degree(v)) / 2


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    topology = generate_topology(seed=TOPOLOGY_SEED)
    edges = list(topology.edges())

    records = []

    print("=" * 65)
    print("PAIRED PROPAGATION MODE COMPARISON")
    print("=" * 65)

    print(f"Topology edges: {len(edges)}")
    print(f"Seeds: {len(SEEDS)}")
    print(f"Probabilities: {PROBABILITIES}")
    print(f"Modes: {MODES}")

    for probability in PROBABILITIES:

        for mode in MODES:

            print(
                f"\nProbability={probability}, mode={mode}"
            )

            for seed in SEEDS:

                for root_edge in edges:

                    result = simulate_fault_propagation(
                        topology=topology,
                        initial_faults=[root_edge],
                        propagation_probability=probability,
                        max_hops=MAX_HOPS,
                        seed=seed,
                        propagation_mode=mode,
                    )

                    records.append({
                        "probability": probability,
                        "mode": mode,
                        "seed": seed,
                        "root_source": root_edge[0],
                        "root_destination": root_edge[1],
                        "root_link_type": get_link_type(
                            topology,
                            root_edge,
                        ),
                        "root_mean_endpoint_degree": (
                            mean_endpoint_degree(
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

    df = pd.DataFrame(records)

    df.to_csv(
        OUTPUT_DIR / "paired_raw_results.csv",
        index=False,
    )

    # --------------------------------------------------------
    # OVERALL COMPARISON
    # --------------------------------------------------------

    overall = (
        df.groupby(["probability", "mode"])
        .agg(
            runs=("total_affected_links", "count"),
            mean_cascade_size=("total_affected_links", "mean"),
            median_cascade_size=("total_affected_links", "median"),
            std_cascade_size=("total_affected_links", "std"),
            propagation_rate=(
                "propagated_links",
                lambda x: (x > 0).mean(),
            ),
        )
        .reset_index()
    )

    overall.to_csv(
        OUTPUT_DIR / "overall_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # DEGREE-CASCADE CORRELATION
    # --------------------------------------------------------

    correlations = []

    for (probability, mode, seed), group in df.groupby(
        ["probability", "mode", "seed"]
    ):

        correlation = group[
            [
                "root_mean_endpoint_degree",
                "total_affected_links",
            ]
        ].corr().iloc[0, 1]

        correlations.append({
            "probability": probability,
            "mode": mode,
            "seed": seed,
            "degree_cascade_correlation": correlation,
        })

    correlation_df = pd.DataFrame(correlations)

    correlation_df.to_csv(
        OUTPUT_DIR / "correlations_by_seed.csv",
        index=False,
    )

    correlation_summary = (
        correlation_df.groupby(["probability", "mode"])
        ["degree_cascade_correlation"]
        .agg(["mean", "std", "median"])
        .reset_index()
    )

    correlation_summary.to_csv(
        OUTPUT_DIR / "correlation_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # ROOT LINK TYPE COMPARISON
    # --------------------------------------------------------

    link_summary = (
        df.groupby(
            ["probability", "mode", "root_link_type"]
        )["total_affected_links"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    link_summary.to_csv(
        OUTPUT_DIR / "link_type_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("OVERALL COMPARISON")
    print("=" * 65)
    print(overall.to_string(index=False))

    print("\n" + "=" * 65)
    print("DEGREE-CASCADE CORRELATION")
    print("=" * 65)
    print(correlation_summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("CASCADE SIZE BY ROOT LINK TYPE")
    print("=" * 65)
    print(link_summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)

    print(f"Total simulations: {len(df)}")
    print(f"Results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
