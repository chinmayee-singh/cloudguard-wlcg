
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from wlcg_fault_lens.topology.generator import generate_topology
from wlcg_fault_lens.fault_injection.propagation import (
    simulate_fault_propagation,
)


OUTPUT_DIR = Path("reports/propagation_seed_analysis")

SEEDS = list(range(10, 20))
PROPAGATION_PROBABILITY = 0.2
MAX_HOPS = 3


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("MULTI-SEED PROPAGATION BIAS ANALYSIS")
    print("=" * 60)

    topology = generate_topology(seed=42)

    edge_records = []

    for index, (source, destination, attributes) in enumerate(
        topology.edges(data=True)
    ):

        edge_records.append({
            "link_id": f"LINK-{index + 1:04d}",
            "source": source,
            "destination": destination,
            "link_type": attributes.get("link_type", "unknown"),
            "mean_endpoint_degree": (
                topology.degree(source)
                + topology.degree(destination)
            ) / 2,
        })

    results = []

    for seed in SEEDS:

        print(f"Running seed {seed}...")

        for edge in edge_records:

            outcome = simulate_fault_propagation(
                topology=topology,
                initial_faults=[
                    (edge["source"], edge["destination"])
                ],
                propagation_probability=PROPAGATION_PROBABILITY,
                max_hops=MAX_HOPS,
                seed=seed,
            )

            affected = outcome["affected_links"]

            results.append({
                "seed": seed,
                "link_id": edge["link_id"],
                "link_type": edge["link_type"],
                "mean_endpoint_degree": edge[
                    "mean_endpoint_degree"
                ],
                "cascade_size": len(affected),
                "propagated_events": max(len(affected) - 1, 0),
                "max_hop_reached": outcome["max_hops_reached"],
            })

    df = pd.DataFrame(results)

    df.to_csv(
        OUTPUT_DIR / "all_seed_simulations.csv",
        index=False,
    )

    # --------------------------------------------------
    # 1. Aggregate across seeds
    # --------------------------------------------------

    print("\nCASCADE SIZE BY ROOT LINK TYPE")
    print("------------------------------")

    type_stats = (
        df.groupby("link_type")["cascade_size"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .round(2)
    )

    print(type_stats)

    type_stats.to_csv(
        OUTPUT_DIR / "cascade_size_by_link_type.csv"
    )

    # --------------------------------------------------
    # 2. Per-seed correlation
    # --------------------------------------------------

    print("\nDEGREE-CASCADE CORRELATION BY SEED")
    print("----------------------------------")

    correlations = []

    for seed, group in df.groupby("seed"):

        correlation = group[
            ["mean_endpoint_degree", "cascade_size"]
        ].corr().iloc[0, 1]

        correlations.append({
            "seed": seed,
            "pearson_correlation": correlation,
            "mean_cascade_size": group["cascade_size"].mean(),
        })

        print(
            f"Seed {seed}: "
            f"correlation={correlation:.4f}, "
            f"mean_size={group['cascade_size'].mean():.2f}"
        )

    correlation_df = pd.DataFrame(correlations)

    correlation_df.to_csv(
        OUTPUT_DIR / "degree_correlation_by_seed.csv",
        index=False,
    )

    print("\nAGGREGATE CORRELATION")
    print("---------------------")

    print(
        "Mean:",
        round(
            correlation_df["pearson_correlation"].mean(),
            4,
        ),
    )

    print(
        "Standard deviation:",
        round(
            correlation_df["pearson_correlation"].std(),
            4,
        ),
    )

    # --------------------------------------------------
    # 3. Compare link types across seeds
    # --------------------------------------------------

    seed_type = (
        df.groupby(["seed", "link_type"])["cascade_size"]
        .mean()
        .reset_index()
    )

    seed_type.to_csv(
        OUTPUT_DIR / "link_type_by_seed.csv",
        index=False,
    )

    # --------------------------------------------------
    # 4. Plot
    # --------------------------------------------------

    plt.figure(figsize=(9, 5))

    df.boxplot(
        column="cascade_size",
        by="link_type",
        grid=False,
    )

    plt.suptitle("")
    plt.title("Cascade Size by Root Link Type Across Seeds")
    plt.xlabel("Root link type")
    plt.ylabel("Cascade size")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cascade_size_by_link_type.png",
        dpi=200,
    )

    plt.close()

    plt.figure(figsize=(9, 5))

    plt.plot(
        correlation_df["seed"],
        correlation_df["pearson_correlation"],
        marker="o",
    )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Random seed")
    plt.ylabel("Pearson correlation")
    plt.title("Topology Degree Bias Across Random Seeds")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "degree_bias_across_seeds.png",
        dpi=200,
    )

    plt.close()

    print("\nOUTPUT DIRECTORY:", OUTPUT_DIR)
    print("TOTAL SIMULATIONS:", len(df))
    print("\nMULTI-SEED ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from wlcg_fault_lens.topology.generator import generate_topology
from wlcg_fault_lens.fault_injection.propagation import (
    simulate_fault_propagation,
)


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

TOPOLOGY_SEED = 42
SEEDS = range(10, 20)

PROPAGATION_PROBABILITY = 0.20
MAX_HOPS = 3
PROPAGATION_MODE = "degree_normalized"

OUTPUT_DIR = Path("reports/propagation_seed_analysis_normalized")


# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------

def get_link_type(topology: nx.Graph, edge: tuple) -> str:
    """Return the link type for an undirected topology edge."""
    u, v = edge

    if topology.has_edge(u, v):
        return topology.edges[u, v].get("link_type", "unknown")

    if topology.has_edge(v, u):
        return topology.edges[v, u].get("link_type", "unknown")

    return "unknown"


def get_mean_endpoint_degree(
    topology: nx.Graph,
    edge: tuple,
) -> float:
    """Calculate the mean degree of the two endpoints."""
    u, v = edge
    return (topology.degree(u) + topology.degree(v)) / 2


# ------------------------------------------------------------
# MAIN EXPERIMENT
# ------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("DEGREE-NORMALIZED PROPAGATION SEED BIAS ANALYSIS")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate a fixed topology for a controlled comparison.
    topology = generate_topology(seed=TOPOLOGY_SEED)

    edges = list(topology.edges())

    print(f"\nTopology nodes: {topology.number_of_nodes()}")
    print(f"Topology edges: {len(edges)}")
    print(f"Random seeds: {len(SEEDS)}")
    print(f"Propagation probability: {PROPAGATION_PROBABILITY}")
    print(f"Maximum hops: {MAX_HOPS}")
    print(f"Propagation mode: {PROPAGATION_MODE}")

    results = []

    # Every edge is used as an initial root fault.
    for seed in SEEDS:
        print(f"\nRunning seed {seed}...")

        for root_edge in edges:
            result = simulate_fault_propagation(
                topology=topology,
                initial_faults=[root_edge],
                propagation_probability=PROPAGATION_PROBABILITY,
                max_hops=MAX_HOPS,
                seed=seed,
                propagation_mode=PROPAGATION_MODE,
            )

            root_source, root_destination = root_edge

            results.append(
                {
                    "seed": seed,
                    "propagation_mode": PROPAGATION_MODE,
                    "root_source": root_source,
                    "root_destination": root_destination,
                    "root_link_type": get_link_type(
                        topology,
                        root_edge,
                    ),
                    "root_mean_endpoint_degree": get_mean_endpoint_degree(
                        topology,
                        root_edge,
                    ),
                    "total_affected_links": result[
                        "total_affected_links"
                    ],
                    "propagated_links": result[
                        "propagated_links"
                    ],
                    "max_hops_reached": result[
                        "max_hops_reached"
                    ],
                }
            )

    # --------------------------------------------------------
    # SAVE RAW RESULTS
    # --------------------------------------------------------

    df = pd.DataFrame(results)

    raw_path = OUTPUT_DIR / "propagation_seed_results.csv"
    df.to_csv(raw_path, index=False)

    print(f"\nRaw results saved: {raw_path}")
    print(f"Total experiment runs: {len(df)}")

    # --------------------------------------------------------
    # SUMMARY BY ROOT LINK TYPE
    # --------------------------------------------------------

    summary = (
        df.groupby("root_link_type")["total_affected_links"]
        .agg(
            count="count",
            mean="mean",
            median="median",
            std="std",
            minimum="min",
            maximum="max",
        )
        .reset_index()
    )

    summary_path = OUTPUT_DIR / "summary_by_link_type.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 60)
    print("CASCADE SIZE BY ROOT LINK TYPE")
    print("=" * 60)
    print(summary.to_string(index=False))

    # --------------------------------------------------------
    # DEGREE-CASCADE CORRELATION BY SEED
    # --------------------------------------------------------

    correlations = []

    for seed, group in df.groupby("seed"):
        correlation = group[
            [
                "root_mean_endpoint_degree",
                "total_affected_links",
            ]
        ].corr().iloc[0, 1]

        correlations.append(
            {
                "seed": seed,
                "propagation_mode": PROPAGATION_MODE,
                "degree_cascade_correlation": correlation,
            }
        )

    correlation_df = pd.DataFrame(correlations)

    correlation_path = OUTPUT_DIR / "degree_correlation_by_seed.csv"
    correlation_df.to_csv(correlation_path, index=False)

    print("\n" + "=" * 60)
    print("DEGREE-CASCADE CORRELATION BY SEED")
    print("=" * 60)
    print(correlation_df.to_string(index=False))

    mean_correlation = correlation_df[
        "degree_cascade_correlation"
    ].mean()

    std_correlation = correlation_df[
        "degree_cascade_correlation"
    ].std()

    print("\nMean correlation:", round(mean_correlation, 4))
    print("Std correlation:", round(std_correlation, 4))

    # --------------------------------------------------------
    # SUMMARY BY ROOT DEGREE
    # --------------------------------------------------------

    degree_summary = (
        df.groupby("root_mean_endpoint_degree")[
            "total_affected_links"
        ]
        .agg(
            count="count",
            mean="mean",
            median="median",
            std="std",
        )
        .reset_index()
    )

    degree_path = OUTPUT_DIR / "summary_by_root_degree.csv"
    degree_summary.to_csv(degree_path, index=False)

    print("\n" + "=" * 60)
    print("SUMMARY BY ROOT ENDPOINT DEGREE")
    print("=" * 60)
    print(degree_summary.to_string(index=False))

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETED")
    print("=" * 60)

    print(f"Propagation mode: {PROPAGATION_MODE}")
    print(f"Total runs: {len(df)}")
    print(f"Mean cascade size: {df['total_affected_links'].mean():.2f}")
    print(f"Median cascade size: {df['total_affected_links'].median():.2f}")
    print(f"Std cascade size: {df['total_affected_links'].std():.2f}")
    print(f"Mean degree correlation: {mean_correlation:.4f}")
    print(f"Correlation std: {std_correlation:.4f}")

    print("\nOutput directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
