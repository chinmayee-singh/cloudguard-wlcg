
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from wlcg_fault_lens.topology.generator import generate_topology


SEEDS = [42, 43, 44, 45, 46]
N_NODES = 150
TARGET_EDGES = 298

OUTPUT = Path("reports/multi_topology_benchmark")
OUTPUT.mkdir(parents=True, exist_ok=True)


def generate_scale_free(seed):
    return nx.barabasi_albert_graph(
        N_NODES, 2, seed=seed
    )


def generate_small_world(seed):
    return nx.connected_watts_strogatz_graph(
        N_NODES,
        k=4,
        p=0.10,
        tries=100,
        seed=seed,
    )


def generate_random(seed):
    """Generate a connected random graph using a seed-specific retry sequence."""

    for attempt in range(100):
        candidate_seed = seed * 1000 + attempt

        graph = nx.gnm_random_graph(
            N_NODES,
            TARGET_EDGES,
            seed=candidate_seed,
        )

        if nx.is_connected(graph):
            graph.graph["requested_seed"] = seed
            graph.graph["generator_seed"] = candidate_seed
            return graph

    raise RuntimeError(
        f"Could not generate a connected random graph for seed {seed}"
    )


def get_topology(family, seed):
    if family == "wlcg_inspired":
        return generate_topology(seed=seed)

    if family == "scale_free":
        return generate_scale_free(seed)

    if family == "small_world":
        return generate_small_world(seed)

    if family == "random":
        return generate_random(seed)

    raise ValueError(f"Unknown family: {family}")


def characterize(graph, family, seed):
    degrees = np.array([
        degree for _, degree in graph.degree()
    ])

    degree_mean = degrees.mean()
    degree_std = degrees.std()

    try:
        assortativity = nx.degree_assortativity_coefficient(graph)
    except (ValueError, ZeroDivisionError):
        assortativity = np.nan

    return {
        "topology_family": family,
        "seed": seed,
        "generator_seed": graph.graph.get("generator_seed", seed),
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "average_degree": degree_mean,
        "degree_std": degree_std,
        "degree_cv": (
            degree_std / degree_mean
            if degree_mean else np.nan
        ),
        "minimum_degree": degrees.min(),
        "maximum_degree": degrees.max(),
        "average_clustering": nx.average_clustering(graph),
        "average_shortest_path": nx.average_shortest_path_length(graph),
        "degree_assortativity": assortativity,
    }


def main():
    families = [
        "wlcg_inspired",
        "scale_free",
        "small_world",
        "random",
    ]

    records = []

    for family in families:
        for seed in SEEDS:
            graph = get_topology(family, seed)

            records.append(
                characterize(graph, family, seed)
            )

            if family == "random":
                print(
                    f"Random topology | requested seed={seed} "
                    f"| generator seed={graph.graph['generator_seed']}"
                )

    df = pd.DataFrame(records)

    df.to_csv(
        OUTPUT / "topology_structure_metrics.csv",
        index=False,
    )

    summary = (
        df.groupby("topology_family")
        .agg({
            "nodes": "mean",
            "edges": "mean",
            "average_degree": "mean",
            "degree_std": "mean",
            "degree_cv": "mean",
            "minimum_degree": "mean",
            "maximum_degree": "mean",
            "average_clustering": "mean",
            "average_shortest_path": "mean",
            "degree_assortativity": "mean",
        })
        .reset_index()
    )

    print("\nTOPOLOGY STRUCTURE COMPARISON")
    print("=" * 85)
    print(summary.to_string(index=False))

    print("\nDetailed results saved to:")
    print(OUTPUT / "topology_structure_metrics.csv")


if __name__ == "__main__":
    main()
