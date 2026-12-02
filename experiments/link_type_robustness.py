
from pathlib import Path

import pandas as pd

from wlcg_fault_lens.topology.generator import generate_topology
from wlcg_fault_lens.fault_injection.propagation import (
    simulate_fault_propagation,
)


def main():
    topology = generate_topology(seed=42)

    link_types = ["backbone", "peer", "access"]
    probabilities = [0.1, 0.2, 0.35, 0.5]
    seeds = [11, 22, 33, 44, 55]
    edges_per_type = 20

    records = []

    for link_type in link_types:
        candidates = sorted(
            [
                (u, v)
                for u, v, data in topology.edges(data=True)
                if data.get("link_type") == link_type
            ]
        )

        selected_edges = candidates[:edges_per_type]

        print(
            f"\n{link_type}: testing "
            f"{len(selected_edges)} starting links"
        )

        for edge_index, initial_fault in enumerate(selected_edges):
            for probability in probabilities:
                for seed in seeds:
                    result = simulate_fault_propagation(
                        topology=topology,
                        initial_faults=[initial_fault],
                        propagation_probability=probability,
                        max_hops=3,
                        seed=seed,
                    )

                    records.append({
                        "link_type": link_type,
                        "edge_index": edge_index,
                        "initial_fault": str(initial_fault),
                        "probability": probability,
                        "seed": seed,
                        "total_affected_links": result[
                            "total_affected_links"
                        ],
                        "propagated_links": result[
                            "propagated_links"
                        ],
                    })

    results = pd.DataFrame(records)

    summary = (
        results.groupby(["link_type", "probability"])
        .agg(
            runs=("total_affected_links", "count"),
            mean_affected_links=("total_affected_links", "mean"),
            std_affected_links=("total_affected_links", "std"),
            median_affected_links=("total_affected_links", "median"),
            min_affected_links=("total_affected_links", "min"),
            max_affected_links=("total_affected_links", "max"),
        )
        .reset_index()
    )

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "link_type_robustness_runs.csv",
        index=False,
    )
    summary.to_csv(
        output_dir / "link_type_robustness_summary.csv",
        index=False,
    )

    print("\nROBUST LINK-TYPE COMPARISON")
    print(summary.to_string(index=False))

    print("\nTotal runs:", len(results))


if __name__ == "__main__":
    main()
