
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

    records = []

    for link_type in link_types:
        candidate_edges = [
            (u, v)
            for u, v, data in topology.edges(data=True)
            if data.get("link_type") == link_type
        ]

        if not candidate_edges:
            print(f"No links found for type: {link_type}")
            continue

        # Use a fixed representative edge for reproducibility.
        initial_fault = candidate_edges[0]

        print(
            f"{link_type}: {len(candidate_edges)} links; "
            f"starting fault: {initial_fault}"
        )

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
                    "probability": probability,
                    "seed": seed,
                    "initial_fault": str(initial_fault),
                    "total_affected_links": result["total_affected_links"],
                    "propagated_links": result["propagated_links"],
                    "max_hops_reached": result["max_hops_reached"],
                })

    results = pd.DataFrame(records)

    summary = (
        results.groupby(["link_type", "probability"])
        .agg(
            mean_affected_links=("total_affected_links", "mean"),
            std_affected_links=("total_affected_links", "std"),
            mean_propagated_links=("propagated_links", "mean"),
        )
        .reset_index()
    )

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "link_type_propagation_runs.csv",
        index=False,
    )
    summary.to_csv(
        output_dir / "link_type_propagation_summary.csv",
        index=False,
    )

    print("\nLINK-TYPE PROPAGATION SUMMARY")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
