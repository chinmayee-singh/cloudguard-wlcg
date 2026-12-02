
from pathlib import Path

import pandas as pd

from wlcg_fault_lens.topology.generator import generate_topology
from wlcg_fault_lens.fault_injection.propagation import (
    simulate_fault_propagation,
)


def main():
    topology = generate_topology(seed=42)

    # Select an existing physical network link.
    initial_fault = list(topology.edges())[0]

    probabilities = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
    seeds = [11, 22, 33, 44, 55]

    records = []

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
                "probability": probability,
                "seed": seed,
                "initial_fault": str(initial_fault),
                "total_affected_links": result["total_affected_links"],
                "propagated_links": result["propagated_links"],
                "max_hops_reached": result["max_hops_reached"],
            })

    results = pd.DataFrame(records)

    summary = (
        results.groupby("probability")
        .agg(
            mean_affected_links=("total_affected_links", "mean"),
            std_affected_links=("total_affected_links", "std"),
            mean_propagated_links=("propagated_links", "mean"),
            mean_max_hops=("max_hops_reached", "mean"),
        )
        .reset_index()
    )

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_dir / "propagation_runs.csv", index=False)
    summary.to_csv(output_dir / "propagation_summary.csv", index=False)

    print("\nFAULT PROPAGATION EXPERIMENT")
    print("---------------------------")
    print("Topology nodes:", topology.number_of_nodes())
    print("Topology links:", topology.number_of_edges())
    print("Initial fault:", initial_fault)
    print("\nSUMMARY")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
