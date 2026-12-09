
from pathlib import Path

import pandas as pd

from wlcg_fault_lens.impact_analysis.mitigation import (
    simulate_isolation,
)
from wlcg_fault_lens.topology.heterogeneous_generator import (
    generate_heterogeneous_topology,
)


def main():
    services = [
        "authentication",
        "scheduler",
        "compute_site_01",
        "compute_site_02",
        "storage_site_01",
        "storage_site_02",
        "data_transfer",
        "monitoring",
    ]

    seeds = [42, 43, 44, 45, 46]

    records = []

    for seed in seeds:
        topology = generate_heterogeneous_topology(seed=seed)

        for service in services:
            result = simulate_isolation(
                infrastructure=topology,
                affected_service=service,
                max_hops=2,
            )

            records.append({
                "seed": seed,
                "service": service,
                "baseline_nodes": result[
                    "baseline_infrastructure_count"
                ],
                "mitigated_nodes": result[
                    "mitigated_infrastructure_count"
                ],
                "nodes_avoided": result[
                    "infrastructure_nodes_avoided"
                ],
                "blast_radius_reduction_pct": result[
                    "blast_radius_reduction_pct"
                ],
            })

    results = pd.DataFrame(records)

    output_dir = Path("reports/mitigation_evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "mitigation_by_service_seed.csv",
        index=False,
    )

    summary = (
        results.groupby("service")
        .agg(
            mean_baseline_nodes=("baseline_nodes", "mean"),
            mean_mitigated_nodes=("mitigated_nodes", "mean"),
            mean_nodes_avoided=("nodes_avoided", "mean"),
            mean_blast_radius_reduction_pct=(
                "blast_radius_reduction_pct", "mean"
            ),
            std_blast_radius_reduction_pct=(
                "blast_radius_reduction_pct", "std"
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        output_dir / "mitigation_summary.csv",
        index=False,
    )

    print("\nMULTI-SERVICE MITIGATION EVALUATION")
    print("=" * 75)
    print(summary.to_string(index=False))

    print("\nTotal scenarios:", len(results))
    print("Topology seeds:", len(seeds))
    print("Services evaluated:", len(services))
    print("Reports saved to:", output_dir)


if __name__ == "__main__":
    main()
