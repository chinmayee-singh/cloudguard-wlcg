
from pathlib import Path

import pandas as pd

from wlcg_fault_lens.topology.heterogeneous_generator import (
    generate_heterogeneous_topology,
)
from wlcg_fault_lens.impact_analysis.mitigation import (
    STRATEGIES,
    simulate_mitigation,
)


ROOT = Path(__file__).resolve().parents[1]

SEEDS = [42, 43, 44, 45, 46]

SERVICES = [
    "authentication",
    "scheduler",
    "compute_site_01",
    "compute_site_02",
    "storage_site_01",
    "storage_site_02",
    "data_transfer",
    "monitoring",
]

MAX_HOPS = 2


def main():

    print("\nSTARTING RESILIENCE BENCHMARK")
    print("=" * 65)

    results = []

    for seed in SEEDS:

        print(f"\nGenerating topology for seed {seed}")

        topology = generate_heterogeneous_topology(
            seed=seed,
        )

        for service in SERVICES:

            for strategy in STRATEGIES:

                result = simulate_mitigation(
                    infrastructure=topology,
                    affected_service=service,
                    strategy=strategy,
                    max_hops=MAX_HOPS,
                )

                row = {
                    "seed": seed,
                    "affected_service": service,
                    "strategy": strategy,
                    "max_hops": MAX_HOPS,

                    "baseline_infrastructure_count":
                        result["baseline_infrastructure_count"],

                    "mitigated_infrastructure_count":
                        result["mitigated_infrastructure_count"],

                    "infrastructure_nodes_avoided":
                        result["infrastructure_nodes_avoided"],

                    "blast_radius_reduction_pct":
                        result["blast_radius_reduction_pct"],

                    "baseline_service_count":
                        result["baseline_service_count"],

                    "mitigated_service_count":
                        result["mitigated_service_count"],

                    "services_no_longer_reachable_count":
                        result["services_no_longer_reachable_count"],

                    "edges_removed":
                        result["edges_removed"],

                    "remaining_edge_count":
                        result["remaining_edge_count"],

                    "connected_components_after":
                        result["connected_components_after"],
                }

                results.append(row)

                print(
                    f"  {service:20s} | "
                    f"{strategy:18s} | "
                    f"blast reduction: "
                    f"{result['blast_radius_reduction_pct']:.2f}%"
                )

    # --------------------------------------------------------
    # Save raw experiment results
    # --------------------------------------------------------

    output_dir = ROOT / "reports/resilience_benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.DataFrame(results)

    raw.to_csv(
        output_dir / "resilience_results_by_seed.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Summary by strategy
    # --------------------------------------------------------

    metric_columns = [
        "baseline_infrastructure_count",
        "mitigated_infrastructure_count",
        "infrastructure_nodes_avoided",
        "blast_radius_reduction_pct",
        "services_no_longer_reachable_count",
        "edges_removed",
        "connected_components_after",
    ]

    summary = (
        raw.groupby("strategy")[metric_columns]
        .agg(["mean", "std", "min", "max"])
    )

    summary.to_csv(
        output_dir / "resilience_strategy_summary.csv"
    )

    # --------------------------------------------------------
    # Summary by service and strategy
    # --------------------------------------------------------

    service_summary = (
        raw.groupby(["affected_service", "strategy"])[
            [
                "mitigated_infrastructure_count",
                "blast_radius_reduction_pct",
                "services_no_longer_reachable_count",
                "edges_removed",
            ]
        ]
        .agg(["mean", "std"])
    )

    service_summary.to_csv(
        output_dir / "resilience_by_service.csv"
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n\nRESILIENCE STRATEGY SUMMARY")
    print("=" * 75)

    print(
        summary.round(3).to_string()
    )

    print("\n\nRESULTS BY SERVICE")
    print("=" * 75)

    for service in SERVICES:

        subset = raw[
            raw["affected_service"] == service
        ]

        print(f"\n{service.upper()}")

        print(
            subset[
                [
                    "strategy",
                    "mitigated_infrastructure_count",
                    "blast_radius_reduction_pct",
                    "services_no_longer_reachable_count",
                    "edges_removed",
                ]
            ].to_string(index=False)
        )

    print("\n\nBENCHMARK COMPLETED")

    print("Total evaluations:", len(raw))
    print("Topology seeds:", len(SEEDS))
    print("Services:", len(SERVICES))
    print("Strategies:", len(STRATEGIES))

    print("\nReports saved to:")
    print(output_dir)


if __name__ == "__main__":
    main()
