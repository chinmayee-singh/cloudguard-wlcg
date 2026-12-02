
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_FILE = Path("reports/multi_topology_benchmark/raw_results.csv")
OUTPUT_DIR = Path("reports/multi_topology_benchmark")

GROUP_LABELS = ["low", "medium", "high"]


def assign_degree_groups(data):
    data = data.copy()
    data["root_degree_group"] = ""

    boundaries = []

    for (family, seed), graph_data in data.groupby(
        ["topology_family", "topology_seed"]
    ):
        indices = graph_data.index
        degrees = graph_data["root_mean_endpoint_degree"]

        unique_degrees = np.sort(degrees.unique())

        if len(unique_degrees) == 1:
            data.loc[indices, "root_degree_group"] = "single"
            boundaries.append({
                "topology_family": family,
                "topology_seed": seed,
                "root_degree_group": "single",
                "minimum_degree": unique_degrees[0],
                "maximum_degree": unique_degrees[0],
                "runs": len(graph_data),
            })
            continue

        # Two distinct values cannot produce three meaningful groups.
        if len(unique_degrees) == 2:
            degree_map = {
                unique_degrees[0]: "low",
                unique_degrees[1]: "high",
            }
            groups = degrees.map(degree_map)
        else:
            # Quantile grouping based on root observation frequencies.
            codes = pd.qcut(
                degrees,
                q=3,
                labels=False,
                duplicates="drop",
            )

            number_of_groups = int(codes.nunique())

            labels = (
                GROUP_LABELS[:number_of_groups]
                if number_of_groups <= 3
                else GROUP_LABELS
            )

            groups = codes.map(
                {i: labels[i] for i in range(number_of_groups)}
            )

        data.loc[indices, "root_degree_group"] = groups.astype(str)

        temp = pd.DataFrame({
            "degree": degrees,
            "group": groups,
        })

        for label, group_data in temp.groupby("group"):
            boundaries.append({
                "topology_family": family,
                "topology_seed": seed,
                "root_degree_group": label,
                "minimum_degree": group_data["degree"].min(),
                "maximum_degree": group_data["degree"].max(),
                "runs": len(group_data),
            })

    return data, pd.DataFrame(boundaries)


def summarize(data, columns):
    return (
        data.groupby(columns, observed=True)
        .agg(
            runs=("propagated_links", "size"),
            mean_root_degree=("root_mean_endpoint_degree", "mean"),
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
        .assign(
            propagation_rate_pct=lambda x: x["propagation_rate"] * 100
        )
    )


def main():
    print("=" * 65)
    print("CORRECTED DEGREE-STRATIFIED ANALYSIS")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = pd.read_csv(INPUT_FILE)

    data, boundaries = assign_degree_groups(data)

    summary = summarize(
        data,
        [
            "topology_family",
            "probability",
            "mode",
            "root_degree_group",
        ],
    )

    per_seed = summarize(
        data,
        [
            "topology_family",
            "topology_seed",
            "probability",
            "mode",
            "root_degree_group",
        ],
    )

    link_types = summarize(
        data,
        [
            "topology_family",
            "probability",
            "mode",
            "root_degree_group",
            "root_link_type",
        ],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        OUTPUT_DIR / "degree_group_summary.csv", index=False
    )
    per_seed.to_csv(
        OUTPUT_DIR / "degree_group_by_seed.csv", index=False
    )
    link_types.to_csv(
        OUTPUT_DIR / "degree_group_by_link_type.csv", index=False
    )
    boundaries.to_csv(
        OUTPUT_DIR / "degree_group_boundaries.csv", index=False
    )

    print("\nOVERALL RESULTS")
    print("=" * 65)

    columns = [
        "topology_family",
        "probability",
        "mode",
        "root_degree_group",
        "runs",
        "mean_root_degree",
        "mean_cascade_size",
        "median_cascade_size",
        "mean_propagated_links",
        "propagation_rate_pct",
    ]

    print(summary[columns].round(3).to_string(index=False))

    print("\nGROUP SIZES AND DEGREE BOUNDARIES")
    print("=" * 65)
    print(boundaries.round(3).to_string(index=False))

    print("\nSaved corrected CSV reports in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
