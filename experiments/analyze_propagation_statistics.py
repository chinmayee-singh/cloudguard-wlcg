
from pathlib import Path

import numpy as np
import pandas as pd


INPUT = Path(
    "reports/topology_generalization/raw_results.csv"
)

OUTPUT = Path("reports/propagation_statistics")
OUTPUT.mkdir(parents=True, exist_ok=True)


def bootstrap_ci(values, iterations=10000, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)

    samples = rng.choice(
        values,
        size=(iterations, len(values)),
        replace=True,
    )

    means = samples.mean(axis=1)

    return (
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def main():
    df = pd.read_csv(INPUT)

    # First aggregate within each topology and simulation seed.
    grouped = (
        df.groupby([
            "topology_seed",
            "simulation_seed",
            "probability",
            "mode",
        ])
        .agg(
            cascade_size=("total_affected_links", "mean"),
            degree_correlation=(
                "root_mean_endpoint_degree",
                lambda x: np.nan,
            ),
        )
        .reset_index()
    )

    correlation_rows = []

    raw_correlations = []

    for keys, group in df.groupby([
        "topology_seed",
        "simulation_seed",
        "probability",
        "mode",
    ]):

        correlation = group[
            [
                "root_mean_endpoint_degree",
                "total_affected_links",
            ]
        ].corr().iloc[0, 1]

        raw_correlations.append({
            "topology_seed": keys[0],
            "simulation_seed": keys[1],
            "probability": keys[2],
            "mode": keys[3],
            "correlation": correlation,
        })

    corr_df = pd.DataFrame(raw_correlations)

    # Confidence intervals across topology/seed combinations.
    for (probability, mode), group in corr_df.groupby(
        ["probability", "mode"]
    ):

        values = group["correlation"].dropna().values
        low, high = bootstrap_ci(values)

        correlation_rows.append({
            "probability": probability,
            "mode": mode,
            "mean_correlation": values.mean(),
            "std_correlation": values.std(ddof=1),
            "ci_95_lower": low,
            "ci_95_upper": high,
            "combinations": len(values),
        })

    correlation_summary = pd.DataFrame(correlation_rows)

    correlation_summary.to_csv(
        OUTPUT / "correlation_confidence_intervals.csv",
        index=False,
    )

    # Paired normalized-vs-independent differences.
    paired = corr_df.pivot_table(
        index=[
            "topology_seed",
            "simulation_seed",
            "probability",
        ],
        columns="mode",
        values="correlation",
    ).dropna()

    paired["correlation_reduction"] = (
        paired["independent"]
        - paired["degree_normalized"]
    )

    paired_summary = (
        paired.groupby("probability")[
            "correlation_reduction"
        ]
        .agg(["mean", "std", "median", "min", "max"])
        .reset_index()
    )

    paired_summary.to_csv(
        OUTPUT / "paired_correlation_reduction.csv",
        index=False,
    )

    print("\nCORRELATION CONFIDENCE INTERVALS")
    print("=" * 65)
    print(correlation_summary.to_string(index=False))

    print("\nPAIRED CORRELATION REDUCTION")
    print("=" * 65)
    print(paired_summary.to_string(index=False))

    print("\nFraction of paired cases with reduced correlation:")

    for probability, group in paired.groupby(level="probability"):
        fraction = (
            group["correlation_reduction"] > 0
        ).mean()

        print(f"p={probability}: {fraction:.3f}")

    print("\nSaved results to:", OUTPUT)


if __name__ == "__main__":
    main()
