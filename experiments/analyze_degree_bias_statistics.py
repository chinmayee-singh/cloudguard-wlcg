
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "reports" / "multi_topology_benchmark" / "degree_group_by_seed.csv"
OUTPUT_DIR = ROOT / "reports" / "multi_topology_benchmark"

# Percentage reductions are not meaningful when the original propagation-rate
# gap is extremely small. A threshold of 0.01 means one percentage point
# when propagation_rate is represented as a fraction.
MIN_BASELINE_GAP = {
    "mean_cascade_size": 0.0,
    "mean_propagated_links": 0.0,
    "propagation_rate": 0.01,
}


def confidence_interval(values):
    """Return mean and 95% t-based confidence interval."""
    values = pd.Series(values).dropna().astype(float)
    n = len(values)

    if n == 0:
        return np.nan, np.nan, np.nan, 0

    mean = values.mean()

    if n == 1:
        return mean, np.nan, np.nan, n

    standard_error = values.std(ddof=1) / np.sqrt(n)
    critical_value = t.ppf(0.975, df=n - 1)
    margin = critical_value * standard_error

    return mean, mean - margin, mean + margin, n


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT}")

    df = pd.read_csv(INPUT)

    required = {
        "topology_family",
        "topology_seed",
        "probability",
        "mode",
        "root_degree_group",
        "mean_cascade_size",
        "mean_propagated_links",
        "propagation_rate",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    metrics = [
        "mean_cascade_size",
        "mean_propagated_links",
        "propagation_rate",
    ]

    index = [
        "topology_family",
        "topology_seed",
        "probability",
        "mode",
    ]

    wide = df.pivot_table(
        index=index,
        columns="root_degree_group",
        values=metrics,
        aggfunc="first",
    )

    # Calculate high-degree minus low-degree differences.
    seed_rows = []

    for metric in metrics:
        for group_name in ["low", "high"]:
            if (metric, group_name) not in wide.columns:
                wide[(metric, group_name)] = np.nan

        differences = wide[(metric, "high")] - wide[(metric, "low")]

        for key, value in differences.items():
            family, seed, probability, mode = key

            seed_rows.append({
                "topology_family": family,
                "topology_seed": seed,
                "probability": probability,
                "mode": mode,
                "metric": metric,
                "high_minus_low": value,
            })

    seed_results = pd.DataFrame(seed_rows).dropna(
        subset=["high_minus_low"]
    )

    seed_output = OUTPUT_DIR / "degree_bias_seed_level.csv"
    seed_results.to_csv(seed_output, index=False)

    # Compare independent and normalized modes using paired topology seeds.
    paired = seed_results.pivot_table(
        index=["topology_family", "topology_seed", "probability", "metric"],
        columns="mode",
        values="high_minus_low",
        aggfunc="first",
    ).reset_index()

    if "independent" not in paired.columns:
        raise ValueError("No independent-mode results found.")

    if "degree_normalized" not in paired.columns:
        raise ValueError("No degree_normalized results found.")

    paired = paired.dropna(
        subset=["independent", "degree_normalized"]
    ).copy()

    paired["gap_reduction"] = (
        paired["independent"] - paired["degree_normalized"]
    )

    # Keep absolute gap reductions for every valid pair.
    # Only calculate percentages when the independent baseline is large
    # enough to make the ratio interpretable.
    paired["gap_reduction_pct"] = np.nan

    for metric, threshold in MIN_BASELINE_GAP.items():
        valid = (
            paired["metric"].eq(metric)
            & paired["independent"].gt(threshold)
        )

        paired.loc[valid, "gap_reduction_pct"] = (
            100
            * paired.loc[valid, "gap_reduction"]
            / paired.loc[valid, "independent"]
        )

    paired_output = OUTPUT_DIR / "degree_bias_paired_seed_comparison.csv"
    paired.to_csv(paired_output, index=False)

    # Summarize across topology seeds, not individual simulations.
    summary_rows = []

    grouping = ["topology_family", "probability", "metric"]

    for keys, group in paired.groupby(grouping):
        family, probability, metric = keys

        for column, label in [
            ("independent", "independent_gap"),
            ("degree_normalized", "normalized_gap"),
            ("gap_reduction", "gap_reduction"),
            ("gap_reduction_pct", "gap_reduction_pct"),
        ]:
            mean, lower, upper, n = confidence_interval(group[column])

            summary_rows.append({
                "topology_family": family,
                "probability": probability,
                "metric": metric,
                "measure": label,
                "n_topology_seeds": n,
                "mean": mean,
                "ci_95_lower": lower,
                "ci_95_upper": upper,
            })

    summary = pd.DataFrame(summary_rows)

    summary_output = OUTPUT_DIR / "degree_bias_statistical_summary.csv"
    summary.to_csv(summary_output, index=False)

    print("\nDEGREE-ASSOCIATED CASCADE BIAS: STATISTICAL ANALYSIS")
    print("=" * 75)

    print("\nPaired topology-seed comparison:")
    print(paired.to_string(index=False))

    print("\nSummary with 95% confidence intervals:")
    print(summary.to_string(index=False))

    print("\nPercentage calculation rule:")
    print(
        "Percentage reductions are omitted when the independent "
        "baseline gap is not greater than the metric-specific threshold."
    )
    print("Thresholds:", MIN_BASELINE_GAP)
    print(
        "Absolute gap reductions remain available even when "
        "percentage reductions are undefined."
    )

    print("\nFiles saved:")
    print(seed_output)
    print(paired_output)
    print(summary_output)

    print(
        "\nIMPORTANT: Confidence intervals use topology seeds as "
        "the replication unit. There are only five planned topology "
        "seeds per family, so results are exploratory. Small-world "
        "results have only two seeds and should be interpreted cautiously."
    )


if __name__ == "__main__":
    main()
