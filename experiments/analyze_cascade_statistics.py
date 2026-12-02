
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_PATH = Path(
    "data/synthetic/link_telemetry_cascade_30d_300c.parquet"
)

OUTPUT_DIR = Path("reports/cascade_analysis")


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CASCADE STATISTICAL ANALYSIS")
    print("=" * 60)

    df = pd.read_parquet(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    events = df[df["fault_start"] == 1].copy()

    # --------------------------------------------------
    # 1. Cascade size distribution
    # --------------------------------------------------

    cascade_stats = (
        events.groupby("cascade_id")
        .agg(
            total_events=("link_id", "count"),
            root_link=("root_fault_link_id", "first"),
            root_timestamp=("timestamp", "min"),
            max_hop=("propagation_hop", "max"),
            unique_link_types=("link_type", "nunique"),
        )
        .reset_index()
    )

    for hop in range(4):

        hop_counts = (
            events[events["propagation_hop"] == hop]
            .groupby("cascade_id")
            .size()
            .rename(f"hop_{hop}_events")
        )

        cascade_stats = cascade_stats.merge(
            hop_counts,
            on="cascade_id",
            how="left",
        )

        cascade_stats[f"hop_{hop}_events"] = (
            cascade_stats[f"hop_{hop}_events"]
            .fillna(0)
            .astype(int)
        )

    cascade_stats["propagated_events"] = (
        cascade_stats["total_events"] - 1
    )

    cascade_stats["propagation_ratio"] = (
        cascade_stats["propagated_events"]
        / cascade_stats["total_events"]
    )

    cascade_stats = cascade_stats.sort_values(
        "total_events",
        ascending=False,
    )

    cascade_stats.to_csv(
        OUTPUT_DIR / "cascade_statistics.csv",
        index=False,
    )

    # --------------------------------------------------
    # 2. Overall statistics
    # --------------------------------------------------

    sizes = cascade_stats["total_events"]

    print("\nCASCADE SIZE DISTRIBUTION")
    print("-------------------------")

    print("Number of cascades:", len(cascade_stats))
    print("Mean:", round(sizes.mean(), 2))
    print("Median:", round(sizes.median(), 2))
    print("Standard deviation:", round(sizes.std(), 2))
    print("Minimum:", int(sizes.min()))
    print("Maximum:", int(sizes.max()))
    print("25th percentile:", round(sizes.quantile(0.25), 2))
    print("75th percentile:", round(sizes.quantile(0.75), 2))
    print("90th percentile:", round(sizes.quantile(0.90), 2))

    print(
        "Coefficient of variation:",
        round(sizes.std() / sizes.mean(), 3),
    )

    # --------------------------------------------------
    # 3. Propagation hop distribution
    # --------------------------------------------------

    print("\nPROPAGATION HOP DISTRIBUTION")
    print("----------------------------")

    hop_distribution = (
        events["propagation_hop"]
        .value_counts()
        .sort_index()
    )

    for hop, count in hop_distribution.items():

        percentage = count / len(events) * 100

        print(
            f"Hop {hop}: {count} events "
            f"({percentage:.2f}%)"
        )

    # --------------------------------------------------
    # 4. Link type analysis
    # --------------------------------------------------

    print("\nFAULT EVENTS BY LINK TYPE")
    print("-------------------------")

    link_type_stats = (
        events.groupby("link_type")
        .agg(
            total_events=("link_id", "count"),
            unique_links=("link_id", "nunique"),
            affected_cascades=("cascade_id", "nunique"),
        )
        .sort_values("total_events", ascending=False)
    )

    print(link_type_stats)

    link_type_stats.to_csv(
        OUTPUT_DIR / "link_type_statistics.csv"
    )

    # --------------------------------------------------
    # 5. Daily cascade distribution
    # --------------------------------------------------

    daily_stats = (
        cascade_stats.assign(
            date=cascade_stats["root_timestamp"].dt.date
        )
        .groupby("date")
        .agg(
            cascades=("cascade_id", "count"),
            total_events=("total_events", "sum"),
            mean_cascade_size=("total_events", "mean"),
        )
    )

    print("\nDAILY CASCADE DISTRIBUTION")
    print("--------------------------")
    print(daily_stats.to_string())

    daily_stats.to_csv(
        OUTPUT_DIR / "daily_cascade_statistics.csv"
    )

    # --------------------------------------------------
    # 6. Save plots
    # --------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.hist(
        sizes,
        bins=20,
        edgecolor="black",
    )

    plt.xlabel("Number of fault events")
    plt.ylabel("Number of cascades")
    plt.title("Cascade Size Distribution")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cascade_size_distribution.png",
        dpi=200,
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    hop_distribution.plot(
        kind="bar",
        edgecolor="black",
    )

    plt.xlabel("Propagation hop")
    plt.ylabel("Number of fault events")
    plt.title("Fault Events by Propagation Hop")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "propagation_hop_distribution.png",
        dpi=200,
    )

    plt.close()

    plt.figure(figsize=(10, 5))

    daily_stats["cascades"].plot(
        marker="o",
    )

    plt.xlabel("Date")
    plt.ylabel("Number of cascades")
    plt.title("Daily Initiating Failure Distribution")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "daily_cascade_distribution.png",
        dpi=200,
    )

    plt.close()

    print("\nOUTPUT FILES")
    print("------------")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(path)

    print("\nCASCADE ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
