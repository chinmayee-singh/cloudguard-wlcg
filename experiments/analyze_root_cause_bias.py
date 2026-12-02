
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from wlcg_fault_lens.topology.generator import generate_topology


DATA_PATH = Path(
    "data/synthetic/link_telemetry_cascade_30d_300c.parquet"
)

OUTPUT_DIR = Path("reports/root_cause_analysis")


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("ROOT-CAUSE AND TOPOLOGY BIAS ANALYSIS")
    print("=" * 60)

    df = pd.read_parquet(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    events = df[df["fault_start"] == 1].copy()

    # Recreate the topology used by the simulator.
    topology = generate_topology(seed=42)

    edges = list(topology.edges(data=True))

    edge_metadata = []

    for index, (source, destination, attributes) in enumerate(edges):

        link_id = f"LINK-{index + 1:04d}"

        edge_metadata.append({
            "link_id": link_id,
            "source_site": source,
            "destination_site": destination,
            "link_type": attributes.get("link_type", "unknown"),
            "source_degree": topology.degree(source),
            "destination_degree": topology.degree(destination),
            "mean_endpoint_degree": (
                topology.degree(source)
                + topology.degree(destination)
            ) / 2,
        })

    edge_df = pd.DataFrame(edge_metadata)

    # --------------------------------------------------
    # 1. Root-cause analysis
    # --------------------------------------------------

    roots = events[
        events["propagation_hop"] == 0
    ].copy()

    roots = roots.merge(
        edge_df[
            ["link_id", "mean_endpoint_degree"]
        ],
        on="link_id",
        how="left",
        validate="many_to_one",
    )

    cascade_sizes = (
        events.groupby("cascade_id")
        .size()
        .rename("cascade_size")
        .reset_index()
    )

    root_analysis = roots[
        [
            "cascade_id",
            "link_id",
            "link_type",
            "mean_endpoint_degree",
        ]
    ].merge(
        cascade_sizes,
        on="cascade_id",
        validate="one_to_one",
    )

    print("\nCASCADE SIZE BY ROOT LINK TYPE")
    print("------------------------------")

    root_type_stats = (
        root_analysis.groupby("link_type")
        ["cascade_size"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .round(2)
    )

    print(root_type_stats)

    root_type_stats.to_csv(
        OUTPUT_DIR / "cascade_size_by_root_type.csv"
    )

    # --------------------------------------------------
    # 2. Cascade size versus root endpoint degree
    # --------------------------------------------------

    print("\nCASCADE SIZE VS ROOT ENDPOINT DEGREE")
    print("------------------------------------")

    correlation = root_analysis[
        ["mean_endpoint_degree", "cascade_size"]
    ].corr().iloc[0, 1]

    print(
        "Pearson correlation:",
        round(correlation, 4),
    )

    print(
        "Mean root endpoint degree:",
        round(
            root_analysis["mean_endpoint_degree"].mean(),
            2,
        ),
    )

    root_analysis.to_csv(
        OUTPUT_DIR / "root_cause_cascade_analysis.csv",
        index=False,
    )

    # --------------------------------------------------
    # 3. Normalize events by available links
    # --------------------------------------------------

    print("\nEVENT RATE PER AVAILABLE LINK")
    print("-----------------------------")

    link_population = (
        df[["link_id", "link_type"]]
        .drop_duplicates()
        .groupby("link_type")
        .size()
        .rename("available_links")
    )

    event_counts = (
        events.groupby("link_type")
        .size()
        .rename("fault_events")
    )

    normalized = pd.concat(
        [link_population, event_counts],
        axis=1,
    ).fillna(0)

    normalized["events_per_link"] = (
        normalized["fault_events"]
        / normalized["available_links"]
    )

    print(normalized.round(2))

    normalized.to_csv(
        OUTPUT_DIR / "normalized_link_type_event_rates.csv"
    )

    # --------------------------------------------------
    # 4. Plot cascade size by root link type
    # --------------------------------------------------

    plt.figure(figsize=(9, 5))

    root_analysis.boxplot(
        column="cascade_size",
        by="link_type",
        grid=False,
    )

    plt.suptitle("")
    plt.title("Cascade Size by Root Link Type")
    plt.xlabel("Root link type")
    plt.ylabel("Number of fault events")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cascade_size_by_root_type.png",
        dpi=200,
    )

    plt.close()

    # --------------------------------------------------
    # 5. Plot degree versus cascade size
    # --------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.scatter(
        root_analysis["mean_endpoint_degree"],
        root_analysis["cascade_size"],
        alpha=0.65,
    )

    plt.xlabel("Mean degree of root link endpoints")
    plt.ylabel("Cascade size")
    plt.title("Root Endpoint Degree vs Cascade Size")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "root_degree_vs_cascade_size.png",
        dpi=200,
    )

    plt.close()

    print("\nOUTPUT FILES")
    print("------------")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(path)

    print("\nROOT-CAUSE ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
