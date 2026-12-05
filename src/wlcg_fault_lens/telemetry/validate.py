
import pandas as pd


def validate_telemetry(path="data/synthetic/link_telemetry.parquet"):

    df = pd.read_parquet(path)

    print("TELEMETRY QUALITY REPORT")
    print("------------------------")

    # 1. Dataset dimensions
    print("\nShape:", df.shape)

    # 2. Missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # 3. Duplicate records
    print("\nDuplicate records:", df.duplicated(
        subset=["timestamp", "link_id"]
    ).sum())

    # 4. Unique links and timestamps
    print("\nUnique links:", df["link_id"].nunique())
    print("Unique timestamps:", df["timestamp"].nunique())

    # 5. Feature ranges
    features = [
        "latency_ms",
        "packet_loss_pct",
        "bandwidth_utilization_pct",
        "throughput_gbps",
    ]

    print("\nFeature ranges:")
    print(df[features].describe().loc[["min", "mean", "max"]])

    # 6. Fault distribution
    print("\nFault onsets:", df["fault_start"].sum())
    print("Active fault records:", df["fault_active"].sum())

    # 7. Future-label distribution
    label_columns = [
        "will_degrade_15m",
        "will_degrade_30m",
        "will_degrade_60m",
    ]

    print("\nFuture label positive rates:")
    for column in label_columns:
        print(
            column,
            f"{df[column].mean() * 100:.2f}%"
        )

    # 8. Fault distribution by link
    events_per_link = df.groupby("link_id")["fault_start"].sum()

    print("\nLinks with at least one fault:")
    print((events_per_link > 0).sum())

    print("\nMaximum faults on one link:")
    print(events_per_link.max())


if __name__ == "__main__":
    validate_telemetry()
