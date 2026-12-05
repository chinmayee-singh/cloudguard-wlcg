
import pandas as pd


RAW_FEATURES = [
    "latency_ms",
    "packet_loss_pct",
    "bandwidth_utilization_pct",
    "throughput_gbps",
]

TARGET_COLUMNS = [
    "will_degrade_15m",
    "will_degrade_30m",
    "will_degrade_60m",
]

ROLLING_WINDOWS = {
    "5m": 1,
    "15m": 3,
    "30m": 6,
    "60m": 12,
}


def build_features(telemetry: pd.DataFrame) -> pd.DataFrame:
    """
    Build leakage-safe features from link telemetry.

    Current measurements are retained. Rolling statistics and
    changes are calculated using only measurements from earlier
    timestamps for the same network link.
    """

    required_columns = {
        "timestamp",
        "link_id",
        *RAW_FEATURES,
        *TARGET_COLUMNS,
    }

    missing = required_columns - set(telemetry.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if telemetry.empty:
        raise ValueError("Telemetry dataset is empty.")

    df = telemetry.copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = df.sort_values(
        ["link_id", "timestamp"]
    ).reset_index(drop=True)

    grouped = df.groupby("link_id", sort=False)

    for column in RAW_FEATURES:
        previous = grouped[column].shift(1)

        df[f"{column}_change"] = (
            df[column] - previous
        ).fillna(0)

        for window_name, window_size in ROLLING_WINDOWS.items():
            historical = grouped[column].transform(
                lambda series: series.shift(1).rolling(
                    window=window_size,
                    min_periods=1,
                ).mean()
            )

            df[f"{column}_mean_{window_name}"] = (
                historical.fillna(0)
            )

        historical_std = grouped[column].transform(
            lambda series: series.shift(1).rolling(
                window=12,
                min_periods=2,
            ).std()
        )

        df[f"{column}_std_60m"] = historical_std.fillna(0)

    # Keep identifiers, current measurements, engineered features,
    # and prediction targets. Exclude fault-state information.
    feature_columns = [
        "timestamp",
        "link_id",
    ]

    for column in ["source_site", "destination_site", "link_type"]:
        if column in df.columns:
            feature_columns.append(column)

    feature_columns += RAW_FEATURES

    engineered_columns = [
        column
        for column in df.columns
        if column.endswith("_change")
        or "_mean_" in column
        or column.endswith("_std_60m")
    ]

    feature_columns += engineered_columns
    feature_columns += TARGET_COLUMNS

    return df[feature_columns].copy()


if __name__ == "__main__":
    from wlcg_fault_lens.telemetry.synthetic import (
        generate_synthetic_telemetry,
    )

    telemetry = generate_synthetic_telemetry(
        days=1,
        seed=42,
    )

    features = build_features(telemetry)

    print("FEATURE ENGINEERING COMPLETE")
    print("-----------------------------")
    print(f"Rows: {len(features)}")
    print(f"Total columns: {len(features.columns)}")
    print(f"Engineered features: {len(engineered_columns) if False else len(features.columns) - len(TARGET_COLUMNS) - 2}")
    print(f"Missing values: {features.isnull().sum().sum()}")
    print("\nFeature columns:")
    print(features.columns.tolist())
