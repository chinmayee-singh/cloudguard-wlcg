
import pandas as pd


def split_temporal_dataset(
    features: pd.DataFrame,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    max_horizon_steps: int = 12,
) -> dict[str, pd.DataFrame]:
    """
    Split telemetry chronologically using global timestamps.

    A gap of max_horizon_steps is left between partitions.
    The final max_horizon_steps are excluded because their
    future labels cannot be fully observed.
    """

    if features.empty:
        raise ValueError("Feature dataset is empty.")

    if "timestamp" not in features.columns:
        raise ValueError("Missing timestamp column.")

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")

    if not 0 < validation_ratio < 1:
        raise ValueError(
            "validation_ratio must be between 0 and 1."
        )

    if train_ratio + validation_ratio >= 1:
        raise ValueError(
            "Train and validation ratios must sum to less than 1."
        )

    if (
        not isinstance(max_horizon_steps, int)
        or isinstance(max_horizon_steps, bool)
        or max_horizon_steps < 1
    ):
        raise ValueError(
            "max_horizon_steps must be a positive integer."
        )

    df = features.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    timestamps = pd.Index(
        sorted(df["timestamp"].unique())
    )

    total_timestamps = len(timestamps)

    train_boundary = int(total_timestamps * train_ratio)
    validation_boundary = int(
        total_timestamps * (train_ratio + validation_ratio)
    )

    train_end = train_boundary - max_horizon_steps
    validation_end = validation_boundary - max_horizon_steps
    test_end = total_timestamps - max_horizon_steps

    if (
        train_end <= 0
        or validation_end <= train_boundary
        or test_end <= validation_boundary
    ):
        raise ValueError(
            "Not enough timestamps for the requested split "
            "and safety gaps. Generate a longer dataset."
        )

    train_times = timestamps[:train_end]
    validation_times = timestamps[
        train_boundary:validation_end
    ]
    test_times = timestamps[
        validation_boundary:test_end
    ]

    splits = {
        "train": df[df["timestamp"].isin(train_times)].copy(),
        "validation": df[
            df["timestamp"].isin(validation_times)
        ].copy(),
        "test": df[df["timestamp"].isin(test_times)].copy(),
    }

    for name in splits:
        splits[name] = splits[name].sort_values(
            ["link_id", "timestamp"]
        ).reset_index(drop=True)

        if splits[name].empty:
            raise ValueError(f"{name} split is empty.")

    return splits


if __name__ == "__main__":
    from wlcg_fault_lens.features.engineering import (
        build_features,
    )
    from wlcg_fault_lens.telemetry.synthetic import (
        generate_synthetic_telemetry,
    )

    telemetry = generate_synthetic_telemetry(
        days=1,
        seed=42,
    )

    features = build_features(telemetry)

    splits = split_temporal_dataset(features)

    print("CHRONOLOGICAL DATA SPLIT")
    print("------------------------")

    for name, dataset in splits.items():
        print(
            f"{name.capitalize():12} "
            f"Rows: {len(dataset):6} | "
            f"Timestamps: {dataset['timestamp'].nunique():3} | "
            f"Links: {dataset['link_id'].nunique():3}"
        )

        print(
            f"              "
            f"{dataset['timestamp'].min()} "
            f"to {dataset['timestamp'].max()}"
        )
