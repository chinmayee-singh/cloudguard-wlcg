
from pathlib import Path

import pandas as pd

from wlcg_fault_lens.features.engineering import build_features
from wlcg_fault_lens.evaluation.splitting import (
    split_temporal_dataset,
)


INPUT_PATH = Path("data/synthetic/link_telemetry_7d.parquet")
OUTPUT_DIR = Path("data/processed")

TARGETS = [
    "will_degrade_15m",
    "will_degrade_30m",
    "will_degrade_60m",
]


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    print("LOADING 7-DAY TELEMETRY")
    telemetry = pd.read_parquet(INPUT_PATH)

    print(f"Raw records: {len(telemetry):,}")

    print("\nBUILDING FEATURES")
    features = build_features(telemetry)

    print(f"Feature records: {len(features):,}")
    print(f"Feature columns: {len(features.columns)}")

    print("\nCREATING CHRONOLOGICAL SPLITS")

    splits = split_temporal_dataset(
        features,
        train_ratio=0.70,
        validation_ratio=0.15,
        max_horizon_steps=12,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, dataset in splits.items():
        output_path = OUTPUT_DIR / f"{name}_features.parquet"
        dataset.to_parquet(output_path, index=False)

        print(f"\n{name.upper()}")
        print("-" * 40)
        print(f"Rows: {len(dataset):,}")
        print(f"Links: {dataset['link_id'].nunique()}")
        print(f"Timestamps: {dataset['timestamp'].nunique()}")
        print(
            f"Period: {dataset['timestamp'].min()} "
            f"to {dataset['timestamp'].max()}"
        )

        print("\nTarget distribution:")

        for target in TARGETS:
            positives = int(dataset[target].sum())
            total = len(dataset)
            percentage = 100 * positives / total

            print(
                f"{target}: {positives:,} positive "
                f"({percentage:.2f}%)"
            )

        print(f"Saved: {output_path}")

    print("\nDATASET PREPARATION COMPLETE")


if __name__ == "__main__":
    main()
