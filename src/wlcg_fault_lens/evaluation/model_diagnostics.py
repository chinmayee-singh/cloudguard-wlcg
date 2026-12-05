
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from wlcg_fault_lens.models.baseline import (
    load_datasets,
    select_features,
)


MODEL_DIR = Path("models/xgboost")
OUTPUT_DIR = Path("data/processed")

TARGETS = [
    "will_degrade_15m",
    "will_degrade_30m",
    "will_degrade_60m",
]


def main():
    datasets = load_datasets()
    train = datasets["train"]

    feature_columns = select_features(train)

    all_importances = []

    for target in TARGETS:
        model_path = MODEL_DIR / f"{target}_xgboost.json"

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        model = XGBClassifier()
        model.load_model(model_path)

        importance = pd.DataFrame({
            "feature": feature_columns,
            "importance": model.feature_importances_,
        })

        importance = importance.sort_values(
            "importance",
            ascending=False,
        )

        importance["target"] = target
        all_importances.append(importance)

        print("\n" + "=" * 60)
        print(f"FEATURE IMPORTANCE: {target}")
        print("=" * 60)

        print(
            importance[
                ["feature", "importance"]
            ].head(15).to_string(index=False)
        )

    combined = pd.concat(
        all_importances,
        ignore_index=True,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "xgboost_feature_importance.csv"
    combined.to_csv(output_path, index=False)

    print("\nDiagnostics saved to:", output_path)


if __name__ == "__main__":
    main()
