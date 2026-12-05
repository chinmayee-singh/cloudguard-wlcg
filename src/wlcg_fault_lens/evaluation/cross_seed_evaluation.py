
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
)

from wlcg_fault_lens.telemetry.synthetic import generate_synthetic_telemetry
from wlcg_fault_lens.features.engineering import build_features
from wlcg_fault_lens.models.baseline import load_datasets, select_features


MODEL_DIR = Path("models/xgboost")
OUTPUT_DIR = Path("data/processed")

TARGETS = [
    "will_degrade_15m",
    "will_degrade_30m",
    "will_degrade_60m",
]


def main():
    print("GENERATING INDEPENDENT DATASET (SEED 43)")

    datasets = load_datasets()
    train = datasets["train"]
    validation = datasets["validation"]

    feature_columns = select_features(train)

    independent_telemetry = generate_synthetic_telemetry(
        days=7,
        seed=43,
    )

    independent_features = build_features(independent_telemetry)

    X_independent = independent_features[feature_columns]

    print("Independent rows:", len(independent_features))
    print("Independent links:", independent_features["link_id"].nunique())

    results = []

    for target in TARGETS:
        print("\n" + "=" * 55)
        print("TARGET:", target)
        print("=" * 55)

        model = XGBClassifier()
        model.load_model(MODEL_DIR / f"{target}_xgboost.json")

        # Choose threshold using seed 42 validation data only.
        X_val = validation[feature_columns]
        y_val = validation[target]

        val_probabilities = model.predict_proba(X_val)[:, 1]

        precision, recall, thresholds = precision_recall_curve(
            y_val,
            val_probabilities,
        )

        f1_values = (
            2 * precision[:-1] * recall[:-1]
            / (precision[:-1] + recall[:-1] + 1e-12)
        )

        best_index = np.argmax(f1_values)
        threshold = thresholds[best_index]

        # Evaluate on completely independent seed 43 data.
        y_test = independent_features[target]
        probabilities = model.predict_proba(X_independent)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        metrics = {
            "target": target,
            "threshold": threshold,
            "pr_auc": average_precision_score(y_test, probabilities),
            "roc_auc": roc_auc_score(y_test, probabilities),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "prevalence": y_test.mean(),
        }

        results.append(metrics)

        for name, value in metrics.items():
            if name != "target":
                print(f"{name:12s}: {value:.4f}")

    results_df = pd.DataFrame(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "cross_seed_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\nCROSS-SEED EXPERIMENT COMPLETE")
    print(results_df.to_string(index=False))
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
