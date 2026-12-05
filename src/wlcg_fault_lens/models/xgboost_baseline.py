
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from wlcg_fault_lens.models.baseline import (
    load_datasets,
    select_features,
    select_threshold,
)


MODEL_DIR = Path("models/xgboost")
TARGETS = [
    "will_degrade_15m",
    "will_degrade_30m",
    "will_degrade_60m",
]


def main():
    datasets = load_datasets()

    train = datasets["train"]
    validation = datasets["validation"]
    test = datasets["test"]

    feature_columns = select_features(train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for target in TARGETS:
        print("\n" + "=" * 55)
        print(f"XGBOOST: {target}")
        print("=" * 55)

        X_train = train[feature_columns]
        y_train = train[target].astype(int)

        X_validation = validation[feature_columns]
        y_validation = validation[target].astype(int)

        X_test = test[feature_columns]
        y_test = test[target].astype(int)

        scale_pos_weight = (
            (len(y_train) - y_train.sum())
            / y_train.sum()
        )

        model = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=4,
            random_state=42,
        )

        print("Fitting model...")
        model.fit(X_train, y_train)

        validation_probabilities = model.predict_proba(
            X_validation
        )[:, 1]

        threshold = select_threshold(
            y_validation,
            validation_probabilities,
        )

        test_probabilities = model.predict_proba(
            X_test
        )[:, 1]

        predictions = (
            test_probabilities >= threshold
        ).astype(int)

        metrics = {
            "target": target,
            "threshold": threshold,
            "pr_auc": average_precision_score(
                y_test,
                test_probabilities,
            ),
            "roc_auc": roc_auc_score(
                y_test,
                test_probabilities,
            ),
            "precision": precision_score(
                y_test,
                predictions,
                zero_division=0,
            ),
            "recall": recall_score(
                y_test,
                predictions,
                zero_division=0,
            ),
            "f1": f1_score(
                y_test,
                predictions,
                zero_division=0,
            ),
        }

        results.append(metrics)

        for name, value in metrics.items():
            if name != "target":
                print(f"{name}: {value:.4f}")

        model_path = MODEL_DIR / f"{target}_xgboost.json"
        model.save_model(model_path)

        print(f"Saved model: {model_path}")

    results_df = pd.DataFrame(results)

    output_path = Path(
        "data/processed/xgboost_baseline_metrics.csv"
    )

    results_df.to_csv(output_path, index=False)

    print("\nXGBOOST EVALUATION COMPLETE")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
