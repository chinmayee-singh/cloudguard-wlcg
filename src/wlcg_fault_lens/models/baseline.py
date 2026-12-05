
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models/baseline")

TARGETS = [
    "will_degrade_15m",
    "will_degrade_30m",
    "will_degrade_60m",
]


def load_datasets():
    return {
        name: pd.read_parquet(
            DATA_DIR / f"{name}_features.parquet"
        )
        for name in ["train", "validation", "test"]
    }


def select_features(train):
    excluded = {
        "timestamp",
        "link_id",
        "source_site",
        "destination_site",
        "link_type",
        *TARGETS,
    }

    return [
        column
        for column in train.select_dtypes(
            include=["number"]
        ).columns
        if column not in excluded
    ]


def select_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))

    return float(thresholds[best_index])


def evaluate_model(y_true, probabilities, threshold):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "pr_auc": average_precision_score(
            y_true,
            probabilities,
        ),
        "roc_auc": roc_auc_score(
            y_true,
            probabilities,
        ),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "prevalence": float(np.mean(y_true)),
    }


def main():
    print("LOADING DATASETS")
    datasets = load_datasets()

    train = datasets["train"]
    validation = datasets["validation"]
    test = datasets["test"]

    feature_columns = select_features(train)

    print(f"Training rows: {len(train):,}")
    print(f"Numeric features: {len(feature_columns)}")
    print(f"Prediction targets: {len(TARGETS)}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for target in TARGETS:
        print("\n" + "=" * 55)
        print(f"TRAINING: {target}")
        print("=" * 55)

        X_train = train[feature_columns]
        y_train = train[target].astype(int)

        X_validation = validation[feature_columns]
        y_validation = validation[target].astype(int)

        X_test = test[feature_columns]
        y_test = test[target].astype(int)

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ])

        print("Fitting Logistic Regression...")
        pipeline.fit(X_train, y_train)

        validation_probabilities = pipeline.predict_proba(
            X_validation
        )[:, 1]

        threshold = select_threshold(
            y_validation,
            validation_probabilities,
        )

        test_probabilities = pipeline.predict_proba(
            X_test
        )[:, 1]

        metrics = evaluate_model(
            y_test,
            test_probabilities,
            threshold,
        )

        print(f"Validation-selected threshold: {threshold:.4f}")
        print(f"Test PR-AUC:  {metrics['pr_auc']:.4f}")
        print(f"Test ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"Test precision: {metrics['precision']:.4f}")
        print(f"Test recall:    {metrics['recall']:.4f}")
        print(f"Test F1:        {metrics['f1']:.4f}")
        print(f"Test prevalence: {metrics['prevalence']:.4f}")

        model_path = MODEL_DIR / f"{target}_logistic.joblib"
        joblib.dump(pipeline, model_path)

        all_results.append({
            "target": target,
            "threshold": threshold,
            **metrics,
        })

        print(f"Saved model: {model_path}")

    results = pd.DataFrame(all_results)

    results_path = DATA_DIR / "logistic_baseline_metrics.csv"
    results.to_csv(results_path, index=False)

    print("\n" + "=" * 55)
    print("BASELINE EVALUATION COMPLETE")
    print("=" * 55)
    print(results.to_string(index=False))
    print(f"\nMetrics saved to: {results_path}")


if __name__ == "__main__":
    main()
