
import os
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from wlcg_fault_lens.models.baseline import select_features


PROJECT_ROOT = Path(
    os.environ.get(
        "WLCG_PROJECT_ROOT",
        Path(__file__).resolve().parents[3],
    )
).resolve()

MODEL_DIR = PROJECT_ROOT / "models" / "xgboost"
METRICS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "xgboost_baseline_metrics.csv"
)
TEST_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "test_features.parquet"
)
OUTPUT_DIR = PROJECT_ROOT / "reports" / "operational_alerts"

TARGETS = [
    "will_degrade_15m",
    "will_degrade_30m",
    "will_degrade_60m",
]

IDENTIFIER_COLUMNS = [
    "timestamp",
    "link_id",
    "source_site",
    "destination_site",
    "link_type",
]


def load_threshold(target, metrics_path=METRICS_PATH):
    """Load the validation-selected threshold for a prediction target."""

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Model metrics file not found: {metrics_path}"
        )

    metrics = pd.read_csv(metrics_path)

    required_columns = {"target", "threshold"}
    if not required_columns.issubset(metrics.columns):
        raise ValueError(
            f"Metrics file must contain {required_columns}."
        )

    rows = metrics.loc[metrics["target"] == target]

    if len(rows) != 1:
        raise ValueError(
            f"Expected exactly one threshold for {target}, "
            f"found {len(rows)}."
        )

    threshold = float(rows.iloc[0]["threshold"])

    if not 0 < threshold < 1:
        raise ValueError(
            f"Invalid threshold for {target}: {threshold}"
        )

    return threshold


def load_model(target, model_dir=MODEL_DIR):
    """Load an already-trained XGBoost model."""

    if target not in TARGETS:
        raise ValueError(f"Unsupported prediction target: {target}")

    model_path = model_dir / f"{target}_xgboost.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    model = XGBClassifier()
    model.load_model(str(model_path))

    return model


def validate_features(features):
    """Validate the engineered telemetry input."""

    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame.")

    if features.empty:
        raise ValueError("Input feature dataset is empty.")

    required = {"timestamp", "link_id"}
    missing = required - set(features.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    result = features.copy()

    result["timestamp"] = pd.to_datetime(
        result["timestamp"],
        errors="coerce",
    )

    if result["timestamp"].isna().any():
        raise ValueError("Invalid or missing timestamps found.")

    if result["link_id"].isna().any():
        raise ValueError("Missing link IDs found.")

    return result


def generate_operational_alerts(
    features,
    target="will_degrade_15m",
    model_dir=MODEL_DIR,
    metrics_path=METRICS_PATH,
):
    """
    Generate operational degradation predictions and alerts.

    This function uses trained models and validation-selected
    thresholds. Ground-truth target labels are not used to
    generate predictions.
    """

    if target not in TARGETS:
        raise ValueError(
            f"Target must be one of: {TARGETS}"
        )

    data = validate_features(features)

    # Select the same numeric model features used during training.
    feature_columns = select_features(data)

    if not feature_columns:
        raise ValueError("No numeric model features were found.")

    model = load_model(target, model_dir)

    # Preserve the exact feature order used by the trained model.
    booster_features = model.get_booster().feature_names

    if booster_features is not None:
        missing = set(booster_features) - set(feature_columns)
        extra = set(feature_columns) - set(booster_features)

        if missing or extra:
            raise ValueError(
                "Input features do not match the trained model. "
                f"Missing: {sorted(missing)}; "
                f"Extra: {sorted(extra)}"
            )

        feature_columns = booster_features

    X = data[feature_columns]

    if X.isna().any().any():
        raise ValueError("Missing values found in model features.")

    if not all(pd.api.types.is_numeric_dtype(X[c]) for c in X):
        raise TypeError("All model features must be numeric.")

    threshold = load_threshold(target, metrics_path)

    # Predict probabilities without using ground-truth labels.
    probabilities = model.predict_proba(X)[:, 1]

    results = data[
        [column for column in IDENTIFIER_COLUMNS if column in data.columns]
    ].copy()

    results["prediction_target"] = target
    results["predicted_probability"] = probabilities
    results["decision_threshold"] = threshold

    results["operational_alert"] = (
        results["predicted_probability"] >= threshold
    )

    results["severity"] = results["operational_alert"].map(
        {True: "high", False: "normal"}
    )

    results = results.sort_values(
        ["timestamp", "link_id"]
    ).reset_index(drop=True)

    return results


def run_all_predictions(
    test_data_path=TEST_DATA_PATH,
    output_dir=OUTPUT_DIR,
):
    """Run all three trained models and save prediction results."""

    if not test_data_path.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {test_data_path}"
        )

    features = pd.read_parquet(test_data_path)

    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []

    for target in TARGETS:
        print(f"\nRunning operational prediction: {target}")

        results = generate_operational_alerts(
            features=features,
            target=target,
        )

        alerts = results.loc[
            results["operational_alert"]
        ].copy()

        predictions_path = (
            output_dir / f"{target}_predictions.csv"
        )
        alerts_path = (
            output_dir / f"{target}_alerts.csv"
        )

        results.to_csv(predictions_path, index=False)
        alerts.to_csv(alerts_path, index=False)

        alert_count = len(alerts)
        total_count = len(results)

        summaries.append(
            {
                "target": target,
                "total_records": total_count,
                "predicted_alerts": alert_count,
                "alert_rate": alert_count / total_count,
                "threshold": results[
                    "decision_threshold"
                ].iloc[0],
            }
        )

        print(f"Records processed: {total_count}")
        print(f"Operational alerts: {alert_count}")
        print(f"Threshold: {results['decision_threshold'].iloc[0]:.6f}")
        print(f"Saved: {alerts_path}")

    summary = pd.DataFrame(summaries)

    summary_path = output_dir / "operational_alert_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 65)
    print("OPERATIONAL ALERT GENERATION COMPLETE")
    print("=" * 65)
    print(summary.to_string(index=False))
    print(f"\nSummary saved to: {summary_path}")

    return summary


if __name__ == "__main__":
    run_all_predictions()
