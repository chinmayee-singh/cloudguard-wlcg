
from __future__ import annotations

from pathlib import Path

import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)


FEATURE_COLUMNS = [
    "auth_failures",
    "requests_per_minute",
    "bytes_sent_mb",
    "unique_destinations",
]


def validate_events(events: pd.DataFrame) -> None:
    if events.empty:
        raise ValueError("Security events dataset is empty.")

    missing = set(FEATURE_COLUMNS) - set(events.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    features = events[FEATURE_COLUMNS]

    if not all(
        pd.api.types.is_numeric_dtype(features[column])
        for column in FEATURE_COLUMNS
    ):
        raise ValueError("All detection features must be numeric.")

    if features.isnull().any().any():
        raise ValueError("Detection features contain missing values.")

    if len(events) < 2:
        raise ValueError("At least two events are required.")


def train_detector(
    training_events: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42,
) -> IsolationForest:
    """
    Train Isolation Forest on normal-only training telemetry.

    The caller is responsible for supplying a clean training
    dataset without injected anomalies.
    """

    validate_events(training_events)

    if not 0 < contamination <= 0.5:
        raise ValueError("Invalid contamination value.")

    if (
        "ground_truth_anomaly" in training_events.columns
        and training_events["ground_truth_anomaly"].eq(1).any()
    ):
        raise ValueError(
            "Training data must contain normal events only."
        )

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )

    model.fit(training_events[FEATURE_COLUMNS])

    return model


def detect_security_events(
    events: pd.DataFrame,
    model: IsolationForest,
) -> pd.DataFrame:
    """
    Apply a previously trained detector to unseen events.
    """

    validate_events(events)

    result = events.copy()
    features = result[FEATURE_COLUMNS]

    # Fixed rule-based baseline.
    result["rule_alert"] = (
        (result["auth_failures"] >= 8)
        | (result["unique_destinations"] >= 8)
        | (
            (result["requests_per_minute"] >= 250)
            & (result["bytes_sent_mb"] >= 400)
        )
    )

    # Unsupervised Isolation Forest.
    result["iforest_alert"] = (
        model.predict(features) == -1
    )

    result["anomaly_score"] = (
        -model.decision_function(features)
    )

    # Combined detector.
    result["detected_anomaly"] = (
        result["rule_alert"]
        | result["iforest_alert"]
    )

    result["risk_score"] = (
        result["rule_alert"].astype(float)
        + result["anomaly_score"]
    )

    result["severity"] = "normal"

    result.loc[
        result["detected_anomaly"],
        "severity",
    ] = "medium"

    result.loc[
        result["rule_alert"],
        "severity",
    ] = "high"

    return result


def evaluate_detection(
    y_true,
    predictions,
    scores,
) -> dict:
    y_true = pd.Series(y_true).astype(int)
    predictions = pd.Series(predictions).astype(int)
    scores = pd.Series(scores).astype(float)

    if not (
        len(y_true) == len(predictions) == len(scores)
    ):
        raise ValueError("Evaluation inputs must have equal lengths.")

    if y_true.nunique() < 2:
        raise ValueError(
            "Evaluation requires both normal and anomalous events."
        )

    true_positives = (
        (y_true == 1) & (predictions == 1)
    ).sum()

    false_positives = (
        (y_true == 0) & (predictions == 1)
    ).sum()

    true_negatives = (
        (y_true == 0) & (predictions == 0)
    ).sum()

    false_positive_rate = (
        false_positives / (false_positives + true_negatives)
        if (false_positives + true_negatives) > 0
        else 0.0
    )

    return {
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
        "pr_auc": average_precision_score(
            y_true,
            scores,
        ),
        "false_positive_rate": false_positive_rate,
        "detected_anomalies": int(predictions.sum()),
        "actual_anomalies": int(y_true.sum()),
    }


def main():
    from wlcg_fault_lens.security.event_generator import (
        generate_security_events,
    )

    print("\nNORMAL-ONLY TRAINING EXPERIMENT")
    print("=" * 55)

    training_events = generate_security_events(
        n_events=5000,
        anomaly_fraction=0.0,
        seed=42,
    )

    testing_events = generate_security_events(
        n_events=3000,
        anomaly_fraction=0.05,
        seed=43,
    )

    print("Training events:", len(training_events))
    print(
        "Training anomalies:",
        int(training_events["ground_truth_anomaly"].sum()),
    )
    print("Testing events:", len(testing_events))
    print(
        "Testing anomalies:",
        int(testing_events["ground_truth_anomaly"].sum()),
    )

    print("\nTRAINING ISOLATION FOREST")

    model = train_detector(
        training_events,
        contamination=0.05,
        random_state=42,
    )

    print("Training completed.")

    print("\nEVALUATING UNSEEN TEST DATA")

    results = detect_security_events(
        testing_events,
        model,
    )

    y_true = results["ground_truth_anomaly"]

    comparison = pd.DataFrame([
        {
            "method": "Rule-based",
            **evaluate_detection(
                y_true,
                results["rule_alert"],
                results["rule_alert"].astype(float),
            ),
        },
        {
            "method": "Isolation Forest",
            **evaluate_detection(
                y_true,
                results["iforest_alert"],
                results["anomaly_score"],
            ),
        },
        {
            "method": "Combined",
            **evaluate_detection(
                y_true,
                results["detected_anomaly"],
                results["risk_score"],
            ),
        },
    ])

    print("\nDETECTION COMPARISON")
    print("=" * 90)
    print(comparison.to_string(index=False))

    print("\nSCENARIO-LEVEL DETECTION")
    print(
        results.groupby("scenario_label")[
            [
                "ground_truth_anomaly",
                "rule_alert",
                "iforest_alert",
                "detected_anomaly",
            ]
        ].mean().to_string()
    )

    output_path = Path("reports/security_detection")
    output_path.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        output_path / "normal_only_detection_metrics.csv",
        index=False,
    )

    results.to_csv(
        output_path / "normal_only_test_results.csv",
        index=False,
    )

    print("\nReports saved to:", output_path)


if __name__ == "__main__":
    main()
