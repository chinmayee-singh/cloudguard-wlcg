
from pathlib import Path

import pandas as pd

from wlcg_fault_lens.security.event_generator import (
    generate_security_events,
)
from wlcg_fault_lens.security.detection import (
    train_detector,
    evaluate_detection,
)


CONTAMINATION_VALUES = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10]


def main():
    print("\nSECURITY DETECTION THRESHOLD EXPERIMENT")
    print("=" * 65)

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

    y_true = testing_events["ground_truth_anomaly"]

    print("Training events:", len(training_events))
    print("Training anomalies:", training_events["ground_truth_anomaly"].sum())
    print("Testing events:", len(testing_events))
    print("Testing anomalies:", y_true.sum())

    # Fixed rule-based baseline.
    rule_alerts = (
        (testing_events["auth_failures"] >= 8)
        | (testing_events["unique_destinations"] >= 8)
        | (
            (testing_events["requests_per_minute"] >= 250)
            & (testing_events["bytes_sent_mb"] >= 400)
        )
    )

    rule_metrics = evaluate_detection(
        y_true,
        rule_alerts,
        rule_alerts.astype(float),
    )

    records = [{
        "method": "Rule-based",
        "contamination": None,
        **rule_metrics,
    }]

    print("\nEVALUATING CONTAMINATION VALUES")
    print("-" * 65)

    for contamination in CONTAMINATION_VALUES:

        model = train_detector(
            training_events,
            contamination=contamination,
            random_state=42,
        )

        features = testing_events[
            [
                "auth_failures",
                "requests_per_minute",
                "bytes_sent_mb",
                "unique_destinations",
            ]
        ]

        predictions = model.predict(features) == -1

        # Higher score means more anomalous.
        anomaly_scores = -model.score_samples(features)

        isolation_metrics = evaluate_detection(
            y_true,
            predictions,
            anomaly_scores,
        )

        records.append({
            "method": "Isolation Forest",
            "contamination": contamination,
            **isolation_metrics,
        })

        combined_predictions = rule_alerts | predictions
        combined_scores = (
            rule_alerts.astype(float) + anomaly_scores
        )

        combined_metrics = evaluate_detection(
            y_true,
            combined_predictions,
            combined_scores,
        )

        records.append({
            "method": "Combined",
            "contamination": contamination,
            **combined_metrics,
        })

    comparison = pd.DataFrame(records)

    print("\nTHRESHOLD COMPARISON")
    print("=" * 110)
    print(comparison.round(4).to_string(index=False))

    output_path = Path(
        "reports/security_detection"
    )
    output_path.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        output_path / "threshold_sensitivity_comparison.csv",
        index=False,
    )

    print("\nSaved:")
    print(output_path / "threshold_sensitivity_comparison.csv")
    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
