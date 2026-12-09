
from pathlib import Path

import pandas as pd

from wlcg_fault_lens.security.event_generator import (
    generate_security_events,
)
from wlcg_fault_lens.security.detection import (
    train_detector,
    evaluate_detection,
)


SEEDS = [42, 43, 44, 45, 46]

CONTAMINATION_VALUES = [
    0.01, 0.02, 0.03, 0.05, 0.08, 0.10
]

FEATURE_COLUMNS = [
    "auth_failures",
    "requests_per_minute",
    "bytes_sent_mb",
    "unique_destinations",
]


def main():

    print("\nSECURITY MULTI-SEED EVALUATION")
    print("=" * 65)

    records = []

    for seed in SEEDS:

        print(f"\nRunning seed {seed}")

        training_events = generate_security_events(
            n_events=5000,
            anomaly_fraction=0.0,
            seed=seed,
        )

        testing_events = generate_security_events(
            n_events=3000,
            anomaly_fraction=0.05,
            seed=seed + 100,
        )

        y_true = testing_events["ground_truth_anomaly"]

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

        records.append({
            "seed": seed,
            "method": "Rule-based",
            "contamination": 0.0,
            **rule_metrics,
        })

        for contamination in CONTAMINATION_VALUES:

            model = train_detector(
                training_events,
                contamination=contamination,
                random_state=seed,
            )

            features = testing_events[FEATURE_COLUMNS]

            predictions = model.predict(features) == -1

            anomaly_scores = -model.score_samples(features)

            isolation_metrics = evaluate_detection(
                y_true,
                predictions,
                anomaly_scores,
            )

            records.append({
                "seed": seed,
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
                "seed": seed,
                "method": "Combined",
                "contamination": contamination,
                **combined_metrics,
            })

    results = pd.DataFrame(records)

    metric_columns = [
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "false_positive_rate",
    ]

    summary = (
        results.groupby(
            ["method", "contamination"]
        )[metric_columns]
        .agg(["mean", "std"])
        .round(4)
    )

    output_path = Path(
        "reports/security_detection/multiseed"
    )

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_path / "security_multiseed_results.csv",
        index=False,
    )

    summary.to_csv(
        output_path / "security_multiseed_summary.csv"
    )

    print("\nMULTI-SEED SUMMARY")
    print("=" * 90)
    print(summary.to_string())

    print("\nIndividual results saved.")
    print("Summary saved.")
    print("Output directory:", output_path)

    print("\nMULTI-SEED EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
