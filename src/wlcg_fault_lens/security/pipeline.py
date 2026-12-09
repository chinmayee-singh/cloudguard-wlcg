
from pathlib import Path

import pandas as pd

from wlcg_fault_lens.security.event_generator import (
    generate_security_events,
)
from wlcg_fault_lens.security.detection import (
    train_detector,
    detect_security_events,
    evaluate_detection,
)
from wlcg_fault_lens.topology.heterogeneous_generator import (
    generate_heterogeneous_topology,
)
from wlcg_fault_lens.impact_analysis.graph_impact import (
    analyze_security_impact,
)
from wlcg_fault_lens.impact_analysis.mitigation import (
    simulate_isolation,
)


def run_pipeline(
    output_dir: str | Path = "reports/integrated_pipeline",
    train_events: int = 5000,
    test_events: int = 3000,
    seed: int = 42,
) -> dict:

    print("\nCLOUDGUARD-WLCG INTEGRATED PIPELINE")
    print("=" * 60)

    # 1. Generate normal-only training data and independent test data.
    print("\n[1/4] GENERATING SECURITY EVENTS")

    training_events = generate_security_events(
        n_events=train_events,
        anomaly_fraction=0.0,
        seed=seed,
    )

    testing_events = generate_security_events(
        n_events=test_events,
        anomaly_fraction=0.05,
        seed=seed + 1,
    )

    if training_events["ground_truth_anomaly"].any():
        raise ValueError("Training data must contain normal events only.")

    # 2. Train anomaly detector.
    print("\n[2/4] TRAINING SECURITY DETECTOR")

    model = train_detector(
        training_events,
        contamination=0.05,
        random_state=seed,
    )

    # 3. Detect anomalies in unseen events.
    print("\n[3/4] DETECTING SECURITY ANOMALIES")

    detected_events = detect_security_events(
        testing_events,
        model,
    )

    metrics = evaluate_detection(
        detected_events["ground_truth_anomaly"],
        detected_events["detected_anomaly"],
        detected_events["risk_score"],
    )

    alerts = detected_events[
        detected_events["detected_anomaly"]
    ].copy()

    print("Test events:", len(detected_events))
    print("Detected alerts:", len(alerts))
    print("Detection precision:", round(metrics["precision"], 4))
    print("Detection recall:", round(metrics["recall"], 4))
    print("Detection F1:", round(metrics["f1"], 4))

    # 4. Analyze graph impact and simulate isolation.
    print("\n[4/4] GRAPH IMPACT AND MITIGATION")

    topology = generate_heterogeneous_topology(seed=seed)

    impact_records = []

    for service in sorted(alerts["destination_service"].unique()):

        service_alerts = alerts[
            alerts["destination_service"] == service
        ]

        impact = analyze_security_impact(
            infrastructure=topology,
            affected_service=service,
            max_hops=2,
        )

        mitigation = simulate_isolation(
            infrastructure=topology,
            affected_service=service,
            max_hops=2,
        )

        impact_records.append({
            "service": service,
            "alert_count": len(service_alerts),
            "impacted_services": impact[
                "impacted_service_count"
            ],
            "baseline_infrastructure": impact[
                "impacted_infrastructure_count"
            ],
            "mitigated_infrastructure": mitigation[
                "mitigated_infrastructure_count"
            ],
            "nodes_avoided": mitigation[
                "infrastructure_nodes_avoided"
            ],
            "blast_radius_reduction_pct": mitigation[
                "blast_radius_reduction_pct"
            ],
        })

    columns = [
        "service",
        "alert_count",
        "impacted_services",
        "baseline_infrastructure",
        "mitigated_infrastructure",
        "nodes_avoided",
        "blast_radius_reduction_pct",
    ]

    impact_results = pd.DataFrame(
        impact_records,
        columns=columns,
    )

    # 5. Save reproducible outputs.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    alerts.to_csv(
        output_dir / "detected_security_alerts.csv",
        index=False,
    )

    impact_results.to_csv(
        output_dir / "security_impact_mitigation.csv",
        index=False,
    )

    pd.DataFrame([metrics]).to_csv(
        output_dir / "detection_metrics.csv",
        index=False,
    )

    print("\nINTEGRATED PIPELINE SUMMARY")
    print("=" * 60)
    print("Training events:", len(training_events))
    print("Training anomalies:", int(
        training_events["ground_truth_anomaly"].sum()
    ))
    print("Testing events:", len(testing_events))
    print("Security alerts:", len(alerts))
    print("Services with alerts:", len(impact_results))

    if not impact_results.empty:
        print("\nImpact and mitigation:")
        print(impact_results.to_string(index=False))

    print("\nReports saved to:", output_dir)
    print("\nPIPELINE COMPLETED SUCCESSFULLY")

    return {
        "model": model,
        "metrics": metrics,
        "alerts": alerts,
        "impact_results": impact_results,
        "training_events": training_events,
        "testing_events": testing_events,
        "output_dir": output_dir,
    }


def main():
    run_pipeline()


if __name__ == "__main__":
    main()
