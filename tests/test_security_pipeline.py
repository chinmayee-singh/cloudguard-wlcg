
import pandas as pd

from wlcg_fault_lens.security.pipeline import run_pipeline


def test_pipeline_runs_and_returns_results(tmp_path):
    result = run_pipeline(
        output_dir=tmp_path,
        train_events=300,
        test_events=300,
        seed=42,
    )

    assert len(result["training_events"]) == 300
    assert len(result["testing_events"]) == 300

    assert result["training_events"][
        "ground_truth_anomaly"
    ].sum() == 0

    assert result["testing_events"][
        "ground_truth_anomaly"
    ].sum() > 0

    assert isinstance(result["alerts"], pd.DataFrame)
    assert isinstance(result["impact_results"], pd.DataFrame)

    assert len(result["alerts"]) > 0
    assert len(result["impact_results"]) > 0


def test_pipeline_detection_metrics_are_valid(tmp_path):
    result = run_pipeline(
        output_dir=tmp_path,
        train_events=300,
        test_events=300,
        seed=42,
    )

    metrics = result["metrics"]

    for metric in ("precision", "recall", "f1", "pr_auc"):
        assert 0 <= metrics[metric] <= 1

    assert metrics["actual_anomalies"] > 0


def test_pipeline_creates_all_reports(tmp_path):
    run_pipeline(
        output_dir=tmp_path,
        train_events=300,
        test_events=300,
        seed=42,
    )

    expected_files = [
        "detected_security_alerts.csv",
        "security_impact_mitigation.csv",
        "detection_metrics.csv",
    ]

    for filename in expected_files:
        path = tmp_path / filename
        assert path.exists()
        assert path.stat().st_size > 0


def test_pipeline_report_columns(tmp_path):
    run_pipeline(
        output_dir=tmp_path,
        train_events=300,
        test_events=300,
        seed=42,
    )

    alerts = pd.read_csv(
        tmp_path / "detected_security_alerts.csv"
    )

    impact = pd.read_csv(
        tmp_path / "security_impact_mitigation.csv"
    )

    metrics = pd.read_csv(
        tmp_path / "detection_metrics.csv"
    )

    assert "detected_anomaly" in alerts.columns
    assert "destination_service" in alerts.columns

    assert "service" in impact.columns
    assert "blast_radius_reduction_pct" in impact.columns

    assert "precision" in metrics.columns
    assert "recall" in metrics.columns
