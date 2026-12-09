
import numpy as np
import pandas as pd
import pytest

from wlcg_fault_lens.security.event_generator import (
    SERVICES,
    ANOMALY_TYPES,
    generate_security_events,
)
from wlcg_fault_lens.security.detection import (
    FEATURE_COLUMNS,
    validate_events,
    train_detector,
    detect_security_events,
    evaluate_detection,
)


@pytest.fixture
def normal_events():
    return generate_security_events(
        n_events=500,
        anomaly_fraction=0.0,
        seed=42,
    )


@pytest.fixture
def mixed_events():
    return generate_security_events(
        n_events=500,
        anomaly_fraction=0.10,
        seed=43,
    )


@pytest.fixture
def trained_model(normal_events):
    return train_detector(
        normal_events,
        contamination=0.05,
        random_state=42,
    )


# ---------------------------------------------------------
# EVENT GENERATION TESTS
# ---------------------------------------------------------


def test_event_generator_expected_row_count():
    events = generate_security_events(n_events=200)

    assert len(events) == 200


def test_event_generator_expected_columns():
    events = generate_security_events(n_events=100)

    expected_columns = {
        "timestamp",
        "event_id",
        "source_service",
        "destination_service",
        "auth_failures",
        "requests_per_minute",
        "bytes_sent_mb",
        "unique_destinations",
        "scenario_label",
        "ground_truth_anomaly",
    }

    assert expected_columns.issubset(events.columns)


def test_event_ids_are_unique():
    events = generate_security_events(n_events=200)

    assert events["event_id"].is_unique


def test_timestamps_are_sorted():
    events = generate_security_events(n_events=200)

    assert events["timestamp"].is_monotonic_increasing


def test_timestamps_have_one_minute_intervals():
    events = generate_security_events(n_events=100)

    differences = events["timestamp"].diff().dropna()

    assert (differences == pd.Timedelta(minutes=1)).all()


def test_anomaly_count_matches_requested_fraction():
    events = generate_security_events(
        n_events=500,
        anomaly_fraction=0.10,
    )

    assert events["ground_truth_anomaly"].sum() == 50


def test_zero_anomaly_fraction_generates_normal_events():
    events = generate_security_events(
        n_events=200,
        anomaly_fraction=0.0,
    )

    assert events["ground_truth_anomaly"].sum() == 0
    assert (events["scenario_label"] == "normal").all()


def test_anomalies_have_valid_scenario_labels():
    events = generate_security_events(
        n_events=500,
        anomaly_fraction=0.20,
    )

    anomaly_events = events[
        events["ground_truth_anomaly"] == 1
    ]

    assert len(anomaly_events) > 0
    assert set(anomaly_events["scenario_label"]).issubset(
        set(ANOMALY_TYPES)
    )


def test_services_are_from_supported_list():
    events = generate_security_events(n_events=200)

    assert set(events["source_service"]).issubset(set(SERVICES))
    assert set(events["destination_service"]).issubset(set(SERVICES))


def test_security_features_are_nonnegative(normal_events):
    assert (normal_events[FEATURE_COLUMNS] >= 0).all().all()


def test_same_seed_generates_identical_events():
    first = generate_security_events(
        n_events=200,
        anomaly_fraction=0.10,
        seed=42,
    )

    second = generate_security_events(
        n_events=200,
        anomaly_fraction=0.10,
        seed=42,
    )

    pd.testing.assert_frame_equal(first, second)


def test_different_seeds_generate_different_events():
    first = generate_security_events(
        n_events=200,
        anomaly_fraction=0.10,
        seed=42,
    )

    second = generate_security_events(
        n_events=200,
        anomaly_fraction=0.10,
        seed=43,
    )

    assert not first.equals(second)


def test_custom_start_time_is_respected():
    events = generate_security_events(
        n_events=20,
        start_time="2026-05-01 12:00:00",
    )

    assert events["timestamp"].iloc[0] == pd.Timestamp(
        "2026-05-01 12:00:00"
    )


def test_too_few_events_are_rejected():
    with pytest.raises(ValueError, match="at least 10"):
        generate_security_events(n_events=9)


@pytest.mark.parametrize(
    "fraction",
    [-0.1, 1.0, 1.5],
)
def test_invalid_anomaly_fraction_is_rejected(fraction):
    with pytest.raises(ValueError, match="anomaly_fraction"):
        generate_security_events(
            n_events=100,
            anomaly_fraction=fraction,
        )


def test_invalid_start_time_is_rejected():
    with pytest.raises(ValueError, match="start_time"):
        generate_security_events(
            n_events=100,
            start_time=pd.NaT,
        )


# ---------------------------------------------------------
# DETECTOR VALIDATION TESTS
# ---------------------------------------------------------


def test_valid_events_pass_validation(normal_events):
    validate_events(normal_events)


def test_empty_dataset_is_rejected():
    empty = pd.DataFrame(columns=FEATURE_COLUMNS)

    with pytest.raises(ValueError, match="empty"):
        validate_events(empty)


def test_missing_feature_column_is_rejected(normal_events):
    invalid = normal_events.drop(columns=["auth_failures"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_events(invalid)


def test_non_numeric_feature_is_rejected(normal_events):
    invalid = normal_events.copy()
    invalid["auth_failures"] = "invalid"

    with pytest.raises(ValueError, match="must be numeric"):
        validate_events(invalid)


def test_missing_feature_values_are_rejected(normal_events):
    invalid = normal_events.copy()
    invalid.loc[0, "auth_failures"] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        validate_events(invalid)


def test_single_event_dataset_is_rejected():
    events = pd.DataFrame({
        column: [1]
        for column in FEATURE_COLUMNS
    })

    with pytest.raises(ValueError, match="At least two"):
        validate_events(events)


# ---------------------------------------------------------
# TRAINING TESTS
# ---------------------------------------------------------


def test_detector_trains_on_normal_only_data(normal_events):
    model = train_detector(
        normal_events,
        contamination=0.05,
        random_state=42,
    )

    assert model is not None
    assert model.n_estimators == 200


def test_detector_rejects_anomalous_training_data(mixed_events):
    with pytest.raises(ValueError, match="normal events only"):
        train_detector(mixed_events)


@pytest.mark.parametrize(
    "contamination",
    [0, -0.1, 0.6, 1.0],
)
def test_invalid_contamination_is_rejected(
    normal_events,
    contamination,
):
    with pytest.raises(ValueError, match="contamination"):
        train_detector(
            normal_events,
            contamination=contamination,
        )


def test_same_seed_produces_reproducible_detector(normal_events):
    first = train_detector(
        normal_events,
        contamination=0.05,
        random_state=42,
    )

    second = train_detector(
        normal_events,
        contamination=0.05,
        random_state=42,
    )

    first_predictions = first.predict(
        normal_events[FEATURE_COLUMNS]
    )

    second_predictions = second.predict(
        normal_events[FEATURE_COLUMNS]
    )

    np.testing.assert_array_equal(
        first_predictions,
        second_predictions,
    )


# ---------------------------------------------------------
# DETECTION TESTS
# ---------------------------------------------------------


def test_detection_preserves_original_columns(
    mixed_events,
    trained_model,
):
    original_columns = set(mixed_events.columns)

    results = detect_security_events(
        mixed_events,
        trained_model,
    )

    assert original_columns.issubset(results.columns)


def test_detection_does_not_modify_input(
    mixed_events,
    trained_model,
):
    original = mixed_events.copy(deep=True)

    detect_security_events(mixed_events, trained_model)

    pd.testing.assert_frame_equal(mixed_events, original)


def test_detection_creates_expected_output_columns(
    mixed_events,
    trained_model,
):
    results = detect_security_events(
        mixed_events,
        trained_model,
    )

    expected = {
        "rule_alert",
        "iforest_alert",
        "anomaly_score",
        "detected_anomaly",
        "risk_score",
        "severity",
    }

    assert expected.issubset(results.columns)


def test_detection_preserves_row_count(
    mixed_events,
    trained_model,
):
    results = detect_security_events(
        mixed_events,
        trained_model,
    )

    assert len(results) == len(mixed_events)


def test_combined_detector_uses_logical_or(
    mixed_events,
    trained_model,
):
    results = detect_security_events(
        mixed_events,
        trained_model,
    )

    expected = (
        results["rule_alert"]
        | results["iforest_alert"]
    )

    pd.testing.assert_series_equal(
        results["detected_anomaly"],
        expected,
        check_names=False,
    )


def test_severity_values_are_valid(
    mixed_events,
    trained_model,
):
    results = detect_security_events(
        mixed_events,
        trained_model,
    )

    assert set(results["severity"]).issubset(
        {"normal", "medium", "high"}
    )


def test_rule_alerts_receive_high_severity(
    mixed_events,
    trained_model,
):
    results = detect_security_events(
        mixed_events,
        trained_model,
    )

    assert (
        results.loc[results["rule_alert"], "severity"] == "high"
    ).all()


def test_iforest_only_alerts_receive_medium_severity(
    mixed_events,
    trained_model,
):
    results = detect_security_events(
        mixed_events,
        trained_model,
    )

    iforest_only = (
        results["iforest_alert"]
        & ~results["rule_alert"]
    )

    assert (
        results.loc[iforest_only, "severity"] == "medium"
    ).all()


def test_normal_events_have_normal_severity_when_not_detected(
    mixed_events,
    trained_model,
):
    results = detect_security_events(
        mixed_events,
        trained_model,
    )

    undetected = ~results["detected_anomaly"]

    assert (
        results.loc[undetected, "severity"] == "normal"
    ).all()


def test_risk_scores_are_finite(
    mixed_events,
    trained_model,
):
    results = detect_security_events(
        mixed_events,
        trained_model,
    )

    assert np.isfinite(results["risk_score"]).all()
    assert np.isfinite(results["anomaly_score"]).all()


# ---------------------------------------------------------
# EVALUATION TESTS
# ---------------------------------------------------------


def test_evaluation_returns_expected_metrics():
    y_true = [0, 0, 1, 1]
    predictions = [0, 1, 1, 1]
    scores = [0.1, 0.6, 0.8, 0.9]

    result = evaluate_detection(
        y_true,
        predictions,
        scores,
    )

    expected = {
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "false_positive_rate",
        "detected_anomalies",
        "actual_anomalies",
    }

    assert expected == set(result.keys())


def test_evaluation_calculates_expected_counts():
    result = evaluate_detection(
        y_true=[0, 0, 1, 1],
        predictions=[0, 1, 1, 1],
        scores=[0.1, 0.6, 0.8, 0.9],
    )

    assert result["detected_anomalies"] == 3
    assert result["actual_anomalies"] == 2
    assert result["false_positive_rate"] == pytest.approx(0.5)


def test_evaluation_perfect_predictions():
    result = evaluate_detection(
        y_true=[0, 0, 1, 1],
        predictions=[0, 0, 1, 1],
        scores=[0.1, 0.2, 0.8, 0.9],
    )

    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["f1"] == pytest.approx(1.0)
    assert result["pr_auc"] == pytest.approx(1.0)
    assert result["false_positive_rate"] == pytest.approx(0.0)


def test_evaluation_rejects_unequal_input_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        evaluate_detection(
            y_true=[0, 1],
            predictions=[0],
            scores=[0.1, 0.9],
        )


def test_evaluation_requires_both_classes():
    with pytest.raises(ValueError, match="both normal and anomalous"):
        evaluate_detection(
            y_true=[0, 0, 0],
            predictions=[0, 0, 1],
            scores=[0.1, 0.2, 0.9],
        )
