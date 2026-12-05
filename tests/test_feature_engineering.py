
import numpy as np
import pandas as pd
import pytest

from wlcg_fault_lens.features.engineering import build_features
from wlcg_fault_lens.telemetry.synthetic import (
    generate_synthetic_telemetry,
)


@pytest.fixture(scope="module")
def telemetry():
    return generate_synthetic_telemetry(days=1, seed=42)


@pytest.fixture(scope="module")
def features(telemetry):
    return build_features(telemetry)


def test_row_count_preserved(telemetry, features):
    assert len(features) == len(telemetry)


def test_expected_number_of_columns(features):
    assert len(features.columns) == 36


def test_no_missing_values(features):
    assert not features.isnull().any().any()


def test_targets_are_preserved(telemetry, features):
    targets = [
        "will_degrade_15m",
        "will_degrade_30m",
        "will_degrade_60m",
    ]

    for target in targets:
        np.testing.assert_array_equal(
            features[target].to_numpy(),
            telemetry.sort_values(
                ["link_id", "timestamp"]
            )[target].to_numpy(),
        )


def test_fault_state_columns_are_excluded(features):
    forbidden = {
        "fault_active",
        "fault_start",
    }

    assert forbidden.isdisjoint(features.columns)


def test_rolling_mean_uses_only_previous_samples(
    telemetry,
    features,
):
    link_id = features["link_id"].iloc[0]

    original = (
        telemetry[telemetry["link_id"] == link_id]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    engineered = (
        features[features["link_id"] == link_id]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    expected = original["latency_ms"].iloc[:3].mean()

    actual = engineered["latency_ms_mean_15m"].iloc[3]

    assert actual == pytest.approx(expected)


def test_first_sample_has_no_previous_history(features):
    first_rows = (
        features.sort_values("timestamp")
        .groupby("link_id", sort=False)
        .head(1)
    )

    assert (first_rows["latency_ms_change"] == 0).all()
    assert (first_rows["latency_ms_mean_5m"] == 0).all()


def test_future_measurements_do_not_change_past_features(
    telemetry,
):
    original_features = build_features(telemetry)

    modified = telemetry.copy()

    link_id = modified["link_id"].iloc[0]

    link_indices = (
        modified[modified["link_id"] == link_id]
        .sort_values("timestamp")
        .index
    )

    future_index = link_indices[10]

    modified.loc[future_index, "latency_ms"] *= 5

    modified_features = build_features(modified)

    original_link = (
        original_features[
            original_features["link_id"] == link_id
        ].sort_values("timestamp")
    )

    modified_link = (
        modified_features[
            modified_features["link_id"] == link_id
        ].sort_values("timestamp")
    )

    historical_columns = [
        column
        for column in original_features.columns
        if column.endswith("_change")
        or "_mean_" in column
        or column.endswith("_std_60m")
    ]

    pd.testing.assert_frame_equal(
        original_link.iloc[:10][historical_columns].reset_index(drop=True),
        modified_link.iloc[:10][historical_columns].reset_index(drop=True),
    )


def test_output_is_sorted(features):
    expected = features.sort_values(
        ["link_id", "timestamp"]
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(features, expected)


def test_reproducible_feature_generation(telemetry, features):
    repeated = build_features(telemetry)

    pd.testing.assert_frame_equal(features, repeated)
