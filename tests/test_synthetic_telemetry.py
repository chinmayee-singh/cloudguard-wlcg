
import numpy as np
import pandas as pd
import pytest

from wlcg_fault_lens.telemetry.synthetic import (
    generate_synthetic_telemetry,
)


@pytest.fixture(scope="module")
def telemetry():
    return generate_synthetic_telemetry(days=1, seed=42)


def test_expected_row_count(telemetry):
    assert len(telemetry) == 298 * 288


def test_unique_links(telemetry):
    assert telemetry["link_id"].nunique() == 298


def test_unique_timestamps(telemetry):
    assert telemetry["timestamp"].nunique() == 288


def test_no_missing_values(telemetry):
    assert not telemetry.isnull().any().any()


def test_no_duplicate_link_timestamps(telemetry):
    assert not telemetry.duplicated(
        subset=["link_id", "timestamp"]
    ).any()


def test_measurement_ranges(telemetry):
    assert (telemetry["latency_ms"] > 0).all()
    assert telemetry["packet_loss_pct"].between(0, 100).all()
    assert telemetry["bandwidth_utilization_pct"].between(0, 100).all()
    assert (telemetry["throughput_gbps"] >= 0).all()


def test_fault_start_is_binary(telemetry):
    assert set(telemetry["fault_start"].unique()) <= {0, 1}


def test_future_label_ordering(telemetry):
    assert (
        telemetry["will_degrade_15m"].to_numpy()
        <= telemetry["will_degrade_30m"].to_numpy()
    ).all()

    assert (
        telemetry["will_degrade_30m"].to_numpy()
        <= telemetry["will_degrade_60m"].to_numpy()
    ).all()


@pytest.mark.parametrize(
    "horizon, label_column",
    [
        (3, "will_degrade_15m"),
        (6, "will_degrade_30m"),
        (12, "will_degrade_60m"),
    ],
)
def test_future_labels_match_fault_starts(
    telemetry,
    horizon,
    label_column,
):
    for _, group in telemetry.groupby("link_id"):
        group = group.sort_values("timestamp")

        expected = np.zeros(len(group), dtype=int)
        fault_indices = np.flatnonzero(
            group["fault_start"].to_numpy()
        )

        for fault_index in fault_indices:
            start = max(0, fault_index - horizon)
            expected[start:fault_index] = 1

        actual = group[label_column].to_numpy()

        np.testing.assert_array_equal(actual, expected)


def test_five_minute_intervals(telemetry):
    for _, group in telemetry.groupby("link_id"):
        timestamps = (
            group.sort_values("timestamp")["timestamp"]
            .diff()
            .dropna()
        )

        assert (timestamps == pd.Timedelta(minutes=5)).all()


def test_seed_reproducibility(telemetry):
    repeated = generate_synthetic_telemetry(
        days=1,
        seed=42,
    )

    pd.testing.assert_frame_equal(telemetry, repeated)
