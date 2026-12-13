import numpy as np
import pandas as pd
import pytest

from wlcg_fault_lens.features.graph import (
    GRAPH_FEATURE_COLUMNS,
    add_graph_neighbour_features,
)


@pytest.fixture
def sample_features():
    records = []

    measurements = {
        "LINK-001": (50.0, 0.1, 30.0, 3.0),
        "LINK-002": (70.0, 0.3, 50.0, 5.0),
        "LINK-003": (90.0, 0.5, 70.0, 7.0),
    }

    endpoints = {
        "LINK-001": ("SITE-A", "SITE-B"),
        "LINK-002": ("SITE-B", "SITE-C"),
        "LINK-003": ("SITE-C", "SITE-D"),
    }

    for timestamp in pd.date_range(
        "2026-01-01",
        periods=2,
        freq="5min",
    ):
        for link_id in measurements:
            latency, loss, utilization, throughput = (
                measurements[link_id]
            )

            records.append({
                "timestamp": timestamp,
                "link_id": link_id,
                "source_site": endpoints[link_id][0],
                "destination_site": endpoints[link_id][1],
                "link_type": "peer",
                "latency_ms": latency,
                "packet_loss_pct": loss,
                "bandwidth_utilization_pct": utilization,
                "throughput_gbps": throughput,
                "will_degrade_15m": 0,
                "will_degrade_30m": 0,
                "will_degrade_60m": 0,
            })

    return pd.DataFrame(records)


def test_row_count_preserved(sample_features):
    result = add_graph_neighbour_features(sample_features)

    assert len(result) == len(sample_features)


def test_original_columns_preserved(sample_features):
    result = add_graph_neighbour_features(sample_features)

    for column in sample_features.columns:
        assert column in result.columns


def test_graph_features_added(sample_features):
    result = add_graph_neighbour_features(sample_features)

    for column in GRAPH_FEATURE_COLUMNS:
        assert column in result.columns


def test_neighbour_count(sample_features):
    result = add_graph_neighbour_features(sample_features)

    first_timestamp = result[
        result["timestamp"] == result["timestamp"].min()
    ].set_index("link_id")

    assert first_timestamp.loc["LINK-001", "neighbor_link_count"] == 1
    assert first_timestamp.loc["LINK-002", "neighbor_link_count"] == 2
    assert first_timestamp.loc["LINK-003", "neighbor_link_count"] == 1


def test_target_link_excluded_from_neighbour_mean(sample_features):
    result = add_graph_neighbour_features(sample_features)

    first_timestamp = result[
        result["timestamp"] == result["timestamp"].min()
    ].set_index("link_id")

    assert first_timestamp.loc[
        "LINK-001", "neighbor_latency_mean"
    ] == pytest.approx(70.0)

    assert first_timestamp.loc[
        "LINK-002", "neighbor_latency_mean"
    ] == pytest.approx(70.0)

    assert first_timestamp.loc[
        "LINK-003", "neighbor_latency_mean"
    ] == pytest.approx(70.0)


def test_neighbour_measurements_are_aggregated(sample_features):
    result = add_graph_neighbour_features(sample_features)

    middle_link = result[
        result["link_id"] == "LINK-002"
    ].iloc[0]

    assert middle_link["neighbor_packet_loss_mean"] == pytest.approx(0.3)
    assert middle_link["neighbor_utilization_mean"] == pytest.approx(50.0)
    assert middle_link["neighbor_throughput_mean"] == pytest.approx(5.0)


def test_no_missing_graph_features(sample_features):
    result = add_graph_neighbour_features(sample_features)

    assert not result[GRAPH_FEATURE_COLUMNS].isnull().any().any()


def test_original_row_order_preserved(sample_features):
    result = add_graph_neighbour_features(sample_features)

    pd.testing.assert_frame_equal(
        result[sample_features.columns].reset_index(drop=True),
        sample_features.reset_index(drop=True),
    )


def test_future_measurements_do_not_change_past_graph_features(
    sample_features,
):
    original = add_graph_neighbour_features(sample_features)

    modified = sample_features.copy()

    future_timestamp = modified["timestamp"].max()

    modified.loc[
        modified["timestamp"] == future_timestamp,
        "latency_ms",
    ] *= 10

    changed = add_graph_neighbour_features(modified)

    past_timestamp = sample_features["timestamp"].min()

    original_past = original[
        original["timestamp"] == past_timestamp
    ][GRAPH_FEATURE_COLUMNS].reset_index(drop=True)

    changed_past = changed[
        changed["timestamp"] == past_timestamp
    ][GRAPH_FEATURE_COLUMNS].reset_index(drop=True)

    pd.testing.assert_frame_equal(original_past, changed_past)


def test_fault_metadata_is_not_required(sample_features):
    result = add_graph_neighbour_features(sample_features)

    assert "fault_active" not in result.columns
    assert "fault_start" not in result.columns


def test_duplicate_link_timestamp_is_rejected(sample_features):
    duplicated = pd.concat(
        [sample_features, sample_features.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        add_graph_neighbour_features(duplicated)


def test_parallel_links_are_rejected(sample_features):
    modified = sample_features.copy()

    modified.loc[
        modified["link_id"] == "LINK-003",
        ["source_site", "destination_site"],
    ] = ["SITE-A", "SITE-B"]

    with pytest.raises(ValueError):
        add_graph_neighbour_features(modified)
