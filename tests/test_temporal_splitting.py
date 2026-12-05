
import pandas as pd
import pytest

from wlcg_fault_lens.evaluation.splitting import (
    split_temporal_dataset,
)


@pytest.fixture
def sample_features():
    timestamps = pd.date_range(
        "2026-01-01",
        periods=288,
        freq="5min",
    )

    records = []

    for link_id in ["LINK-001", "LINK-002"]:
        for timestamp in timestamps:
            records.append({
                "timestamp": timestamp,
                "link_id": link_id,
                "latency_ms": 50.0,
                "will_degrade_15m": 0,
                "will_degrade_30m": 0,
                "will_degrade_60m": 0,
            })

    return pd.DataFrame(records)


def test_all_splits_are_nonempty(sample_features):
    splits = split_temporal_dataset(sample_features)

    for dataset in splits.values():
        assert not dataset.empty


def test_splits_are_chronological(sample_features):
    splits = split_temporal_dataset(sample_features)

    assert (
        splits["train"]["timestamp"].max()
        < splits["validation"]["timestamp"].min()
    )

    assert (
        splits["validation"]["timestamp"].max()
        < splits["test"]["timestamp"].min()
    )


def test_safety_gaps(sample_features):
    splits = split_temporal_dataset(
        sample_features,
        max_horizon_steps=12,
    )

    train_end = splits["train"]["timestamp"].max()
    validation_start = splits["validation"]["timestamp"].min()

    validation_end = splits["validation"]["timestamp"].max()
    test_start = splits["test"]["timestamp"].min()

    assert (
        validation_start - train_end
        == pd.Timedelta(minutes=65)
    )

    assert (
        test_start - validation_end
        == pd.Timedelta(minutes=65)
    )


def test_all_links_preserved(sample_features):
    splits = split_temporal_dataset(sample_features)

    for dataset in splits.values():
        assert dataset["link_id"].nunique() == 2


def test_incomplete_final_horizon_excluded(sample_features):
    splits = split_temporal_dataset(sample_features)

    latest_timestamp = max(
        dataset["timestamp"].max()
        for dataset in splits.values()
    )

    assert latest_timestamp == pd.Timestamp(
        "2026-01-01 22:55:00"
    )


def test_invalid_ratios_raise_error(sample_features):
    with pytest.raises(ValueError):
        split_temporal_dataset(
            sample_features,
            train_ratio=0.8,
            validation_ratio=0.3,
        )


def test_empty_dataset_raises_error():
    with pytest.raises(ValueError):
        split_temporal_dataset(pd.DataFrame())


def test_splits_do_not_overlap(sample_features):
    splits = split_temporal_dataset(sample_features)

    train_times = set(splits["train"]["timestamp"])
    validation_times = set(splits["validation"]["timestamp"])
    test_times = set(splits["test"]["timestamp"])

    assert train_times.isdisjoint(validation_times)
    assert train_times.isdisjoint(test_times)
    assert validation_times.isdisjoint(test_times)
