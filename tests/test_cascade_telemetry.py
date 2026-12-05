
from wlcg_fault_lens.telemetry.cascade import (
    generate_cascade_telemetry,
)


def test_cascade_dataset_shape():
    data = generate_cascade_telemetry(days=1, seed=42)

    assert len(data) == 298 * 288
    assert data["link_id"].nunique() == 298
    assert data["timestamp"].nunique() == 288


def test_cascade_metadata_exists():
    data = generate_cascade_telemetry(days=1, seed=42)

    assert "cascade_id" in data.columns
    assert "root_fault_link_id" in data.columns
    assert "propagation_hop" in data.columns


def test_initial_fault_exists():
    data = generate_cascade_telemetry(
        days=1,
        seed=42,
        propagation_probability=0,
    )

    assert data["fault_start"].sum() == 1

    initial = data[data["fault_start"] == 1]

    assert (initial["propagation_hop"] == 0).all()


def test_cascade_propagation():
    data = generate_cascade_telemetry(
        days=1,
        seed=42,
        propagation_probability=1,
        max_hops=2,
    )

    fault_records = data[data["fault_start"] == 1]

    assert fault_records["propagation_hop"].max() == 2
    assert len(fault_records) > 1


def test_reproducibility():
    first = generate_cascade_telemetry(days=1, seed=42)
    second = generate_cascade_telemetry(days=1, seed=42)

    assert first.equals(second)


def test_future_labels_are_binary():
    data = generate_cascade_telemetry(days=1, seed=42)

    for column in (
        "will_degrade_15m",
        "will_degrade_30m",
        "will_degrade_60m",
    ):
        assert set(data[column].unique()).issubset({0, 1})


def test_fault_metadata_is_not_everywhere():
    data = generate_cascade_telemetry(days=1, seed=42)

    assert data["cascade_id"].notna().any()
    assert data["cascade_id"].isna().any()


def test_multiple_cascades_per_day():
    data = generate_cascade_telemetry(
        days=1,
        seed=42,
        cascades_per_day=3,
        propagation_probability=0,
    )

    events = data[data["fault_start"] == 1]

    assert events["cascade_id"].nunique() == 3
    assert len(events) == 3

    roots = events[events["propagation_hop"] == 0]

    assert len(roots) == 3


def test_invalid_cascade_count():
    import pytest

    with pytest.raises(ValueError):
        generate_cascade_telemetry(
            days=1,
            cascades_per_day=11,
        )


def test_multiple_cascade_reproducibility():
    first = generate_cascade_telemetry(
        days=1,
        seed=42,
        cascades_per_day=3,
    )

    second = generate_cascade_telemetry(
        days=1,
        seed=42,
        cascades_per_day=3,
    )

    assert first.equals(second)
