
from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(
    "data/synthetic/link_telemetry_cascade_30d_300c.parquet"
)

EXPECTED_DAYS = 30
EXPECTED_LINKS = 298
EXPECTED_CASCADES = 300

INTERVAL_MINUTES = 5
FAULT_DURATION_STEPS = 3

LABEL_HORIZONS = {
    "will_degrade_15m": 3,
    "will_degrade_30m": 6,
    "will_degrade_60m": 12,
}

MEASUREMENT_COLUMNS = [
    "latency_ms",
    "packet_loss_pct",
    "bandwidth_utilization_pct",
    "throughput_gbps",
]

REQUIRED_COLUMNS = [
    "timestamp",
    "link_id",
    "source_site",
    "destination_site",
    "link_type",
    *MEASUREMENT_COLUMNS,
    "fault_active",
    "fault_start",
    "cascade_id",
    "root_fault_link_id",
    "propagation_hop",
    *LABEL_HORIZONS.keys(),
]


def check(condition, message):
    if not condition:
        raise AssertionError(message)

    print("[PASS]", message)


def validate_dataset():

    print("=" * 60)
    print("30-DAY CASCADE DATASET VALIDATION")
    print("=" * 60)

    check(DATA_PATH.exists(), f"Dataset exists: {DATA_PATH}")

    df = pd.read_parquet(DATA_PATH)

    print("\nBASIC DATASET CHECKS")
    print("--------------------")

    check(
        set(REQUIRED_COLUMNS).issubset(df.columns),
        "All required columns are present",
    )

    check(
        len(df) == EXPECTED_DAYS * 288 * EXPECTED_LINKS,
        "Expected total telemetry row count",
    )

    check(
        df["link_id"].nunique() == EXPECTED_LINKS,
        "Exactly 298 unique links",
    )

    check(
        df["timestamp"].nunique() == EXPECTED_DAYS * 288,
        "Exactly 8,640 unique timestamps",
    )

    check(
        df["cascade_id"].nunique() == EXPECTED_CASCADES,
        "Exactly 300 unique cascades",
    )

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    check(
        not df.duplicated(["timestamp", "link_id"]).any(),
        "No duplicate timestamp-link records",
    )

    timestamps = pd.DatetimeIndex(
        sorted(df["timestamp"].unique())
    )

    differences = timestamps.to_series().diff().dropna()

    check(
        (differences == pd.Timedelta(minutes=INTERVAL_MINUTES)).all(),
        "Telemetry timestamps follow 5-minute intervals",
    )

    check(
        df[MEASUREMENT_COLUMNS].notna().all().all(),
        "No missing core measurement values",
    )

    print("\nFAULT EVENT CHECKS")
    print("------------------")

    events = df.loc[df["fault_start"] == 1].copy()

    check(
        len(events) == 6163,
        "Expected 6,163 total fault events",
    )

    check(
        (events["propagation_hop"] == 0).sum() == EXPECTED_CASCADES,
        "Exactly 300 initiating failures",
    )

    check(
        (events["propagation_hop"] > 0).sum()
        == len(events) - EXPECTED_CASCADES,
        "All remaining events are propagated failures",
    )

    check(
        df["fault_active"].isin([0, 1]).all(),
        "fault_active contains only binary values",
    )

    check(
        df["fault_start"].isin([0, 1]).all(),
        "fault_start contains only binary values",
    )

    check(
        int(df["fault_active"].sum())
        == len(events) * FAULT_DURATION_STEPS,
        "Active fault duration matches event count",
    )

    print("\nCASCADE STRUCTURE CHECKS")
    print("------------------------")

    check(
        events["cascade_id"].notna().all(),
        "Every fault event has a cascade ID",
    )

    check(
        events["root_fault_link_id"].notna().all(),
        "Every fault event has a root fault link ID",
    )

    check(
        events["propagation_hop"].between(0, 3).all(),
        "Propagation hops are between 0 and 3",
    )

    roots = events[
        events["propagation_hop"] == 0
    ].copy()

    root_counts = roots.groupby("cascade_id").size()

    check(
        len(root_counts) == EXPECTED_CASCADES
        and (root_counts == 1).all(),
        "Every cascade has exactly one initiating failure",
    )

    root_links_match = (
        roots["link_id"] == roots["root_fault_link_id"]
    ).all()

    check(
        root_links_match,
        "Each initiating failure matches its root link ID",
    )

    root_times = roots[
        ["cascade_id", "timestamp"]
    ].rename(columns={"timestamp": "root_timestamp"})

    merged = events.merge(
        root_times,
        on="cascade_id",
        how="left",
        validate="many_to_one",
    )

    expected_times = (
        merged["root_timestamp"]
        + pd.to_timedelta(
            merged["propagation_hop"] * INTERVAL_MINUTES,
            unit="min",
        )
    )

    check(
        (merged["timestamp"] == expected_times).all(),
        "Propagation event timing matches hop delays",
    )

    root_id_counts = (
        events.groupby("cascade_id")["root_fault_link_id"]
        .nunique()
    )

    check(
        (root_id_counts == 1).all(),
        "Each cascade has one consistent root link ID",
    )

    print("\nLABEL VALIDATION")
    print("----------------")

    for column in LABEL_HORIZONS:

        check(
            df[column].isin([0, 1]).all(),
            f"{column} contains only binary values",
        )

    df = df.sort_values(
        ["link_id", "timestamp"]
    ).reset_index(drop=True)

    events_by_link = {
        link_id: group["timestamp"].to_numpy()
        for link_id, group in events.groupby("link_id")
    }

    label_errors = {
        column: 0 for column in LABEL_HORIZONS
    }

    for link_id, group in df.groupby("link_id", sort=False):

        link_timestamps = group["timestamp"].to_numpy()

        event_timestamps = events_by_link.get(
            link_id,
            np.array([], dtype="datetime64[ns]"),
        )

        event_positions = np.searchsorted(
            link_timestamps,
            event_timestamps,
        )

        for column, horizon_steps in LABEL_HORIZONS.items():

            expected = np.zeros(
                len(group),
                dtype=np.int8,
            )

            for position, event_timestamp in zip(
                event_positions,
                event_timestamps,
            ):

                check_timestamp = (
                    position < len(link_timestamps)
                    and link_timestamps[position] == event_timestamp
                )

                if not check_timestamp:
                    raise AssertionError(
                        f"Event timestamp missing for link {link_id}"
                    )

                start = max(0, position - horizon_steps)

                expected[start:position] = 1

            actual = group[column].to_numpy(dtype=np.int8)

            label_errors[column] += int(
                np.count_nonzero(actual != expected)
            )

    for column, errors in label_errors.items():

        check(
            errors == 0,
            f"{column} exactly matches independently recomputed labels",
        )

    print("\nDATASET SUMMARY")
    print("----------------")

    print("Rows:", len(df))
    print("Links:", df["link_id"].nunique())
    print("Timestamps:", df["timestamp"].nunique())
    print("Cascades:", df["cascade_id"].nunique())
    print("Fault events:", len(events))
    print("Initiating failures:", len(roots))
    print(
        "Propagated failures:",
        len(events) - len(roots),
    )
    print("Active fault records:", int(df["fault_active"].sum()))

    print("\nHOP DISTRIBUTION")

    print(
        events["propagation_hop"]
        .value_counts()
        .sort_index()
    )

    print("\nLABEL POSITIVE COUNTS")

    for column in LABEL_HORIZONS:
        print(column, ":", int(df[column].sum()))

    print("\n" + "=" * 60)
    print("ALL DATASET VALIDATION CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    validate_dataset()
