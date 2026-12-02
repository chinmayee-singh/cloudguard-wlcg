
import pandas as pd

PATH = "data/synthetic/link_telemetry_cascade_7d_70c.parquet"

df = pd.read_parquet(PATH)

print("=" * 60)
print("70-CASCADE DATASET VALIDATION")
print("=" * 60)

# 1. Dataset structure
print("\n1. DATASET STRUCTURE")

print("Shape:", df.shape)
print("Links:", df["link_id"].nunique())
print("Timestamps:", df["timestamp"].nunique())
print("Cascades:", df["cascade_id"].nunique())

duplicates = df.duplicated(["timestamp", "link_id"]).sum()

print("Duplicate records:", duplicates)

assert duplicates == 0
assert df["link_id"].nunique() == 298
assert df["timestamp"].nunique() == 2016
assert df["cascade_id"].nunique() == 70

# 2. Missing values
print("\n2. MISSING VALUE ANALYSIS")

print(df.isna().sum().to_string())

measurement_columns = [
    "latency_ms",
    "packet_loss_pct",
    "bandwidth_utilization_pct",
    "throughput_gbps",
]

assert df[measurement_columns].isna().sum().sum() == 0

print("Core measurements contain no missing values.")

# 3. Fault event statistics
print("\n3. FAULT EVENT STATISTICS")

events = df[df["fault_start"] == 1].copy()

print("Total events:", len(events))
print("Root failures:", (events["propagation_hop"] == 0).sum())
print("Propagated failures:", (events["propagation_hop"] > 0).sum())

assert len(events) == 1326
assert (events["propagation_hop"] == 0).sum() == 70

# 4. One root per cascade
print("\n4. ROOT FAILURE VALIDATION")

root_events = events[
    events["propagation_hop"] == 0
]

roots_per_cascade = root_events.groupby("cascade_id").size()

assert len(roots_per_cascade) == 70
assert (roots_per_cascade == 1).all()

print("Every cascade has exactly one root.")

# Root link metadata must match the actual root event.
for cascade_id, group in events.groupby("cascade_id"):

    root = group[group["propagation_hop"] == 0].iloc[0]

    assert (
        group["root_fault_link_id"] == root["link_id"]
    ).all()

print("Root link metadata is consistent.")

# 5. Propagation timing
print("\n5. PROPAGATION TIMING")

for cascade_id, group in events.groupby("cascade_id"):

    root = group[group["propagation_hop"] == 0].iloc[0]

    root_time = root["timestamp"]

    expected_times = (
        root_time
        + pd.to_timedelta(
            group["propagation_hop"] * 5,
            unit="min",
        )
    )

    assert (group["timestamp"].reset_index(drop=True)
            == expected_times.reset_index(drop=True)).all()

print("All propagation events follow the configured 5-minute hop delay.")

# 6. Hop distribution
print("\n6. PROPAGATION HOP DISTRIBUTION")

hop_counts = events["propagation_hop"].value_counts().sort_index()

print(hop_counts)

# 7. Fault duration
print("\n7. FAULT DURATION")

active_records = int(df["fault_active"].sum())

assert active_records == len(events) * 3

print("Active records:", active_records)
print("Duration per event: 3 samples (15 minutes)")

# 8. Labels
print("\n8. FUTURE LABEL DISTRIBUTION")

for horizon in (15, 30, 60):

    column = f"will_degrade_{horizon}m"

    assert set(df[column].unique()).issubset({0, 1})

    print(
        column,
        int(df[column].sum()),
        f"({df[column].mean() * 100:.3f}%)",
    )

# Verify labels independently for every link.
print("\n9. LABEL CONSISTENCY")

for horizon in (15, 30, 60):

    steps = horizon // 5

    for _, group in df.groupby("link_id", sort=False):

        group = group.sort_values("timestamp")

        starts = group["fault_start"].to_numpy()
        actual = group[f"will_degrade_{horizon}m"].to_numpy()

        expected = [0] * len(group)

        for position in range(len(group)):

            if starts[position] == 1:

                first = max(0, position - steps)

                for index in range(first, position):
                    expected[index] = 1

        assert (actual == expected).all(), (
            f"Label mismatch: {horizon}m"
        )

    print(f"{horizon}-minute labels verified.")

# 10. Metadata
print("\n10. METADATA")

print(
    "Rows with cascade metadata:",
    int(df["cascade_id"].notna().sum()),
)

print(
    "Rows with valid propagation hop:",
    int((df["propagation_hop"] >= 0).sum()),
)

print(
    "Distinct affected links:",
    events["link_id"].nunique(),
)

print("\n" + "=" * 60)
print("ALL VALIDATION CHECKS PASSED")
print("=" * 60)
