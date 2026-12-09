
from __future__ import annotations

import numpy as np
import pandas as pd


SERVICES = [
    "authentication",
    "scheduler",
    "compute_site_01",
    "compute_site_02",
    "storage_site_01",
    "storage_site_02",
    "data_transfer",
    "monitoring",
]

ANOMALY_TYPES = [
    "brute_force",
    "unusual_access",
    "traffic_spike",
]


def generate_security_events(
    n_events: int = 5000,
    anomaly_fraction: float = 0.05,
    seed: int = 42,
    start_time: str | pd.Timestamp = "2026-01-01",
) -> pd.DataFrame:
    """
    Generate synthetic security telemetry for distributed
    scientific computing infrastructure.

    Anomalies have varying intensities and partially overlap
    with normal behaviour.

    Ground-truth labels are retained for evaluation only.
    They must never be used as model input features.

    Parameters
    ----------
    n_events:
        Number of events to generate.
    anomaly_fraction:
        Fraction of events labelled as anomalous.
    seed:
        Random seed for reproducibility.
    start_time:
        Timestamp of the first generated event.
    """

    if n_events < 10:
        raise ValueError("n_events must be at least 10.")

    if not 0 <= anomaly_fraction < 1:
        raise ValueError("anomaly_fraction must be in [0, 1).")

    start_time = pd.Timestamp(start_time)

    if pd.isna(start_time):
        raise ValueError("start_time must be a valid timestamp.")

    rng = np.random.default_rng(seed)

    timestamps = pd.date_range(
        start=start_time,
        periods=n_events,
        freq="min",
    )

    events = pd.DataFrame({
        "timestamp": timestamps,
        "event_id": [f"SEC-{i:06d}" for i in range(n_events)],
        "source_service": rng.choice(SERVICES, size=n_events),
        "destination_service": rng.choice(SERVICES, size=n_events),
        "auth_failures": rng.poisson(0.3, n_events),
        "requests_per_minute": rng.gamma(3, 12, n_events),
        "bytes_sent_mb": rng.gamma(2, 15, n_events),
        "unique_destinations": rng.integers(1, 5, n_events),
        "scenario_label": "normal",
        "ground_truth_anomaly": 0,
    })

    anomaly_count = int(n_events * anomaly_fraction)

    if anomaly_count == 0:
        return events

    anomaly_indices = rng.choice(
        n_events,
        size=anomaly_count,
        replace=False,
    )

    anomaly_types = rng.choice(
        ANOMALY_TYPES,
        size=anomaly_count,
    )

    for index, anomaly_type in zip(anomaly_indices, anomaly_types):
        events.at[index, "ground_truth_anomaly"] = 1
        events.at[index, "scenario_label"] = anomaly_type

        intensity = rng.choice(
            ["low", "medium", "high"],
            p=[0.50, 0.35, 0.15],
        )

        if anomaly_type == "brute_force":

            if intensity == "low":
                auth = rng.integers(2, 6)
                requests = rng.uniform(15, 55)

            elif intensity == "medium":
                auth = rng.integers(5, 10)
                requests = rng.uniform(25, 85)

            else:
                auth = rng.integers(10, 18)
                requests = rng.uniform(40, 110)

            events.at[index, "auth_failures"] = int(auth)
            events.at[index, "requests_per_minute"] = float(requests)
            events.at[index, "bytes_sent_mb"] = float(
                rng.uniform(2, 35)
            )

        elif anomaly_type == "unusual_access":

            if intensity == "low":
                destinations = rng.integers(3, 6)
                requests = rng.uniform(25, 75)

            elif intensity == "medium":
                destinations = rng.integers(5, 9)
                requests = rng.uniform(40, 120)

            else:
                destinations = rng.integers(8, 13)
                requests = rng.uniform(60, 180)

            events.at[index, "auth_failures"] = int(
                rng.integers(0, 3)
            )
            events.at[index, "requests_per_minute"] = float(requests)
            events.at[index, "unique_destinations"] = int(destinations)
            events.at[index, "bytes_sent_mb"] = float(
                rng.uniform(5, 100)
            )

        elif anomaly_type == "traffic_spike":

            if intensity == "low":
                requests = rng.uniform(55, 120)
                bytes_sent = rng.uniform(40, 120)

            elif intensity == "medium":
                requests = rng.uniform(100, 260)
                bytes_sent = rng.uniform(100, 400)

            else:
                requests = rng.uniform(220, 650)
                bytes_sent = rng.uniform(300, 1000)

            events.at[index, "auth_failures"] = int(
                rng.integers(0, 3)
            )
            events.at[index, "requests_per_minute"] = float(requests)
            events.at[index, "bytes_sent_mb"] = float(bytes_sent)

    return events.sort_values(
        "timestamp"
    ).reset_index(drop=True)


if __name__ == "__main__":

    security_events = generate_security_events()

    print("SECURITY EVENT GENERATION COMPLETE")
    print("----------------------------------")
    print(f"Total events: {len(security_events)}")
    print(
        "Anomalous events:",
        int(security_events["ground_truth_anomaly"].sum()),
    )

    print("\nScenario distribution:")
    print(security_events["scenario_label"].value_counts())

    print("\nFeature statistics:")
    print(
        security_events.groupby("scenario_label")[
            [
                "auth_failures",
                "requests_per_minute",
                "bytes_sent_mb",
                "unique_destinations",
            ]
        ].mean().round(2)
    )

    print("\nSample events:")
    print(security_events.head())
