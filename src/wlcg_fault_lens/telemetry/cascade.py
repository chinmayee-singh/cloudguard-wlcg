
from pathlib import Path

import numpy as np
import pandas as pd

from wlcg_fault_lens.topology.generator import generate_topology
from wlcg_fault_lens.fault_injection.temporal_cascade import (
    generate_temporal_cascade_schedule,
)


def generate_cascade_telemetry(
    days: int = 1,
    seed: int = 42,
    cascades_per_day: int = 1,
    propagation_probability: float = 0.2,
    max_hops: int = 3,
    propagation_delay_steps: int = 1,
    fault_duration_steps: int = 3,
) -> pd.DataFrame:
    """
    Generate synthetic telemetry containing temporally cascading faults.

    Each day contains a configurable number of initiating failures.
    Descendant failures propagate probabilistically through the topology.

    Sampling interval: 5 minutes.

    This is an illustrative simulation, not measured or calibrated
    CERN/WLCG network telemetry.
    """

    if not isinstance(days, int) or isinstance(days, bool) or days < 1:
        raise ValueError("days must be a positive integer")

    if (
        not isinstance(cascades_per_day, int)
        or isinstance(cascades_per_day, bool)
        or not 1 <= cascades_per_day <= 10
    ):
        raise ValueError(
            "cascades_per_day must be an integer between 1 and 10"
        )

    if not isinstance(max_hops, int) or isinstance(max_hops, bool) or max_hops < 0:
        raise ValueError("max_hops must be a non-negative integer")

    if (
        not isinstance(propagation_delay_steps, int)
        or isinstance(propagation_delay_steps, bool)
        or propagation_delay_steps < 1
    ):
        raise ValueError("propagation_delay_steps must be positive")

    if (
        not isinstance(fault_duration_steps, int)
        or isinstance(fault_duration_steps, bool)
        or fault_duration_steps < 1
    ):
        raise ValueError("fault_duration_steps must be positive")

    # A minimum spacing of 26 samples gives each cascade enough
    # room for its warning interval and three propagation hops.
    minimum_separation = (
        6
        + max_hops * propagation_delay_steps
        + fault_duration_steps
    )

    if minimum_separation > 26:
        raise ValueError(
            "Cascade duration and warning window are too long "
            "for the configured cascade spacing"
        )

    rng = np.random.default_rng(seed)

    topology = generate_topology(seed=seed)

    samples_per_day = 288
    total_samples = days * samples_per_day

    timestamps = pd.date_range(
        start="2026-01-01",
        periods=total_samples,
        freq="5min",
    )

    daily_cycle = np.sin(
        2 * np.pi * (np.arange(total_samples) % samples_per_day)
        / samples_per_day
    )

    edges = list(topology.edges(data=True))

    # ------------------------------------------------
    # 1. Generate multiple temporally separated cascades
    # ------------------------------------------------

    schedules = []
    cascade_number = 0

    for day in range(days):

        day_start = day * samples_per_day

        for cascade_index in range(cascades_per_day):

            cascade_number += 1

            initial_start_step = (
                day_start + 12 + cascade_index * 26
            )

            root_edge = edges[
                int(rng.integers(0, len(edges)))
            ]

            root_link_id = (
                f"LINK-{edges.index(root_edge) + 1:04d}"
            )

            schedule = generate_temporal_cascade_schedule(
                topology=topology,
                initial_fault=(
                    root_edge[0],
                    root_edge[1],
                ),
                initial_start_step=initial_start_step,
                total_steps=total_samples,
                propagation_probability=propagation_probability,
                max_hops=max_hops,
                propagation_delay_steps=propagation_delay_steps,
                fault_duration_steps=fault_duration_steps,
                seed=seed + cascade_number,
            )

            schedule["cascade_id"] = (
                f"CASCADE-{cascade_number:04d}"
            )

            schedule["root_fault_link_id"] = root_link_id

            schedules.append(schedule)

    complete_schedule = pd.concat(
        schedules,
        ignore_index=True,
    )

    # ------------------------------------------------
    # 2. Generate normal telemetry and apply cascades
    # ------------------------------------------------

    records = []

    for link_index, (source, destination, attributes) in enumerate(
        edges,
        start=1,
    ):

        n = total_samples
        link_id = f"LINK-{link_index:04d}"

        base_latency = attributes["latency_ms"]
        base_packet_loss = attributes["packet_loss_pct"]

        latency = (
            base_latency
            + 3 * daily_cycle
            + rng.normal(0, 1.5, n)
        )

        packet_loss = (
            base_packet_loss
            + rng.normal(0, 0.015, n)
        )

        utilization = (
            rng.uniform(25, 65)
            + 8 * daily_cycle
            + rng.normal(0, 4, n)
        )

        fault_active = np.zeros(n, dtype=int)
        fault_start = np.zeros(n, dtype=int)

        cascade_ids = np.full(n, None, dtype=object)
        root_link_ids = np.full(n, None, dtype=object)
        propagation_hops = np.full(n, -1, dtype=int)

        fault_indices = []

        link_events = complete_schedule[
            complete_schedule["link_id"] == link_id
        ]

        occupied = np.zeros(n, dtype=bool)

        for _, event in link_events.iterrows():

            start = int(event["fault_start_step"])
            end = int(event["fault_end_step"])
            hop = int(event["hop"])

            warning_start = max(0, start - 6)

            # Prevent overlapping warning/fault intervals.
            if occupied[warning_start:end].any():
                raise ValueError(
                    f"Overlapping cascade events for {link_id}"
                )

            occupied[warning_start:end] = True

            fault_indices.append(start)

            fault_start[start] = 1
            fault_active[start:end] = 1

            warning_length = start - warning_start

            if warning_length > 0:

                ramp = np.linspace(
                    0.1,
                    1.0,
                    warning_length,
                )

                latency[warning_start:start] += 15 * ramp
                packet_loss[warning_start:start] += 0.2 * ramp
                utilization[warning_start:start] += 12 * ramp

            latency[start:end] += rng.uniform(30, 60)
            packet_loss[start:end] += rng.uniform(1.0, 3.0)
            utilization[start:end] += 25

            cascade_ids[warning_start:end] = event["cascade_id"]

            root_link_ids[warning_start:end] = (
                event["root_fault_link_id"]
            )

            propagation_hops[warning_start:end] = hop

        # ------------------------------------------------
        # 3. Generate future degradation labels
        # ------------------------------------------------

        labels = {}

        for horizon_minutes in (15, 30, 60):

            horizon_steps = horizon_minutes // 5

            future_label = np.zeros(n, dtype=int)

            for fault_index in fault_indices:

                first = max(
                    0,
                    fault_index - horizon_steps,
                )

                future_label[first:fault_index] = 1

            labels[f"will_degrade_{horizon_minutes}m"] = future_label

        # ------------------------------------------------
        # 4. Bound measurements
        # ------------------------------------------------

        latency = np.clip(latency, 1, None)
        packet_loss = np.clip(packet_loss, 0, 100)
        utilization = np.clip(utilization, 0, 100)

        throughput = (
            attributes["bandwidth_gbps"]
            * utilization / 100
        )

        link_records = pd.DataFrame(
            {
                "timestamp": timestamps,
                "link_id": link_id,
                "source_site": source,
                "destination_site": destination,
                "link_type": attributes["link_type"],
                "latency_ms": latency,
                "packet_loss_pct": packet_loss,
                "bandwidth_utilization_pct": utilization,
                "throughput_gbps": throughput,
                "fault_active": fault_active,
                "fault_start": fault_start,
                "cascade_id": cascade_ids,
                "root_fault_link_id": root_link_ids,
                "propagation_hop": propagation_hops,
                **labels,
            }
        )

        records.append(link_records)

    return pd.concat(records, ignore_index=True)


if __name__ == "__main__":

    telemetry = generate_cascade_telemetry(
        days=7,
        seed=42,
        cascades_per_day=10,
    )

    output_path = Path(
        "data/synthetic/link_telemetry_cascade_7d_70c.parquet"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    telemetry.to_parquet(
        output_path,
        index=False,
    )

    events = telemetry[
        telemetry["fault_start"] == 1
    ]

    print("CASCADE TELEMETRY GENERATED")
    print("---------------------------")
    print("Rows:", len(telemetry))
    print("Unique links:", telemetry["link_id"].nunique())
    print("Timestamps:", telemetry["timestamp"].nunique())
    print("Cascade IDs:", telemetry["cascade_id"].nunique())
    print("Initiating failures:", (events["propagation_hop"] == 0).sum())
    print("Total fault events:", len(events))
    print("Active fault records:", int(telemetry["fault_active"].sum()))

    print("\nPropagation hops:")
    print(
        events["propagation_hop"]
        .value_counts()
        .sort_index()
    )

    print("\nOutput:", output_path)
