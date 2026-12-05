
from pathlib import Path

import numpy as np
import pandas as pd

from wlcg_fault_lens.topology.generator import generate_topology


def generate_synthetic_telemetry(
    days: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic link-level telemetry.

    Sampling interval: 5 minutes.

    Node-independent measurements:
        - latency
        - packet loss
        - bandwidth utilization
        - throughput

    Fault information:
        - fault_active
        - fault_start
        - future degradation labels (15, 30, 60 minutes)

    Fault injection:
        0-2 fault events per link per day.

    All measurements and fault events are synthetic.
    They do not represent measured CERN/WLCG infrastructure.
    """

    if not isinstance(days, int) or isinstance(days, bool) or days < 1:
        raise ValueError("days must be a positive integer")

    rng = np.random.default_rng(seed)

    topology = generate_topology(seed=seed)

    samples_per_day = 288
    total_samples = days * samples_per_day

    timestamps = pd.date_range(
        start="2026-01-01",
        periods=total_samples,
        freq="5min",
    )

    # Daily traffic pattern repeats every 24 hours.
    daily_cycle = np.sin(
        2 * np.pi * (np.arange(total_samples) % samples_per_day)
        / samples_per_day
    )

    records = []

    for link_index, (source, destination, attributes) in enumerate(
        topology.edges(data=True),
        start=1,
    ):

        n = total_samples

        # ----------------------------------------
        # 1. Generate normal operating conditions
        # ----------------------------------------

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

        # Tracks occupied warning and fault intervals.
        occupied = np.zeros(n, dtype=bool)

        fault_indices = []

        # ----------------------------------------
        # 2. Inject 0-2 faults per link per day
        # ----------------------------------------

        for day in range(days):

            day_start = day * samples_per_day
            day_end = (day + 1) * samples_per_day

            number_of_faults = int(rng.integers(0, 3))

            candidates = rng.permutation(
                np.arange(
                    day_start + 12,
                    day_end - 12,
                )
            )

            injected = 0

            for start in candidates:

                if injected >= number_of_faults:
                    break

                duration = int(rng.integers(3, 9))
                end = min(start + duration, day_end)

                # Six samples of early warning.
                warning_start = start - 6

                # Avoid overlapping warning/fault episodes.
                if occupied[warning_start:end].any():
                    continue

                occupied[warning_start:end] = True

                fault_indices.append(start)

                fault_start[start] = 1
                fault_active[start:end] = 1

                # --------------------------------
                # 3. Gradual pre-fault degradation
                # --------------------------------

                warning_length = start - warning_start

                ramp = np.linspace(
                    0.1,
                    1.0,
                    warning_length,
                )

                latency[warning_start:start] += 15 * ramp

                packet_loss[warning_start:start] += 0.2 * ramp

                utilization[warning_start:start] += 12 * ramp

                # --------------------------------
                # 4. Strong degradation during fault
                # --------------------------------

                latency[start:end] += rng.uniform(30, 60)

                packet_loss[start:end] += rng.uniform(1.0, 3.0)

                utilization[start:end] += 25

                injected += 1

        # ----------------------------------------
        # 5. Generate future fault-onset labels
        # ----------------------------------------

        labels = {}

        for horizon_minutes in (15, 30, 60):

            horizon_steps = horizon_minutes // 5

            future_label = np.zeros(n, dtype=int)

            for fault_index in fault_indices:

                first = max(
                    0,
                    fault_index - horizon_steps,
                )

                # Positive only before the fault begins.
                future_label[first:fault_index] = 1

            labels[f"will_degrade_{horizon_minutes}m"] = future_label

        # ----------------------------------------
        # 6. Bound measurements to valid ranges
        # ----------------------------------------

        latency = np.clip(latency, 1, None)

        packet_loss = np.clip(
            packet_loss,
            0,
            100,
        )

        utilization = np.clip(
            utilization,
            0,
            100,
        )

        throughput = (
            attributes["bandwidth_gbps"]
            * utilization / 100
        )

        # ----------------------------------------
        # 7. Build link-level telemetry table
        # ----------------------------------------

        link_records = pd.DataFrame(
            {
                "timestamp": timestamps,
                "link_id": f"LINK-{link_index:04d}",
                "source_site": source,
                "destination_site": destination,
                "link_type": attributes["link_type"],
                "latency_ms": latency,
                "packet_loss_pct": packet_loss,
                "bandwidth_utilization_pct": utilization,
                "throughput_gbps": throughput,
                "fault_active": fault_active,
                "fault_start": fault_start,
                **labels,
            }
        )

        records.append(link_records)

    telemetry = pd.concat(
        records,
        ignore_index=True,
    )

    return telemetry


if __name__ == "__main__":

    telemetry = generate_synthetic_telemetry(
        days=1,
        seed=42,
    )

    output_path = Path(
        "data/synthetic/link_telemetry.parquet"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    telemetry.to_parquet(
        output_path,
        index=False,
    )

    print("SYNTHETIC TELEMETRY GENERATED")
    print("-----------------------------")

    print("Rows:", len(telemetry))

    print(
        "Unique links:",
        telemetry["link_id"].nunique(),
    )

    print("Time interval: 5 minutes")

    print(
        "Fault events:",
        int(telemetry["fault_start"].sum()),
    )

    print(
        "Active fault records:",
        int(telemetry["fault_active"].sum()),
    )

    print("Output:", output_path)
