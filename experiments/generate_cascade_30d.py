
from pathlib import Path

from wlcg_fault_lens.telemetry.cascade import (
    generate_cascade_telemetry,
)


def main():

    days = 30
    cascades_per_day = 10
    seed = 42

    print("=" * 55)
    print("GENERATING 30-DAY CASCADE DATASET")
    print("=" * 55)

    telemetry = generate_cascade_telemetry(
        days=days,
        seed=seed,
        cascades_per_day=cascades_per_day,
        propagation_probability=0.2,
        max_hops=3,
        propagation_delay_steps=1,
        fault_duration_steps=3,
    )

    output_path = Path(
        "data/synthetic/link_telemetry_cascade_30d_300c.parquet"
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

    print("\nDATASET SUMMARY")
    print("---------------------------")

    print("Rows:", len(telemetry))
    print("Links:", telemetry["link_id"].nunique())
    print("Timestamps:", telemetry["timestamp"].nunique())
    print("Cascade IDs:", telemetry["cascade_id"].nunique())

    print(
        "Initiating failures:",
        int((events["propagation_hop"] == 0).sum()),
    )

    print("Total fault events:", len(events))

    print(
        "Propagated failures:",
        int((events["propagation_hop"] > 0).sum()),
    )

    print(
        "Active fault records:",
        int(telemetry["fault_active"].sum()),
    )

    print("\nPROPAGATION HOPS")
    print(
        events["propagation_hop"]
        .value_counts()
        .sort_index()
    )

    print("\nOUTPUT:", output_path)


if __name__ == "__main__":
    main()
