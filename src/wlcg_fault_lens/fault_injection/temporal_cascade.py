
import pandas as pd
import networkx as nx

from wlcg_fault_lens.fault_injection.propagation import (
    simulate_fault_propagation,
)


def generate_temporal_cascade_schedule(
    topology: nx.Graph,
    initial_fault: tuple,
    initial_start_step: int,
    total_steps: int,
    propagation_probability: float = 0.2,
    max_hops: int = 3,
    propagation_delay_steps: int = 1,
    fault_duration_steps: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a time-ordered schedule of cascading link faults.

    One propagation step represents propagation_delay_steps
    telemetry intervals. Each telemetry interval is 5 minutes.

    Hop 0: initiating fault.
    Hop 1: directly affected links.
    Hop 2+: subsequent propagation.
    """

    if not isinstance(initial_start_step, int) or isinstance(
        initial_start_step, bool
    ):
        raise ValueError("initial_start_step must be an integer")

    if not isinstance(total_steps, int) or isinstance(total_steps, bool):
        raise ValueError("total_steps must be an integer")

    if not 0 <= initial_start_step < total_steps:
        raise ValueError("initial_start_step must be within the time range")

    if not isinstance(propagation_delay_steps, int) or isinstance(
        propagation_delay_steps, bool
    ) or propagation_delay_steps < 1:
        raise ValueError("propagation_delay_steps must be a positive integer")

    if not isinstance(fault_duration_steps, int) or isinstance(
        fault_duration_steps, bool
    ) or fault_duration_steps < 1:
        raise ValueError("fault_duration_steps must be a positive integer")

    if not isinstance(max_hops, int) or isinstance(max_hops, bool) or max_hops < 0:
        raise ValueError("max_hops must be a non-negative integer")

    def edge_key(u, v):
        return tuple(sorted((u, v)))

    # Preserve the same link ID assignment as synthetic.py.
    edge_lookup = {}

    for index, (u, v) in enumerate(topology.edges(), start=1):
        edge_lookup[edge_key(u, v)] = {
            "link_id": f"LINK-{index:04d}",
            "source_site": u,
            "destination_site": v,
        }

    propagation = simulate_fault_propagation(
        topology=topology,
        initial_faults=[initial_fault],
        propagation_probability=propagation_probability,
        max_hops=max_hops,
        seed=seed,
    )

    records = []

    for edge, hop in propagation["affected_links"].items():

        start_step = (
            initial_start_step
            + hop * propagation_delay_steps
        )

        # Ignore faults that would start outside the dataset.
        if start_step >= total_steps:
            continue

        end_step = min(
            start_step + fault_duration_steps,
            total_steps,
        )

        link_info = edge_lookup[edge]

        records.append({
            **link_info,
            "fault_start_step": start_step,
            "fault_end_step": end_step,
            "hop": hop,
            "is_initial_fault": hop == 0,
            "propagation_probability": propagation_probability,
            "seed": seed,
        })

    schedule = pd.DataFrame(records)

    return schedule.sort_values(
        ["fault_start_step", "hop", "link_id"]
    ).reset_index(drop=True)
