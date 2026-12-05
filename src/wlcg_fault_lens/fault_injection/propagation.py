
from collections import deque
import random

import networkx as nx


def simulate_fault_propagation(
    topology: nx.Graph,
    initial_faults: list[tuple[str, str]],
    propagation_probability: float = 0.35,
    max_hops: int = 3,
    seed: int = 42,
    propagation_mode: str = "independent",
) -> dict:
    """
    Simulate probabilistic fault propagation across an undirected network.

    Modes
    -----
    independent:
        Every candidate neighbouring link receives the same propagation
        probability. This preserves the original simulator.

    degree_normalized:
        Adjusts candidate propagation probability according to the degree
        of the shared endpoint. The total probability of at least one
        transmission opportunity at an endpoint is approximately bounded
        by the configured propagation probability.

    This is an illustrative stochastic model, not a calibrated physical
    network model.
    """

    if not isinstance(topology, nx.Graph):
        raise TypeError("topology must be a NetworkX graph")

    if topology.is_directed():
        raise TypeError("Directed graphs are not supported")

    if topology.is_multigraph():
        raise TypeError("MultiGraphs are not supported")

    if not 0 <= propagation_probability <= 1:
        raise ValueError(
            "propagation_probability must be between 0 and 1"
        )

    if not isinstance(max_hops, int) or isinstance(max_hops, bool):
        raise TypeError("max_hops must be an integer")

    if max_hops < 0:
        raise ValueError("max_hops must be non-negative")

    if not initial_faults:
        raise ValueError("At least one initial fault is required")

    if propagation_mode not in {
        "independent",
        "degree_normalized",
    }:
        raise ValueError(
            "propagation_mode must be 'independent' "
            "or 'degree_normalized'"
        )

    rng = random.Random(seed)

    def edge_key(u, v):
        return tuple(sorted((u, v)))

    valid_edges = {
        edge_key(u, v)
        for u, v in topology.edges()
    }

    normalized_initial_faults = []

    for fault in initial_faults:

        if not isinstance(fault, (tuple, list)) or len(fault) != 2:
            raise ValueError(
                "Each initial fault must be an edge: (source, destination)"
            )

        key = edge_key(fault[0], fault[1])

        if key not in valid_edges:
            raise ValueError(
                f"Fault edge {fault} does not exist in topology"
            )

        normalized_initial_faults.append(key)

    queue = deque()
    affected = {}
    propagation_events = []

    for key in normalized_initial_faults:

        if key not in affected:
            affected[key] = 0
            queue.append((key, 0))

    while queue:

        current_edge, current_hop = queue.popleft()

        if current_hop >= max_hops:
            continue

        u, v = current_edge

        candidates = set()

        for node in (u, v):

            for neighbor in topology.neighbors(node):

                candidate = edge_key(node, neighbor)

                if candidate not in affected:
                    candidates.add(candidate)

        for candidate in sorted(candidates):

            if propagation_mode == "independent":

                candidate_probability = propagation_probability

            else:

                shared_endpoints = set(candidate).intersection(
                    {u, v}
                )

                if len(shared_endpoints) != 1:
                    raise RuntimeError(
                        "Unexpected candidate edge relationship"
                    )

                shared_endpoint = next(iter(shared_endpoints))

                opportunities = max(
                    topology.degree(shared_endpoint) - 1,
                    1,
                )

                candidate_probability = (
                    1 - (1 - propagation_probability)
                    ** (1 / opportunities)
                )

            if rng.random() < candidate_probability:

                next_hop = current_hop + 1

                affected[candidate] = next_hop

                queue.append((candidate, next_hop))

                propagation_events.append({
                    "source_link": current_edge,
                    "affected_link": candidate,
                    "hop": next_hop,
                })

    unique_initial_faults = set(normalized_initial_faults)

    return {
        "initial_faults": normalized_initial_faults,
        "affected_links": affected,
        "propagation_events": propagation_events,
        "total_affected_links": len(affected),
        "propagated_links": (
            len(affected) - len(unique_initial_faults)
        ),
        "max_hops_reached": max(affected.values(), default=0),
        "seed": seed,
        "propagation_mode": propagation_mode,
    }
