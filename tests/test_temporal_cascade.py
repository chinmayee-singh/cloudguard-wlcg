
import networkx as nx

from wlcg_fault_lens.fault_injection.temporal_cascade import (
    generate_temporal_cascade_schedule,
)


def create_topology():
    graph = nx.Graph()
    graph.add_edges_from([
        ("A", "B"),
        ("B", "C"),
        ("C", "D"),
    ])
    return graph


def test_initial_fault_schedule():
    graph = create_topology()

    result = generate_temporal_cascade_schedule(
        graph,
        ("A", "B"),
        initial_start_step=10,
        total_steps=100,
        propagation_probability=0,
    )

    assert len(result) == 1
    assert result.iloc[0]["fault_start_step"] == 10
    assert result.iloc[0]["hop"] == 0
    assert result.iloc[0]["is_initial_fault"]


def test_temporal_propagation():
    graph = create_topology()

    result = generate_temporal_cascade_schedule(
        graph,
        ("A", "B"),
        initial_start_step=10,
        total_steps=100,
        propagation_probability=1,
        max_hops=2,
        propagation_delay_steps=2,
    )

    assert len(result) == 3

    hop_times = dict(zip(result["hop"], result["fault_start_step"]))

    assert hop_times[0] == 10
    assert hop_times[1] == 12
    assert hop_times[2] == 14


def test_fault_duration():
    graph = create_topology()

    result = generate_temporal_cascade_schedule(
        graph,
        ("A", "B"),
        initial_start_step=10,
        total_steps=100,
        propagation_probability=0,
        fault_duration_steps=4,
    )

    assert result.iloc[0]["fault_end_step"] == 14


def test_same_seed_is_reproducible():
    graph = create_topology()

    first = generate_temporal_cascade_schedule(
        graph, ("A", "B"), 10, 100, seed=123
    )

    second = generate_temporal_cascade_schedule(
        graph, ("A", "B"), 10, 100, seed=123
    )

    assert first.equals(second)
