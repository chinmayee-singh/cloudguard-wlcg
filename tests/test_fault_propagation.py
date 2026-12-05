
import networkx as nx
import pytest

from wlcg_fault_lens.fault_injection.propagation import (
    simulate_fault_propagation,
)


def create_test_topology():
    graph = nx.Graph()
    graph.add_edges_from([
        ("A", "B"),
        ("B", "C"),
        ("C", "D"),
        ("B", "E"),
        ("E", "F"),
    ])
    return graph


def create_high_degree_topology():
    """Create a root edge connected to a high-degree endpoint."""
    graph = nx.Graph()
    graph.add_edge("A", "B")

    for i in range(10):
        graph.add_edge("B", f"LEAF-{i}")

    return graph


# ------------------------------------------------------------
# ORIGINAL PROPAGATION TESTS
# ------------------------------------------------------------

def test_initial_fault_is_recorded():
    graph = create_test_topology()

    result = simulate_fault_propagation(
        graph,
        [("A", "B")],
        propagation_probability=0,
    )

    assert result["total_affected_links"] == 1
    assert result["affected_links"][("A", "B")] == 0


def test_probability_zero_prevents_propagation():
    graph = create_test_topology()

    result = simulate_fault_propagation(
        graph,
        [("A", "B")],
        propagation_probability=0,
    )

    assert result["propagated_links"] == 0


def test_probability_one_propagates_until_max_hops():
    graph = create_test_topology()

    result = simulate_fault_propagation(
        graph,
        [("A", "B")],
        propagation_probability=1,
        max_hops=2,
    )

    assert result["affected_links"][("B", "C")] == 1
    assert result["affected_links"][("B", "E")] == 1
    assert result["affected_links"][("C", "D")] == 2
    assert result["affected_links"][("E", "F")] == 2
    assert result["max_hops_reached"] == 2


def test_same_seed_is_reproducible():
    graph = create_test_topology()

    first = simulate_fault_propagation(
        graph,
        [("A", "B")],
        seed=123,
    )

    second = simulate_fault_propagation(
        graph,
        [("A", "B")],
        seed=123,
    )

    assert first == second


def test_invalid_edge_is_rejected():
    graph = create_test_topology()

    with pytest.raises(ValueError):
        simulate_fault_propagation(
            graph,
            [("A", "Z")],
        )


def test_empty_initial_faults_are_rejected():
    graph = create_test_topology()

    with pytest.raises(ValueError):
        simulate_fault_propagation(graph, [])


def test_invalid_probability_is_rejected():
    graph = create_test_topology()

    with pytest.raises(ValueError):
        simulate_fault_propagation(
            graph,
            [("A", "B")],
            propagation_probability=1.5,
        )


# ------------------------------------------------------------
# DEGREE-NORMALIZED MODE TESTS
# ------------------------------------------------------------

def test_degree_normalized_mode_is_recorded():
    graph = create_test_topology()

    result = simulate_fault_propagation(
        graph,
        [("A", "B")],
        propagation_probability=0.2,
        propagation_mode="degree_normalized",
    )

    assert result["propagation_mode"] == "degree_normalized"


def test_degree_normalized_probability_zero_prevents_propagation():
    graph = create_test_topology()

    result = simulate_fault_propagation(
        graph,
        [("A", "B")],
        propagation_probability=0,
        propagation_mode="degree_normalized",
    )

    assert result["propagated_links"] == 0


def test_degree_normalized_probability_one_propagates():
    graph = create_test_topology()

    result = simulate_fault_propagation(
        graph,
        [("A", "B")],
        propagation_probability=1,
        max_hops=2,
        propagation_mode="degree_normalized",
    )

    assert result["propagated_links"] == 4
    assert result["max_hops_reached"] == 2


def test_degree_normalized_mode_is_reproducible():
    graph = create_test_topology()

    first = simulate_fault_propagation(
        graph,
        [("A", "B")],
        propagation_probability=0.2,
        seed=123,
        propagation_mode="degree_normalized",
    )

    second = simulate_fault_propagation(
        graph,
        [("A", "B")],
        propagation_probability=0.2,
        seed=123,
        propagation_mode="degree_normalized",
    )

    assert first == second


def test_degree_normalization_reduces_high_degree_bias():
    graph = create_high_degree_topology()

    independent_counts = []
    normalized_counts = []

    for seed in range(500):
        independent = simulate_fault_propagation(
            graph,
            [("A", "B")],
            propagation_probability=0.2,
            max_hops=1,
            seed=seed,
            propagation_mode="independent",
        )

        normalized = simulate_fault_propagation(
            graph,
            [("A", "B")],
            propagation_probability=0.2,
            max_hops=1,
            seed=seed,
            propagation_mode="degree_normalized",
        )

        independent_counts.append(
            independent["propagated_links"]
        )

        normalized_counts.append(
            normalized["propagated_links"]
        )

    independent_mean = sum(independent_counts) / len(independent_counts)
    normalized_mean = sum(normalized_counts) / len(normalized_counts)

    assert independent_mean > 1.5
    assert normalized_mean < 0.5
    assert normalized_mean < independent_mean


# ------------------------------------------------------------
# INPUT VALIDATION TESTS
# ------------------------------------------------------------

def test_invalid_propagation_mode_is_rejected():
    graph = create_test_topology()

    with pytest.raises(ValueError):
        simulate_fault_propagation(
            graph,
            [("A", "B")],
            propagation_mode="unknown",
        )


def test_directed_graph_is_rejected():
    graph = nx.DiGraph()
    graph.add_edge("A", "B")

    with pytest.raises(TypeError):
        simulate_fault_propagation(
            graph,
            [("A", "B")],
        )


def test_multigraph_is_rejected():
    graph = nx.MultiGraph()
    graph.add_edge("A", "B")

    with pytest.raises(TypeError):
        simulate_fault_propagation(
            graph,
            [("A", "B")],
        )


def test_boolean_max_hops_is_rejected():
    graph = create_test_topology()

    with pytest.raises(TypeError):
        simulate_fault_propagation(
            graph,
            [("A", "B")],
            max_hops=True,
        )
