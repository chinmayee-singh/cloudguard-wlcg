import networkx as nx
import numpy as np


def build_wlcg_topology(num_sites: int = 40, seed: int = 42) -> np.ndarray:
    """Creates a row-normalized adjacency matrix for a WLCG-like hub topology."""
    graph = nx.barabasi_albert_graph(n=num_sites, m=2, seed=seed)
    adj = nx.to_numpy_array(graph, dtype=np.float32)
    deg = np.maximum(adj.sum(axis=1, keepdims=True), 1.0)
    return adj / deg


def generate_snapshots(
    adj_norm: np.ndarray, num_snapshots: int = 600, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates telemetry snapshots (N x 5 features per site) and binary fault labels:
    Features: [cpu_load, fts_queue_depth, transfer_fail_rate, throughput_norm, packet_loss]
    """
    rng = np.random.default_rng(seed)
    n = adj_norm.shape[0]
    X_all = np.zeros((num_snapshots, n, 5), dtype=np.float32)
    y_all = np.zeros((num_snapshots, n), dtype=np.float32)

    for t in range(num_snapshots):
        cpu = rng.normal(0.42, 0.08, n)
        queue = rng.normal(0.30, 0.07, n)
        fail_rate = rng.normal(0.05, 0.02, n)
        throughput = rng.normal(0.75, 0.08, n)
        pkt_loss = rng.normal(0.02, 0.01, n)

        primary_faults = np.zeros(n, dtype=np.float32)
        fault_nodes = rng.choice(n, size=rng.integers(2, 4), replace=False)
        primary_faults[fault_nodes] = 1.0

        hop1_stress = adj_norm @ primary_faults
        hop2_stress = adj_norm @ hop1_stress
        total_stress = primary_faults + 0.75 * hop1_stress + 0.40 * hop2_stress

        cpu = np.clip(cpu + 0.35 * total_stress, 0.0, 1.0)
        queue = np.clip(queue + 0.45 * total_stress, 0.0, 1.0)
        fail_rate = np.clip(fail_rate + 0.40 * total_stress, 0.0, 1.0)
        throughput = np.clip(throughput - 0.45 * total_stress, 0.05, 1.0)
        pkt_loss = np.clip(pkt_loss + 0.25 * total_stress, 0.0, 1.0)

        X_all[t] = np.stack([cpu, queue, fail_rate, throughput, pkt_loss], axis=-1)
        y_all[t] = (total_stress + rng.normal(0, 0.06, n) > 0.38).astype(np.float32)

    return X_all, y_all