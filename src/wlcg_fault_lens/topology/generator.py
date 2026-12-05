
import networkx as nx
import numpy as np


def generate_topology(
    n_tier1=10,
    n_tier2=139,
    seed=42
):
    """
    Generate a synthetic WLCG network topology.

    Returns:
        NetworkX graph containing sites and network links.
    """

    rng = np.random.default_rng(seed)
    graph = nx.Graph()

    regions = [
        "Europe",
        "Asia",
        "North America",
        "South America",
        "Africa"
    ]

    # --------------------------------
    # 1. Create Tier-0 site
    # --------------------------------

    tier0 = "T0-001"

    graph.add_node(
        tier0,
        tier="Tier-0",
        region="Europe",
        cpu_capacity=50000,
        storage_pb=100,
        site_type="Central"
    )

    # --------------------------------
    # 2. Create Tier-1 sites
    # --------------------------------

    tier1_sites = []

    for i in range(1, n_tier1 + 1):

        site = f"T1-{i:03d}"

        tier1_sites.append(site)

        graph.add_node(
            site,
            tier="Tier-1",
            region=regions[(i - 1) % len(regions)],
            cpu_capacity=int(rng.integers(5000, 15000)),
            storage_pb=round(
                float(rng.uniform(10, 50)), 2
            ),
            site_type="Regional"
        )

    # --------------------------------
    # 3. Connect Tier-0 to Tier-1
    # --------------------------------

    def add_link(source, destination, link_type):

        graph.add_edge(
            source,
            destination,
            link_type=link_type,
            bandwidth_gbps=round(
                float(rng.uniform(10, 100)), 2
            ),
            latency_ms=round(
                float(rng.uniform(5, 100)), 2
            ),
            packet_loss_pct=round(
                float(rng.uniform(0, 0.5)), 3
            )
        )

    for site in tier1_sites:
        add_link(tier0, site, "backbone")

    # Tier-1 ring connections

    for i in range(len(tier1_sites)):

        source = tier1_sites[i]
        destination = tier1_sites[
            (i + 1) % len(tier1_sites)
        ]

        add_link(source, destination, "peer")

    # --------------------------------
    # 4. Create Tier-2 sites
    # --------------------------------

    tier2_sites = []
    tier2_parents = {}

    for i in range(1, n_tier2 + 1):

        site = f"T2-{i:03d}"

        parent = tier1_sites[
            (i - 1) % n_tier1
        ]

        tier2_sites.append(site)
        tier2_parents[site] = parent

        graph.add_node(
            site,
            tier="Tier-2",
            region=graph.nodes[parent]["region"],
            cpu_capacity=int(rng.integers(500, 5000)),
            storage_pb=round(
                float(rng.uniform(1, 10)), 2
            ),
            site_type="Computing"
        )

        add_link(parent, site, "access")

    # --------------------------------
    # 5. Add cross-region connections
    # --------------------------------

    for site in tier2_sites:

        candidates = [
            other for other in tier2_sites
            if tier2_parents[other] != tier2_parents[site]
        ]

        peer = rng.choice(candidates)

        if not graph.has_edge(site, peer):
            add_link(site, peer, "peer")

    # --------------------------------
    # 6. Store graph metadata
    # --------------------------------

    graph.graph["name"] = "Synthetic WLCG"
    graph.graph["seed"] = seed
    graph.graph["tier0_count"] = 1
    graph.graph["tier1_count"] = n_tier1
    graph.graph["tier2_count"] = n_tier2

    return graph


if __name__ == "__main__":

    G = generate_topology()

    print("WLCG TOPOLOGY GENERATED")
    print("-----------------------")
    print("Total sites:", G.number_of_nodes())
    print("Total links:", G.number_of_edges())
    print("Is connected:", nx.is_connected(G))
    print("Tier-0:", G.graph["tier0_count"])
    print("Tier-1:", G.graph["tier1_count"])
    print("Tier-2:", G.graph["tier2_count"])
