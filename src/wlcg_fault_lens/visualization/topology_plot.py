
import networkx as nx
import matplotlib.pyplot as plt

from wlcg_fault_lens.topology.generator import generate_topology


def visualize_topology(graph):

    # Separate nodes according to infrastructure tier
    tier0 = [
        n for n, d in graph.nodes(data=True)
        if d["tier"] == "Tier-0"
    ]

    tier1 = [
        n for n, d in graph.nodes(data=True)
        if d["tier"] == "Tier-1"
    ]

    tier2 = [
        n for n, d in graph.nodes(data=True)
        if d["tier"] == "Tier-2"
    ]

    # Generate graph layout
    positions = nx.spring_layout(
        graph,
        seed=42,
        k=0.35,
        iterations=100
    )

    plt.figure(figsize=(16, 11))

    # Draw network connections
    nx.draw_networkx_edges(
        graph,
        positions,
        alpha=0.18,
        width=0.7,
        edge_color="gray"
    )

    # Draw Tier-2 sites
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=tier2,
        node_color="orange",
        node_size=35,
        label="Tier-2"
    )

    # Draw Tier-1 sites
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=tier1,
        node_color="royalblue",
        node_size=150,
        label="Tier-1"
    )

    # Draw Tier-0 site
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=tier0,
        node_color="red",
        node_size=500,
        label="Tier-0"
    )

    # Label only important sites to avoid clutter
    important_sites = tier0 + tier1

    nx.draw_networkx_labels(
        graph,
        positions,
        labels={
            node: node for node in important_sites
        },
        font_size=7
    )

    plt.title(
        "Synthetic WLCG Network Topology",
        fontsize=18
    )

    plt.legend(
        loc="upper right",
        title="Infrastructure Tiers"
    )

    plt.axis("off")
    plt.tight_layout()

    # Save visualization
    plt.savefig(
        "data/synthetic/wlcg_topology.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":

    G = generate_topology()

    visualize_topology(G)

    print("Topology visualization saved!")
