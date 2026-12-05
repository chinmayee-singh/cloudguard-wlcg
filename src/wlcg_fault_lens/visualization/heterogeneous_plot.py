
import math

import matplotlib.pyplot as plt
import networkx as nx

from wlcg_fault_lens.topology.heterogeneous_generator import (
    generate_heterogeneous_topology,
)


def visualize_heterogeneous_topology(graph):

    # Separate entities by type.
    sites = [
        node for node, data in graph.nodes(data=True)
        if data["node_type"] == "site"
    ]

    links = [
        node for node, data in graph.nodes(data=True)
        if data["node_type"] == "network_link"
    ]

    endpoints = [
        node for node, data in graph.nodes(data=True)
        if data["node_type"] == "storage_endpoint"
    ]

    # Build a site-only graph to calculate the main layout.
    site_graph = nx.Graph()
    site_graph.add_nodes_from(sites)

    for link in links:
        data = graph.nodes[link]

        site_graph.add_edge(
            data["source_site"],
            data["destination_site"],
        )

    # Calculate positions only for the 150 sites.
    site_positions = nx.spring_layout(
        site_graph,
        seed=42,
        k=0.65,
        iterations=150,
    )

    positions = dict(site_positions)

    # Place each network link near the midpoint of its endpoints.
    for index, link in enumerate(links):

        data = graph.nodes[link]

        source = data["source_site"]
        destination = data["destination_site"]

        x1, y1 = site_positions[source]
        x2, y2 = site_positions[destination]

        dx = x2 - x1
        dy = y2 - y1

        length = math.hypot(dx, dy) or 1.0

        offset = 0.018 * (1 if index % 2 == 0 else -1)

        positions[link] = (
            (x1 + x2) / 2 - (dy / length) * offset,
            (y1 + y2) / 2 + (dx / length) * offset,
        )

    # Place storage endpoints slightly away from their sites.
    for index, endpoint in enumerate(endpoints):

        site = graph.nodes[endpoint]["site_id"]

        x, y = site_positions[site]

        angle = 2 * math.pi * index / len(endpoints)

        radius = 0.045

        positions[endpoint] = (
            x + radius * math.cos(angle),
            y + radius * math.sin(angle),
        )

    # Build a simple undirected graph for drawing.
    # This avoids duplicate directional arrows.
    drawing_graph = nx.Graph()

    drawing_graph.add_nodes_from(graph.nodes)

    for source, destination, data in graph.edges(data=True):
        drawing_graph.add_edge(source, destination)

    fig, ax = plt.subplots(figsize=(18, 13))

    # Draw relationships.
    nx.draw_networkx_edges(
        drawing_graph,
        positions,
        ax=ax,
        alpha=0.18,
        width=0.55,
        edge_color="gray",
        arrows=False,
    )

    # Storage endpoints.
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=endpoints,
        node_color="seagreen",
        node_shape="s",
        node_size=13,
        label="Storage Endpoint",
        ax=ax,
    )

    # Network links.
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=links,
        node_color="darkorange",
        node_shape="d",
        node_size=22,
        label="Network Link",
        ax=ax,
    )

    # Computing sites.
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=sites,
        node_color="royalblue",
        node_size=38,
        label="Computing Site",
        ax=ax,
    )

    # Highlight Tier-0.
    tier0 = [
        site for site in sites
        if graph.nodes[site].get("tier") == "Tier-0"
    ]

    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=tier0,
        node_color="crimson",
        node_size=180,
        label="Tier-0 Site",
        ax=ax,
    )

    ax.set_title(
        "Synthetic WLCG Heterogeneous Infrastructure",
        fontsize=17,
        pad=18,
    )

    ax.legend(loc="upper right", frameon=True)
    ax.axis("off")

    fig.tight_layout()

    fig.savefig(
        "data/synthetic/wlcg_heterogeneous_topology.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)


if __name__ == "__main__":

    graph = generate_heterogeneous_topology()

    visualize_heterogeneous_topology(graph)

    print("Heterogeneous topology visualization saved!")
