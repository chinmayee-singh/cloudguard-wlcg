import networkx as nx

from wlcg_fault_lens.topology.generator import generate_topology


def generate_heterogeneous_topology(
    n_tier1: int = 10,
    n_tier2: int = 139,
    seed: int = 42,
) -> nx.MultiDiGraph:
    """
    Convert the synthetic site-level topology into a heterogeneous graph.

    Node types:
        - site
        - network_link
        - storage_endpoint

    Relationship types:
        - INCIDENT_TO
        - HAS_ENDPOINT
        - BELONGS_TO

    Note:
        All infrastructure and measurements are synthetic.
        They do not represent measured CERN/WLCG infrastructure.
    """

    base_graph = generate_topology(
        n_tier1=n_tier1,
        n_tier2=n_tier2,
        seed=seed,
    )

    graph = nx.MultiDiGraph()

    # 1. Copy computing sites as typed entities.
    for site_id, attributes in base_graph.nodes(data=True):
        graph.add_node(
            site_id,
            **attributes,
            node_type="site",
        )

    # 2. Convert every physical connection into a Network Link entity.
    for index, (source, destination, attributes) in enumerate(
        base_graph.edges(data=True),
        start=1,
    ):
        link_id = f"LINK-{index:04d}"

        graph.add_node(
            link_id,
            node_type="network_link",
            source_site=source,
            destination_site=destination,
            **attributes,
        )

        # Both sites are incident to this physical link.
        graph.add_edge(
            source,
            link_id,
            relation="INCIDENT_TO",
        )

        graph.add_edge(
            link_id,
            source,
            relation="INCIDENT_TO",
        )

        graph.add_edge(
            destination,
            link_id,
            relation="INCIDENT_TO",
        )

        graph.add_edge(
            link_id,
            destination,
            relation="INCIDENT_TO",
        )

    # 3. Create one synthetic storage endpoint per site.
    for site_id, attributes in base_graph.nodes(data=True):
        endpoint_id = f"SE-{site_id}"

        graph.add_node(
            endpoint_id,
            node_type="storage_endpoint",
            site_id=site_id,
            storage_pb=attributes["storage_pb"],
        )

        graph.add_edge(
            site_id,
            endpoint_id,
            relation="HAS_ENDPOINT",
        )

        graph.add_edge(
            endpoint_id,
            site_id,
            relation="BELONGS_TO",
        )

    # 4. Store graph-level metadata.
    graph.graph.update(
        {
            "name": "Synthetic WLCG Heterogeneous Topology",
            "seed": seed,
            "tier0_count": 1,
            "tier1_count": n_tier1,
            "tier2_count": n_tier2,
            "site_count": base_graph.number_of_nodes(),
            "network_link_count": base_graph.number_of_edges(),
            "storage_endpoint_count": base_graph.number_of_nodes(),
            "synthetic": True,
        }
    )

    return graph


if __name__ == "__main__":
    graph = generate_heterogeneous_topology()

    node_types = {}

    for _, attributes in graph.nodes(data=True):
        node_type = attributes["node_type"]
        node_types[node_type] = node_types.get(node_type, 0) + 1

    relation_types = {}

    for _, _, attributes in graph.edges(data=True):
        relation = attributes["relation"]
        relation_types[relation] = relation_types.get(relation, 0) + 1

    print("HETEROGENEOUS WLCG TOPOLOGY")
    print("--------------------------")
    print("Total graph nodes:", graph.number_of_nodes())
    print("Total relationships:", graph.number_of_edges())
    print("Weakly connected:", nx.is_weakly_connected(graph))

    print("\nNode types:")
    for node_type, count in sorted(node_types.items()):
        print(f"{node_type}: {count}")

    print("\nRelationship types:")
    for relation, count in sorted(relation_types.items()):
        print(f"{relation}: {count}")
