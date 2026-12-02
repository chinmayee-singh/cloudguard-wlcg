
from pathlib import Path

import pandas as pd

from wlcg_fault_lens.topology.generator import generate_topology


def main():
    graph = generate_topology(seed=42)

    records = []

    for u, v, data in graph.edges(data=True):
        records.append({
            "source": u,
            "destination": v,
            "link_type": data["link_type"],
            "source_degree": graph.degree(u),
            "destination_degree": graph.degree(v),
            "mean_endpoint_degree": (
                graph.degree(u) + graph.degree(v)
            ) / 2,
            "max_endpoint_degree": max(
                graph.degree(u), graph.degree(v)
            ),
        })

    df = pd.DataFrame(records)

    print("\nDEGREE DISTRIBUTION BY LINK TYPE")
    print(
        df.groupby("link_type")[
            ["source_degree", "destination_degree",
             "mean_endpoint_degree", "max_endpoint_degree"]
        ].describe().round(2).to_string()
    )

    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)

    df.to_csv(output / "link_degree_analysis.csv", index=False)

    print("\nSaved: data/processed/link_degree_analysis.csv")


if __name__ == "__main__":
    main()
