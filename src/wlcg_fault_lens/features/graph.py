from __future__ import annotations

import numpy as np
import pandas as pd


MEASUREMENT_COLUMNS = [
    "latency_ms",
    "packet_loss_pct",
    "bandwidth_utilization_pct",
    "throughput_gbps",
]

GRAPH_FEATURE_COLUMNS = [
    "neighbor_link_count",
    "neighbor_latency_mean",
    "neighbor_packet_loss_mean",
    "neighbor_utilization_mean",
    "neighbor_throughput_mean",
]


def add_graph_neighbour_features(features: pd.DataFrame) -> pd.DataFrame:
    """
    Add measurements aggregated from links sharing an endpoint site.

    The aggregation uses measurements at the same timestamp. The target
    link is excluded from its own neighbour aggregates.

    Only topology identifiers and current telemetry measurements are
    accessed. Labels, fault state, cascade metadata, and future telemetry
    are never used.

    The input row order and existing columns are preserved.
    """

    required = {
        "timestamp",
        "link_id",
        "source_site",
        "destination_site",
        *MEASUREMENT_COLUMNS,
    }

    missing = required.difference(features.columns)

    if missing:
        raise ValueError(
            f"Missing required graph-feature columns: {sorted(missing)}"
        )

    if features.empty:
        raise ValueError("Cannot generate graph features for an empty dataset")

    if features.duplicated(["timestamp", "link_id"]).any():
        raise ValueError(
            "Each link must have exactly one row per timestamp"
        )

    endpoint_counts = (
        features.groupby("link_id")[
            ["source_site", "destination_site"]
        ]
        .nunique()
    )

    if (endpoint_counts > 1).any().any():
        raise ValueError(
            "A link must retain the same endpoints across timestamps"
        )

    # A simple graph is assumed: no parallel links between the same sites.
    endpoint_pairs = features[
        ["link_id", "source_site", "destination_site"]
    ].drop_duplicates()

    normalized_pairs = endpoint_pairs.apply(
        lambda row: tuple(sorted((
            row["source_site"],
            row["destination_site"],
        ))),
        axis=1,
    )

    if normalized_pairs.duplicated().any():
        raise ValueError(
            "Parallel links between the same endpoint sites are unsupported"
        )

    result = features.copy()
    result["_graph_row_id"] = np.arange(len(result))

    # Each link contributes one incidence record at each endpoint.
    source_incidence = result[
        ["_graph_row_id", "timestamp", "source_site", *MEASUREMENT_COLUMNS]
    ].rename(columns={"source_site": "site"})

    destination_incidence = result[
        [
            "_graph_row_id",
            "timestamp",
            "destination_site",
            *MEASUREMENT_COLUMNS,
        ]
    ].rename(columns={"destination_site": "site"})

    incidence = pd.concat(
        [source_incidence, destination_incidence],
        ignore_index=True,
    )

    aggregations = {
        "neighbor_link_count": ("_graph_row_id", "size"),
    }

    for column in MEASUREMENT_COLUMNS:
        aggregations[f"{column}_sum"] = (column, "sum")

    site_aggregates = (
        incidence.groupby(
            ["timestamp", "site"],
            sort=False,
            observed=True,
        )
        .agg(**aggregations)
        .reset_index()
    )

    source_aggregates = site_aggregates.rename(
        columns={
            "site": "source_site",
            **{
                name: f"source_{name}"
                for name in aggregations
            },
        }
    )

    destination_aggregates = site_aggregates.rename(
        columns={
            "site": "destination_site",
            **{
                name: f"destination_{name}"
                for name in aggregations
            },
        }
    )

    result = result.merge(
        source_aggregates,
        on=["timestamp", "source_site"],
        how="left",
        sort=False,
        validate="many_to_one",
    )

    result = result.merge(
        destination_aggregates,
        on=["timestamp", "destination_site"],
        how="left",
        sort=False,
        validate="many_to_one",
    )

    # The target link appears once in each endpoint aggregate.
    result["neighbor_link_count"] = (
        result["source_neighbor_link_count"]
        + result["destination_neighbor_link_count"]
        - 2
    )

    for column in MEASUREMENT_COLUMNS:
        neighbour_sum = (
            result[f"source_{column}_sum"]
            + result[f"destination_{column}_sum"]
            - 2 * result[column]
        )

        result_name = {
            "latency_ms": "neighbor_latency_mean",
            "packet_loss_pct": "neighbor_packet_loss_mean",
            "bandwidth_utilization_pct": "neighbor_utilization_mean",
            "throughput_gbps": "neighbor_throughput_mean",
        }[column]

        result[result_name] = np.where(
            result["neighbor_link_count"] > 0,
            neighbour_sum / result["neighbor_link_count"].clip(lower=1),
            0.0,
        )

    helper_columns = [
        "_graph_row_id",
        *[
            f"{prefix}_{name}"
            for prefix in ("source", "destination")
            for name in aggregations
        ],
    ]

    result = (
        result.sort_values("_graph_row_id")
        .drop(columns=helper_columns)
        .reset_index(drop=True)
    )

    return result
