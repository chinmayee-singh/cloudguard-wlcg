
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wlcg_fault_lens.security.event_generator import (
    generate_security_events,
)
from wlcg_fault_lens.security.detection import (
    train_detector,
    detect_security_events,
)
from wlcg_fault_lens.topology.heterogeneous_generator import (
    generate_heterogeneous_topology,
)
from wlcg_fault_lens.incident_correlation.correlation import (
    build_service_link_mapping,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TIME_WINDOW_MINUTES = 5
MAX_GRAPH_HOPS = 2

N_RANDOMIZATIONS = 999
RANDOM_SEED = 2026


# ============================================================
# 1. INPUT VALIDATION
# ============================================================

def validate_alert_columns(
    security: pd.DataFrame,
    operational: pd.DataFrame,
) -> None:

    security_required = {
        "timestamp",
        "event_id",
        "source_service",
        "destination_service",
        "detected_anomaly",
        "severity",
        "anomaly_score",
        "risk_score",
    }

    operational_required = {
        "timestamp",
        "link_id",
        "prediction_target",
        "predicted_probability",
        "decision_threshold",
        "operational_alert",
    }

    missing_security = security_required - set(security.columns)
    missing_operational = operational_required - set(
        operational.columns
    )

    if missing_security:
        raise ValueError(
            f"Missing security columns: {sorted(missing_security)}"
        )

    if missing_operational:
        raise ValueError(
            f"Missing operational columns: {sorted(missing_operational)}"
        )

    if security.empty:
        raise ValueError("Security dataset is empty.")

    if operational.empty:
        raise ValueError("Operational dataset is empty.")


# ============================================================
# 2. COMMON ONE-TO-ONE MATCHING
# ============================================================

def select_one_to_one_matches(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    """
    Greedy one-to-one assignment.

    Each security event and operational alert can appear
    in at most one selected match.

    Priority:
      1. Smallest absolute time difference.
      2. Highest security risk score.
      3. Stable event and operational IDs.
    """

    if candidates.empty:
        return candidates.copy()

    candidates = candidates.copy()

    candidates["absolute_time_difference"] = (
        candidates["time_difference_minutes"].abs()
    )

    candidates = candidates.sort_values(
        [
            "absolute_time_difference",
            "risk_score",
            "event_id",
            "operational_alert_id",
        ],
        ascending=[True, False, True, True],
        kind="mergesort",
    )

    selected = []

    used_security = set()
    used_operational = set()

    for row in candidates.to_dict("records"):

        event_id = row["event_id"]
        operational_id = row["operational_alert_id"]

        if event_id in used_security:
            continue

        if operational_id in used_operational:
            continue

        selected.append(row)

        used_security.add(event_id)
        used_operational.add(operational_id)

    if not selected:
        return candidates.iloc[0:0].drop(
            columns=["absolute_time_difference"],
            errors="ignore",
        )

    result = pd.DataFrame(selected)

    return (
        result.drop(
            columns=["absolute_time_difference"],
            errors="ignore",
        )
        .reset_index(drop=True)
    )


# ============================================================
# 3. PREPARE ALERTS
# ============================================================

def prepare_alerts(
    security_alerts: pd.DataFrame,
    operational_alerts: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    security = security_alerts.copy()
    operational = operational_alerts.copy()

    validate_alert_columns(security, operational)

    security["timestamp"] = pd.to_datetime(
        security["timestamp"],
        errors="coerce",
    )

    operational["timestamp"] = pd.to_datetime(
        operational["timestamp"],
        errors="coerce",
    )

    if security["timestamp"].isna().any():
        raise ValueError("Invalid security timestamps.")

    if operational["timestamp"].isna().any():
        raise ValueError("Invalid operational timestamps.")

    if (
        security["timestamp"].dt.tz
        != operational["timestamp"].dt.tz
    ):
        raise ValueError(
            "Security and operational timestamp timezone "
            "conventions differ."
        )

    security = security[
        security["detected_anomaly"].fillna(False).astype(bool)
    ].copy()

    operational = operational[
        operational["operational_alert"].fillna(False).astype(bool)
    ].copy()

    security = security.drop_duplicates(
        subset=["event_id"],
        keep="first",
    ).reset_index(drop=True)

    operational = operational.reset_index(drop=True)

    operational["operational_alert_id"] = [
        f"OP-{index:07d}"
        for index in range(len(operational))
    ]

    return security, operational


# ============================================================
# 4. GRAPH-AWARE MATCHING
# ============================================================

def graph_aware_matching(
    security: pd.DataFrame,
    operational: pd.DataFrame,
    service_links: dict[str, list[str]],
    time_window_minutes: int,
) -> pd.DataFrame:
    """
    A match requires:
      - A shared graph-associated network link.
      - Temporal proximity within the configured window.

    Uses the same one-to-one matching rule as the time-only
    baseline.
    """

    if security.empty or operational.empty:
        return pd.DataFrame()

    candidate_frames = []

    for role, column in [
        ("source", "source_service"),
        ("destination", "destination_service"),
    ]:

        subset = security[
            [
                "timestamp",
                "event_id",
                column,
                "severity",
                "risk_score",
                "anomaly_score",
            ]
        ].copy()

        subset = subset.rename(
            columns={column: "related_service"}
        )

        subset["service_role"] = role

        subset["link_id"] = subset["related_service"].map(
            service_links
        )

        subset = subset.explode("link_id")

        subset = subset.dropna(
            subset=["link_id"]
        )

        candidate_frames.append(subset)

    candidates = pd.concat(
        candidate_frames,
        ignore_index=True,
    )

    if candidates.empty:
        return pd.DataFrame()

    candidates = candidates.drop_duplicates(
        subset=[
            "event_id",
            "related_service",
            "link_id",
        ]
    )

    operational_columns = [
        "operational_alert_id",
        "timestamp",
        "link_id",
        "prediction_target",
        "predicted_probability",
        "decision_threshold",
    ]

    # Generate candidate pairs only on shared links.
    pairs = candidates.merge(
        operational[operational_columns],
        on="link_id",
        how="inner",
        suffixes=("_security", "_operational"),
    )

    if pairs.empty:
        return pd.DataFrame()

    pairs["time_difference_minutes"] = (
        pairs["timestamp_security"]
        - pairs["timestamp_operational"]
    ).dt.total_seconds() / 60.0

    pairs = pairs[
        pairs["time_difference_minutes"].abs()
        <= time_window_minutes
    ].copy()

    if pairs.empty:
        return pd.DataFrame()

    pairs["association_type"] = "graph_and_time"

    return select_one_to_one_matches(pairs)


# ============================================================
# 5. TIME-ONLY MATCHING
# ============================================================

def time_only_matching(
    security: pd.DataFrame,
    operational: pd.DataFrame,
    time_window_minutes: int,
) -> pd.DataFrame:
    """
    Baseline that ignores graph relationships.

    Uses exactly the same one-to-one assignment rule as
    graph-aware matching.
    """

    if security.empty or operational.empty:
        return pd.DataFrame()

    security_subset = security[
        [
            "timestamp",
            "event_id",
            "severity",
            "risk_score",
            "anomaly_score",
        ]
    ].copy()

    operational_subset = operational[
        [
            "operational_alert_id",
            "timestamp",
            "link_id",
            "prediction_target",
            "predicted_probability",
            "decision_threshold",
        ]
    ].copy()

    pairs = security_subset.merge(
        operational_subset,
        how="cross",
        suffixes=("_security", "_operational"),
    )

    pairs["time_difference_minutes"] = (
        pairs["timestamp_security"]
        - pairs["timestamp_operational"]
    ).dt.total_seconds() / 60.0

    pairs = pairs[
        pairs["time_difference_minutes"].abs()
        <= time_window_minutes
    ].copy()

    if pairs.empty:
        return pd.DataFrame()

    pairs["association_type"] = "time_only"

    return select_one_to_one_matches(pairs)


# ============================================================
# 6. CIRCULAR TIME SHIFT
# ============================================================

def circular_shift_security_alerts(
    security: pd.DataFrame,
    offset_minutes: int,
    period_minutes: int,
    observation_start: pd.Timestamp,
) -> pd.DataFrame:
    """
    Circularly shift security timestamps relative to the
    beginning of the full observation window.

    The full observation window is used as the origin,
    not the earliest detected security alert.
    """

    if period_minutes <= 0:
        raise ValueError("period_minutes must be positive.")

    shifted = security.copy()

    elapsed_minutes = (
        shifted["timestamp"] - observation_start
    ).dt.total_seconds() / 60.0

    shifted_elapsed = (
        elapsed_minutes + offset_minutes
    ) % period_minutes

    shifted["timestamp"] = (
        observation_start
        + pd.to_timedelta(shifted_elapsed, unit="min")
    )

    return shifted


# ============================================================
# 7. METRICS
# ============================================================

def calculate_metrics(
    method: str,
    matches: pd.DataFrame,
    total_security: int,
    total_operational: int,
) -> dict:

    if matches.empty:
        matched_security = 0
        matched_operational = 0
        associations = 0

    else:
        matched_security = matches["event_id"].nunique()

        matched_operational = (
            matches["operational_alert_id"].nunique()
        )

        associations = len(matches)

    return {
        "method": method,
        "matched_security_events": matched_security,
        "matched_operational_alerts": matched_operational,
        "associations": associations,
        "unmatched_security_events": (
            total_security - matched_security
        ),
        "unmatched_operational_alerts": (
            total_operational - matched_operational
        ),
    }


# ============================================================
# 8. GENERATE AND DETECT SECURITY EVENTS
# ============================================================

print("\nGENERATING SECURITY TRAINING DATA")

training_events = generate_security_events(
    n_events=5000,
    anomaly_fraction=0.0,
    seed=42,
)

print("\nLOADING SYNCHRONIZED SECURITY EVENTS")

security_events = pd.read_parquet(
    ROOT / "data/synthetic/integrated_security_events.parquet"
)

if security_events.empty:
    raise ValueError("Integrated security events dataset is empty.")

security_events["timestamp"] = pd.to_datetime(
    security_events["timestamp"],
    errors="coerce",
)

if security_events["timestamp"].isna().any():
    raise ValueError(
        "Integrated security events contain invalid timestamps."
    )

print("\nTRAINING SECURITY DETECTOR")

detector = train_detector(
    training_events,
    contamination=0.01,
    random_state=42,
)

print("\nDETECTING SECURITY ANOMALIES")

security_results = detect_security_events(
    security_events,
    detector,
)

print("\nLOADING OPERATIONAL ALERTS")

operational_alerts = pd.read_csv(
    ROOT
    / "reports/operational_alerts/will_degrade_15m_alerts.csv"
)

security, operational = prepare_alerts(
    security_results,
    operational_alerts,
)

print("\nGENERATING INFRASTRUCTURE TOPOLOGY")

infrastructure = generate_heterogeneous_topology(
    seed=42,
)

service_links = build_service_link_mapping(
    infrastructure,
    max_hops=MAX_GRAPH_HOPS,
)


# ============================================================
# 9. ACTUAL MATCHING
# ============================================================

print("\nRUNNING ACTUAL GRAPH-AWARE MATCHING")

actual_graph = graph_aware_matching(
    security,
    operational,
    service_links,
    TIME_WINDOW_MINUTES,
)

print("\nRUNNING ACTUAL TIME-ONLY MATCHING")

actual_time = time_only_matching(
    security,
    operational,
    TIME_WINDOW_MINUTES,
)

total_security = len(security)
total_operational = len(operational)

actual_metrics = pd.DataFrame(
    [
        calculate_metrics(
            "graph_aware",
            actual_graph,
            total_security,
            total_operational,
        ),
        calculate_metrics(
            "time_only",
            actual_time,
            total_security,
            total_operational,
        ),
    ]
)


# ============================================================
# 10. SAVE ACTUAL RESULTS
# ============================================================

output_dir = ROOT / "reports/incident_correlation"
validation_dir = output_dir / "validation"

output_dir.mkdir(parents=True, exist_ok=True)
validation_dir.mkdir(parents=True, exist_ok=True)

actual_graph.to_csv(
    output_dir / "matched_correlations.csv",
    index=False,
)

actual_time.to_csv(
    output_dir / "time_only_matches.csv",
    index=False,
)

actual_metrics.to_csv(
    validation_dir / "actual_metrics.csv",
    index=False,
)


# ============================================================
# 11. RANDOMISATION CONFIGURATION
# ============================================================

# Use the full synchronized observation window.
full_start = security_events["timestamp"].min()
full_end = security_events["timestamp"].max()

period_minutes = int(
    (full_end - full_start).total_seconds() / 60
) + 1

# Exclude shifts close to zero in either circular direction.
minimum_shift = TIME_WINDOW_MINUTES + 1
maximum_shift = period_minutes - TIME_WINDOW_MINUTES - 1

if maximum_shift < minimum_shift:
    raise ValueError(
        "Observation window is too short for circular-shift testing."
    )

rng = np.random.default_rng(RANDOM_SEED)

random_results = []

print("\nSTARTING CIRCULAR-SHIFT RANDOMISATION")
print("=" * 65)

for iteration in range(N_RANDOMIZATIONS):

    offset = int(
        rng.integers(
            minimum_shift,
            maximum_shift + 1,
        )
    )

    randomized_security = circular_shift_security_alerts(
        security,
        offset_minutes=offset,
        period_minutes=period_minutes,
        observation_start=full_start,
    )

    randomized_graph = graph_aware_matching(
        randomized_security,
        operational,
        service_links,
        TIME_WINDOW_MINUTES,
    )

    randomized_time = time_only_matching(
        randomized_security,
        operational,
        TIME_WINDOW_MINUTES,
    )

    graph_metrics = calculate_metrics(
        "graph_aware",
        randomized_graph,
        total_security,
        total_operational,
    )

    graph_metrics["iteration"] = iteration + 1
    graph_metrics["shift_minutes"] = offset

    random_results.append(graph_metrics)

    time_metrics = calculate_metrics(
        "time_only",
        randomized_time,
        total_security,
        total_operational,
    )

    time_metrics["iteration"] = iteration + 1
    time_metrics["shift_minutes"] = offset

    random_results.append(time_metrics)

    if (iteration + 1) % 50 == 0:
        print(
            f"Completed {iteration + 1}/{N_RANDOMIZATIONS}"
        )


# ============================================================
# 12. SAVE RANDOMISATION RESULTS
# ============================================================

random_df = pd.DataFrame(random_results)

random_df.to_csv(
    validation_dir / "circular_shift_by_seed.csv",
    index=False,
)


# ============================================================
# 13. RANDOMISATION SUMMARY
# ============================================================

metric_columns = [
    "matched_security_events",
    "matched_operational_alerts",
    "associations",
]

summary = (
    random_df
    .groupby("method")[metric_columns]
    .agg(["mean", "std", "min", "max"])
)

summary.to_csv(
    validation_dir / "circular_shift_summary.csv"
)


# ============================================================
# 14. EMPIRICAL P-VALUES
# ============================================================

p_value_rows = []

for method in ["graph_aware", "time_only"]:

    actual_value = int(
        actual_metrics.loc[
            actual_metrics["method"] == method,
            "matched_security_events",
        ].iloc[0]
    )

    null_values = random_df.loc[
        random_df["method"] == method,
        "matched_security_events",
    ]

    exceedances = int(
        (null_values >= actual_value).sum()
    )

    # Plus-one correction prevents zero empirical p-values.
    p_value = (
        1 + exceedances
    ) / (
        1 + len(null_values)
    )

    p_value_rows.append(
        {
            "method": method,
            "actual_matched_security_events": actual_value,
            "random_mean": null_values.mean(),
            "random_std": null_values.std(),
            "randomizations_at_least_as_large": exceedances,
            "randomization_count": len(null_values),
            "empirical_p_value": p_value,
        }
    )

p_values = pd.DataFrame(p_value_rows)

p_values.to_csv(
    validation_dir / "circular_shift_p_values.csv",
    index=False,
)


# ============================================================
# 15. GRAPH CONTRIBUTION COMPARISON
# ============================================================

graph_actual = int(
    actual_metrics.loc[
        actual_metrics["method"] == "graph_aware",
        "matched_security_events",
    ].iloc[0]
)

time_actual = int(
    actual_metrics.loc[
        actual_metrics["method"] == "time_only",
        "matched_security_events",
    ].iloc[0]
)

comparison = pd.DataFrame(
    [
        {
            "comparison": "graph_aware_minus_time_only",
            "graph_aware_matches": graph_actual,
            "time_only_matches": time_actual,
            "difference": graph_actual - time_actual,
        }
    ]
)

comparison.to_csv(
    validation_dir / "graph_vs_time_only.csv",
    index=False,
)


# ============================================================
# 16. FINAL REPORT
# ============================================================

print("\nACTUAL MATCHING COMPARISON")
print("=" * 75)
print(actual_metrics.to_string(index=False))

print("\nCIRCULAR-SHIFT RANDOMISATION SUMMARY")
print("=" * 75)
print(summary.round(3).to_string())

print("\nEMPIRICAL RANDOMISATION P-VALUES")
print("=" * 75)
print(p_values.round(4).to_string(index=False))

print("\nGRAPH-AWARE VS TIME-ONLY")
print("=" * 75)
print(comparison.to_string(index=False))

print("\nDETECTED SECURITY ALERTS:", total_security)
print("OPERATIONAL ALERTS:", total_operational)

print("\nVALIDATION REPORTS SAVED TO:")
print(validation_dir)

print("\nCIRCULAR-SHIFT VALIDATION COMPLETED")
