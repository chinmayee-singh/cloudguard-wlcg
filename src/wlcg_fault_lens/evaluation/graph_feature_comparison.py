
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from wlcg_fault_lens.evaluation.splitting import (
    split_temporal_dataset,
)
from wlcg_fault_lens.features.engineering import build_features
from wlcg_fault_lens.features.graph import (
    add_graph_neighbour_features,
    GRAPH_FEATURE_COLUMNS,
)
from wlcg_fault_lens.models.baseline import (
    select_features,
    select_threshold,
)


DATA_DIR = Path("data/synthetic")
OUTPUT_DIR = Path("reports/graph_feature_comparison")

DATASETS = {
    "independent": "link_telemetry_7d.parquet",
    "cascade_70c": "link_telemetry_cascade_7d_70c.parquet",
}

TARGETS = [
    "will_degrade_15m",
    "will_degrade_30m",
    "will_degrade_60m",
]

RANDOM_STATE = 42
MAX_HORIZON_STEPS = 12

MODEL_CONFIG = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "n_jobs": 4,
    "random_state": RANDOM_STATE,
}


def make_model(y_train: pd.Series) -> XGBClassifier:
    positive_count = int(y_train.sum())
    negative_count = len(y_train) - positive_count

    if positive_count == 0:
        raise ValueError(
            "Training split contains no positive labels."
        )

    config = MODEL_CONFIG.copy()
    config["scale_pos_weight"] = (
        negative_count / positive_count
    )

    return XGBClassifier(**config)


def check_matching_splits(
    baseline_splits: dict[str, pd.DataFrame],
    graph_splits: dict[str, pd.DataFrame],
) -> None:
    """Ensure both experiments use exactly the same observations."""

    identity_columns = ["timestamp", "link_id"]

    for split_name in ("train", "validation", "test"):
        baseline_ids = baseline_splits[split_name][
            identity_columns
        ].reset_index(drop=True)

        graph_ids = graph_splits[split_name][
            identity_columns
        ].reset_index(drop=True)

        if not baseline_ids.equals(graph_ids):
            raise RuntimeError(
                f"{split_name} observations differ between models."
            )


def evaluate_one_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    target: str,
    dataset_name: str,
    model_name: str,
) -> dict:
    y_train = train[target].astype(int)
    y_validation = validation[target].astype(int)
    y_test = test[target].astype(int)

    if y_train.nunique() < 2:
        raise ValueError(
            f"{dataset_name}/{target}: training labels contain "
            "only one class."
        )

    if y_validation.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError(
            f"{dataset_name}/{target}: validation or test split "
            "contains only one class."
        )

    model = make_model(y_train)

    print(
        f"\nTraining {dataset_name} | {target} | {model_name}"
    )
    print("Features:", len(feature_columns))
    print("Training rows:", f"{len(train):,}")
    print("Training positives:", int(y_train.sum()))

    model.fit(
        train[feature_columns],
        y_train,
    )

    validation_probabilities = model.predict_proba(
        validation[feature_columns]
    )[:, 1]

    # Threshold selection uses validation data only.
    threshold = select_threshold(
        y_validation,
        validation_probabilities,
    )

    test_probabilities = model.predict_proba(
        test[feature_columns]
    )[:, 1]

    predictions = (
        test_probabilities >= threshold
    ).astype(int)

    result = {
        "dataset": dataset_name,
        "target": target,
        "model": model_name,
        "feature_count": len(feature_columns),
        "threshold": float(threshold),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "train_positives": int(y_train.sum()),
        "validation_positives": int(y_validation.sum()),
        "test_positives": int(y_test.sum()),
        "pr_auc": float(
            average_precision_score(
                y_test,
                test_probabilities,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_test,
                test_probabilities,
            )
        ),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
    }

    print(
        f"PR-AUC: {result['pr_auc']:.4f} | "
        f"ROC-AUC: {result['roc_auc']:.4f} | "
        f"F1: {result['f1']:.4f}"
    )

    return result


def run_experiment() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []
    split_records = []
    feature_records = []

    for dataset_name, filename in DATASETS.items():
        dataset_path = DATA_DIR / filename

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}"
            )

        print("\n" + "=" * 75)
        print(f"DATASET: {dataset_name}")
        print(f"FILE: {dataset_path}")
        print("=" * 75)

        raw = pd.read_parquet(dataset_path)

        required_columns = {
            "timestamp",
            "link_id",
            "source_site",
            "destination_site",
            "latency_ms",
            "packet_loss_pct",
            "bandwidth_utilization_pct",
            "throughput_gbps",
            *TARGETS,
        }

        missing = required_columns.difference(raw.columns)

        if missing:
            raise ValueError(
                f"{filename} is missing columns: {sorted(missing)}"
            )

        # Build the same original telemetry features used by the baseline.
        baseline_features = build_features(raw)

        # Graph features use only same-timestamp neighbour measurements.
        graph_features = add_graph_neighbour_features(
            baseline_features
        )

        # Split each representation independently using the same
        # chronological splitting function and safety gap.
        baseline_splits = split_temporal_dataset(
            baseline_features,
            max_horizon_steps=MAX_HORIZON_STEPS,
        )

        graph_splits = split_temporal_dataset(
            graph_features,
            max_horizon_steps=MAX_HORIZON_STEPS,
        )

        check_matching_splits(
            baseline_splits,
            graph_splits,
        )

        print("\nTEMPORAL SPLITS")

        for split_name in ("train", "validation", "test"):
            split = baseline_splits[split_name]

            print(
                f"{split_name:12} "
                f"rows={len(split):,} "
                f"timestamps={split['timestamp'].nunique()} "
                f"positives_30m={int(split['will_degrade_30m'].sum())}"
            )

            split_records.append({
                "dataset": dataset_name,
                "split": split_name,
                "rows": len(split),
                "timestamps": split["timestamp"].nunique(),
                "start": str(split["timestamp"].min()),
                "end": str(split["timestamp"].max()),
            })

        # Preserve the original model's feature-selection logic.
        baseline_columns = select_features(
            baseline_splits["train"]
        )

        graph_columns = (
            baseline_columns
            + [
                column
                for column in GRAPH_FEATURE_COLUMNS
                if column not in baseline_columns
            ]
        )

        missing_graph_columns = set(
            GRAPH_FEATURE_COLUMNS
        ).difference(graph_splits["train"].columns)

        if missing_graph_columns:
            raise RuntimeError(
                "Graph features were not generated: "
                f"{sorted(missing_graph_columns)}"
            )

        feature_records.append({
            "dataset": dataset_name,
            "baseline_features": baseline_columns,
            "graph_features": graph_columns,
        })

        for target in TARGETS:
            for model_name, columns, splits in [
                (
                    "telemetry_only",
                    baseline_columns,
                    baseline_splits,
                ),
                (
                    "telemetry_plus_graph",
                    graph_columns,
                    graph_splits,
                ),
            ]:
                result = evaluate_one_model(
                    train=splits["train"],
                    validation=splits["validation"],
                    test=splits["test"],
                    feature_columns=columns,
                    target=target,
                    dataset_name=dataset_name,
                    model_name=model_name,
                )

                all_results.append(result)

        del raw
        del baseline_features
        del graph_features

    results_df = pd.DataFrame(all_results)

    metrics_path = OUTPUT_DIR / "metrics.csv"
    results_df.to_csv(metrics_path, index=False)

    # Produce a direct graph-minus-baseline PR-AUC comparison.
    comparison = results_df.pivot(
        index=["dataset", "target"],
        columns="model",
        values="pr_auc",
    ).reset_index()

    comparison["pr_auc_delta"] = (
        comparison["telemetry_plus_graph"]
        - comparison["telemetry_only"]
    )

    comparison_path = OUTPUT_DIR / "comparison_summary.csv"
    comparison.to_csv(comparison_path, index=False)

    split_path = OUTPUT_DIR / "split_summary.csv"
    pd.DataFrame(split_records).to_csv(
        split_path,
        index=False,
    )

    metadata = {
        "random_state": RANDOM_STATE,
        "max_horizon_steps": MAX_HORIZON_STEPS,
        "model_config": MODEL_CONFIG,
        "datasets": DATASETS,
        "graph_feature_columns": GRAPH_FEATURE_COLUMNS,
        "feature_columns": feature_records,
        "experiment_note": (
            "Graph features aggregate same-timestamp measurements "
            "from other links sharing either endpoint. The target "
            "link is excluded. No labels, fault state, cascade "
            "metadata, or future telemetry are used."
        ),
    }

    metadata_path = OUTPUT_DIR / "experiment_metadata.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\n" + "=" * 75)
    print("GRAPH FEATURE COMPARISON COMPLETE")
    print("=" * 75)

    print("\nPR-AUC comparison:")
    print(comparison.to_string(index=False))

    print("\nSaved outputs:")
    print(metrics_path)
    print(comparison_path)
    print(split_path)
    print(metadata_path)


if __name__ == "__main__":
    run_experiment()
