
from __future__ import annotations

import gc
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

from wlcg_fault_lens.telemetry.synthetic import (
    generate_synthetic_telemetry,
)
from wlcg_fault_lens.telemetry.cascade import (
    generate_cascade_telemetry,
)
from wlcg_fault_lens.features.engineering import build_features
from wlcg_fault_lens.features.graph import (
    add_graph_neighbour_features,
    GRAPH_FEATURE_COLUMNS,
)
from wlcg_fault_lens.evaluation.splitting import (
    split_temporal_dataset,
)
from wlcg_fault_lens.models.baseline import (
    select_features,
    select_threshold,
)

OUTPUT_DIR = Path(
    "reports/graph_feature_comparison/multi_seed"
)

SEEDS = [42, 43, 44, 45, 46]

TARGETS = [
    "will_degrade_15m",
    "will_degrade_30m",
    "will_degrade_60m",
]

MAX_HORIZON_STEPS = 12

CASCADE_CONFIG = {
    "days": 7,
    "cascades_per_day": 10,
    "propagation_probability": 0.2,
    "max_hops": 3,
    "propagation_delay_steps": 1,
    "fault_duration_steps": 3,
}

def make_model(
    y_train: pd.Series,
    seed: int,
) -> XGBClassifier:

    positive_count = int(y_train.sum())
    negative_count = len(y_train) - positive_count

    if positive_count == 0:
        raise ValueError(
            "Training split contains no positive labels."
        )

    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        scale_pos_weight=negative_count / positive_count,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=4,
        random_state=seed,
    )

def validate_splits(
    baseline_splits: dict,
    graph_splits: dict,
) -> None:

    identity_columns = ["timestamp", "link_id"]

    for split_name in ("train", "validation", "test"):

        baseline_ids = (
            baseline_splits[split_name][identity_columns]
            .reset_index(drop=True)
        )

        graph_ids = (
            graph_splits[split_name][identity_columns]
            .reset_index(drop=True)
        )

        if not baseline_ids.equals(graph_ids):
            raise RuntimeError(
                f"Different observations in {split_name} split."
            )

def evaluate_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    target: str,
    dataset_name: str,
    model_name: str,
    seed: int,
) -> dict:

    y_train = train[target].astype(int)
    y_validation = validation[target].astype(int)
    y_test = test[target].astype(int)

    for split_name, labels in (
        ("training", y_train),
        ("validation", y_validation),
        ("test", y_test),
    ):
        if labels.nunique() != 2:
            raise ValueError(
                f"{dataset_name}, seed {seed}, {target}: "
                f"{split_name} split has only one label class."
            )

    model = make_model(y_train, seed)

    model.fit(
        train[feature_columns],
        y_train,
    )

    validation_probabilities = model.predict_proba(
        validation[feature_columns]
    )[:, 1]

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

    return {
        "seed": seed,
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

def generate_dataset(
    dataset_name: str,
    seed: int,
) -> pd.DataFrame:

    print(
        f"\nGenerating {dataset_name} data "
        f"for seed {seed}..."
    )

    if dataset_name == "independent":
        return generate_synthetic_telemetry(
            days=7,
            seed=seed,
        )

    if dataset_name == "cascade_70c":
        return generate_cascade_telemetry(
            seed=seed,
            **CASCADE_CONFIG,
        )

    raise ValueError(f"Unknown dataset: {dataset_name}")

def build_and_split(
    raw: pd.DataFrame,
) -> tuple[dict, dict, list[str], list[str]]:

    baseline_features = build_features(raw)

    graph_features = add_graph_neighbour_features(
        baseline_features
    )

    baseline_splits = split_temporal_dataset(
        baseline_features,
        max_horizon_steps=MAX_HORIZON_STEPS,
    )

    graph_splits = split_temporal_dataset(
        graph_features,
        max_horizon_steps=MAX_HORIZON_STEPS,
    )

    validate_splits(
        baseline_splits,
        graph_splits,
    )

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

    return (
        baseline_splits,
        graph_splits,
        baseline_columns,
        graph_columns,
    )

def save_results(
    results: list[dict],
) -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "per_seed_metrics.csv",
        index=False,
    )

    # Calculate paired graph-minus-baseline PR-AUC.
    paired = results_df.pivot(
        index=["seed", "dataset", "target"],
        columns="model",
        values="pr_auc",
    ).reset_index()

    paired["pr_auc_delta"] = (
        paired["telemetry_plus_graph"]
        - paired["telemetry_only"]
    )

    paired.to_csv(
        OUTPUT_DIR / "paired_pr_auc_deltas.csv",
        index=False,
    )

    paired_summary = (
        paired.groupby(["dataset", "target"])
        .agg(
            mean_pr_auc_delta=("pr_auc_delta", "mean"),
            std_pr_auc_delta=("pr_auc_delta", "std"),
            positive_seed_count=(
                "pr_auc_delta",
                lambda values: int((values > 0).sum()),
            ),
            negative_seed_count=(
                "pr_auc_delta",
                lambda values: int((values < 0).sum()),
            ),
            zero_delta_seed_count=(
                "pr_auc_delta",
                lambda values: int((values == 0).sum()),
            ),
            seed_count=("pr_auc_delta", "count"),
        )
        .reset_index()
    )

    paired_summary.to_csv(
        OUTPUT_DIR / "paired_pr_auc_summary.csv",
        index=False,
    )

    metric_summary = (
        results_df.groupby(
            ["dataset", "target", "model"]
        )
        .agg(
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
            seed_count=("seed", "count"),
        )
        .reset_index()
    )

    metric_summary.to_csv(
        OUTPUT_DIR / "metric_summary.csv",
        index=False,
    )

def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for dataset_name in (
        "independent",
        "cascade_70c",
    ):

        for seed in SEEDS:

            print("\n" + "=" * 75)
            print(f"DATASET: {dataset_name} | SEED: {seed}")
            print("=" * 75)

            raw = generate_dataset(
                dataset_name,
                seed,
            )

            (
                baseline_splits,
                graph_splits,
                baseline_columns,
                graph_columns,
            ) = build_and_split(raw)

            print(
                "Rows:",
                f"{len(raw):,}",
                "| Links:",
                raw["link_id"].nunique(),
                "| Timestamps:",
                raw["timestamp"].nunique(),
            )

            print(
                "Features:",
                len(baseline_columns),
                "baseline /",
                len(graph_columns),
                "graph-enhanced",
            )

            for target in TARGETS:

                for model_name, columns, splits in (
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
                ):

                    result = evaluate_model(
                        train=splits["train"],
                        validation=splits["validation"],
                        test=splits["test"],
                        feature_columns=columns,
                        target=target,
                        dataset_name=dataset_name,
                        model_name=model_name,
                        seed=seed,
                    )

                    results.append(result)

                    print(
                        f"{target} | {model_name} | "
                        f"PR-AUC={result['pr_auc']:.4f} | "
                        f"F1={result['f1']:.4f}"
                    )

            # Save after every seed so completed work survives interruption.
            save_results(results)

            del raw
            del baseline_splits
            del graph_splits
            gc.collect()

    print("\n" + "=" * 75)
    print("MULTI-SEED EXPERIMENT COMPLETE")
    print("=" * 75)

    summary = pd.read_csv(
        OUTPUT_DIR / "paired_pr_auc_summary.csv"
    )

    print("\nPAIRED PR-AUC SUMMARY")
    print(summary.to_string(index=False))

    metadata = {
        "seeds": SEEDS,
        "datasets": [
            "independent",
            "cascade_70c",
        ],
        "targets": TARGETS,
        "max_horizon_steps": MAX_HORIZON_STEPS,
        "cascade_config": CASCADE_CONFIG,
        "model_config": {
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
        },
        "graph_features": GRAPH_FEATURE_COLUMNS,
        "method": (
            "Paired evaluation: each feature-set comparison uses "
            "the same generated dataset, temporal partitions, "
            "and seed-specific XGBoost random state."
        ),
        "data_note": (
            "All data are synthetic and are generated in memory. "
            "No existing Parquet datasets are overwritten."
        ),
    }

    with (
        OUTPUT_DIR / "experiment_metadata.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\nOutput directory:", OUTPUT_DIR)

if __name__ == "__main__":
    main()