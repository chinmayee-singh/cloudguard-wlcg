
from __future__ import annotations

import gc
import json
from pathlib import Path

import pandas as pd

from wlcg_fault_lens.evaluation import graph_feature_multiseed as experiment


OUTPUT_DIR = Path("reports/graph_feature_comparison/multi_seed")

EXISTING_SEEDS = [42, 43, 44, 45, 46]
NEW_SEEDS = list(range(47, 57))
ALL_SEEDS = EXISTING_SEEDS + NEW_SEEDS

DATASETS = ["independent", "cascade_70c"]
MODELS = ["telemetry_only", "telemetry_plus_graph"]


def load_and_validate_existing_results() -> list[dict]:
    """Load and validate the completed five-seed experiment."""

    results_path = OUTPUT_DIR / "per_seed_metrics.csv"

    if not results_path.exists():
        raise FileNotFoundError(
            f"Existing results not found: {results_path}"
        )

    existing = pd.read_csv(results_path)

    required_columns = {
        "seed",
        "dataset",
        "target",
        "model",
        "pr_auc",
    }

    missing = required_columns - set(existing.columns)

    if missing:
        raise ValueError(
            f"Existing results are missing columns: {sorted(missing)}"
        )

    existing["seed"] = existing["seed"].astype(int)

    if existing.duplicated(
        subset=["seed", "dataset", "target", "model"]
    ).any():
        raise ValueError(
            "Duplicate experiment records found in existing CSV."
        )

    actual_seeds = sorted(existing["seed"].unique().tolist())

    if actual_seeds != EXISTING_SEEDS:
        raise ValueError(
            "Expected existing seeds "
            f"{EXISTING_SEEDS}, but found {actual_seeds}. "
            "Stopping to protect existing results."
        )

    expected_records = (
        len(EXISTING_SEEDS)
        * len(DATASETS)
        * len(experiment.TARGETS)
        * len(MODELS)
    )

    if len(existing) != expected_records:
        raise ValueError(
            f"Expected {expected_records} existing records, "
            f"but found {len(existing)}. "
            "Stopping rather than extending incomplete results."
        )

    expected_keys = {
        (seed, dataset, target, model)
        for seed in EXISTING_SEEDS
        for dataset in DATASETS
        for target in experiment.TARGETS
        for model in MODELS
    }

    actual_keys = set(
        existing[
            ["seed", "dataset", "target", "model"]
        ].itertuples(index=False, name=None)
    )

    if actual_keys != expected_keys:
        raise ValueError(
            "Existing results do not contain every expected "
            "dataset/seed/target/model combination."
        )

    print("Existing five-seed results validated.")
    print(f"Existing records: {len(existing)}")
    print(f"Existing seeds: {actual_seeds}")

    return existing.to_dict(orient="records")


def save_combined_metadata() -> None:
    metadata_path = OUTPUT_DIR / "experiment_metadata.json"

    metadata = {
        "seeds": ALL_SEEDS,
        "existing_seeds": EXISTING_SEEDS,
        "new_seeds_added": NEW_SEEDS,
        "datasets": DATASETS,
        "targets": experiment.TARGETS,
        "max_horizon_steps": experiment.MAX_HORIZON_STEPS,
        "cascade_config": experiment.CASCADE_CONFIG,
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
        "graph_features": experiment.GRAPH_FEATURE_COLUMNS,
        "method": (
            "Paired evaluation: each feature-set comparison uses "
            "the same generated dataset, temporal partitions, "
            "and seed-specific XGBoost random state. "
            "Existing seeds 42-46 were preserved; seeds 47-56 "
            "were added in a separate extension run."
        ),
        "data_note": (
            "All data are synthetic and generated in memory. "
            "No existing Parquet datasets are overwritten."
        ),
    }

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Preserve all previously completed results.
    results = load_and_validate_existing_results()

    completed_pairs = {
        (int(row["seed"]), row["dataset"])
        for row in results
    }

    print("\n" + "=" * 75)
    print("EXTENDING GRAPH FEATURE EXPERIMENT")
    print("=" * 75)
    print("Existing seeds:", EXISTING_SEEDS)
    print("New seeds:", NEW_SEEDS)
    print("Total planned seeds:", len(ALL_SEEDS))

    for dataset_name in DATASETS:
        for seed in NEW_SEEDS:

            if (seed, dataset_name) in completed_pairs:
                print(
                    f"Skipping completed pair: "
                    f"{dataset_name}, seed {seed}"
                )
                continue

            print("\n" + "=" * 75)
            print(f"DATASET: {dataset_name} | SEED: {seed}")
            print("=" * 75)

            raw = experiment.generate_dataset(
                dataset_name,
                seed,
            )

            (
                baseline_splits,
                graph_splits,
                baseline_columns,
                graph_columns,
            ) = experiment.build_and_split(raw)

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

            pair_results = []

            for target in experiment.TARGETS:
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
                    result = experiment.evaluate_model(
                        train=splits["train"],
                        validation=splits["validation"],
                        test=splits["test"],
                        feature_columns=columns,
                        target=target,
                        dataset_name=dataset_name,
                        model_name=model_name,
                        seed=seed,
                    )

                    pair_results.append(result)

                    print(
                        f"{target} | {model_name} | "
                        f"PR-AUC={result['pr_auc']:.4f} | "
                        f"F1={result['f1']:.4f}"
                    )

            if len(pair_results) != (
                len(experiment.TARGETS) * len(MODELS)
            ):
                raise RuntimeError(
                    f"Incomplete result set for "
                    f"{dataset_name}, seed {seed}."
                )

            # Add only after the complete dataset-seed pair succeeds.
            results.extend(pair_results)

            # Save combined original + new results immediately.
            experiment.save_results(results)
            save_combined_metadata()

            completed_pairs.add((seed, dataset_name))

            print(
                f"\nSaved combined results. "
                f"Completed dataset-seed pairs: "
                f"{len(completed_pairs)} / "
                f"{len(DATASETS) * len(ALL_SEEDS)}"
            )

            del raw
            del baseline_splits
            del graph_splits
            gc.collect()

    # Final integrity checks.
    results_df = pd.read_csv(
        OUTPUT_DIR / "per_seed_metrics.csv"
    )

    actual_seeds = sorted(
        results_df["seed"].astype(int).unique().tolist()
    )

    expected_count = (
        len(ALL_SEEDS)
        * len(DATASETS)
        * len(experiment.TARGETS)
        * len(MODELS)
    )

    if actual_seeds != ALL_SEEDS:
        raise RuntimeError(
            f"Final seed mismatch: {actual_seeds}"
        )

    if len(results_df) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} records, "
            f"found {len(results_df)}."
        )

    if results_df.duplicated(
        subset=["seed", "dataset", "target", "model"]
    ).any():
        raise RuntimeError(
            "Duplicate records detected in final results."
        )

    print("\n" + "=" * 75)
    print("15-SEED EXPERIMENT COMPLETE")
    print("=" * 75)

    print("\nPAIRED PR-AUC SUMMARY")
    summary = pd.read_csv(
        OUTPUT_DIR / "paired_pr_auc_summary.csv"
    )
    print(summary.to_string(index=False))

    print("\nMETRIC SUMMARY")
    metrics = pd.read_csv(
        OUTPUT_DIR / "metric_summary.csv"
    )
    print(metrics.to_string(index=False))

    print("\nTotal records:", len(results_df))
    print("Seeds:", actual_seeds)
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
