
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score

from wlcg_fault_lens.models.baseline import (
    load_datasets,
    select_features,
    select_threshold,
    evaluate_model,
)


TARGETS = [
    "will_degrade_15m",
    "will_degrade_30m",
    "will_degrade_60m",
]

OUTPUT_PATH = Path("data/processed/ablation_results.csv")


def main():
    datasets = load_datasets()

    train = datasets["train"]
    validation = datasets["validation"]
    test = datasets["test"]

    all_features = select_features(train)

    # Keep only lagged rolling means and standard deviations.
    # Exclude current measurements and change features.
    historical_features = [
        column
        for column in all_features
        if "_mean_" in column or column.endswith("_std_60m")
    ]

    print("FEATURE ABLATION EXPERIMENT")
    print("---------------------------")
    print(f"Full feature count: {len(all_features)}")
    print(f"Historical-only feature count: {len(historical_features)}")
    print("\nHistorical features:")
    print(historical_features)

    results = []

    for target in TARGETS:
        print("\n" + "=" * 55)
        print(f"TARGET: {target}")
        print("=" * 55)

        X_train = train[historical_features]
        y_train = train[target].astype(int)

        X_validation = validation[historical_features]
        y_validation = validation[target].astype(int)

        X_test = test[historical_features]
        y_test = test[target].astype(int)

        scale_pos_weight = (
            (len(y_train) - y_train.sum()) / y_train.sum()
        )

        model = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=4,
            random_state=42,
        )

        print("Training historical-only model...")
        model.fit(X_train, y_train)

        validation_probabilities = model.predict_proba(
            X_validation
        )[:, 1]

        threshold = select_threshold(
            y_validation,
            validation_probabilities,
        )

        test_probabilities = model.predict_proba(
            X_test
        )[:, 1]

        metrics = evaluate_model(
            y_test,
            test_probabilities,
            threshold,
        )

        result = {
            "target": target,
            "feature_set": "historical_only",
            "feature_count": len(historical_features),
            "threshold": threshold,
            **metrics,
        }

        results.append(result)

        print(f"PR-AUC: {metrics['pr_auc']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1: {metrics['f1']:.4f}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nABLATION COMPLETE")
    print(results_df.to_string(index=False))
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
