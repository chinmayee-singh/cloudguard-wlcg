
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "docs" / "screenshots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Figure 1: Fault prediction performance
# --------------------------------------------------

def create_fault_prediction_figure():
    csv_path = ROOT / "data" / "processed" / "xgboost_baseline_metrics.csv"
    df = pd.read_csv(csv_path)

    horizon_labels = {
        "will_degrade_15m": "15 minutes",
        "will_degrade_30m": "30 minutes",
        "will_degrade_60m": "60 minutes",
    }

    df["horizon"] = df["target"].map(horizon_labels)
    df = df.dropna(subset=["horizon"])

    fig, ax = plt.subplots(figsize=(9, 5.5))

    x = range(len(df))
    width = 0.35

    ax.bar(
        [i - width / 2 for i in x],
        df["pr_auc"],
        width,
        label="PR-AUC",
    )

    ax.bar(
        [i + width / 2 for i in x],
        df["f1"],
        width,
        label="F1-score",
    )

    ax.set_xticks(list(x))
    ax.set_xticklabels(df["horizon"])
    ax.set_ylim(0, 1.08)

    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Evaluation score")
    ax.set_title("XGBoost Fault Prediction Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    output = OUTPUT_DIR / "10-fault-prediction-performance.png"
    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)

    print(f"Created: {output}")


# --------------------------------------------------
# Figure 2: Security multi-seed evaluation
# --------------------------------------------------

def create_security_figure():
    csv_path = (
        ROOT
        / "reports"
        / "security_detection"
        / "multiseed"
        / "security_multiseed_summary.csv"
    )

    # This CSV has three header rows, including duplicate
    # metric names for mean and standard deviation.
    raw = pd.read_csv(csv_path, header=None)

    metrics = [
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "false_positive_rate",
    ]

    columns = ["method", "contamination"]

    for metric in metrics:
        columns.extend([f"{metric}_mean", f"{metric}_std"])

    df = raw.iloc[3:].copy()
    df.columns = columns
    df = df.dropna(subset=["method", "contamination"])

    df["contamination"] = pd.to_numeric(
        df["contamination"], errors="coerce"
    )

    for column in columns[2:]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df[df["method"] == "Combined"].sort_values("contamination")

    if df.empty:
        raise ValueError("No Combined detector results found.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    x = df["contamination"]

    # Precision, recall and F1 with standard deviation.
    for metric, label in [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-score"),
    ]:
        axes[0].errorbar(
            x,
            df[f"{metric}_mean"],
            yerr=df[f"{metric}_std"],
            marker="o",
            capsize=3,
            label=label,
        )

    axes[0].set_title("Detection Performance")
    axes[0].set_xlabel("Contamination")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # False-positive rate with standard deviation.
    axes[1].errorbar(
        x,
        df["false_positive_rate_mean"],
        yerr=df["false_positive_rate_std"],
        marker="o",
        capsize=3,
        label="False-positive rate",
    )

    axes[1].set_title("False-positive Rate")
    axes[1].set_xlabel("Contamination")
    axes[1].set_ylabel("False-positive rate")
    axes[1].set_ylim(bottom=0)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(
        "Isolation Forest Security Detection: Five-Seed Evaluation",
        fontsize=13,
    )

    fig.tight_layout()

    output = OUTPUT_DIR / "11-security-multiseed-evaluation.png"
    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)

    print(f"Created: {output}")


# --------------------------------------------------
# Figure 3: Mitigation by service
# --------------------------------------------------

def create_mitigation_figure():
    csv_path = (
        ROOT
        / "reports"
        / "mitigation_evaluation"
        / "mitigation_summary.csv"
    )

    df = pd.read_csv(csv_path)

    df = df.sort_values(
        "mean_blast_radius_reduction_pct",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        df["service"],
        df["mean_blast_radius_reduction_pct"],
    )

    ax.set_xlabel("Mean blast-radius reduction (%)")
    ax.set_ylabel("Service")
    ax.set_title("Host Isolation: Blast-Radius Reduction by Service")
    ax.set_xlim(0, 105)
    ax.grid(axis="x", alpha=0.3)

    for index, value in enumerate(
        df["mean_blast_radius_reduction_pct"]
    ):
        ax.text(
            value + 0.5,
            index,
            f"{value:.2f}%",
            va="center",
            fontsize=8,
        )

    fig.tight_layout()

    output = OUTPUT_DIR / "12-mitigation-by-service.png"
    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)

    print(f"Created: {output}")


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":
    create_fault_prediction_figure()
    create_security_figure()
    create_mitigation_figure()

    print("\nAll research figures generated successfully.")
