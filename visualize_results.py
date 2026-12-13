
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load final experiment results
data = pd.read_csv("results/final_summary.csv")

# Create output directory
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

models = data["Model"].tolist()
metrics = ["Precision", "Recall", "F1", "ROC-AUC"]

# Figure 1: Overall model comparison
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(models))
width = 0.19

for i, metric in enumerate(metrics):
    ax.bar(
        x + (i - 1.5) * width,
        data[f"{metric}_mean"],
        width,
        yerr=data[f"{metric}_std"],
        capsize=3,
        label=metric
    )

ax.set_xticks(x)
ax.set_xticklabels(models, rotation=15)
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.set_title("Overall Model Performance Comparison")
ax.legend(loc="lower right")

fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "overall_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# Figure 2 and 3: F1 and ROC-AUC comparison
for metric, filename in [
    ("F1", "f1_comparison.png"),
    ("ROC-AUC", "roc_auc_comparison.png")
]:
    sorted_data = data.sort_values(
        f"{metric}_mean",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        sorted_data["Model"],
        sorted_data[f"{metric}_mean"],
        yerr=sorted_data[f"{metric}_std"],
        capsize=5,
        color=sns.color_palette("Blues_r", len(models))
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=6
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} Comparison Across Models")
    ax.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

# Figure 4: Precision vs Recall
fig, ax = plt.subplots(figsize=(9, 6))

for _, row in data.iterrows():
    ax.errorbar(
        row["Recall_mean"],
        row["Precision_mean"],
        xerr=row["Recall_std"],
        yerr=row["Precision_std"],
        fmt="o",
        markersize=9,
        capsize=4,
        label=row["Model"]
    )

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Trade-off")
ax.set_xlim(0.65, 0.80)
ax.set_ylim(0.50, 0.90)
ax.legend(loc="lower left")

fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "precision_recall_tradeoff.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

print("\n=== VISUALIZATION COMPLETE ===")

for file in sorted(FIGURES_DIR.glob("*.png")):
    print(file)

print("\nAll figures saved successfully.")
