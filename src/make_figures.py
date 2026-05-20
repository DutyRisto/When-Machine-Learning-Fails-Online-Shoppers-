"""Create report figures from the generated CSV tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA_PATH, FIGURES_DIR, TABLES_DIR, ensure_dirs


def _selected_summary() -> pd.DataFrame:
    broken = pd.read_csv(TABLES_DIR / "broken_results_by_seed.csv")
    corrected = pd.read_csv(TABLES_DIR / "corrected_results_by_seed.csv")
    return pd.concat([broken, corrected], ignore_index=True)


def make_dataset_figures() -> None:
    df = pd.read_csv(DATA_PATH)
    # Class balance
    counts = df["Revenue"].value_counts().sort_index()
    labels = ["No purchase", "Purchase"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar(labels, counts.values)
    ax.set_title("Class distribution of Revenue")
    ax.set_ylabel("Number of sessions")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 80, f"{v:,}\n({v / len(df):.1%})", ha="center")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig01_class_distribution.png", dpi=220)
    plt.close(fig)

    # PageValues distribution by class (log scale for readability)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    no_purchase = df.loc[~df["Revenue"], "PageValues"]
    purchase = df.loc[df["Revenue"], "PageValues"]
    ax.boxplot([no_purchase, purchase], labels=labels, showfliers=False)
    ax.set_title("PageValues is much larger in purchase sessions")
    ax.set_ylabel("PageValues (outliers hidden)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig02_pagevalues_by_class.png", dpi=220)
    plt.close(fig)

    month_rates = df.groupby("Month")["Revenue"].mean().reindex(["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(month_rates.index, month_rates.values)
    ax.set_title("Purchase rate varies by month")
    ax.set_ylabel("Purchase rate")
    ax.set_ylim(0, max(month_rates.values) * 1.25)
    for i, v in enumerate(month_rates.values):
        ax.text(i, v + 0.006, f"{v:.1%}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig03_purchase_rate_by_month.png", dpi=220)
    plt.close(fig)


def make_main_comparison_figures() -> None:
    df = _selected_summary()
    scenarios = [
        ("broken_rf_all_features", "normal_default", "Broken\nnormal"),
        ("broken_rf_all_features", "pagevalues_masked_default", "Broken\nPageValues=0"),
        ("broken_rf_all_features", "permute_PageValues", "Broken\npermute PageValues"),
        ("broken_rf_all_features", "permute_Weekend", "Broken\npermute Weekend"),
        ("corrected_rf_no_pagevalues_weighted", "normal_f2_threshold", "Corrected\nnormal"),
        ("corrected_rf_no_pagevalues_weighted", "pagevalues_masked_f2_threshold", "Corrected\nPageValues=0"),
    ]
    rows = []
    for pipeline, scenario, label in scenarios:
        g = df[(df["pipeline"] == pipeline) & (df["scenario"] == scenario)]
        rows.append({
            "label": label,
            "recall_mean": g["recall"].mean(),
            "recall_std": g["recall"].std(ddof=1),
            "f2_mean": g["f2"].mean(),
            "f2_std": g["f2"].std(ddof=1),
            "pr_auc_mean": g["pr_auc"].mean(),
            "pr_auc_std": g["pr_auc"].std(ddof=1),
            "accuracy_mean": g["accuracy"].mean(),
            "accuracy_std": g["accuracy"].std(ddof=1),
        })
    comp = pd.DataFrame(rows)
    comp.to_csv(TABLES_DIR / "main_comparison_for_report.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    x = np.arange(len(comp))
    ax.bar(x, comp["recall_mean"], yerr=comp["recall_std"], capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(comp["label"], rotation=25, ha="right")
    ax.set_ylabel("Recall on purchase class")
    ax.set_title("Shortcut failure: purchase recall collapses when PageValues breaks")
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig04_recall_shortcut_failure.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    width = 0.25
    x = np.arange(4)
    labels = ["Broken normal", "Broken PageValues=0", "Corrected normal", "Corrected PageValues=0"]
    selected = [
        df[(df["pipeline"] == "broken_rf_all_features") & (df["scenario"] == "normal_default")],
        df[(df["pipeline"] == "broken_rf_all_features") & (df["scenario"] == "pagevalues_masked_default")],
        df[(df["pipeline"] == "corrected_rf_no_pagevalues_weighted") & (df["scenario"] == "normal_f2_threshold")],
        df[(df["pipeline"] == "corrected_rf_no_pagevalues_weighted") & (df["scenario"] == "pagevalues_masked_f2_threshold")],
    ]
    metrics = ["recall", "f2", "pr_auc"]
    for j, metric in enumerate(metrics):
        means = [g[metric].mean() for g in selected]
        stds = [g[metric].std(ddof=1) for g in selected]
        ax.bar(x + (j - 1) * width, means, width=width, yerr=stds, capsize=3, label=metric)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_title("Before/after correction under the same counterfactual deployment")
    ax.set_ylabel("Metric value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig05_before_after_metrics.png", dpi=220)
    plt.close(fig)

    # Confusion matrices averaged across seeds for the three most informative cases.
    for pipeline, scenario, name, title in [
        ("broken_rf_all_features", "normal_default", "fig06_cm_broken_normal.png", "Broken model - normal test"),
        ("broken_rf_all_features", "pagevalues_masked_default", "fig07_cm_broken_masked.png", "Broken model - PageValues masked"),
        ("corrected_rf_no_pagevalues_weighted", "pagevalues_masked_f2_threshold", "fig08_cm_corrected_masked.png", "Corrected model - PageValues masked"),
    ]:
        g = df[(df["pipeline"] == pipeline) & (df["scenario"] == scenario)]
        cm = np.array([[g["tn"].mean(), g["fp"].mean()], [g["fn"].mean(), g["tp"].mean()]])
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        im = ax.imshow(cm)
        ax.set_title(title)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred. no", "Pred. yes"])
        ax.set_yticklabels(["True no", "True yes"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / name, dpi=220)
        plt.close(fig)


def make_importance_figure() -> None:
    imp = pd.read_csv(TABLES_DIR / "broken_grouped_gini_importance_seed4.csv").head(10)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.barh(imp["feature"][::-1], imp["gini_importance"][::-1])
    ax.set_title("Top grouped Random Forest importances in the broken model")
    ax.set_xlabel("Grouped impurity importance")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig09_grouped_feature_importance.png", dpi=220)
    plt.close(fig)


def make_bonus_figure() -> None:
    bonus_path = TABLES_DIR / "bonus_imbalance_results_by_seed.csv"
    if not bonus_path.exists():
        return
    bonus = pd.read_csv(bonus_path)
    summary = bonus.groupby(["pipeline", "target_train_positive_rate"], as_index=False).agg(
        recall_mean=("recall", "mean"), recall_std=("recall", "std"), f2_mean=("f2", "mean"), f2_std=("f2", "std")
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for pipeline in summary["pipeline"].unique():
        g = summary[summary["pipeline"] == pipeline].sort_values("target_train_positive_rate")
        label = "Unweighted RF" if pipeline == "unweighted_rf_default" else "Weighted + stable RF"
        ax.errorbar(g["target_train_positive_rate"], g["recall_mean"], yerr=g["recall_std"], marker="o", capsize=3, label=label)
    ax.set_xlabel("Positive rate forced in training data")
    ax.set_ylabel("Purchase recall on unchanged test set")
    ax.set_title("Bonus: imbalance stress test")
    ax.set_ylim(0, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig10_bonus_imbalance_recall.png", dpi=220)
    plt.close(fig)


def make_all_figures() -> None:
    ensure_dirs()
    make_dataset_figures()
    make_main_comparison_figures()
    make_importance_figure()
    make_bonus_figure()


if __name__ == "__main__":
    make_all_figures()
    print(f"Figures written to {FIGURES_DIR}")
