"""Bonus failure mode: artificially vary imbalance and track rare-class recall.

This script is intentionally lighter than the main experiment because it is a
secondary analysis. It still uses fixed seeds and the same preprocessing logic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from common import (
    TABLES_DIR,
    add_result,
    best_threshold,
    compute_metrics,
    ensure_dirs,
    load_data,
    make_preprocessor,
    split_data,
    summarize_results,
)

BONUS_SEEDS = [0, 1, 2]
BONUS_TREES = 60


def make_bonus_unweighted(seed: int) -> Pipeline:
    clf = RandomForestClassifier(
        n_estimators=BONUS_TREES,
        max_depth=None,
        min_samples_leaf=1,
        class_weight=None,
        n_jobs=1,
        random_state=seed,
    )
    return Pipeline([("pre", make_preprocessor(use_pagevalues=True)), ("clf", clf)])


def make_bonus_weighted_stable(seed: int) -> Pipeline:
    clf = RandomForestClassifier(
        n_estimators=BONUS_TREES,
        max_depth=10,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=seed,
    )
    return Pipeline([("pre", make_preprocessor(use_pagevalues=False)), ("clf", clf)])


def downsample_positive_rate(X_train: pd.DataFrame, y_train: pd.Series, target_positive_rate: float, seed: int):
    rng = np.random.default_rng(seed)
    pos_idx = np.array(y_train[y_train == 1].index)
    neg_idx = np.array(y_train[y_train == 0].index)
    n_neg = len(neg_idx)
    n_pos_needed = int(round((target_positive_rate / (1 - target_positive_rate)) * n_neg))
    n_pos_needed = min(n_pos_needed, len(pos_idx))
    sampled_pos = rng.choice(pos_idx, size=n_pos_needed, replace=False)
    keep_idx = np.concatenate([neg_idx, sampled_pos])
    rng.shuffle(keep_idx)
    return X_train.loc[keep_idx], y_train.loc[keep_idx]


def run() -> pd.DataFrame:
    ensure_dirs()
    X, y, _ = load_data()
    rows = []
    target_rates = [0.15, 0.10, 0.05, 0.02]

    for seed in BONUS_SEEDS:
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed)
        for rate in target_rates:
            X_sub, y_sub = downsample_positive_rate(X_train, y_train, rate, seed)
            actual_rate = float(y_sub.mean())
            for model_name, builder in [
                ("unweighted_rf_default", make_bonus_unweighted),
                ("weighted_stable_rf_f2_threshold", make_bonus_weighted_stable),
            ]:
                model = builder(seed)
                model.fit(X_sub, y_sub)
                p_val = model.predict_proba(X_val)[:, 1]
                threshold = 0.5 if model_name == "unweighted_rf_default" else best_threshold(y_val, p_val, beta=2.0)[0]
                p_test = model.predict_proba(X_test)[:, 1]
                m = compute_metrics(y_test, p_test, threshold)
                m["target_train_positive_rate"] = rate
                m["actual_train_positive_rate"] = actual_rate
                add_result(rows, m, seed=seed, pipeline=model_name, scenario="imbalance_stress_test", threshold=threshold)

    results = pd.DataFrame(rows)
    results.to_csv(TABLES_DIR / "bonus_imbalance_results_by_seed.csv", index=False)
    summarize_results(results, ["pipeline", "target_train_positive_rate"]).to_csv(TABLES_DIR / "bonus_imbalance_summary.csv", index=False)
    return results


if __name__ == "__main__":
    df = run()
    print(df.head())
    print(f"Wrote {len(df)} rows to reports/tables/bonus_imbalance_results_by_seed.csv")
