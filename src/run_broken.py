"""Run the broken/reference pipeline independently."""
from __future__ import annotations

import pandas as pd

from common import (
    RANDOM_SEEDS,
    TABLES_DIR,
    add_result,
    best_threshold,
    compute_metrics,
    ensure_dirs,
    grouped_gini_importance,
    load_data,
    make_broken_pipeline,
    mask_pagevalues,
    permute_feature,
    split_data,
    summarize_results,
)


def run() -> pd.DataFrame:
    ensure_dirs()
    X, y, _ = load_data()
    rows = []
    last_model = None

    for seed in RANDOM_SEEDS:
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed)
        model = make_broken_pipeline(seed)
        model.fit(X_train, y_train)
        last_model = model

        p_val = model.predict_proba(X_val)[:, 1]
        threshold_f2, _ = best_threshold(y_val, p_val, beta=2.0)

        p_test = model.predict_proba(X_test)[:, 1]
        add_result(rows, compute_metrics(y_test, p_test, 0.5), seed=seed, pipeline="broken_rf_all_features", scenario="normal_default", threshold=0.5)
        add_result(rows, compute_metrics(y_test, p_test, threshold_f2), seed=seed, pipeline="broken_rf_all_features", scenario="normal_f2_threshold", threshold=threshold_f2)

        X_masked = mask_pagevalues(X_test, value=0.0)
        p_masked = model.predict_proba(X_masked)[:, 1]
        add_result(rows, compute_metrics(y_test, p_masked, 0.5), seed=seed, pipeline="broken_rf_all_features", scenario="pagevalues_masked_default", threshold=0.5)
        add_result(rows, compute_metrics(y_test, p_masked, threshold_f2), seed=seed, pipeline="broken_rf_all_features", scenario="pagevalues_masked_f2_threshold", threshold=threshold_f2)

        for feature in ["PageValues", "Weekend", "Month", "ExitRates"]:
            X_perm = permute_feature(X_test, feature=feature, seed=seed)
            p_perm = model.predict_proba(X_perm)[:, 1]
            add_result(rows, compute_metrics(y_test, p_perm, 0.5), seed=seed, pipeline="broken_rf_all_features", scenario=f"permute_{feature}", threshold=0.5)

    results = pd.DataFrame(rows)
    results.to_csv(TABLES_DIR / "broken_results_by_seed.csv", index=False)
    summarize_results(results, ["pipeline", "scenario"]).to_csv(TABLES_DIR / "broken_summary.csv", index=False)
    if last_model is not None:
        grouped_gini_importance(last_model).to_csv(TABLES_DIR / "broken_grouped_gini_importance_seed4.csv", index=False)
    return results


if __name__ == "__main__":
    df = run()
    print(df.head())
    print(f"Wrote {len(df)} rows to reports/tables/broken_results_by_seed.csv")
