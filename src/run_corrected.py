"""Run the corrected pipeline independently."""
from __future__ import annotations

import pandas as pd

from common import (
    RANDOM_SEEDS,
    TABLES_DIR,
    add_result,
    best_threshold,
    compute_metrics,
    ensure_dirs,
    load_data,
    make_corrected_pipeline,
    mask_pagevalues,
    split_data,
    summarize_results,
)


def run() -> pd.DataFrame:
    ensure_dirs()
    X, y, _ = load_data()
    rows = []

    for seed in RANDOM_SEEDS:
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed)
        model = make_corrected_pipeline(seed)
        model.fit(X_train, y_train)

        p_val = model.predict_proba(X_val)[:, 1]
        threshold_f2, _ = best_threshold(y_val, p_val, beta=2.0)

        p_test = model.predict_proba(X_test)[:, 1]
        add_result(rows, compute_metrics(y_test, p_test, 0.5), seed=seed, pipeline="corrected_rf_no_pagevalues_weighted", scenario="normal_default", threshold=0.5)
        add_result(rows, compute_metrics(y_test, p_test, threshold_f2), seed=seed, pipeline="corrected_rf_no_pagevalues_weighted", scenario="normal_f2_threshold", threshold=threshold_f2)

        # The corrected preprocessor does not use PageValues, so masking it should not affect predictions.
        X_masked = mask_pagevalues(X_test, value=0.0)
        p_masked = model.predict_proba(X_masked)[:, 1]
        add_result(rows, compute_metrics(y_test, p_masked, threshold_f2), seed=seed, pipeline="corrected_rf_no_pagevalues_weighted", scenario="pagevalues_masked_f2_threshold", threshold=threshold_f2)

    results = pd.DataFrame(rows)
    results.to_csv(TABLES_DIR / "corrected_results_by_seed.csv", index=False)
    summarize_results(results, ["pipeline", "scenario"]).to_csv(TABLES_DIR / "corrected_summary.csv", index=False)
    return results


if __name__ == "__main__":
    df = run()
    print(df.head())
    print(f"Wrote {len(df)} rows to reports/tables/corrected_results_by_seed.csv")
