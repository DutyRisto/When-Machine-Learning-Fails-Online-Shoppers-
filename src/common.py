"""Shared utilities for the mini-project: When ML Fails.

The code intentionally keeps the broken and corrected pipelines explicit rather
than hiding the modeling choices in a notebook. This makes the comparison easy
to reproduce and audit.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "online_shoppers_intention.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

RANDOM_SEEDS = [0, 1, 2, 3, 4]
N_TREES = 160
TEST_SIZE = 0.20
VAL_SIZE_WITHIN_TRAIN = 0.20

NUMERIC_ALL = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]
NUMERIC_STABLE = [c for c in NUMERIC_ALL if c != "PageValues"]
CATEGORICAL = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]
TARGET = "Revenue"


def ensure_dirs() -> None:
    for path in [FIGURES_DIR, TABLES_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def load_data(data_path: Path = DATA_PATH) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load the UCI Online Shoppers dataset and return X, y, full df.

    Integer-coded fields such as Browser or Region are categorical IDs, not
    ordinal numbers. They are converted to strings before one-hot encoding.
    """
    if not data_path.exists():
        raise FileNotFoundError(
            f"Missing dataset at {data_path}. The repository should include the CSV in data/raw/."
        )
    df = pd.read_csv(data_path)
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column {TARGET!r} in {data_path}")
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET]).copy()
    for col in ["OperatingSystems", "Browser", "Region", "TrafficType"]:
        X[col] = X[col].astype(str)
    X["Weekend"] = X["Weekend"].astype(str)
    return X, y, df


def split_data(X: pd.DataFrame, y: pd.Series, seed: int):
    """Return train/validation/test splits with stratification."""
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VAL_SIZE_WITHIN_TRAIN,
        stratify=y_train_full,
        random_state=seed,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_preprocessor(use_pagevalues: bool) -> ColumnTransformer:
    numeric_cols = NUMERIC_ALL if use_pagevalues else NUMERIC_STABLE
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ],
        remainder="drop",
    )


def make_broken_pipeline(seed: int) -> Pipeline:
    """Reference model: a strong in-distribution Random Forest that uses all features.

    It is deliberately allowed to use PageValues so that the shortcut can be
    diagnosed. No class weighting is used.
    """
    clf = RandomForestClassifier(
        n_estimators=N_TREES,
        max_depth=None,
        min_samples_leaf=1,
        class_weight=None,
        n_jobs=1,
        random_state=seed,
    )
    return Pipeline([("pre", make_preprocessor(use_pagevalues=True)), ("clf", clf)])


def make_corrected_pipeline(seed: int) -> Pipeline:
    """Corrected model: removes the unstable shortcut and uses cost-sensitive training."""
    clf = RandomForestClassifier(
        n_estimators=N_TREES,
        max_depth=10,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=seed,
    )
    return Pipeline([("pre", make_preprocessor(use_pagevalues=False)), ("clf", clf)])


def best_threshold(y_true: Iterable[int], proba: np.ndarray, beta: float = 2.0) -> Tuple[float, float]:
    """Choose a decision threshold on validation data by maximizing F-beta."""
    thresholds = np.linspace(0.02, 0.98, 197)
    scores = []
    for threshold in thresholds:
        pred = (proba >= threshold).astype(int)
        scores.append(fbeta_score(y_true, pred, beta=beta, zero_division=0))
    idx = int(np.argmax(scores))
    return float(thresholds[idx]), float(scores[idx])


def compute_metrics(y_true: Iterable[int], proba: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute metrics for an imbalanced binary classification problem."""
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def add_result(rows: List[Dict[str, float]], metrics: Dict[str, float], *, seed: int, pipeline: str, scenario: str, threshold: float) -> None:
    row = dict(metrics)
    row.update({"seed": seed, "pipeline": pipeline, "scenario": scenario, "threshold": threshold})
    rows.append(row)


def mask_pagevalues(X: pd.DataFrame, value: float = 0.0) -> pd.DataFrame:
    X_masked = X.copy()
    X_masked["PageValues"] = value
    return X_masked


def permute_feature(X: pd.DataFrame, feature: str, seed: int) -> pd.DataFrame:
    X_perm = X.copy()
    rng = np.random.default_rng(seed)
    values = X_perm[feature].to_numpy().copy()
    rng.shuffle(values)
    X_perm[feature] = values
    return X_perm


def summarize_results(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    metric_cols = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "f2", "roc_auc", "pr_auc", "brier", "threshold", "tn", "fp", "fn", "tp"]
    rows = []
    for keys, group in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        for col in metric_cols:
            row[f"{col}_mean"] = group[col].mean()
            row[f"{col}_std"] = group[col].std(ddof=1) if len(group) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def format_mean_std(mean: float, std: float, decimals: int = 3) -> str:
    return f"{mean:.{decimals}f} +/- {std:.{decimals}f}"


def grouped_gini_importance(model: Pipeline) -> pd.DataFrame:
    """Aggregate Random Forest impurity importances from one-hot columns to raw features."""
    pre = model.named_steps["pre"]
    clf = model.named_steps["clf"]
    transformed_names = pre.get_feature_names_out()
    importances = clf.feature_importances_

    raw_scores: Dict[str, float] = {feature: 0.0 for feature in NUMERIC_ALL + CATEGORICAL}
    for name, score in zip(transformed_names, importances):
        if name.startswith("num__"):
            raw = name.replace("num__", "", 1)
        elif name.startswith("cat__"):
            without_prefix = name.replace("cat__", "", 1)
            raw = next((col for col in CATEGORICAL if without_prefix.startswith(f"{col}_")), without_prefix)
        else:
            raw = name
        raw_scores[raw] = raw_scores.get(raw, 0.0) + float(score)
    return pd.DataFrame({"feature": list(raw_scores.keys()), "gini_importance": list(raw_scores.values())}).sort_values(
        "gini_importance", ascending=False
    )
