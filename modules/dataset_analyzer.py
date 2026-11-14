"""dataset_analyzer.py - extracts characteristics of a CSV dataset with Pandas/NumPy."""
import numpy as np
import pandas as pd

from modules.problem_detector import detect_problem_type

SMALL_LIMIT = 1_000      # rows below this  -> small
LARGE_LIMIT = 10_000     # rows from this   -> large
HIGH_DIM_LIMIT = 30      # features from this -> "high"


def load_csv(file_or_path) -> pd.DataFrame:
    return pd.read_csv(file_or_path)


def find_id_columns(df: pd.DataFrame):
    """Columns that look like row identifiers (unique integers / strings)."""
    ids = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        if n > 20 and s.nunique(dropna=True) == n and (
            pd.api.types.is_integer_dtype(s) or s.dtype == object
        ):
            ids.append(col)
    return ids


def size_category(n_rows: int) -> str:
    if n_rows < SMALL_LIMIT:
        return "small"
    if n_rows < LARGE_LIMIT:
        return "medium"
    return "large"


def _nonlinear_hint(df, target, feature_cols):
    """Regression-only heuristic: Spearman noticeably stronger than Pearson."""
    try:
        y = df[target]
        gaps = []
        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                pair = df[[col, target]].dropna()
                if len(pair) > 30 and pair[col].nunique() > 5:
                    p = abs(pair[col].corr(pair[target], method="pearson"))
                    s = abs(pair[col].corr(pair[target], method="spearman"))
                    gaps.append(s - p)
        if not gaps:
            return "unknown"
        return "yes" if max(gaps) > 0.15 else "no"
    except Exception:  # noqa: BLE001
        return "unknown"


def analyze_dataset(df: pd.DataFrame, target=None, problem_override="auto") -> dict:
    """Return a dict of dataset characteristics (the 'facts' for Prolog)."""
    n_rows, n_cols = df.shape
    id_cols = [c for c in find_id_columns(df) if c != target]
    feature_cols = [c for c in df.columns if c != target and c not in id_cols]

    numeric = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in feature_cols if c not in numeric]

    missing_by_col = df.isna().sum()
    missing_by_col = missing_by_col[missing_by_col > 0].sort_values(ascending=False)
    missing_pct = float(df.isna().sum().sum() / df.size * 100) if df.size else 0.0

    problem = detect_problem_type(df, target, problem_override)

    info = {
        "rows": n_rows,
        "columns": n_cols,
        "target": target,
        "id_columns": id_cols,
        "feature_columns": feature_cols,
        "n_features": len(feature_cols),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "missing_total": int(df.isna().sum().sum()),
        "missing_pct": round(missing_pct, 2),
        "missing_by_col": missing_by_col.to_dict(),
        "has_missing": bool(len(missing_by_col)),
        "duplicate_rows": int(df.duplicated().sum()),
        "problem_type": problem,
        "dataset_type": "tabular",
        "size": size_category(n_rows),
        "feature_level": "high" if len(feature_cols) >= HIGH_DIM_LIMIT else "normal",
        "n_classes": None,
        "class_distribution": None,
        "imbalanced": False,
        "nonlinear": "unknown",
    }

    if problem == "classification" and target is not None:
        counts = df[target].value_counts(dropna=True)
        info["n_classes"] = int(counts.size)
        info["class_distribution"] = counts.to_dict()
        if counts.size >= 2:
            info["imbalanced"] = bool(counts.min() / counts.max() < 0.25)
    elif problem == "regression" and target is not None:
        info["nonlinear"] = _nonlinear_hint(df, target, feature_cols)
        info["target_stats"] = df[target].describe().round(3).to_dict()

    return info


def to_prolog_facts(info: dict, need_interpretable=False, nonlinear_override="auto") -> dict:
    """Convert analysis results to the facts asserted into Prolog."""
    nonlinear = info["nonlinear"] if nonlinear_override == "auto" else nonlinear_override
    facts = {
        "problem_type": info["problem_type"],
        "dataset_type": info["dataset_type"],
        "dataset_size": info["size"],
        "has_missing_values": "yes" if info["has_missing"] else "no",
        "has_categorical": "yes" if info["categorical_columns"] else "no",
        "feature_level": info["feature_level"],
        "class_imbalance": "yes" if info["imbalanced"] else "no",
        "need_interpretable": "yes" if need_interpretable else "no",
    }
    if info["n_classes"]:
        facts["target_classes"] = info["n_classes"]
    if nonlinear in ("yes", "no"):
        facts["nonlinear"] = nonlinear
    return facts
