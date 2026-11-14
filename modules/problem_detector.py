"""problem_detector.py - decide classification / regression / clustering."""
import pandas as pd

CLASSIFICATION_MAX_UNIQUE = 10


def detect_problem_type(df: pd.DataFrame, target=None, override="auto") -> str:
    """
    - No target column            -> clustering
    - User override (not 'auto')  -> that choice
    - Text / boolean / category   -> classification
    - Numeric with few distinct values (<=10, or integer-valued with a very low
      unique ratio) -> classification
    - Otherwise numeric           -> regression
    """
    if target is None or target not in df.columns:
        return "clustering"
    if override in ("classification", "regression", "clustering"):
        return override

    s = df[target].dropna()
    if s.empty:
        return "classification"
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return "classification"

    n_unique = s.nunique()
    if n_unique <= CLASSIFICATION_MAX_UNIQUE:
        return "classification"
    is_integer_valued = (s % 1 == 0).all()
    if is_integer_valued and n_unique <= 20 and n_unique / len(s) < 0.05:
        return "classification"
    return "regression"
