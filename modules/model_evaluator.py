"""model_evaluator.py - optionally trains the recommended models and compares real performance."""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from modules.recommendation_engine import pretty

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:  # noqa: BLE001
    HAS_XGB = False

MAX_ROWS = 5000


def _estimator(algo, problem):
    clf = problem == "classification"
    table = {
        "linear_regression": lambda: LinearRegression(),
        "logistic_regression": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
        "decision_tree": lambda: DecisionTreeClassifier(random_state=0) if clf else DecisionTreeRegressor(random_state=0),
        "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1) if clf
        else RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1),
        "knn": lambda: KNeighborsClassifier() if clf else KNeighborsRegressor(),
        "svm": lambda: SVC() if clf else SVR(),
        "naive_bayes": lambda: GaussianNB(),
    }
    if HAS_XGB:
        table["xgboost"] = lambda: XGBClassifier(eval_metric="logloss", verbosity=0) if clf else XGBRegressor(verbosity=0)
    return table[algo]() if algo in table else None


def _preprocessor(X):
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    parts = []
    if num:
        parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("sc", StandardScaler())]), num))
    if cat:
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    return ColumnTransformer(parts)


def evaluate_supervised(df, info, algorithms, cv=5):
    problem, target = info["problem_type"], info["target"]
    data = df.dropna(subset=[target]).drop(columns=info["id_columns"], errors="ignore")
    note = ""
    if len(data) > MAX_ROWS:
        data = data.sample(MAX_ROWS, random_state=0)
        note = f"Evaluated on a random sample of {MAX_ROWS} rows for speed."
    X = data.drop(columns=[target])
    y = data[target]
    if problem == "classification":
        y = LabelEncoder().fit_transform(y.astype(str))
        scoring = {"accuracy": "accuracy", "f1_weighted": "f1_weighted"}
        folds = min(cv, int(np.bincount(y).min()))
        if folds < 2:
            raise ValueError("Each class needs at least 2 rows for cross-validation.")
    else:
        scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error"}
        folds = cv

    rows = []
    for algo in algorithms:
        est = _estimator(algo, problem)
        if est is None:
            rows.append({"Algorithm": pretty(algo), "Status": "skipped (xgboost not installed)"})
            continue
        try:
            pipe = Pipeline([("prep", _preprocessor(X)), ("model", est)])
            t0 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cvres = cross_validate(pipe, X, y, cv=folds, scoring=scoring)
            row = {"Algorithm": pretty(algo), "Status": "ok"}
            for m in scoring:
                v = cvres[f"test_{m}"].mean()
                row[{"accuracy": "Accuracy", "f1_weighted": "F1 (weighted)",
                     "r2": "R2", "rmse": "RMSE"}[m]] = round(abs(v) if m == "rmse" else v, 4)
            row["Time (s)"] = round(time.time() - t0, 2)
            rows.append(row)
        except Exception as exc:  # noqa: BLE001
            rows.append({"Algorithm": pretty(algo), "Status": f"failed: {exc}"[:80]})
    out = pd.DataFrame(rows)
    sort_col = "F1 (weighted)" if problem == "classification" else "R2"
    if sort_col in out:
        out = out.sort_values(sort_col, ascending=False, na_position="last").reset_index(drop=True)
    return out, note


def evaluate_clustering(df, info, k_range=range(2, 9)):
    X = df[info["numeric_columns"]].copy()
    if X.shape[1] == 0:
        raise ValueError("K-Means needs at least one numeric column.")
    X = X.sample(min(len(X), 3000), random_state=0)
    Xs = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    rows = []
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Xs)
        rows.append({"k": k, "Silhouette": round(silhouette_score(Xs, labels), 4)})
    return pd.DataFrame(rows)
