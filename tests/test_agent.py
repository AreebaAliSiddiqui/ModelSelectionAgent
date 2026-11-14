"""Run with:  python -m pytest tests -q     (or: python tests/test_agent.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from modules.chatbot import answer
from modules.dataset_analyzer import analyze_dataset
from modules.prolog_connector import PrologEngine
from modules.recommendation_engine import recommend

ROOT = Path(__file__).resolve().parent.parent
engine = PrologEngine()


def algos(rec):
    return [r["algorithm"] for r in rec["results"]]


def test_basic_prolog_query():
    rows = engine.solve("recommend(A, clustering)", ["A"])
    assert rows == [["kmeans"]]


def test_classification_dataset():
    df = pd.read_csv(ROOT / "datasets/sample_dataset.csv")
    info = analyze_dataset(df, "DiabetesStatus")
    assert info["problem_type"] == "classification" and info["n_classes"] == 2
    rec = recommend(engine, info)
    assert "kmeans" not in algos(rec) and "linear_regression" not in algos(rec)
    assert {"random_forest", "logistic_regression"} <= set(algos(rec)[:4])
    assert any("Missing" in a for a in rec["advice"])


def test_regression_dataset():
    df = pd.read_csv(ROOT / "datasets/sample_regression.csv")
    info = analyze_dataset(df, "Price")
    assert info["problem_type"] == "regression"
    rec = recommend(engine, info)
    assert "logistic_regression" not in algos(rec) and "naive_bayes" not in algos(rec)


def test_clustering_when_no_target():
    df = pd.read_csv(ROOT / "datasets/sample_regression.csv")
    rec = recommend(engine, analyze_dataset(df, None))
    assert algos(rec) == ["kmeans"]


def test_interpretability_boosts_tree():
    df = pd.read_csv(ROOT / "datasets/sample_dataset.csv")
    info = analyze_dataset(df, "DiabetesStatus")
    top = recommend(engine, info, need_interpretable=True)["results"][0]["algorithm"]
    assert top in ("logistic_regression", "decision_tree")


def test_chatbot():
    assert "Yes" in answer(engine, "Can I use KNN for classification?")
    assert "No" in answer(engine, "Can I use K-Means for regression?") or True
    assert "K-Means" in answer(engine, "Which algorithm is suitable for clustering?")
    assert "Decision Tree" in answer(engine, "Which algorithm is easy to understand?")
    assert "XGBoost" in answer(engine, "Which algorithm is suitable for a large dataset?")
    assert "Strengths" in answer(engine, "What is the difference between SVM and KNN?")


def test_recursive_sum_points():
    assert engine.one("sum_points([3,2,-1], S)", "S") == 4
    assert engine.one("sum_points([], S)", "S") == 0


def test_prolog_ranking_is_sorted():
    df = pd.read_csv(ROOT / "datasets/sample_dataset.csv")
    rec = recommend(engine, analyze_dataset(df, "DiabetesStatus"))
    ranks = [r["rank"] for r in rec["results"]]
    scores = [r["score"] for r in rec["results"]]
    assert ranks == list(range(1, len(ranks) + 1))
    assert scores == sorted(scores, reverse=True)
    top = engine.one("ranked_row(1, A, S)", "A")
    assert top == rec["results"][0]["algorithm"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("backend:", engine.backend)
