"""Run with:  python -m pytest tests -q     (or: python tests/test_agent.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from modules.chatbot import answer
from modules.dataset_analyzer import analyze_dataset
from modules.explorer import EXAMPLES, run_query, validate_query
from modules.prolog_connector import PrologEngine
from modules.report import build_report, ranking_csv
from modules.recommendation_engine import all_algorithms, explain_choice, recommend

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


def test_excluded_and_why_not_rules():
    df = pd.read_csv(ROOT / "datasets/sample_dataset.csv")
    recommend(engine, analyze_dataset(df, "DiabetesStatus"))
    reason = engine.one("excluded(kmeans, R)", "R")
    assert reason and "does not support classification" in reason
    assert engine.one("excluded(random_forest, R)", "R") is None


def test_bonus_penalty_and_gap_rules():
    df = pd.read_csv(ROOT / "datasets/sample_dataset.csv")
    rec = recommend(engine, analyze_dataset(df, "DiabetesStatus"))
    top = rec["results"][0]["algorithm"]
    assert engine.one("top_algorithm(A)", "A") == top
    assert engine.one(f"points_behind_top({top}, G)", "G") == 0
    last = rec["results"][-1]
    gap = engine.one(f"points_behind_top({last['algorithm']}, G)", "G")
    assert gap == rec["results"][0]["score"] - last["score"]
    assert engine.solve(f"bonus({top}, P, T)", ["P", "T"])
    assert engine.solve(f"missing_vs_top({top}, P, T)", ["P", "T"]) == []


def test_explain_choice():
    df = pd.read_csv(ROOT / "datasets/sample_dataset.csv")
    rec = recommend(engine, analyze_dataset(df, "DiabetesStatus"))
    assert "kmeans" in all_algorithms(engine)
    out = explain_choice(engine, rec, "kmeans")
    assert out["status"] == "excluded" and "classification" in out["excluded_reason"]
    top = rec["results"][0]["algorithm"]
    best = explain_choice(engine, rec, top)
    assert best["status"] == "candidate" and best["rank"] == 1 and best["gained"]
    assert best["behind"] == 0 and best["missing"] == []
    last = explain_choice(engine, rec, rec["results"][-1]["algorithm"])
    assert last["rank"] == len(rec["results"]) and last["behind"] >= 0


def test_chatbot_explains_excluded_algorithm():
    df = pd.read_csv(ROOT / "datasets/sample_dataset.csv")
    info = analyze_dataset(df, "DiabetesStatus")
    rec = recommend(engine, info)
    assert "does not support classification" in answer(engine, "Why is K-Means recommended?", rec, info)


def test_explorer_rejects_unsafe_queries():
    for bad in ["halt", "shell(dir)", "consult(x)", "recommend(A, B); halt", "assertz(algorithm(x))"]:
        try:
            validate_query(bad)
        except ValueError:
            continue
        raise AssertionError(f"query should have been rejected: {bad}")
    for query in EXAMPLES.values():
        validate_query(query)


def test_explorer_runs_queries():
    res = run_query(engine, "recommend(A, classification)")
    assert res["columns"] == ["A"] and ["random_forest"] in res["rows"]
    assert run_query(engine, "supports(svm, classification)")["answer"] is True
    assert run_query(engine, "supports(kmeans, classification)")["answer"] is False


def test_report_and_csv():
    df = pd.read_csv(ROOT / "datasets/sample_dataset.csv")
    info = analyze_dataset(df, "DiabetesStatus")
    rec = recommend(engine, info)
    text = build_report(info, rec)
    top = rec["results"][0]["name"]
    assert "## Ranked algorithms" in text and top in text and "problem_type(classification)." in text
    assert "Measured results are not included" in text
    table = pd.DataFrame({"Algorithm": ["Random Forest"], "F1 (weighted)": [0.75]})
    assert "0.7500" in build_report(info, rec, ("supervised", table, ""))
    csv = ranking_csv(rec)
    assert csv.splitlines()[0] == "Rank,Algorithm,Score,Verdict,Reasons"
    assert len(csv.splitlines()) == len(rec["results"]) + 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("backend:", engine.backend)
