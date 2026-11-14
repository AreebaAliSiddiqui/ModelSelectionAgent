"""recommendation_engine.py - asks Prolog for scores, reasons, advice and explanations."""
from modules.dataset_analyzer import to_prolog_facts

NAMES = {
    "linear_regression": "Linear Regression",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "K-Nearest Neighbors (KNN)",
    "svm": "Support Vector Machine (SVM)",
    "naive_bayes": "Naive Bayes",
    "xgboost": "XGBoost",
    "kmeans": "K-Means Clustering",
}


def pretty(algo: str) -> str:
    return NAMES.get(algo, algo.replace("_", " ").title())


def recommend(engine, info, need_interpretable=False, nonlinear_override="auto"):
    """Run the Prolog reasoning engine and return a structured recommendation."""
    facts = to_prolog_facts(info, need_interpretable, nonlinear_override)
    engine.set_facts(facts)

    # Prolog does the ranking (ranked_row/3); Python only formats the answer.
    rows = engine.solve("ranked_row(Rank, A, S)", ["Rank", "A", "S"])

    results = []
    for rank, algo, score in rows:
        reasons = engine.one(f"reasons({algo}, R)", "R") or []
        explanation = engine.one(f"explain({algo}, E)", "E") or ""
        label = "Recommended" if rank == 1 else ("Suitable" if rank <= 4 else "Possible")
        results.append({
            "rank": rank, "algorithm": algo, "name": pretty(algo),
            "score": score, "label": label,
            "reasons": reasons, "explanation": explanation,
        })

    advice = engine.one("all_advice(L)", "L") or []
    strategy = engine.one("strategy(S)", "S")
    return {"facts": facts, "results": results, "advice": advice, "strategy": strategy}


def summary_text(info, rec) -> str:
    """Human-readable agent answer."""
    top = rec["results"][:4]
    lines = [f"Your problem looks like **{info['problem_type']}**"]
    if info["target"]:
        lines[0] += f" (target: `{info['target']}`"
        if info["n_classes"]:
            lines[0] += f", {info['n_classes']} classes"
        lines[0] += ")."
    else:
        lines[0] += " because no target column was selected."
    lines.append("")
    lines.append("Recommended algorithms:")
    for r in top:
        main = r["reasons"][1] if len(r["reasons"]) > 1 else r["reasons"][0]
        lines.append(f"{r['rank']}. **{r['name']}** (score {r['score']}) - {main}")
    if rec["strategy"]:
        lines += ["", f"**Suggested strategy:** {rec['strategy']}"]
    lines += ["", "_Generated from dataset characteristics and Prolog knowledge rules. "
              "Scores measure rule matches, not proven accuracy - verify with experiments._"]
    return "\n".join(lines)
