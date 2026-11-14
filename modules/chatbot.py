"""chatbot.py - answers ML-algorithm questions by querying Prolog."""
import re
from modules.recommendation_engine import pretty

ALIASES = {
    "linear_regression": ["linear regression"],
    "logistic_regression": ["logistic regression", "logistic"],
    "decision_tree": ["decision tree", "decision trees"],
    "random_forest": ["random forest", "random forests", " rf "],
    "knn": ["knn", "k-nearest", "k nearest", "nearest neighbor", "nearest neighbour"],
    "svm": ["svm", "support vector"],
    "naive_bayes": ["naive bayes", "naïve bayes"],
    "xgboost": ["xgboost", "xg boost", "gradient boosting"],
    "kmeans": ["k-means", "kmeans", "k means"],
}

# (keywords, prolog property, heading) - checked in order, most specific first
TOPICS = [
    (["binary"], "binary_strong", "support binary classification"),
    (["multi-class", "multiclass", "multi class"], "multiclass_strong", "handle multi-class targets"),
    (["large", "big dataset", "big data", "millions", "scalab"], "scales_large", "scale to large datasets"),
    (["interpret", "easy to understand", "explainable", "explain the result", "simple to understand", "transparent"],
     "interpretable", "are easy to interpret"),
    (["missing"], "handles_missing", "handle missing values natively"),
    (["imbalanc"], "handles_imbalance", "cope with imbalanced classes (class weights)"),
    (["small dataset", "small data", "few rows", "little data"], "good_small", "work well on small datasets"),
    (["nonlinear", "non-linear", "non linear"], "handles_nonlinear", "capture non-linear relationships"),
    (["high dimension", "many features", "high-dimension"], "good_high_dim", "work with many features"),
    (["baseline", "starting point", "quick start"], "baseline", "make good fast baselines"),
    (["scaling", "normaliz", "standardiz"], "needs_scaling", "need feature scaling"),
    (["categorical"], "handles_categorical", "work well with categorical features"),
]
TYPES = {"clustering": ["cluster", "unsupervised", "unlabeled", "unlabelled"],
         "regression": ["regression", "predict a number", "continuous", "numeric target", "price"],
         "classification": ["classif", "category", "categorical target", "predict whether", "yes/no"]}

HELP = (
    "I can answer questions such as:\n"
    "- Which algorithm is suitable for classification / regression / clustering?\n"
    "- Which algorithm is suitable for a large dataset?\n"
    "- Which algorithm is easy to understand?\n"
    "- Which algorithm supports binary classification?\n"
    "- Can I use KNN for classification?\n"
    "- What is the difference between SVM and KNN?\n"
    "- Explain Random Forest / Why is Random Forest recommended?"
)


def _algos_in(text):
    padded = f" {text} "
    found = []
    for algo, names in ALIASES.items():
        pos = [padded.find(n) for n in names if padded.find(n) >= 0]
        if pos:
            found.append((min(pos), algo))
    return [a for _, a in sorted(found)]


def _names(lst):
    return ", ".join(pretty(a) for a in lst)


def _nice(tokens):
    return ", ".join(t.replace("_", " ") for t in tokens)


def answer(engine, question: str, rec=None, info=None) -> str:
    q = question.lower().strip()
    if not q:
        return HELP
    algos = _algos_in(q)

    # 1. Comparison
    if len(algos) >= 2 and any(k in q for k in ["differ", "compare", " vs", "versus", "better", "between"]):
        a, b = algos[:2]
        rows = engine.solve(f"pros({a},P1), cons({a},C1), pros({b},P2), cons({b},C2)",
                            ["P1", "C1", "P2", "C2"])
        p1, c1, p2, c2 = rows[0]
        ea = engine.one(f"explain({a},E)", "E")
        eb = engine.one(f"explain({b},E)", "E")
        return (f"**{pretty(a)}** - {ea}\n\n**{pretty(b)}** - {eb}\n\n"
                f"| | {pretty(a)} | {pretty(b)} |\n|---|---|---|\n"
                f"| Strengths | {_nice(p1)} | {_nice(p2)} |\n"
                f"| Weaknesses | {_nice(c1)} | {_nice(c2)} |")

    # 2. "Can I use X for <type>?"
    if algos and re.search(r"\b(can i|can we|is .* (suitable|good|ok)|does .* support|use)\b", q):
        for ptype, kws in TYPES.items():
            if any(k in q for k in kws):
                a = algos[0]
                if engine.holds(f"supports({a},{ptype})"):
                    return f"**Yes** - {pretty(a)} can be used for {ptype}. {engine.one(f'explain({a},E)', 'E')}"
                alt = engine.one(f"algorithms_for({ptype},L)", "L")
                return (f"**No** - {pretty(a)} does not support {ptype}. "
                        f"Try: {_names(alt)}.")

    # 3. "Why is X recommended?"
    if algos and "why" in q:
        a = algos[0]
        if rec:
            for r in rec["results"]:
                if r["algorithm"] == a:
                    bullets = "\n".join(f"- {t}" for t in r["reasons"])
                    return (f"**{r['name']}** is ranked #{r['rank']} (score {r['score']}) for your dataset:\n"
                            f"{bullets}")
            reason = engine.one(f"excluded({a},R)", "R")
            return f"**{pretty(a)}** - {reason or 'it is not in the current ranking.'}"
        return (f"{engine.one(f'explain({a},E)', 'E')}\n\n(Analyze a dataset first to get "
                "dataset-specific reasons.)")

    # 4. Topic questions: "which algorithm ..."
    if any(w in q for w in ["which", "what algorithm", "recommend", "suggest", "best", "suitable", "supports"]):
        for kws, prop, heading in TOPICS:
            if any(k in q for k in kws):
                lst = engine.one(f"algorithms_with({prop},L)", "L") or []
                return f"Algorithms that {heading}: **{_names(lst)}**."
        for ptype, kws in TYPES.items():
            if any(k in q for k in kws):
                lst = engine.one(f"algorithms_for({ptype},L)", "L") or []
                return f"Algorithms for {ptype}: **{_names(lst)}**."

    # 5. Explain an algorithm
    if algos:
        a = algos[0]
        e = engine.one(f"explain({a},E)", "E")
        p = engine.one(f"pros({a},P)", "P") or []
        c = engine.one(f"cons({a},C)", "C") or []
        types = [r[0] for r in engine.solve(f"supports({a},T)", ["T"])]
        return (f"**{pretty(a)}** - {e}\n\n- Supports: {', '.join(types)}\n"
                f"- Strengths: {_nice(p)}\n- Weaknesses: {_nice(c)}")

    # 6. Plain problem-type questions
    for ptype, kws in TYPES.items():
        if any(k in q for k in kws):
            lst = engine.one(f"algorithms_for({ptype},L)", "L") or []
            return f"Algorithms for {ptype}: **{_names(lst)}**."
    return "Sorry, I did not understand that.\n\n" + HELP
