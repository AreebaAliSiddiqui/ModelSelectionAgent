"""explorer.py - lets the user run their own Prolog queries on the knowledge base.

Only predicates from the project's own knowledge base can be called, so the
query box cannot be used to run arbitrary Prolog (no shell, no file access).
"""
import re
from pathlib import Path

PROLOG_DIR = Path(__file__).resolve().parent.parent / "prolog"
KB_FILES = ["knowledge_base.pl", "selection_rules.pl", "explanations.pl"]

# Predicates a query may call (everything defined in prolog/*.pl that is safe to run).
ALLOWED = {
    # knowledge_base.pl
    "algorithm", "supports", "property", "recommend", "recommend_binary",
    "recommend_large", "recommend_interpretable", "best_for_binary_classification",
    "best_for_large_dataset", "best_for_interpretability", "best_for_clustering",
    "algorithms_with", "algorithms_for",
    # selection_rules.pl (these use the facts of the analysed dataset)
    "candidate", "reason", "reasons", "score", "ranked_row", "top_algorithm",
    "excluded", "bonus", "penalty", "missing_vs_top", "points_behind_top",
    "sum_points", "advice", "all_advice", "strategy",
    # explanations.pl
    "explain", "pros", "cons",
}

# Ready-made examples: label -> query
EXAMPLES = {
    "Which algorithms support classification?": "recommend(A, classification)",
    "Which algorithms are interpretable?": "property(A, interpretable)",
    "Strengths and weaknesses of SVM": "pros(svm, P), cons(svm, C)",
    "Which algorithms handle missing values?": "algorithms_with(handles_missing, L)",
    "Score of every algorithm (needs a dataset)": "score(A, S)",
    "Final ranking (needs a dataset)": "ranked_row(Rank, A, S)",
    "Why points were lost (needs a dataset)": "penalty(A, Points, Reason)",
    "Which algorithms are ruled out (needs a dataset)": "excluded(A, Reason)",
}

_ALLOWED_CHARS = re.compile(r"^[A-Za-z0-9_(),\s<>=\\+]+$")


def _split_goals(query: str):
    """Split a query on the commas that are not inside brackets."""
    parts, depth, current = [], 0, ""
    for ch in query:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced brackets in the query.")
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    if depth != 0:
        raise ValueError("Unbalanced brackets in the query.")
    parts.append(current)
    return [p.strip() for p in parts]


def validate_query(text: str) -> str:
    """Return a cleaned query, or raise ValueError explaining what is not allowed."""
    query = text.strip()
    if query.endswith("."):
        query = query[:-1].strip()
    if not query:
        raise ValueError("Type a query first, for example: recommend(A, classification)")
    if len(query) > 300:
        raise ValueError("The query is too long.")
    if not _ALLOWED_CHARS.match(query):
        raise ValueError("Only letters, digits, brackets, commas and the signs < > = \\+ are allowed.")
    if re.search(r"(?<![A-Za-z0-9_])\(", query):
        raise ValueError("Brackets are only allowed directly after a predicate name.")

    unknown = [n for n in re.findall(r"\b([a-z][A-Za-z0-9_]*)\s*\(", query) if n not in ALLOWED]
    if unknown:
        raise ValueError("Unknown or not allowed predicate: " + ", ".join(sorted(set(unknown))))

    for goal in _split_goals(query):
        body = goal[2:].strip() if goal.startswith("\\+") else goal
        is_call = re.match(r"^[a-z][A-Za-z0-9_]*\s*\(.*\)$", body)
        is_comparison = re.search(r"[<>=]", body) and "(" not in body
        if not (is_call or is_comparison):
            raise ValueError(f"'{goal}' is not a valid goal. Use a predicate such as "
                             "recommend(A, classification) or a comparison such as S > 3.")
    return query


def run_query(engine, text: str, limit: int = 200) -> dict:
    """Run a validated query. Returns {query, columns, rows, truncated, answer}."""
    query = validate_query(text)
    variables = list(dict.fromkeys(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", query)))
    if not variables:  # no variables: a plain yes/no question
        return {"query": query, "columns": [], "rows": [], "truncated": False,
                "answer": bool(engine.holds(query))}
    rows = engine.solve(query, variables)
    return {"query": query, "columns": variables, "rows": rows[:limit],
            "truncated": len(rows) > limit, "answer": None}


def read_kb_file(name: str) -> str:
    """Source text of one knowledge-base file (shown on the Prolog Explorer page)."""
    if name not in KB_FILES:
        raise ValueError(f"Unknown file: {name}")
    return (PROLOG_DIR / name).read_text(encoding="utf-8")
