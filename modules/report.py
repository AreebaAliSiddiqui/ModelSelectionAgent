"""report.py - builds a downloadable Markdown report and a CSV ranking."""
from datetime import datetime

import pandas as pd

NOTE = ("Scores count how many Prolog knowledge-base rules match the dataset. "
        "They are heuristics, not proof of higher accuracy - verify with experiments.")


def _md_table(df: pd.DataFrame) -> str:
    """Small Markdown table writer (avoids needing the optional 'tabulate' package)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):  # itertuples keeps int columns as ints
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(info: dict, rec: dict, eval_result=None) -> str:
    """Markdown report: dataset summary, Prolog facts, ranking with reasons, advice.

    eval_result is the tuple stored by the Comparison page (or None).
    """
    out = [f"# ML Model Selection Report",
           f"_Generated {datetime.now():%Y-%m-%d %H:%M}_", "",
           "## Dataset summary",
           f"- Rows: **{info['rows']:,}**, columns: **{info['columns']}**",
           f"- Problem type: **{info['problem_type']}**"
           + (f" (target: `{info['target']}`" + (f", {info['n_classes']} classes" if info["n_classes"] else "") + ")"
              if info["target"] else " (no target column selected)"),
           f"- Dataset size: **{info['size']}**, features: **{info['n_features']}** "
           f"({len(info['numeric_columns'])} numeric, {len(info['categorical_columns'])} categorical)",
           f"- Missing values: **{info['missing_pct']}%**, duplicate rows: **{info['duplicate_rows']}**",
           f"- Class imbalance: **{'yes' if info['imbalanced'] else 'no'}**",
           f"- ID-like columns ignored: **{', '.join(info['id_columns']) or 'none'}**", "",
           "## Prolog facts sent to the knowledge base", "```prolog"]
    out += [f"{k}({v})." for k, v in rec["facts"].items()]
    out += ["```", "", "## Ranked algorithms", "",
            "| Rank | Algorithm | Score | Verdict |", "|---|---|---|---|"]
    out += [f"| {r['rank']} | {r['name']} | {r['score']} | {r['label']} |" for r in rec["results"]]
    out.append("")
    for r in rec["results"]:
        out += [f"### {r['rank']}. {r['name']} (score {r['score']})", r["explanation"], "",
                "Prolog rules that fired:"]
        out += [f"- {t}" for t in r["reasons"]]
        out.append("")
    if rec["advice"]:
        out += ["## Advice"] + [f"- {a}" for a in rec["advice"]] + [""]
    if rec["strategy"]:
        out += ["## Suggested strategy", rec["strategy"], ""]

    if eval_result:
        out.append("## Measured results (cross-validation)")
        if eval_result[0] == "cluster":
            out += ["", _md_table(eval_result[1]), ""]
        else:
            _, table, note = eval_result
            if note:
                out += [f"_{note}_", ""]
            out += [_md_table(table), ""]
    else:
        out += ["_Measured results are not included. Run the Comparison page before "
                "downloading to add them._", ""]
    out += ["---", f"_{NOTE}_", ""]
    return "\n".join(out)


def ranking_csv(rec: dict) -> str:
    """CSV of the ranking (one row per algorithm)."""
    rows = [{"Rank": r["rank"], "Algorithm": r["name"], "Score": r["score"],
             "Verdict": r["label"], "Reasons": "; ".join(r["reasons"])} for r in rec["results"]]
    return pd.DataFrame(rows).to_csv(index=False)
