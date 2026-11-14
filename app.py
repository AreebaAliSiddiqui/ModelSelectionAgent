"""ML Model Selection Agent - Streamlit dashboard.   Run:  streamlit run app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

# Guard: this file must be started with `streamlit run app.py`, not `python app.py`.
from streamlit.runtime.scriptrunner import get_script_run_ctx  # noqa: E402

if get_script_run_ctx() is None:
    print("\nThis is a Streamlit app. Start it with:\n\n    streamlit run app.py\n")
    sys.exit(0)

from modules.chatbot import HELP, answer
from modules.dataset_analyzer import analyze_dataset, load_csv
from modules.explorer import EXAMPLES, KB_FILES, read_kb_file, run_query
from modules.model_evaluator import HAS_XGB, evaluate_clustering, evaluate_supervised
from modules.prolog_connector import PrologEngine
from modules.report import build_report, ranking_csv
from modules.recommendation_engine import all_algorithms, explain_choice, pretty, recommend, summary_text
from utils import visualizations as viz

st.set_page_config(page_title="ML Model Selection Agent", page_icon="🤖", layout="wide")

# Let long metric values (e.g. "Classification") wrap instead of ending in "..."
st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] { font-size: 1.7rem; }
    [data-testid="stMetricValue"] > div { overflow: visible; text-overflow: clip; white-space: normal; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_engine():
    return PrologEngine()


try:
    engine = get_engine()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not start SWI-Prolog: {exc}")
    st.stop()

ss = st.session_state
for key, default in {"df": None, "info": None, "rec": None, "chat": [], "eval": None}.items():
    ss.setdefault(key, default)
ss.setdefault("explorer_query", next(iter(EXAMPLES.values())))

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🤖 ML Model Selection Agent")
page = st.sidebar.radio("Page", ["Dataset Analyzer", "AI Recommender", "Ask AI", "Prolog Explorer", "Comparison"])
st.sidebar.caption(f"Prolog backend: `{engine.backend}`")


def refresh_analysis():
    """Re-run analysis + Prolog reasoning from current sidebar settings."""
    if ss.df is None:
        return
    ss.info = analyze_dataset(ss.df, ss.target if ss.target != "(none - clustering)" else None,
                              ss.problem_override)
    ss.rec = recommend(engine, ss.info, ss.need_interp, ss.nonlinear_override)
    ss.eval = None


# ------------------------------------------------------------------ page 1
if page == "Dataset Analyzer":
    st.title("📊 Dataset Analyzer")
    c1, c2 = st.columns([2, 1])
    upload = c1.file_uploader("Upload a CSV dataset", type="csv")
    if c2.button("Load sample (diabetes)"):
        ss.df = load_csv("datasets/sample_dataset.csv")
        ss.target_default = "DiabetesStatus"
    if c2.button("Load sample (house prices)"):
        ss.df = load_csv("datasets/sample_regression.csv")
        ss.target_default = "Price"
    if upload is not None:
        ss.df = load_csv(upload)
        ss.target_default = ss.df.columns[-1]

    if ss.df is None:
        st.info("Upload a CSV file or load a sample dataset to begin.")
        st.stop()
    df = ss.df
    if df is None:  # safety net
        raise SystemExit
    options = list(df.columns) + ["(none - clustering)"]
    default = ss.get("target_default", df.columns[-1])
    s1, s2, s3, s4 = st.columns(4)
    s1.selectbox("Target column", options, index=options.index(default) if default in options else 0,
                 key="target", on_change=refresh_analysis)
    s2.selectbox("Problem type", ["auto", "classification", "regression", "clustering"],
                 key="problem_override", on_change=refresh_analysis)
    s3.selectbox("Non-linear relationships?", ["auto", "yes", "no"],
                 key="nonlinear_override", on_change=refresh_analysis)
    s4.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)  # align with the select boxes
    s4.checkbox("Interpretable model", key="need_interp", on_change=refresh_analysis,
                help="Tick this if you need a model that is easy to explain (decision tree, logistic regression...).")
    refresh_analysis()
    info = ss.info

    m = st.columns(5)
    m[0].metric("Rows", f"{info['rows']:,}")
    m[1].metric("Columns", info["columns"])
    m[2].metric("Problem", info["problem_type"].title())
    m[3].metric("Classes", info["n_classes"] or "-")
    m[4].metric("Missing", f"{info['missing_pct']}%")

    top = ss.rec["results"][0] if ss.rec["results"] else None
    if top:
        st.success(f"🧠 Top pick for this dataset: **{top['name']}** (score {top['score']}). "
                   "Open **AI Recommender** for the full ranking and the reasons.")

    st.subheader("Preview")
    st.dataframe(df.head(20))

    a, b = st.columns(2)
    with a:
        st.subheader("Characteristics")
        st.write(f"- Dataset size: **{info['size']}**\n"
                 f"- Features: **{info['n_features']}** "
                 f"({len(info['numeric_columns'])} numeric, {len(info['categorical_columns'])} categorical)\n"
                 f"- Duplicate rows: **{info['duplicate_rows']}**\n"
                 f"- Class imbalance: **{'yes' if info['imbalanced'] else 'no'}**\n"
                 f"- ID-like columns ignored: **{', '.join(info['id_columns']) or 'none'}**")
        st.subheader("Prolog facts sent")
        st.code("\n".join(f"{k}({v})." for k, v in ss.rec["facts"].items()), language="prolog")
    with b:
        if info["class_distribution"]:
            st.pyplot(viz.class_distribution(info["class_distribution"], info["target"]))
        if info["missing_by_col"]:
            st.pyplot(viz.missing_values(info["missing_by_col"]))

# ------------------------------------------------------------------ page 2
elif page == "AI Recommender":
    st.title("🧠 AI Recommender")
    if ss.rec is None:
        st.info("Analyze a dataset first (Dataset Analyzer page).")
        st.stop()
    info, rec = ss.info, ss.rec
    st.markdown(summary_text(info, rec))
    for adv in rec["advice"]:
        st.warning(adv)
    st.pyplot(viz.rule_scores(rec["results"]))

    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download report (.md)", build_report(info, rec, ss.eval),
                       file_name="model_selection_report.md", mime="text/markdown")
    d2.download_button("⬇️ Download ranking (.csv)", ranking_csv(rec),
                       file_name="algorithm_ranking.csv", mime="text/csv")
    st.caption("Tip: run the Comparison page first and the report will also include the measured results.")

    st.subheader("Ranked algorithms")
    for r in rec["results"]:
        icon = {"Recommended": "🟢", "Suitable": "🔵", "Possible": "⚪"}[r["label"]]
        with st.expander(f"{icon} #{r['rank']} {r['name']} - {r['label']} (score {r['score']})",
                         expanded=r["rank"] <= 2):
            st.write(r["explanation"])
            st.markdown("**Why (Prolog rules that fired):**")
            for t in r["reasons"]:
                st.markdown(f"- {t}")

    st.subheader("🔍 Why / why not?")
    st.caption("Pick any algorithm - even one that was ruled out - and see which Prolog rules "
               "gave it points, which took points away, and what the top choice has that it lacks.")
    choice = st.selectbox("Algorithm", all_algorithms(engine), format_func=pretty)
    d = explain_choice(engine, rec, choice)
    if d["status"] == "excluded":
        st.error(f"**{d['name']}** - {d['excluded_reason']}")
    else:
        if d["rank"] == 1:
            st.success(f"**{d['name']}** is the top choice (score {d['score']}).")
        else:
            st.info(f"**{d['name']}** is ranked #{d['rank']} (score {d['score']}), "
                    f"{d['behind']} point(s) behind the top choice.")
        g, l = st.columns(2)
        g.markdown("**✅ Points gained**")
        for pts, text in d["gained"]:
            g.markdown(f"- **+{pts}** {text}")
        l.markdown("**⚠️ Points lost**")
        for pts, text in d["lost"]:
            l.markdown(f"- **{pts}** {text}")
        if not d["lost"]:
            l.markdown("- none")
        if d["missing"]:
            st.markdown("**What the top choice has that this one lacks:**")
            for pts, text in d["missing"]:
                st.markdown(f"- +{pts} {text}")

# ------------------------------------------------------------------ page 3
elif page == "Ask AI":
    st.title("💬 Ask AI")
    with st.expander("Example questions"):
        st.markdown(HELP)
    for role, msg in ss.chat:
        st.chat_message(role).markdown(msg)
    q = st.chat_input("Ask about ML algorithms...")
    if q:
        reply = answer(engine, q, ss.rec, ss.info)
        ss.chat += [("user", q), ("assistant", reply)]
        st.chat_message("user").markdown(q)
        st.chat_message("assistant").markdown(reply)

# ------------------------------------------------------------------ page 4
elif page == "Prolog Explorer":
    st.title("🔬 Prolog Explorer")
    st.caption("The agent's knowledge base is plain Prolog. Run your own queries or read the source files.")
    tab_query, tab_kb = st.tabs(["Run a query", "Knowledge base files"])

    with tab_query:
        def _use_example():
            ss.explorer_query = EXAMPLES[ss.explorer_example]

        st.selectbox("Example queries", list(EXAMPLES), key="explorer_example", on_change=_use_example)
        st.text_input("Prolog query (the final dot is optional)", key="explorer_query")
        if ss.rec is None:
            st.caption("No dataset analysed yet - queries that need dataset facts "
                       "(score, ranked_row, penalty, excluded...) will return nothing.")
        try:
            result = run_query(engine, ss.explorer_query)
        except ValueError as exc:
            st.warning(str(exc))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prolog error: {exc}")
        else:
            st.code(f"?- {result['query']}.", language="prolog")
            if not result["columns"]:
                st.success("true.") if result["answer"] else st.error("false.")
            elif not result["rows"]:
                st.error("false. (no solutions)")
            else:
                st.dataframe(pd.DataFrame(result["rows"], columns=result["columns"]))
                st.caption(f"{len(result['rows'])} solution(s)" +
                           (" - list truncated" if result["truncated"] else ""))

    with tab_kb:
        for name, tab in zip(KB_FILES, st.tabs(KB_FILES)):
            with tab:
                st.code(read_kb_file(name), language="prolog")

# ------------------------------------------------------------------ page 5
else:
    st.title("⚖️ Comparison & Model Testing")
    if ss.rec is None:
        st.info("Analyze a dataset first (Dataset Analyzer page).")
        st.stop()
    info, rec = ss.info, ss.rec
    st.caption("Trains the top-ranked algorithms with 5-fold cross-validation. "
               "This is the real test - Prolog scores are only heuristics.")
    if not HAS_XGB:
        st.caption("XGBoost is not installed; it will be skipped (`pip install xgboost`).")
    if info["problem_type"] == "clustering":
        if st.button("Run K-Means for k = 2..8"):
            with st.spinner("Clustering..."):
                ss.eval = ("cluster", evaluate_clustering(ss.df, info))
    else:
        names = [r["algorithm"] for r in rec["results"]]
        chosen = st.multiselect("Algorithms to test", names, default=names[:5],
                                format_func=lambda a: next(r["name"] for r in rec["results"] if r["algorithm"] == a))
        if st.button("Train and compare") and chosen:
            with st.spinner("Training models..."):
                try:
                    ss.eval = ("supervised",) + evaluate_supervised(ss.df, info, chosen)
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
    if ss.eval:
        if ss.eval[0] == "cluster":
            st.dataframe(ss.eval[1])
            st.pyplot(viz.silhouette_curve(ss.eval[1]))
        else:
            _, table, note = ss.eval
            if note:
                st.caption(note)
            st.dataframe(table)
            metric = "F1 (weighted)" if info["problem_type"] == "classification" else "R2"
            if metric in table:
                st.pyplot(viz.metric_bars(table, metric))
