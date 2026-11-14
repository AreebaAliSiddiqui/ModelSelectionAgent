"""visualizations.py - Matplotlib figures for the dashboard."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GREEN, GREY = "#3b6fd4", "#2e9e6b", "#8a94a6"

# Transparent figures with mid-grey text stay readable on both the light and
# the dark Streamlit theme (a white chart box looked out of place in dark mode).
TEXT = "#7d8590"
plt.rcParams["savefig.transparent"] = True


def _finish(fig, ax, title):
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.set_title(title, fontsize=10, weight="bold", color=TEXT)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    for name, spine in ax.spines.items():
        spine.set_color(TEXT)
        if name in ("top", "right"):
            spine.set_visible(False)
    fig.tight_layout()
    return fig


def class_distribution(dist: dict, target: str):
    fig, ax = plt.subplots(figsize=(4, 2.6))
    ax.bar([str(k) for k in dist], list(dist.values()), color=BLUE)
    ax.set_ylabel("Rows")
    return _finish(fig, ax, f"Class distribution: {target}")


def missing_values(missing: dict):
    fig, ax = plt.subplots(figsize=(4, 2.6))
    ax.barh(list(missing)[::-1], list(missing.values())[::-1], color="#d9822b")
    ax.set_xlabel("Missing cells")
    return _finish(fig, ax, "Missing values by column")


def rule_scores(results):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    names = [r["name"] for r in results][::-1]
    scores = [r["score"] for r in results][::-1]
    ax.barh(names, scores, color=[GREEN if s == max(scores) else BLUE for s in scores])
    ax.set_xlabel("Prolog rule-match score")
    return _finish(fig, ax, "Rule-based ranking (not accuracy)")


def metric_bars(df, metric):
    d = df.dropna(subset=[metric])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(d["Algorithm"], d[metric], color=BLUE)
    ax.set_ylabel(metric)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    return _finish(fig, ax, f"Measured {metric} (cross-validated)")


def silhouette_curve(df):
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(df["k"], df["Silhouette"], marker="o", color=BLUE)
    ax.set_xlabel("k")
    ax.set_ylabel("Silhouette")
    return _finish(fig, ax, "K-Means: choosing k")
