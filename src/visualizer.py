"""
Visualization utilities for EDA and model evaluation.
All plots are saved to the results/ directory.
"""

import logging
from pathlib import Path
from typing import List, Optional, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from wordcloud import WordCloud

logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Consistent styling
plt.rcParams.update({
    "figure.facecolor": "#0f0f0f",
    "axes.facecolor": "#1a1a2e",
    "axes.edgecolor": "#444",
    "axes.labelcolor": "#e0e0e0",
    "xtick.color": "#aaa",
    "ytick.color": "#aaa",
    "text.color": "#e0e0e0",
    "grid.color": "#333",
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "font.family": "DejaVu Sans",
})

PALETTE = {
    "positive": "#4ade80",
    "neutral":  "#facc15",
    "negative": "#f87171",
}


def _save(fig: plt.Figure, filename: str) -> None:
    path = RESULTS_DIR / filename
    fig.savefig(path, bbox_inches="tight", dpi=150, facecolor=fig.get_facecolor())
    logger.info(f"Saved: {path}")
    plt.close(fig)


def plot_label_distribution(df: pd.DataFrame, label_col: str = "label") -> None:
    """Bar chart of sentiment label counts."""
    counts = df[label_col].value_counts()
    colors = [PALETTE.get(l, "#888") for l in counts.index]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.5, edgecolor="none")
    ax.bar_label(bars, fmt="%d", padding=4, color="#e0e0e0", fontsize=11)
    ax.set_title("Sentiment Label Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Comments")
    ax.set_xlabel("Sentiment")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, "label_distribution.png")


def plot_comment_length(df: pd.DataFrame, text_col: str = "text") -> None:
    """Distribution of comment character lengths."""
    lengths = df[text_col].str.len()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col in zip(axes, ["text", "processed_text"]):
        data = df[col].str.len() if col in df.columns else lengths
        label = "Raw" if col == "text" else "Processed"
        ax.hist(data.clip(upper=data.quantile(0.99)), bins=60,
                color="#60a5fa", edgecolor="none", alpha=0.85)
        ax.set_title(f"{label} Comment Length", fontsize=12, fontweight="bold")
        ax.set_xlabel("Characters")
        ax.set_ylabel("Count")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    fig.suptitle("Comment Length Distribution", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "comment_length_distribution.png")


def plot_confusion_matrix(cm: List[List[int]], classes: List[str]) -> None:
    """Heatmap of the confusion matrix."""
    cm_arr = np.array(cm)
    cm_norm = cm_arr.astype(float) / cm_arr.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_norm, annot=cm_arr, fmt="d",
        xticklabels=classes, yticklabels=classes,
        cmap="Blues", ax=ax, linewidths=0.5,
        annot_kws={"size": 13},
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("Confusion Matrix (row-normalized)", fontsize=13, fontweight="bold", pad=10)
    fig.tight_layout()
    _save(fig, "confusion_matrix.png")


def plot_top_features(
    top_pos: pd.DataFrame,
    top_neg: pd.DataFrame,
    n: int = 15,
) -> None:
    """Horizontal bar charts of most discriminative TF-IDF features."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, df_feat, color, title in zip(
        axes,
        [top_pos.head(n), top_neg.head(n)],
        ["#4ade80", "#f87171"],
        ["Top Positive Features", "Top Negative Features"],
    ):
        ax.barh(df_feat["feature"][::-1], df_feat["coefficient"][::-1],
                color=color, edgecolor="none")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("LR Coefficient")
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)

    fig.suptitle("Most Discriminative TF-IDF Features", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, "top_tfidf_features.png")


def plot_wordcloud(df: pd.DataFrame, label: str, text_col: str = "processed_text") -> None:
    """Word cloud for a given sentiment class."""
    text = " ".join(df.loc[df["label"] == label, text_col].dropna().tolist())
    color = PALETTE.get(label, "#aaa").lstrip("#")
    r, g, b = int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)

    def color_func(*args, **kwargs):
        brightness = np.random.randint(100, 255)
        return f"rgb({int(r*brightness/255)},{int(g*brightness/255)},{int(b*brightness/255)})"

    wc = WordCloud(
        background_color="#1a1a2e",
        width=800, height=400,
        max_words=150,
        color_func=color_func,
        prefer_horizontal=0.9,
        collocations=False,
    ).generate(text)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"Word Cloud — {label.capitalize()} Comments",
                 fontsize=14, fontweight="bold", pad=10)
    fig.tight_layout()
    _save(fig, f"wordcloud_{label}.png")


def plot_cv_scores(cv_scores: List[float]) -> None:
    """Bar chart of cross-validation fold scores."""
    folds = [f"Fold {i+1}" for i in range(len(cv_scores))]
    mean_acc = np.mean(cv_scores)

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(folds, cv_scores, color="#818cf8", edgecolor="none", width=0.5)
    ax.axhline(mean_acc, color="#facc15", linestyle="--", linewidth=1.5,
               label=f"Mean: {mean_acc:.4f}")
    ax.bar_label(bars, fmt="%.4f", padding=3, color="#e0e0e0", fontsize=10)
    ax.set_ylim(max(0, min(cv_scores) - 0.05), 1.02)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
    ax.set_title("Cross-Validation Accuracy per Fold", fontsize=13, fontweight="bold")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, "cv_scores.png")


def generate_all_plots(
    df: pd.DataFrame,
    cm: List[List[int]],
    classes: List[str],
    top_pos: pd.DataFrame,
    top_neg: pd.DataFrame,
    cv_scores: Optional[List[float]] = None,
) -> None:
    """Convenience wrapper to generate all standard plots."""
    plot_label_distribution(df)
    plot_comment_length(df)
    plot_confusion_matrix(cm, classes)
    plot_top_features(top_pos, top_neg)
    for label in ["positive", "negative", "neutral"]:
        if label in df["label"].unique():
            plot_wordcloud(df, label)
    if cv_scores:
        plot_cv_scores(cv_scores)
    logger.info("All plots generated and saved to results/")
