"""Model evaluation metrics, visualizations, and reproducible reporting module."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless/server execution
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

import config

logger = logging.getLogger(__name__)

# Consistent dark-mode styling for evaluation charts
_DARK_BG = "#0E1117"
_CARD_BG = "#161B22"
_TEXT_COLOR = "#E6EDF3"
_GRID_COLOR = "#30363D"
_ACCENT_REAL = "#2EA043"
_ACCENT_FAKE = "#F85149"


def _apply_dark_style(ax: plt.Axes, fig: plt.Figure) -> None:
    """Apply clean dark-theme styling to matplotlib figure and axes."""
    fig.patch.set_facecolor(_DARK_BG)
    ax.set_facecolor(_CARD_BG)
    ax.tick_params(colors=_TEXT_COLOR, labelsize=10)
    ax.xaxis.label.set_color(_TEXT_COLOR)
    ax.yaxis.label.set_color(_TEXT_COLOR)
    ax.title.set_color(_TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(_GRID_COLOR)


def evaluate_classifier(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Calculate comprehensive classification metrics from real test predictions."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[config.LABEL_FAKE, config.LABEL_REAL],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[config.LABEL_FAKE, config.LABEL_REAL],
        zero_division=0,
    )

    roc_auc: Optional[float] = None
    if y_score is not None:
        try:
            roc_auc = round(float(roc_auc_score(y_true, y_score)), 4)
        except ValueError:
            roc_auc = None

    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "model_name": model_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "tn_fake_as_fake": tn,
        "fp_fake_as_real": fp,
        "fn_real_as_fake": fn,
        "tp_real_as_real": tp,
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def plot_class_distribution(
    class_counts: Dict[str, int],
    output_path: Path = config.EVALUATION_REPORTS_DIR / "class_distribution.png",
) -> Path:
    """Generate and save a bar chart of REAL vs FAKE class distribution."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [config.LABEL_REAL, config.LABEL_FAKE]
    counts = [class_counts.get(lbl, 0) for lbl in labels]
    colors = [_ACCENT_REAL, _ACCENT_FAKE]
    total = sum(counts)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    _apply_dark_style(ax, fig)
    bars = ax.bar(labels, counts, color=colors, width=0.5, edgecolor="#FFFFFF22")
    ax.set_title("Dataset Class Distribution (REAL vs FAKE)", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Articles", fontsize=11)
    ax.grid(axis="y", color=_GRID_COLOR, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)

    for bar, count in zip(bars, counts):
        pct = (count / total * 100.0) if total > 0 else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts) * 0.02,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            color=_TEXT_COLOR,
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.18 if counts else 1)
    fig.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def plot_model_comparison(
    results: List[Dict[str, Any]],
    output_path: Path = config.EVALUATION_REPORTS_DIR / "model_comparison.png",
) -> Path:
    """Generate and save a grouped bar chart comparing Accuracy, Precision, Recall, F1."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_names = [r["model_name"] for r in results]
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    palette = ["#58A6FF", "#3FB950", "#D29922", "#BC8CFF"]

    x = np.arange(len(model_names))
    width = 0.18

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    _apply_dark_style(ax, fig)

    for idx, (metric, label, color) in enumerate(zip(metrics, metric_labels, palette)):
        values = [r[metric] for r in results]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=label, color=color)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.004,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                color=_TEXT_COLOR,
                fontsize=8,
            )

    ax.set_title("Classifier Performance Comparison (Test Set)", fontsize=13, fontweight="bold", pad=34)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=10, color=_TEXT_COLOR)
    ax.set_ylabel("Score", fontsize=11)
    min_score = min(r[m] for r in results for m in metrics) if results else 0.0
    ax.set_ylim(max(0.0, min_score - 0.05), 1.03)
    ax.grid(axis="y", color=_GRID_COLOR, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    legend = ax.legend(
        facecolor=_CARD_BG,
        edgecolor=_GRID_COLOR,
        labelcolor=_TEXT_COLOR,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=True,
    )
    legend.get_frame().set_alpha(0.95)

    fig.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    cm: List[List[int]],
    model_name: str,
    output_path: Path = config.EVALUATION_REPORTS_DIR / "confusion_matrix_best.png",
) -> Path:
    """Generate and save a confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.array(cm)
    total = cm_arr.sum()
    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            pct = (cm_arr[i, j] / total * 100.0) if total > 0 else 0.0
            annot[i, j] = f"{cm_arr[i, j]:,}\n({pct:.2f}%)"

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    _apply_dark_style(ax, fig)
    dark_cmap = LinearSegmentedColormap.from_list("dark_blue", ["#161B22", "#1B4B8A", "#1F6FEB"])
    sns.heatmap(
        cm_arr,
        annot=annot,
        fmt="",
        cmap=dark_cmap,
        cbar=False,
        xticklabels=[config.LABEL_FAKE, config.LABEL_REAL],
        yticklabels=[config.LABEL_FAKE, config.LABEL_REAL],
        annot_kws={"size": 11, "weight": "bold", "color": "#F0F6FC"},
        linewidths=1.5,
        linecolor=_DARK_BG,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("Actual Label", fontsize=11)
    ax.tick_params(colors=_TEXT_COLOR)

    fig.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def plot_roc_curves(
    roc_inputs: List[Dict[str, Any]],
    y_true: np.ndarray,
    output_path: Path = config.EVALUATION_REPORTS_DIR / "roc_curve.png",
) -> Optional[Path]:
    """Generate and save ROC curves for models providing probabilities or decision scores."""
    valid_inputs = [item for item in roc_inputs if item.get("y_score") is not None]
    if not valid_inputs:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=150)
    _apply_dark_style(ax, fig)

    colors = ["#58A6FF", "#3FB950", "#D29922"]
    for idx, item in enumerate(valid_inputs):
        fpr, tpr, _ = roc_curve(y_true, item["y_score"])
        auc_val = roc_auc_score(y_true, item["y_score"])
        ax.plot(
            fpr,
            tpr,
            lw=2.2,
            color=colors[idx % len(colors)],
            label=f"{item['model_name']} (AUC = {auc_val:.4f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", lw=1.2, color="#8B949E", label="Random Chance (AUC = 0.5000)")
    ax.set_title("ROC Curves (Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate (FAKE predicted as REAL)", fontsize=10)
    ax.set_ylabel("True Positive Rate (REAL predicted as REAL)", fontsize=10)
    ax.grid(color=_GRID_COLOR, linestyle="--", alpha=0.5)
    legend = ax.legend(facecolor=_CARD_BG, edgecolor=_GRID_COLOR, labelcolor=_TEXT_COLOR, loc="lower right")
    legend.get_frame().set_alpha(0.9)

    fig.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def save_evaluation_reports(
    evaluation_payload: Dict[str, Any],
    json_path: Path = config.EVALUATION_REPORT_PATH,
    md_path: Path = config.EVALUATION_REPORTS_DIR / "evaluation_report.md",
) -> None:
    """Save machine-readable JSON and human-readable Markdown evaluation reports."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    best_name = evaluation_payload["selected_model"]
    results = evaluation_payload["models"]
    best_res = next(r for r in results if r["model_name"] == best_name)

    lines = [
        "# Fake News Detection — Model Evaluation Report",
        "",
        f"**Selected Best Model:** `{best_name}`",
        f"**Test Set Size:** {evaluation_payload['test_samples']:,} articles",
        "",
        "## Model Comparison (Test Set)",
        "",
        "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |",
        "|-------|----------|-----------|--------|----------|---------|",
    ]
    for r in results:
        auc_str = f"{r['roc_auc']:.4f}" if r["roc_auc"] is not None else "N/A"
        lines.append(
            f"| {r['model_name']} | {r['accuracy']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['f1_score']:.4f} | {auc_str} |"
        )

    lines.extend(
        [
            "",
            f"## Best Model Error Analysis (`{best_name}`)",
            "",
            f"- **True Negatives (FAKE correctly predicted as FAKE):** {best_res['tn_fake_as_fake']:,}",
            f"- **False Positives (FAKE misclassified as REAL):** {best_res['fp_fake_as_real']:,}",
            f"- **False Negatives (REAL misclassified as FAKE):** {best_res['fn_real_as_fake']:,}",
            f"- **True Positives (REAL correctly predicted as REAL):** {best_res['tp_real_as_real']:,}",
            "",
            "### Understanding False Positives vs. False Negatives",
            "",
            "- **False Positive (FAKE labeled as REAL):** Misleading or fabricated content is presented as likely authentic, risking misinformation spread.",
            "- **False Negative (REAL labeled as FAKE):** Legitimate journalism is wrongly flagged as fake. In real-world moderation or news-ranking systems, false negatives can cause wrongful suppression/censorship of factual reporting and erode user trust in both legitimate outlets and the detection tool itself.",
            "",
            "> **Disclaimer:** This system performs statistical text classification based on patterns in the training corpus. It is **not** an independent fact-checking or truth-verification system.",
        ]
    )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("Saved evaluation reports to %s and %s", json_path, md_path)
