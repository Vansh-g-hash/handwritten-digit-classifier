"""Matplotlib chart builders, themed to match the app and always titled.

Every chart returns a ``matplotlib.figure.Figure`` for the caller to render
with ``st.pyplot(fig)`` alongside a plain-language caption — charts are
never shown without a title and explanation (see project design spec).
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

_BG = "#121826"
_FG = "#E7EAF2"
_GRID = "#232B3D"
_ACCENT = "#6366F1"
_ACCENT2 = "#22D3EE"


def _style_axes(ax) -> None:
    ax.set_facecolor(_BG)
    ax.figure.set_facecolor(_BG)
    ax.tick_params(colors=_FG, labelsize=9)
    ax.xaxis.label.set_color(_FG)
    ax.yaxis.label.set_color(_FG)
    ax.title.set_color(_FG)
    for spine in ax.spines.values():
        spine.set_color(_GRID)
    ax.grid(color=_GRID, linewidth=0.6, alpha=0.6)


def class_probability_bar_chart(class_names: list[str], probabilities: list[float], title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    colors = [_ACCENT2 if p == max(probabilities) else _ACCENT for p in probabilities]
    ax.bar(class_names, probabilities, color=colors)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.set_xlabel("Digit class")
    ax.set_title(title)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def raw_vs_calibrated_chart(class_names: list[str], raw: list[float], calibrated: list[float]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(class_names))
    width = 0.38
    ax.bar(x - width / 2, raw, width, label="Raw softmax", color=_ACCENT)
    ax.bar(x + width / 2, calibrated, width, label="Calibrated", color=_ACCENT2)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.set_ylabel("Probability")
    ax.set_title("Raw vs. calibrated probability per class")
    ax.legend(facecolor=_BG, labelcolor=_FG, edgecolor=_GRID)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def confusion_matrix_heatmap(
    matrix: list[list[float]], class_names: list[str], normalized: bool, title: str
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    arr = np.array(matrix)
    im = ax.imshow(arr, cmap="viridis", vmin=0, vmax=1 if normalized else arr.max())
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    fmt = "{:.2f}" if normalized else "{:.0f}"
    threshold = arr.max() / 2 if arr.max() > 0 else 0.5
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                fmt.format(arr[i, j]),
                ha="center",
                va="center",
                color="white" if arr[i, j] < threshold else "black",
                fontsize=7,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=_FG)
    plt.setp(cbar.ax.get_yticklabels(), color=_FG)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def reliability_diagram(bins_before: list[dict], bins_after: list[dict], title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color=_GRID, label="Perfect calibration")

    for bins, label, color in (
        (bins_before, "Before calibration", "#F87171"),
        (bins_after, "After calibration", _ACCENT2),
    ):
        xs = [b["avg_confidence"] for b in bins if b["count"] > 0]
        ys = [b["accuracy"] for b in bins if b["count"] > 0]
        ax.plot(xs, ys, marker="o", label=label, color=color, linewidth=1.6, markersize=4)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Average predicted confidence (per bin)")
    ax.set_ylabel("Observed accuracy (per bin)")
    ax.set_title(title)
    ax.legend(facecolor=_BG, labelcolor=_FG, edgecolor=_GRID, fontsize=8)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def training_curves(history: dict[str, list[float]], title: str) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    epochs = range(1, len(history.get("loss", [])) + 1)
    ax1.plot(epochs, history.get("loss", []), label="Train loss", color=_ACCENT)
    ax1.plot(epochs, history.get("val_loss", []), label="Val loss", color=_ACCENT2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend(facecolor=_BG, labelcolor=_FG, edgecolor=_GRID, fontsize=8)
    _style_axes(ax1)

    ax2.plot(epochs, history.get("accuracy", []), label="Train acc", color=_ACCENT)
    ax2.plot(epochs, history.get("val_accuracy", []), label="Val acc", color=_ACCENT2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy")
    ax2.legend(facecolor=_BG, labelcolor=_FG, edgecolor=_GRID, fontsize=8)
    _style_axes(ax2)

    fig.suptitle(title, color=_FG)
    fig.tight_layout()
    return fig


def robustness_curve(severities: list[float], accuracies: list[float], transform_name: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(severities, accuracies, marker="o", color=_ACCENT2, linewidth=2)
    ax.set_xlabel("Severity")
    ax.set_ylabel("Accuracy retained")
    ax.set_ylim(0, 1)
    ax.set_title(f"Robustness curve: {transform_name}")
    _style_axes(ax)
    fig.tight_layout()
    return fig


def confidence_distribution_chart(correct: list[float], incorrect: list[float]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bins = np.linspace(0, 1, 21)
    ax.hist(correct, bins=bins, alpha=0.7, label="Correct predictions", color=_ACCENT2)
    ax.hist(incorrect, bins=bins, alpha=0.7, label="Incorrect predictions", color="#F87171")
    ax.set_xlabel("Calibrated confidence")
    ax.set_ylabel("Count")
    ax.set_title("Confidence distribution: correct vs. incorrect")
    ax.legend(facecolor=_BG, labelcolor=_FG, edgecolor=_GRID, fontsize=8)
    _style_axes(ax)
    fig.tight_layout()
    return fig
