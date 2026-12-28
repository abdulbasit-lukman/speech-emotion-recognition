"""SVG figures: confusion matrix, per-class F1, split comparison, MFCC example."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import LABELS
from .features import frame_features, load_audio

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def confusion_matrix_svg(cm: list[list[int]], path: Path, title: str) -> None:
    cm = np.array(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=40, ha="left")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("True emotion")
    ax.set_title(title)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.2f}", ha="center",
                    va="center", fontsize=7.5,
                    color="white" if norm[i, j] > 0.55 else "black")
    fig.colorbar(im, ax=ax, label="Row-normalised share")
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def per_class_f1_svg(per_class: dict, path: Path) -> None:
    f1 = [per_class[label]["f1"] for label in LABELS]
    support = [per_class[label]["support"] for label in LABELS]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.bar(LABELS, f1, color="#3b6ea5")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 (held-out actors)")
    ax.set_title("Per-class F1 on actors never seen in training")
    for bar, value, n in zip(bars, f1, support):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02,
                f"{value:.2f}\n(n={n})", ha="center", fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="left")
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def split_comparison_svg(actor_metrics: dict, random_metrics: dict, path: Path) -> None:
    names = ["Accuracy", "Balanced\naccuracy", "Macro F1"]
    keys = ["accuracy", "balanced_accuracy", "macro_f1"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(x - 0.2, [actor_metrics[k] for k in keys], width=0.4,
           label="Actor-independent split (honest)", color="#3b6ea5")
    ax.bar(x + 0.2, [random_metrics[k] for k in keys], width=0.4,
           label="Random recording split (leaky)", color="#c47b3a")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Same model, two evaluation designs")
    ax.legend(fontsize=8.5)
    for i, k in enumerate(keys):
        ax.text(i - 0.2, actor_metrics[k] + 0.02, f"{actor_metrics[k]:.3f}",
                ha="center", fontsize=8)
        ax.text(i + 0.2, random_metrics[k] + 0.02, f"{random_metrics[k]:.3f}",
                ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def mfcc_example_svg(examples: list[tuple[str, Path]], path: Path) -> None:
    """Waveform + MFCC heatmap for one recording of two contrasting emotions."""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6),
                             gridspec_kw={"width_ratios": [1, 1.4]})
    for row, (label, wav) in enumerate(examples[:2]):
        signal = load_audio(wav)
        feats, _ = frame_features(signal)
        mfcc = feats[:, :13].T
        t = np.arange(len(signal)) / 16_000
        axes[row, 0].plot(t, signal, linewidth=0.5, color="#3b6ea5")
        axes[row, 0].set_title(f"{label}: waveform", fontsize=10)
        axes[row, 0].set_xlabel("Seconds")
        axes[row, 0].set_ylabel("Amplitude")
        im = axes[row, 1].imshow(mfcc, aspect="auto", origin="lower",
                                 cmap="viridis")
        axes[row, 1].set_title(f"{label}: 13 MFCCs over time", fontsize=10)
        axes[row, 1].set_xlabel("Frame (10 ms step)")
        axes[row, 1].set_ylabel("Coefficient")
        fig.colorbar(im, ax=axes[row, 1], shrink=0.9)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)
