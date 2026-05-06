"""
eda.py — Exploratory Data Analysis for AG News 8k dataset.
Produces plots saved to plots/eda_*.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from collections import Counter
from nltk.tokenize import word_tokenize

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# Consistent palette
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def plot_class_distribution(labels, label_names, save=True):
    counts = Counter(labels)
    names = [label_names[i] for i in sorted(counts)]
    vals = [counts[i] for i in sorted(counts)]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, vals, color=PALETTE, edgecolor="white", linewidth=0.8)
    ax.set_title("Class Distribution — AG News (8,000 samples)", fontsize=13, pad=10)
    ax.set_ylabel("Sample count")
    ax.set_ylim(0, max(vals) * 1.2)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20, str(v),
                ha="center", va="bottom", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = f"{PLOT_DIR}/eda_class_distribution.png"
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[eda] Saved {path}")
    plt.close()
    return path


def plot_text_length_distribution(texts, labels, label_names, save=True):
    lengths = [len(t.split()) for t in texts]
    df = pd.DataFrame({"length": lengths, "label": [label_names[l] for l in labels]})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Overall histogram
    axes[0].hist(lengths, bins=40, color="#4C72B0", edgecolor="white", alpha=0.85)
    axes[0].axvline(np.mean(lengths), color="#C44E52", linestyle="--", label=f"Mean={np.mean(lengths):.0f}")
    axes[0].axvline(np.median(lengths), color="#55A868", linestyle="--", label=f"Median={np.median(lengths):.0f}")
    axes[0].set_title("Text Length Distribution (words)", fontsize=11)
    axes[0].set_xlabel("Word count")
    axes[0].set_ylabel("Frequency")
    axes[0].legend(fontsize=9)
    axes[0].spines[["top", "right"]].set_visible(False)

    # Box plot per class
    order = label_names
    sns.boxplot(data=df, x="label", y="length", order=order, palette=PALETTE, ax=axes[1],
                flierprops=dict(marker="o", markersize=2, alpha=0.3))
    axes[1].set_title("Text Length by Class", fontsize=11)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Word count")
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = f"{PLOT_DIR}/eda_text_lengths.png"
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[eda] Saved {path}")
    plt.close()
    return path


def plot_top_words(cleaned_texts, labels, label_names, top_n=15, save=True):
    """Plot top-N words per class after preprocessing."""
    fig, axes = plt.subplots(1, len(label_names), figsize=(16, 4), sharey=False)

    for idx, (cls_idx, cls_name) in enumerate(enumerate(label_names)):
        cls_texts = [cleaned_texts[i] for i, l in enumerate(labels) if l == cls_idx]
        words = []
        for t in cls_texts:
            words.extend(t.split())
        counter = Counter(words).most_common(top_n)
        words_sorted, counts_sorted = zip(*counter) if counter else ([], [])

        ax = axes[idx]
        ax.barh(list(words_sorted)[::-1], list(counts_sorted)[::-1], color=PALETTE[idx], alpha=0.85)
        ax.set_title(cls_name, fontsize=10, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        if idx == 0:
            ax.set_xlabel("Frequency")

    plt.suptitle(f"Top-{top_n} Words per Class (after preprocessing)", fontsize=12, y=1.02)
    plt.tight_layout()
    path = f"{PLOT_DIR}/eda_top_words.png"
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[eda] Saved {path}")
    plt.close()
    return path


def run_eda(texts, cleaned_texts, labels, label_names):
    print("[eda] Running EDA...")
    p1 = plot_class_distribution(labels, label_names)
    p2 = plot_text_length_distribution(texts, labels, label_names)
    p3 = plot_top_words(cleaned_texts, labels, label_names)

    # Print summary stats
    lengths = [len(t.split()) for t in texts]
    print(f"\n--- Dataset Summary ---")
    print(f"  Total samples   : {len(texts)}")
    print(f"  Classes         : {label_names}")
    print(f"  Avg word count  : {np.mean(lengths):.1f}")
    print(f"  Median wc       : {np.median(lengths):.1f}")
    print(f"  Min/Max wc      : {min(lengths)} / {max(lengths)}")
    unique_vocab = set()
    for t in cleaned_texts:
        unique_vocab.update(t.split())
    print(f"  Vocab size (cleaned): {len(unique_vocab)}")
    print("-----------------------\n")
    return p1, p2, p3


if __name__ == "__main__":
    from data_loader import load_data
    texts, labels, label_names, cleaned = load_data()
    run_eda(texts, cleaned, labels, label_names)
