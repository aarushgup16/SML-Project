"""
visualize.py — Produce all results visualizations:
  - Confusion matrices
  - Accuracy / F1 comparison bar charts (all models × all feature sets)
  - t-SNE / PCA 2D scatter plots of embeddings
  - Heatmap summary table
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#9467bd"]
FEATURE_COLORS = {
    "BoW": "#4C72B0",
    "TF-IDF": "#DD8452",
    "DistilBERT CLS": "#55A868",
    "DistilBERT Mean": "#C44E52",
}


def plot_confusion_matrix(cm, class_names, title, save_name, save: bool = True):
    """Normalized confusion matrix."""
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, linecolor="white", ax=ax
    )
    ax.set_title(title, fontsize=11, pad=10)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    plt.tight_layout()
    path = f"{PLOT_DIR}/{save_name}.png"
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_all_confusion_matrices(all_results: dict, class_names: list, save: bool = True):
    """Plot confusion matrices for best model per feature set."""
    paths = []
    for feat_name, model_results in all_results.items():
        # Best model by accuracy
        best_model = max(model_results, key=lambda k: model_results[k]["accuracy"])
        cm = model_results[best_model]["cm"]
        title = f"Confusion Matrix — {best_model} on {feat_name}"
        sname = f"cm_{feat_name.replace(' ', '_').replace('-', '_')}_best"
        p = plot_confusion_matrix(cm, class_names, title, sname, save)
        paths.append(p)
    return paths


def plot_model_comparison(all_results: dict, metric: str = "accuracy", save: bool = True):
    """
    Grouped bar chart comparing models across feature spaces.
    all_results: { feature_name: { model_name: {"accuracy": ..., "macro_f1": ...} } }
    """
    feature_names = list(all_results.keys())
    model_names = list(list(all_results.values())[0].keys())
    n_models = len(model_names)
    n_feats = len(feature_names)

    x = np.arange(n_models)
    width = 0.8 / n_feats

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax_idx, met in enumerate(["accuracy", "macro_f1"]):
        ax = axes[ax_idx]
        for i, feat in enumerate(feature_names):
            vals = [all_results[feat][m][met] for m in model_names]
            offset = (i - n_feats / 2 + 0.5) * width
            bars = ax.bar(x + offset, vals, width=width * 0.92,
                          label=feat, color=list(FEATURE_COLORS.values())[i % len(FEATURE_COLORS)],
                          edgecolor="white", linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel(met.replace("_", " ").title())
        ax.set_title(f"Model Comparison — {met.replace('_',' ').title()}", fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
        ax.set_axisbelow(True)

    plt.tight_layout()
    path = f"{PLOT_DIR}/results_model_comparison.png"
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[viz] Saved {path}")
    plt.close()
    return path


def plot_heatmap_summary(all_results: dict, save: bool = True):
    """Heatmap of Accuracy for all models × feature combos."""
    feature_names = list(all_results.keys())
    model_names = list(list(all_results.values())[0].keys())

    acc_matrix = np.zeros((len(model_names), len(feature_names)))
    f1_matrix = np.zeros((len(model_names), len(feature_names)))
    for j, feat in enumerate(feature_names):
        for i, model in enumerate(model_names):
            acc_matrix[i, j] = all_results[feat][model]["accuracy"]
            f1_matrix[i, j] = all_results[feat][model]["macro_f1"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, mat, title in zip(axes, [acc_matrix, f1_matrix], ["Accuracy", "Macro F1"]):
        sns.heatmap(
            mat, annot=True, fmt=".3f", cmap="YlOrRd",
            xticklabels=feature_names, yticklabels=model_names,
            linewidths=0.5, linecolor="white", vmin=0.4, vmax=1.0, ax=ax
        )
        ax.set_title(f"{title} — Models × Feature Spaces", fontsize=11)
        ax.set_xlabel("Feature Space")
        ax.set_ylabel("Model")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=9)

    plt.tight_layout()
    path = f"{PLOT_DIR}/results_heatmap.png"
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[viz] Saved {path}")
    plt.close()
    return path


def plot_tsne_embeddings(X_embed, y_labels, label_names, title: str, save_name: str,
                         n_components: int = 2, perplexity: int = 40, save: bool = True):
    """t-SNE 2D scatter plot of embeddings, colored by class."""
    print(f"[viz] Running t-SNE for {title}...")
    # Reduce to 50D with PCA first for speed
    X_pca = PCA(n_components=min(50, X_embed.shape[1]), random_state=42).fit_transform(X_embed)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=1000, verbose=0)
    X_2d = tsne.fit_transform(X_pca)

    fig, ax = plt.subplots(figsize=(7, 6))
    for cls_idx, cls_name in enumerate(label_names):
        mask = np.array(y_labels) == cls_idx
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   label=cls_name, s=8, alpha=0.6,
                   color=PALETTE[cls_idx % len(PALETTE)])
    ax.set_title(f"t-SNE — {title}", fontsize=11)
    ax.legend(fontsize=9, markerscale=2)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = f"{PLOT_DIR}/{save_name}.png"
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[viz] Saved {path}")
    plt.close()
    return path


def plot_pca_2d(X_embed, y_labels, label_names, title: str, save_name: str, save: bool = True):
    """PCA 2D scatter plot of embeddings."""
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_embed)

    fig, ax = plt.subplots(figsize=(7, 6))
    for cls_idx, cls_name in enumerate(label_names):
        mask = np.array(y_labels) == cls_idx
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   label=cls_name, s=8, alpha=0.6,
                   color=PALETTE[cls_idx % len(PALETTE)])
    ax.set_title(f"PCA (2D) — {title}\n"
                 f"Var explained: PC1={pca.explained_variance_ratio_[0]:.1%}, "
                 f"PC2={pca.explained_variance_ratio_[1]:.1%}", fontsize=10)
    ax.legend(fontsize=9, markerscale=2)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = f"{PLOT_DIR}/{save_name}.png"
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[viz] Saved {path}")
    plt.close()
    return path
