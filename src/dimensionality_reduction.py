"""
dimensionality_reduction.py — Part D: Dimensionality reduction analysis.
  - Truncated SVD (LSA) on TF-IDF sparse features
  - PCA on encoder (dense) embeddings
Saves explained variance plots and re-evaluates models on reduced features.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import TruncatedSVD, PCA

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# Components to evaluate performance at
SVD_COMPONENTS = [50, 100, 200, 300]
PCA_COMPONENTS = [32, 64, 128, 256]


# ------------------------------------------------------------------
# Explained variance plots
# ------------------------------------------------------------------

def plot_explained_variance_svd(X_tfidf_train, max_components: int = 300, save: bool = True):
    """Cumulative explained variance for TruncatedSVD on TF-IDF."""
    print("[dimred] Computing SVD explained variance...")
    svd = TruncatedSVD(n_components=max_components, random_state=42)
    svd.fit(X_tfidf_train)
    cum_var = np.cumsum(svd.explained_variance_ratio_)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(np.arange(1, max_components + 1), svd.explained_variance_ratio_,
                 color="#4C72B0", linewidth=1.5)
    axes[0].set_title("Individual Explained Variance — TruncatedSVD (TF-IDF)", fontsize=10)
    axes[0].set_xlabel("Component index")
    axes[0].set_ylabel("Variance explained")
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].plot(np.arange(1, max_components + 1), cum_var, color="#DD8452", linewidth=2)
    thresholds = [0.5, 0.7, 0.9]
    for t in thresholds:
        idx = np.searchsorted(cum_var, t)
        if idx < max_components:
            axes[1].axvline(idx, linestyle="--", linewidth=0.9, alpha=0.7, label=f"{t*100:.0f}% @ {idx}")
            axes[1].axhline(t, linestyle=":", linewidth=0.8, alpha=0.5, color="grey")
    axes[1].set_title("Cumulative Explained Variance — TruncatedSVD (TF-IDF)", fontsize=10)
    axes[1].set_xlabel("Number of components")
    axes[1].set_ylabel("Cumulative variance")
    axes[1].legend(fontsize=8)
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = f"{PLOT_DIR}/dimred_svd_variance.png"
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[dimred] Saved {path}")
    plt.close()
    return path, svd


def plot_explained_variance_pca(X_embed_train, max_components: int = 256, save: bool = True):
    """Cumulative explained variance for PCA on encoder embeddings."""
    print("[dimred] Computing PCA explained variance...")
    pca = PCA(n_components=min(max_components, X_embed_train.shape[1]), random_state=42)
    pca.fit(X_embed_train)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    n = len(cum_var)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(np.arange(1, n + 1), pca.explained_variance_ratio_,
                 color="#55A868", linewidth=1.5)
    axes[0].set_title("Individual Explained Variance — PCA (DistilBERT Embeddings)", fontsize=10)
    axes[0].set_xlabel("Component index")
    axes[0].set_ylabel("Variance explained")
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].plot(np.arange(1, n + 1), cum_var, color="#C44E52", linewidth=2)
    thresholds = [0.7, 0.85, 0.95]
    for t in thresholds:
        idx = np.searchsorted(cum_var, t)
        if idx < n:
            axes[1].axvline(idx, linestyle="--", linewidth=0.9, alpha=0.7, label=f"{t*100:.0f}% @ {idx}")
            axes[1].axhline(t, linestyle=":", linewidth=0.8, alpha=0.5, color="grey")
    axes[1].set_title("Cumulative Explained Variance — PCA (DistilBERT)", fontsize=10)
    axes[1].set_xlabel("Number of components")
    axes[1].set_ylabel("Cumulative variance")
    axes[1].legend(fontsize=8)
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = f"{PLOT_DIR}/dimred_pca_variance.png"
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[dimred] Saved {path}")
    plt.close()
    return path, pca


# ------------------------------------------------------------------
# Apply dimensionality reduction
# ------------------------------------------------------------------

def apply_svd(X_train, X_test, n_components: int):
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    X_tr_red = svd.fit_transform(X_train)
    X_te_red = svd.transform(X_test)
    return X_tr_red, X_te_red, svd


def apply_pca(X_train, X_test, n_components: int):
    pca = PCA(n_components=n_components, random_state=42)
    X_tr_red = pca.fit_transform(X_train)
    X_te_red = pca.transform(X_test)
    return X_tr_red, X_te_red, pca


# ------------------------------------------------------------------
# Performance vs components sweep
# ------------------------------------------------------------------

def sweep_components(X_train, X_test, y_train, y_test, reducer_fn, component_list,
                     model_name: str, feature_name: str, save: bool = True):
    """
    Run a single model (Logistic Regression) across different component counts,
    return accuracy and F1 at each point.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    accs, f1s = [], []
    print(f"[dimred] Sweeping {feature_name} components for {model_name}...")
    for nc in component_list:
        X_tr_r, X_te_r, _ = reducer_fn(X_train, X_test, nc)
        clf = LogisticRegression(max_iter=1000, random_state=42, multi_class="multinomial")
        clf.fit(X_tr_r, y_train)
        preds = clf.predict(X_te_r)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        accs.append(acc)
        f1s.append(f1)
        print(f"   n={nc}: Acc={acc:.4f}  F1={f1:.4f}")
    return component_list, accs, f1s


def plot_performance_vs_components(
    svd_results, pca_results, svd_components, pca_components, save: bool = True
):
    """Plot accuracy vs n_components for SVD and PCA side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    svd_comps, svd_accs, svd_f1s = svd_results
    pca_comps, pca_accs, pca_f1s = pca_results

    ax = axes[0]
    ax.plot(svd_comps, svd_accs, "o-", color="#4C72B0", label="Accuracy", linewidth=2)
    ax.plot(svd_comps, svd_f1s, "s--", color="#DD8452", label="Macro F1", linewidth=2)
    ax.set_title("TruncatedSVD on TF-IDF — LR Performance vs Components", fontsize=10)
    ax.set_xlabel("SVD components")
    ax.set_ylabel("Score")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ax.plot(pca_comps, pca_accs, "o-", color="#55A868", label="Accuracy", linewidth=2)
    ax.plot(pca_comps, pca_f1s, "s--", color="#C44E52", label="Macro F1", linewidth=2)
    ax.set_title("PCA on DistilBERT Embeddings — LR Performance vs Components", fontsize=10)
    ax.set_xlabel("PCA components")
    ax.set_ylabel("Score")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = f"{PLOT_DIR}/dimred_perf_vs_components.png"
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[dimred] Saved {path}")
    plt.close()
    return path
