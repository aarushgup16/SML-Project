"""
main.py — Master pipeline for SML Course Project.
Orchestrates:
  1. Data loading & preprocessing
  2. EDA
  3. Sparse features (BoW, TF-IDF) — Part A
  4. Contextual embeddings (DistilBERT) — Part B
  5. Model training & evaluation — Part C
  6. Dimensionality reduction analysis — Part D
  7. All visualizations

Run:  python main.py
"""

import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split

# ──────────────────────────────────────────────
# 0. Paths
# ──────────────────────────────────────────────
DATA_CACHE = "data/ag_news_8k.pkl"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# 1. Data loading & preprocessing
# ──────────────────────────────────────────────
from src.data_loader import load_ag_news, preprocess_corpus, save_data, load_data

if os.path.exists(DATA_CACHE):
    print("[main] Loading cached dataset...")
    texts, labels, label_names, cleaned = load_data(DATA_CACHE)
else:
    texts, labels, label_names = load_ag_news()
    cleaned = preprocess_corpus(texts)
    save_data(texts, labels, label_names, cleaned)

print(f"[main] {len(texts)} samples | Classes: {label_names}")

# Train/test split (stratified 80/20)
(X_tr_raw, X_te_raw, X_tr_clean, X_te_clean,
 y_train, y_test) = [None] * 6

idx = list(range(len(texts)))
from sklearn.model_selection import train_test_split
tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=labels)

X_tr_raw   = [texts[i]   for i in tr_idx]
X_te_raw   = [texts[i]   for i in te_idx]
X_tr_clean = [cleaned[i] for i in tr_idx]
X_te_clean = [cleaned[i] for i in te_idx]
y_train    = [labels[i]  for i in tr_idx]
y_test     = [labels[i]  for i in te_idx]

print(f"[main] Train: {len(y_train)} | Test: {len(y_test)}")

# ──────────────────────────────────────────────
# 2. EDA
# ──────────────────────────────────────────────
from src.eda import run_eda
print("\n[main] Running EDA...")
run_eda(texts, cleaned, labels, label_names)

# ──────────────────────────────────────────────
# 3. Sparse features — Part A
# ──────────────────────────────────────────────
from src.sparse_features import build_bow, build_tfidf, save_features, load_features

if os.path.exists("data/bow_features.pkl"):
    print("[main] Loading cached BoW features...")
    X_tr_bow, X_te_bow, bow_vec = load_features("bow")
else:
    X_tr_bow, X_te_bow, bow_vec = build_bow(X_tr_clean, X_te_clean)
    save_features("bow", X_tr_bow, X_te_bow, bow_vec)

if os.path.exists("data/tfidf_features.pkl"):
    print("[main] Loading cached TF-IDF features...")
    X_tr_tfidf, X_te_tfidf, tfidf_vec = load_features("tfidf")
else:
    X_tr_tfidf, X_te_tfidf, tfidf_vec = build_tfidf(X_tr_clean, X_te_clean)
    save_features("tfidf", X_tr_tfidf, X_te_tfidf, tfidf_vec)

# ──────────────────────────────────────────────
# 4. Contextual embeddings — Part B
# ──────────────────────────────────────────────
from src.contextual_embeddings import extract_embeddings

print("\n[main] Extracting DistilBERT embeddings...")
cls_all, mean_all = extract_embeddings(
    texts,
    model_name="distilbert-base-uncased",
    cache_name="distilbert",
)
X_tr_cls  = cls_all[tr_idx]
X_te_cls  = cls_all[te_idx]
X_tr_mean = mean_all[tr_idx]
X_te_mean = mean_all[te_idx]

# ──────────────────────────────────────────────
# 5. Models — Part C
# ──────────────────────────────────────────────
from src.models import run_all_models

print("\n[main] Training models on all feature sets...")

all_results = {}

all_results["BoW"] = run_all_models(
    X_tr_bow, X_te_bow, y_train, y_test, "BoW"
)
all_results["TF-IDF"] = run_all_models(
    X_tr_tfidf, X_te_tfidf, y_train, y_test, "TF-IDF"
)
all_results["DistilBERT CLS"] = run_all_models(
    X_tr_cls, X_te_cls, y_train, y_test, "DistilBERT CLS"
)
all_results["DistilBERT Mean"] = run_all_models(
    X_tr_mean, X_te_mean, y_train, y_test, "DistilBERT Mean"
)

# Save results
with open(f"{RESULTS_DIR}/all_results.pkl", "wb") as f:
    pickle.dump(all_results, f)
print(f"[main] Saved results to {RESULTS_DIR}/all_results.pkl")

# ──────────────────────────────────────────────
# 6. Dimensionality reduction — Part D
# ──────────────────────────────────────────────
from src.dimensionality_reduction import (
    plot_explained_variance_svd, plot_explained_variance_pca,
    apply_svd, apply_pca, sweep_components, plot_performance_vs_components,
    SVD_COMPONENTS, PCA_COMPONENTS
)

print("\n[main] Dimensionality reduction analysis...")
plot_explained_variance_svd(X_tr_tfidf)
plot_explained_variance_pca(X_tr_cls)

svd_results = sweep_components(
    X_tr_tfidf, X_te_tfidf, y_train, y_test,
    apply_svd, SVD_COMPONENTS,
    model_name="Logistic Regression", feature_name="TF-IDF SVD"
)
svd_bow_results = sweep_components(
    X_tr_bow, X_te_bow, y_train, y_test,
    apply_svd, SVD_COMPONENTS,
    model_name="Logistic Regression", feature_name="BoW SVD"
)
pca_results = sweep_components(
    X_tr_cls, X_te_cls, y_train, y_test,
    apply_pca, PCA_COMPONENTS,
    model_name="Logistic Regression", feature_name="DistilBERT PCA"
)
plot_performance_vs_components(svd_results, pca_results, SVD_COMPONENTS, PCA_COMPONENTS)

# ──────────────────────────────────────────────
# 7. Visualizations
# ──────────────────────────────────────────────
from src.visualize import (
    plot_all_confusion_matrices, plot_model_comparison,
    plot_heatmap_summary, plot_tsne_embeddings, plot_pca_2d
)

print("\n[main] Generating visualizations...")
plot_model_comparison(all_results)
plot_heatmap_summary(all_results)
plot_all_confusion_matrices(all_results, label_names)

# t-SNE for DistilBERT embeddings (sampled for speed)
sample_n = 2000
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(labels), size=sample_n, replace=False)
plot_tsne_embeddings(
    cls_all[sample_idx], [labels[i] for i in sample_idx],
    label_names, "DistilBERT CLS", "tsne_distilbert_cls"
)
plot_pca_2d(
    cls_all[sample_idx], [labels[i] for i in sample_idx],
    label_names, "DistilBERT CLS", "pca2d_distilbert_cls"
)

# ──────────────────────────────────────────────
# 8. Print final summary table
# ──────────────────────────────────────────────
print("\n" + "=" * 65)
print(f"{'Feature':<22} {'Model':<22} {'Accuracy':>10} {'F1 (macro)':>12}")
print("=" * 65)
for feat, res in all_results.items():
    for model, metrics in res.items():
        print(f"{feat:<22} {model:<22} {metrics['accuracy']:>10.4f} {metrics['macro_f1']:>12.4f}")
print("=" * 65)
print("\n[main] Pipeline complete. All plots saved to plots/")
