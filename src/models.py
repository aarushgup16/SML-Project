"""
models.py — Part C: Train classical ML models on both feature spaces.
Models:
  - Logistic Regression
  - Linear SVM
  - RBF SVM
  - KNN (K-Nearest Neighbours)
  - KMeans (unsupervised → mapped to labels via Hungarian algorithm)
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from scipy.optimize import linear_sum_assignment


# ------------------------------------------------------------------
# Model factory
# ------------------------------------------------------------------

def get_models():
    """Return dict of model_name → sklearn estimator."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs", multi_class="multinomial", random_state=42
        ),
        "Linear SVM": LinearSVC(C=1.0, max_iter=2000, random_state=42),
        "RBF SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute"),
    }


# ------------------------------------------------------------------
# KMeans with label-matching (Hungarian assignment)
# ------------------------------------------------------------------

def kmeans_accuracy(X_train, X_test, y_train, y_test, n_clusters: int = 4, random_state: int = 42):
    """
    Train KMeans, assign cluster IDs to true labels via Hungarian algorithm,
    then report accuracy and F1. Works for both dense and sparse inputs.
    """
    # Convert sparse to dense for KMeans
    if hasattr(X_train, "toarray"):
        X_tr = X_train.toarray()
        X_te = X_test.toarray()
    else:
        X_tr = X_train
        X_te = X_test

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10, max_iter=300)
    km.fit(X_tr)

    # Build cost matrix for Hungarian assignment
    train_pred = km.predict(X_tr)
    n_classes = n_clusters
    cost = np.zeros((n_classes, n_classes), dtype=int)
    for pred, true in zip(train_pred, y_train):
        cost[pred][true] += 1

    # Hungarian algorithm: maximise agreement
    row_ind, col_ind = linear_sum_assignment(-cost)
    cluster_to_label = dict(zip(row_ind, col_ind))

    # Apply mapping to test predictions
    test_clusters = km.predict(X_te)
    mapped_preds = np.array([cluster_to_label.get(c, 0) for c in test_clusters])

    acc = accuracy_score(y_test, mapped_preds)
    f1 = f1_score(y_test, mapped_preds, average="macro", zero_division=0)
    return acc, f1, mapped_preds, km


# ------------------------------------------------------------------
# Training & evaluation
# ------------------------------------------------------------------

def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    """Fit model, predict, return metrics dict."""
    # Convert sparse → dense for RBF SVM and KNN
    if name in ("RBF SVM", "KNN (k=5)"):
        if hasattr(X_train, "toarray"):
            X_tr = X_train.toarray()
            X_te = X_test.toarray()
        else:
            X_tr, X_te = X_train, X_test
    else:
        X_tr, X_te = X_train, X_test

    model.fit(X_tr, y_train)
    preds = model.predict(X_te)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, preds)
    return {"accuracy": acc, "macro_f1": f1, "preds": preds, "cm": cm}


def run_all_models(X_train, X_test, y_train, y_test, feature_name: str, n_clusters: int = 4):
    """
    Run all models on a feature set. Returns results dict.
    """
    print(f"\n{'='*55}")
    print(f"  Feature: {feature_name}")
    print(f"{'='*55}")
    results = {}
    models = get_models()

    for name, model in models.items():
        print(f"  Training {name}...", end=" ", flush=True)
        res = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        results[name] = res
        print(f"Acc={res['accuracy']:.4f}  F1={res['macro_f1']:.4f}")

    # KMeans
    print(f"  Training KMeans...", end=" ", flush=True)
    acc_km, f1_km, km_preds, km_model = kmeans_accuracy(
        X_train, X_test, y_train, y_test, n_clusters=n_clusters
    )
    results["KMeans"] = {
        "accuracy": acc_km,
        "macro_f1": f1_km,
        "preds": km_preds,
        "cm": confusion_matrix(y_test, km_preds),
        "model": km_model,
    }
    print(f"Acc={acc_km:.4f}  F1={f1_km:.4f}")

    return results
