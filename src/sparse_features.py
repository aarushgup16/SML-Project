"""
sparse_features.py — Part A: Sparse feature extraction.
  1. Unigram Bag-of-Words
  2. Bigram TF-IDF
Both with vocabulary pruning (min_df, max_df).
"""

import os
import pickle
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

FEAT_DIR = "data"
os.makedirs(FEAT_DIR, exist_ok=True)


def build_bow(train_texts: list, test_texts: list, min_df: int = 3, max_df: float = 0.95,
              max_features: int = 30000):
    """
    Unigram Bag-of-Words with vocabulary pruning.
    min_df: ignore terms appearing in fewer than min_df documents (pruning rare words)
    max_df: ignore terms appearing in more than max_df fraction (pruning stopword-like terms)
    max_features: upper cap on vocab size
    """
    print("[sparse] Building unigram BoW...")
    vec = CountVectorizer(
        ngram_range=(1, 1),
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        binary=False,        # raw counts
        strip_accents="unicode",
    )
    X_train = vec.fit_transform(train_texts)
    X_test = vec.transform(test_texts)
    print(f"[sparse] BoW vocab size: {len(vec.vocabulary_)}")
    print(f"[sparse] BoW X_train shape: {X_train.shape}, X_test: {X_test.shape}")
    return X_train, X_test, vec


def build_tfidf(train_texts: list, test_texts: list, min_df: int = 3, max_df: float = 0.95,
                max_features: int = 30000):
    """
    Bigram TF-IDF with vocabulary pruning.
    ngram_range=(1,2) captures both unigrams and bigrams.
    sublinear_tf=True applies log normalization.
    """
    print("[sparse] Building bigram TF-IDF...")
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    X_train = vec.fit_transform(train_texts)
    X_test = vec.transform(test_texts)
    print(f"[sparse] TF-IDF vocab size: {len(vec.vocabulary_)}")
    print(f"[sparse] TF-IDF X_train shape: {X_train.shape}, X_test: {X_test.shape}")
    return X_train, X_test, vec


def save_features(name: str, X_train, X_test, vectorizer):
    path = f"{FEAT_DIR}/{name}_features.pkl"
    with open(path, "wb") as f:
        pickle.dump({"X_train": X_train, "X_test": X_test, "vectorizer": vectorizer}, f)
    print(f"[sparse] Saved {path}")


def load_features(name: str):
    path = f"{FEAT_DIR}/{name}_features.pkl"
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["X_train"], d["X_test"], d["vectorizer"]


if __name__ == "__main__":
    from data_loader import load_data
    from sklearn.model_selection import train_test_split

    texts, labels, label_names, cleaned = load_data()
    X_tr_txt, X_te_txt, y_train, y_test = train_test_split(
        cleaned, labels, test_size=0.2, random_state=42, stratify=labels
    )

    X_tr_bow, X_te_bow, bow_vec = build_bow(X_tr_txt, X_te_txt)
    save_features("bow", X_tr_bow, X_te_bow, bow_vec)

    X_tr_tfidf, X_te_tfidf, tfidf_vec = build_tfidf(X_tr_txt, X_te_txt)
    save_features("tfidf", X_tr_tfidf, X_te_tfidf, tfidf_vec)
