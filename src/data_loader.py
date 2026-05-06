"""
data_loader.py — Load AG News dataset (8000 samples, 4 classes) from HuggingFace
and perform preprocessing: tokenization, stop-word removal, vocabulary pruning.
"""

import os
import pickle
import re
import string
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from datasets import load_dataset

nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)

SEED = 42
N_SAMPLES = 8000
DATA_PATH = "data/ag_news_8k.pkl"


def load_ag_news(n_samples: int = N_SAMPLES, seed: int = SEED):
    """
    Load AG News from HuggingFace, stratified sample to n_samples.
    Returns (texts, labels, label_names).
    """
    print("[data_loader] Loading AG News from HuggingFace...")
    dataset = load_dataset("ag_news", split="train")

    df = pd.DataFrame({"text": dataset["text"], "label": dataset["label"]})
    label_names = dataset.features["label"].names

    # Stratified sample: 2000 per class × 4 classes = 8000
    per_class = n_samples // len(label_names)
    sampled = (
        df.groupby("label", group_keys=False)
        .apply(lambda x: x.sample(n=per_class, random_state=seed))
        .reset_index(drop=True)
    )
    sampled = sampled.sample(frac=1, random_state=seed).reset_index(drop=True)

    print(f"[data_loader] Dataset: {len(sampled)} samples, {len(label_names)} classes: {label_names}")
    print(sampled["label"].value_counts().sort_index())
    return sampled["text"].tolist(), sampled["label"].tolist(), label_names


def preprocess_text(text: str, stop_words: set) -> str:
    """Lowercase, remove punctuation/numbers, tokenize, remove stop-words."""
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    return " ".join(tokens)


def preprocess_corpus(texts: list) -> list:
    """Apply preprocessing pipeline to all texts."""
    print("[data_loader] Preprocessing corpus...")
    sw = set(stopwords.words("english"))
    cleaned = [preprocess_text(t, sw) for t in texts]
    return cleaned


def save_data(texts, labels, label_names, cleaned_texts, path: str = DATA_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(
            {"texts": texts, "labels": labels, "label_names": label_names, "cleaned": cleaned_texts}, f
        )
    print(f"[data_loader] Saved to {path}")


def load_data(path: str = DATA_PATH):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["texts"], d["labels"], d["label_names"], d["cleaned"]


if __name__ == "__main__":
    texts, labels, label_names = load_ag_news()
    cleaned = preprocess_corpus(texts)
    save_data(texts, labels, label_names, cleaned)
    print("[data_loader] Done.")
