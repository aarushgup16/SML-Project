"""
contextual_embeddings.py — Part B: Extract frozen pretrained encoder embeddings.
Models: DistilBERT (default), BERT-base-uncased.
Extracts: CLS token embedding AND mean-pooled embedding.
Embeddings are cached to disk to avoid recomputation.
"""

import os
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

EMBED_DIR = "embeddings"
os.makedirs(EMBED_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32


def mean_pool(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token embeddings, ignoring padding tokens."""
    mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    summed = torch.sum(token_embeddings * mask_expanded, dim=1)
    count = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return summed / count


def extract_embeddings(
    texts: list,
    model_name: str = "distilbert-base-uncased",
    max_length: int = 128,
    cache_name: str = None,
):
    """
    Extract CLS and mean-pooled embeddings from a frozen pretrained encoder.
    Returns:
        cls_embeddings   : np.ndarray of shape (N, hidden_dim)
        mean_embeddings  : np.ndarray of shape (N, hidden_dim)
    """
    if cache_name is None:
        cache_name = model_name.replace("/", "_").replace("-", "_")

    cls_path = f"{EMBED_DIR}/{cache_name}_cls.npy"
    mean_path = f"{EMBED_DIR}/{cache_name}_mean.npy"

    if os.path.exists(cls_path) and os.path.exists(mean_path):
        print(f"[embeddings] Loading cached embeddings from {EMBED_DIR}/")
        return np.load(cls_path), np.load(mean_path)

    print(f"[embeddings] Extracting from {model_name} on {DEVICE}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    model.to(DEVICE)

    all_cls, all_mean = [], []

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Extracting"):
            batch = texts[i : i + BATCH_SIZE]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(DEVICE)

            outputs = model(**encoded)
            last_hidden = outputs.last_hidden_state  # (B, seq_len, hidden_dim)

            # CLS token (first token)
            cls_emb = last_hidden[:, 0, :].cpu().numpy()
            # Mean-pooled
            mean_emb = mean_pool(last_hidden, encoded["attention_mask"]).cpu().numpy()

            all_cls.append(cls_emb)
            all_mean.append(mean_emb)

    cls_arr = np.vstack(all_cls)
    mean_arr = np.vstack(all_mean)

    np.save(cls_path, cls_arr)
    np.save(mean_path, mean_arr)
    print(f"[embeddings] Saved {cls_path} and {mean_path}")
    print(f"[embeddings] Shape: CLS={cls_arr.shape}, Mean={mean_arr.shape}")

    return cls_arr, mean_arr


if __name__ == "__main__":
    from data_loader import load_data
    from sklearn.model_selection import train_test_split

    texts, labels, label_names, cleaned = load_data()
    X_tr_txt, X_te_txt, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # DistilBERT
    cls_all, mean_all = extract_embeddings(
        texts,  # Extract all texts at once, split later
        model_name="distilbert-base-uncased",
        cache_name="distilbert",
    )

    print(f"CLS embedding shape : {cls_all.shape}")
    print(f"Mean embedding shape: {mean_all.shape}")
