# SML Course Project — T2-25-26-AIM 102
## Text Classification: Sparse Features vs. Contextual Embeddings



---

## Project Structure

```
sml_project/
├── main.py                        ← Master pipeline runner (run this)
├── requirements.txt               ← Python dependencies
├── report.tex                     ← LaTeX report (upload to Overleaf)
├── src/
│   ├── data_loader.py             ← AG News dataset loading & preprocessing
│   ├── eda.py                     ← Exploratory data analysis + plots
│   ├── sparse_features.py         ← Part A: BoW + TF-IDF
│   ├── contextual_embeddings.py   ← Part B: DistilBERT feature extraction
│   ├── models.py                  ← Part C: LR, SVM, KNN, KMeans
│   ├── dimensionality_reduction.py← Part D: SVD + PCA analysis
│   └── visualize.py               ← All result plots
├── data/                          ← Auto-created: cached datasets & features
├── embeddings/                    ← Auto-created: cached .npy embedding files
├── results/                       ← Auto-created: pickled results
└── plots/                         ← Auto-created: all saved figures
```

---


This will:
- Download AG News from HuggingFace (first run only)
- Preprocess text and cache to `data/`
- Build BoW and TF-IDF features and cache to `data/`
- Extract DistilBERT CLS + mean-pooled embeddings and cache to `embeddings/`
- Train all 5 models × 4 feature sets = 20 experiments
- Run SVD + PCA analysis
- Generate all plots in `plots/`
- Print the final summary table

### 3. GPU recommendation
For Part B (embedding extraction), it is strongly recommended to run on Kaggle or Google Colab with GPU enabled. DistilBERT inference on 8,000 texts takes ~2–3 minutes on GPU and ~20–30 minutes on CPU.

The embeddings are cached after first extraction, so GPU is only needed once.

---


## Notes

- Dataset: AG News from HuggingFace (`ag_news`), 8,000 stratified samples
- All models are strictly classical ML (scikit-learn) — no fine-tuning
- DistilBERT is used as a FROZEN feature extractor only
- KMeans uses Hungarian algorithm for cluster-to-label mapping

---

## Key Results

| Feature         | Best Model           | Accuracy | Macro F1 |
|-----------------|----------------------|----------|----------|
| BoW             | RBF SVM              | 88.62%   | 88.56%   |
| TF-IDF          | RBF SVM              | 89.12%   | 89.07%   |
| DistilBERT CLS  | RBF SVM              | 90.50%   | 90.45%   |
| DistilBERT Mean | LR / RBF SVM (tied)  | 90.75%   | 90.72%   |