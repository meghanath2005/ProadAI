"""Train a CUDA review-text classifier using star ratings as weak labels."""

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

from src.forecasting.train import fit_cuda_network


def train_text_pilot(reviews, output: Path, seed: int, sources: list[str]) -> dict:
    """Hold out products and learn to identify 1–2-star reviews from their text."""
    eligible = reviews.loc[reviews["rating"].ne(3) & reviews["review_text"].str.strip().ne("")].copy()
    eligible["text_key"] = eligible["review_text"].str.casefold()
    eligible = eligible.drop_duplicates("text_key")
    target = eligible["rating"].le(2).astype(int).to_numpy()
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train, test = next(split.split(eligible, target, eligible["parent_asin"]))
    if min(np.unique(target[train]).size, np.unique(target[test]).size) < 2:
        raise ValueError("The text pilot requires both rating classes in train and held-out products.")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=2048, sublinear_tf=True, dtype=np.float32)
    train_x = vectorizer.fit_transform(eligible.iloc[train]["review_text"]).toarray()
    test_x = vectorizer.transform(eligible.iloc[test]["review_text"]).toarray()
    negatives = int(target[train].sum())
    weight = (len(train) - negatives) / negatives
    model, gpu = fit_cuda_network(train_x, target[train], seed, positive_weight=weight)
    with torch.inference_mode():
        probabilities = model(torch.as_tensor(test_x, device="cuda")).sigmoid().flatten().cpu().numpy()
    predicted = probabilities >= .5
    report = {
        "task": "Review-text classification using star ratings as weak labels",
        "positive_class": "1–2 stars", "other_class": "4–5 stars", "sources": sources,
        "gpu": gpu, "pytorch_cuda": torch.version.cuda,
        "train_reviews": len(train), "test_reviews": len(test),
        "train_products": int(eligible.iloc[train]["parent_asin"].nunique()),
        "test_products": int(eligible.iloc[test]["parent_asin"].nunique()),
        "test_low_rating_reviews": int(target[test].sum()),
        "test_average_precision": float(average_precision_score(target[test], probabilities)),
        "test_macro_f1": float(f1_score(target[test], predicted, average="macro", zero_division=0)),
        "test_low_rating_recall": float(recall_score(target[test], predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(target[test], predicted, labels=[0, 1]).tolist(),
    }
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "input_features": train_x.shape[1]}, output / "cuda_text_pilot.pt")
    joblib.dump(vectorizer, output / "tfidf.joblib")
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
