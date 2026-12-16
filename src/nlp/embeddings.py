"""Encode reviews with a frozen local encoder and discover complaint clusters."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


class ReviewEncoder:
    def __init__(self, model_path: Path | None = None, device: str = "cpu"):
        self.model = None
        self.method = "hashed_ngrams"
        self.vectorizer = HashingVectorizer(n_features=384, ngram_range=(1, 2), alternate_sign=True,
                                           norm="l2", dtype=np.float32)
        if model_path is not None:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(str(model_path), device=device, local_files_only=True,
                                             model_kwargs={"use_safetensors": True})
            self.method = "minilm"

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if self.model is not None:
            return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                     show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        return self.vectorizer.transform(texts).toarray()


def complaint_topics(aspects: pd.DataFrame, encoder: ReviewEncoder, count: int, seed: int,
                     sample_cap: int = 24000) -> pd.DataFrame:
    """Cluster distinct negative clauses and label topics with cluster-specific terms."""
    negative = aspects[aspects["sentiment"].eq("negative")].drop_duplicates(["review_id", "clause"]).copy()
    if len(negative) > sample_cap:
        negative = negative.sample(n=sample_cap, random_state=seed)
    columns = ["review_id", "clause", "topic_id", "terms"]
    if len(negative) < 4:
        return pd.DataFrame(columns=columns)
    phrases = negative["clause"].tolist()
    vectors = encoder.encode(phrases)
    size = min(count, max(2, len(negative) // 8), len(np.unique(vectors, axis=0)))
    with threadpool_limits(limits=4):
        labels = MiniBatchKMeans(n_clusters=size, random_state=seed, n_init=5, batch_size=512).fit_predict(vectors)
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=6000)
    try:
        matrix = normalize(tfidf.fit_transform(phrases))
    except ValueError:
        names = {label: f"Cluster {label + 1}" for label in np.unique(labels)}
    else:
        terms = tfidf.get_feature_names_out()
        baseline = np.asarray(matrix.mean(axis=0)).ravel()
        names = {}
        for label in np.unique(labels):
            salience = np.asarray(matrix[labels == label].mean(axis=0)).ravel() - baseline
            names[label] = ", ".join(terms[np.argsort(-salience, kind="stable")[:4]])
    return negative.assign(topic_id=labels, terms=[names[label] for label in labels])[columns]
