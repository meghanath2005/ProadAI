"""Fuse product-scoped lexical and Qdrant vector results."""

import threading
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models
from sklearn.feature_extraction.text import TfidfVectorizer


class ReviewIndex:
    def __init__(self, data: Path, url: str | None = None, api_key: str | None = None):
        self.client = QdrantClient(url=url, api_key=api_key, timeout=10) if url else QdrantClient(":memory:")
        self.lock = threading.RLock()
        self.collection = None
        self.encoder_method = None
        path = data / "embeddings.npz"
        if not path.is_file():
            return
        with np.load(path, allow_pickle=False) as archive:
            vectors = archive["vectors"]
            review_ids = archive["review_ids"]
            products = archive["parent_asin"]
            self.encoder_method = archive["method"].item()
            self.collection = f"headphone_reviews_{archive['dataset_id'].item()}"
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(self.collection,
                                              vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE))
            if self.client.count(self.collection, exact=True).count != len(review_ids):
                for start in range(0, len(vectors), 256):
                    batch = slice(start, start + 256)
                    points = [models.PointStruct(id=str(uuid5(NAMESPACE_URL, review_id)), vector=vector.tolist(),
                                                 payload={"review_id": review_id, "parent_asin": asin})
                              for review_id, asin, vector in zip(review_ids[batch], products[batch], vectors[batch], strict=True)]
                    self.client.upsert(self.collection, points=points, wait=True)

    def close(self) -> None:
        self.client.close()

    def search(self, query: str, rows: list[dict], encoder, product_id: str, limit: int) -> list[dict]:
        if not rows:
            return []
        candidates = {entry["review_id"]: entry for entry in rows}
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=20000)
        try:
            matrix = vectorizer.fit_transform([entry["review_text"] for entry in rows])
        except ValueError:
            lexical = []
        else:
            relevance = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
            lexical = [rows[index]["review_id"] for index in np.argsort(-relevance, kind="stable")[:limit * 4]
                       if relevance[index] > 0]
        vector = []
        if self.collection is not None and encoder is not None:
            with self.lock:
                values = encoder.encode([query])[0].tolist()
                matches = self.client.query_points(
                    self.collection, query=values,
                    query_filter=models.Filter(must=[models.FieldCondition(key="parent_asin", match=models.MatchValue(value=product_id))]),
                    limit=limit * 4, with_payload=True,
                ).points
            vector = [point.payload["review_id"] for point in matches if point.payload["review_id"] in candidates]
        fused: dict[str, float] = {}
        for result in (lexical, vector):
            for rank, review_id in enumerate(result, 1):
                fused[review_id] = fused.get(review_id, 0) + 1 / (50 + rank)
        if not fused:
            return []
        ranked = sorted(fused, key=lambda key: (-fused[key], key))
        return [candidates[key] for key in ranked[:limit]]
