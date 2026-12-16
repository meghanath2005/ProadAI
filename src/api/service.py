"""Coordinate persisted product data, risk inference and review evidence."""

import json
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.api.store import ReviewStore
from src.explainability.shapley import product_factors
from src.forecasting.inference import RiskModel
from src.nlp.embeddings import ReviewEncoder
from src.rag.blueprint import make_blueprint
from src.rag.providers import Generator
from src.rag.retrieval import ReviewIndex

ROOT = Path(__file__).resolve().parents[2]
LOOKUP = "sound bass comfort fit noise cancellation charging battery durability broken microphone bluetooth pairing value design packaging warranty"


class IntelligenceService:
    def __init__(self, data: Path, models: Path, provider: str):
        self.store = ReviewStore(data)
        self.models = models
        self.index = None
        self.encoder = None
        self.model = None
        self.snapshots = None
        self.background = None
        self.metrics = None
        self.provider = None if provider == "checklist" else Generator(provider)
        self.config = json.loads((ROOT / "configs" / "production.json").read_text(encoding="utf-8"))
        self.quality = self.load_json(data / "quality.json") or {}
        self.images = self.load_json(data / "images.json") or {}
        self.uk_asins = set(self.quality.get("uk_asins", []))
        self.run = self.load_json(models / "manifest.json") or {}
        if (data / "embeddings.npz").is_file():
            self.index = ReviewIndex(data, url=os.environ.get("QDRANT_URL") or None, api_key=os.environ.get("QDRANT_API_KEY"))
            path = ROOT / "models" / "pretrained" / "minilm" if self.index.encoder_method == "minilm" else None
            if path is None or path.is_dir():
                self.encoder = ReviewEncoder(path)
        if self.run.get("status") == "trained" and self.run.get("dataset_id") == self.quality.get("dataset_id"):
            self.models = models / self.run.get("artifacts", "")
            self.model = RiskModel(self.models / "models.joblib")
            self.snapshots = pd.read_parquet(self.models / "latest_snapshots.parquet").set_index("parent_asin", drop=False)
            self.background = pd.read_parquet(self.models / "background.parquet")
            self.metrics = self.load_json(self.models / "metrics.json")
            self.config.update(self.run.get("config", {}))

    @staticmethod
    def load_json(path: Path) -> dict | None:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def close(self) -> None:
        if self.index is not None:
            self.index.close()

    def market(self, key):
        return "UK" if key in self.uk_asins else "US"

    @lru_cache(maxsize=2048)
    def prediction(self, product_id: str) -> dict:
        if self.model is None:
            return {"status": "model_unavailable", "reason": self.run.get("reason", "Train from product-complete review histories to publish a 30-day model.")}
        if product_id not in self.snapshots.index:
            return {"status": "insufficient_data", "reason": "The product has too few reviews in the trailing 90 days."}
        snapshot = self.snapshots.loc[[product_id]]
        probability = float(self.model.predict(snapshot)[0])
        risk = "high" if probability >= self.config["risk_threshold"] else "medium" if probability >= self.config["medium_risk_threshold"] else "low"
        return {"status": "ready", "probability": probability, "risk_level": risk, "as_of": snapshot.iloc[0]["as_of"],
                "market": self.market(product_id),
                "horizon_days": self.config["label_horizon_days"], "model": self.model.name,
                "reviews_90d": int(snapshot.iloc[0]["review_count_90d"])}

    @lru_cache(maxsize=128)
    def explanation(self, product_id: str) -> dict:
        prediction = self.prediction(product_id)
        if prediction["status"] != "ready":
            return prediction
        output = product_factors(self.model, self.background, self.snapshots.loc[[product_id]], self.config["seed"])
        for factor in output["factors"][:6]:
            name = factor["feature"]
            if "_complaint_" in name:
                aspect = name.split("_complaint_", 1)[0]
                factor["supporting_reviews"] = self.evidence(product_id, aspect.replace("_", " "), 3)
        return {"status": "ready", "method": "Permutation SHAP on calibrated probability", **output}

    def evidence(self, product_id: str, query: str, limit: int = 10) -> list[dict]:
        candidates = self.store.candidates(product_id)
        if self.index is None:
            self.index = ReviewIndex(self.store.folder)
        reviews = self.index.search(query, candidates, self.encoder, product_id, limit)
        tags = defaultdict(list)
        for tag in self.store.tags(product_id, [row["review_id"] for row in reviews]):
            if len(tags[tag["review_id"]]) < 8:
                tags[tag["review_id"]].append({"aspect": tag["aspect"], "sentiment": tag["sentiment"], "excerpt": tag["clause"][:320]})
        return [{"review_id": row["review_id"], "rating": row["rating"], "excerpt": row["review_text"][:450],
                 "review_timestamp": row["review_timestamp"], "aspects": tags[row["review_id"]]} for row in reviews]

    def blueprint(self, product: dict, query: str = "") -> dict:
        product_id = product["parent_asin"]
        search_query = f"{query} {query} {query} {LOOKUP}" if query else LOOKUP
        evidence = self.evidence(product_id, search_query)
        aspects = self.store.sentiment(product_id)["aspects"]
        insights = {
            "strengths": [row for row in aspects if row["sentiment"] == "positive"][:5],
            "complaints": [row for row in aspects if row["sentiment"] == "negative"][:5],
        }
        return make_blueprint({**product, **insights}, self.prediction(product_id), evidence, self.provider)
