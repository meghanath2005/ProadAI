"""Synthetic fixtures test serving, point-in-time NLP and citation rejection."""

import csv
import io
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.explainability.shapley import product_factors
from src.features.snapshots import build_snapshots, chronological_splits
from src.nlp.aspects import analyze_aspects
from src.preprocessing.reviews import clean_review, product_metadata
from src.preprocessing.storage import store_sample
from src.rag.blueprint import GeneratedActions, Recommendation, validate_actions

ASIN = "SYNTH00001"


def test_mixed_sentiment_is_attributed_to_each_aspect():
    reviews = pd.DataFrame([{"review_id": "fixture", "review_text": "The sound quality is fantastic, but the battery drains quickly and the build quality is awful."}])
    mentions = analyze_aspects(reviews)
    labels = set(mentions[["aspect", "sentiment"]].itertuples(index=False, name=None))
    assert {("sound_quality", "positive"), ("battery_life", "negative"), ("build_quality", "negative")} <= labels


def test_aspect_and_embedding_features_cannot_see_future():
    config = {"snapshots_every_days": 7, "label_horizon_days": 30, "min_history_reviews": 1,
              "min_future_reviews": 1, "rating_drop": .4, "negative_share": .30}
    as_of = pd.Timestamp("2020-04-01", tz="UTC")
    dates = pd.to_datetime(["2020-02-01", "2020-03-25", "2020-04-02"], utc=True)
    reviews = pd.DataFrame({"review_id": ["a", "b", "c"], "parent_asin": ASIN, "review_timestamp": dates,
                            "rating": [4, 4, 1], "verified_purchase": True})
    aspects = pd.DataFrame({"review_id": ["a", "b", "c"], "aspect": ["battery_life"] * 3,
                            "sentiment": ["positive", "positive", "negative"]})
    embedding = pd.DataFrame([[1, 0], [0, 1], [-1, 0]], index=["a", "b", "c"])
    actual = build_snapshots(reviews, config, aspects=aspects, embeddings=embedding, as_of=as_of).iloc[0]
    assert actual["battery_life_complaint_share_30d"] == 0
    assert actual["aspect_sentiment_change"] != actual["aspect_sentiment_change"]  # No reviews in the preceding 30-day window.
    assert np.isclose(actual["semantic_drift_30_90"], 1)
    assert pd.isna(actual["target"])


def test_citations_must_match_review_aspect_and_direction():
    evidence = [{"review_id": "actual", "aspects": [{"aspect": "battery_life", "sentiment": "negative"}]}]
    fields = {"aspect": "battery_life", "action": "Run timed battery playback tests.",
              "rationale": "The cited review reports fast battery drain."}
    valid = Recommendation(category="quality_check", review_ids=["actual"], **fields)
    assert validate_actions(GeneratedActions(recommendations=[valid]), evidence).recommendations == [valid]
    fabricated = valid.model_copy(update={"review_ids": ["fabricated"]})
    wrong_direction = valid.model_copy(update={"category": "preserve"})
    for invalid in (fabricated, wrong_direction):
        with pytest.raises(ValueError, match="Every citation"):
            validate_actions(GeneratedActions(recommendations=[invalid]), evidence)


def test_shap_factors_add_to_calibrated_probability():
    class SyntheticPredictor:
        features = ["a", "b"]

        def predict(self, rows):
            return np.asarray(rows).sum(axis=1) / 10

    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 3.0, 2.0]})
    output = product_factors(SyntheticPredictor(), frame.iloc[:2], frame.iloc[[2]], 42)
    contributions = [value["contribution"] for value in output["factors"]]
    assert output["base_probability"] + sum(contributions) == pytest.approx(output["prediction"])


def test_api_products_blueprint_and_csv(tmp_path):
    timestamp = int(datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    product = product_metadata({"parent_asin": ASIN, "title": "Synthetic fixture headphones"})
    review = clean_review({"rating": 2, "text": "The battery drains quickly and the fit is comfortable.", "timestamp": timestamp}, ASIN)
    review["suspicious_review"] = False
    store_sample(tmp_path, [product], [review], {})
    analyze_aspects(pd.DataFrame([review])).to_parquet(tmp_path / "aspects.parquet", index=False)
    application = create_app(tmp_path, tmp_path / "models", "checklist")
    with TestClient(application) as client:
        assert client.get("/health").json()["status"] == "ready"
        assert client.get("/products", params={"q": "fixture"}).json()[0]["parent_asin"] == ASIN
        assert client.get(f"/products/{ASIN}/prediction").json()["status"] == "model_unavailable"
        assert client.post("/analyze-product", json={"product": f"https://www.amazon.in/dp/{ASIN}"}).status_code == 200
        assert client.post("/analyze-product", json={"product": f"https://amazon.in.example/dp/{ASIN}"}).status_code == 422
        blueprint = client.post("/generate-blueprint", json={"product": ASIN}).json()
        assert blueprint["recommendations"]
        assert all(item["review_ids"] == [review["review_id"]] for item in blueprint["recommendations"])
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(("rating", "review_text", "timestamp"))
        writer.writerow((2, "Battery drains quickly.", "2023-05-12T00:00:00Z"))
        result = client.post("/analyze-product/csv", files={"file": ("test.csv", buffer.getvalue(), "text/csv")})
        assert result.status_code == 200
        assert result.json()["valid_reviews"] == 1
        assert client.get("/overview").json()["watchlist"] == []
        service = application.state.service
        service.snapshots = pd.DataFrame({"review_count_90d": [17]}, index=[ASIN])
        class ConstantRisk:
            def predict(self, frame):
                return np.array([0.51])

        service.model = ConstantRisk()
        overview = client.get("/overview").json()
        assert overview["high_risk_products"] == overview["forecast_products"] == 1
        assert overview["watchlist"] == [{"parent_asin": ASIN, "product_title": "Synthetic fixture headphones",
                                          "reviews": 17, "probability": 0.51,
                                          "image": None, "market": "US", "as_of": None}]


def test_recent_windows_keep_the_label_embargo():
    dates = pd.date_range("2021-01-01", periods=120, freq="7D", tz="UTC")
    frame = pd.DataFrame({"as_of": dates, "label_until": dates + pd.Timedelta(days=30),
                          "target": np.arange(len(dates)) % 2})
    splits = chronological_splits(frame, recent_weeks=10)
    assert len(splits["test"]) == 10
    assert splits["train"].as_of.max() > dates[-1] - pd.Timedelta(weeks=36)
    parts = list(splits.values())
    for earlier, later in zip(parts, parts[1:]):
        assert earlier.label_until.max() < later.as_of.min()
