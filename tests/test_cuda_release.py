"""Opt-in CUDA integration test using only synthetic fixtures in pytest temp storage."""

import os

import numpy as np
import pandas as pd
import pytest

from src.forecasting.inference import RiskModel
from src.pipeline import dataset_fingerprint, run_forecasting, write_json


@pytest.mark.skipif(os.environ.get("PROADAI_TEST_CUDA") != "1", reason="requires a local CUDA test environment")
def test_cuda_trains_calibrates_and_publishes(tmp_path):
    config = {"sample_reviews": 3000, "snapshots_every_days": 7, "label_horizon_days": 30,
              "min_history_reviews": 10, "min_future_reviews": 5, "rating_drop": .4, "negative_share": .30,
              "risk_threshold": .5, "seed": 42}
    rng = np.random.default_rng(config["seed"])
    rows = []
    for product in range(5):
        for day in range(0, 730, 2):
            negative = (day // 18 + product) % 4 == 0
            rating = 2 if negative else 5
            timestamp = pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=day)
            rows.append({"review_id": f"fixture-{product}-{day}", "parent_asin": f"SYNTH{product}",
                         "rating": rating, "review_timestamp": timestamp, "verified_purchase": day % 6 != 0})
    reviews = pd.DataFrame(rows)
    data = tmp_path / "data"
    data.mkdir()
    reviews.to_parquet(data / "reviews.parquet", index=False)
    reviews[["review_id"]].assign(aspect="battery_life", sentiment=np.where(reviews["rating"].eq(2), "negative", "positive")).to_parquet(
        data / "aspects.parquet", index=False)
    np.savez_compressed(data / "embeddings.npz", vectors=rng.normal(size=(len(reviews), 8)).astype(np.float32),
                        review_ids=reviews["review_id"].to_numpy(dtype=str))
    write_json(data / "quality.json", {"dataset_id": dataset_fingerprint(reviews), "sample_kind": "local_files",
                                      "review_scan_limit_reached": False, "product_history_truncated": False})
    models = tmp_path / "models"
    output = tmp_path / "run"
    result = run_forecasting(data, models, output, config, tmp_path / "tracking")
    assert result["status"] == "trained"
    directory = models / result["artifacts"]
    model = RiskModel(directory / "models.joblib")
    probabilities = model.predict(pd.read_parquet(directory / "latest_snapshots.parquet"))
    assert len(probabilities) == 5
    assert np.all((0 <= probabilities) & (probabilities <= 1))
    assert (output / "shap_summary.html").is_file()
    assert (directory / "cuda_mlp.pt").is_file()
