"""Tests using explicitly synthetic records. Fixtures never feed pilot metrics."""

import json
from datetime import datetime, timezone

import duckdb
import pandas as pd

from src.features.snapshots import build_snapshots, chronological_splits
from src.ingestion.amazon import json_records
from src.preprocessing.reviews import build_sample
from src.preprocessing.storage import store_sample


def write_records(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def test_ingestion_deduplicates_validates_and_writes(tmp_path):
    timestamp = int(datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    record = {"parent_asin": "SYNTH1", "rating": 4, "timestamp": timestamp,
              "title": " OK ", "text": "<b>Works</b> &amp; fits", "user_id": "fixture-user",
              "verified_purchase": True, "helpful_vote": 0}
    metadata = write_records(tmp_path / "metadata.jsonl", [
        {"parent_asin": "SYNTH1", "title": "Synthetic wired headphones", "price": "17.95"},
        {"parent_asin": "SYNTH2", "title": "Replacement case for headphones"},
    ])
    reviews = write_records(tmp_path / "reviews.jsonl", [record, record, {**record, "rating": 9},
                                                         {**record, "parent_asin": "SYNTH2"}])
    products, cleaned, quality = build_sample(metadata, reviews, 10, 10)
    assert quality["duplicate_reviews"] == quality["invalid_matched_reviews"] == quality["unmatched_reviews"] == 1
    assert quality["verified_share_among_known"] == 1
    database = store_sample(tmp_path / "processed", products, cleaned, quality)
    with duckdb.connect(str(database), read_only=True) as db:
        assert db.sql("SELECT review_text, price FROM reviews JOIN products USING (parent_asin)").fetchall() == [("Works & fits", 17.95)]
    assert len(pd.read_parquet(database.parent / "reviews.parquet")) == 1


def test_prefix_drops_truncated_last_line(tmp_path):
    prefix = tmp_path / "reviews.prefix.jsonl"
    prefix.write_bytes(b'{"rating": 5}\nmalformed\n{"rating": ')
    assert list(json_records(prefix)) == [{"rating": 5}, None]


def test_snapshot_features_exclude_future_reviews_and_retrospective_columns():
    as_of = pd.Timestamp("2020-04-01", tz="UTC")
    ratings = [(as_of - pd.Timedelta(days=90), 1), (as_of, 5),
               (as_of + pd.Timedelta(days=1), 2), (as_of + pd.Timedelta(days=30), 2)]
    data = pd.DataFrame([{"parent_asin": "SYNTH1", "review_timestamp": date, "rating": rating,
                          "verified_purchase": True, "helpful_vote": 99999, "price": 888}
                         for date, rating in ratings])
    config = {"snapshots_every_days": 7, "label_horizon_days": 30, "min_history_reviews": 1,
              "min_future_reviews": 2, "rating_drop": .4, "negative_share": .30}
    row = build_snapshots(data, config).iloc[0]
    assert row["as_of"] == as_of
    assert row["review_count_90d"] == 1
    assert row["mean_rating_90d"] == 5
    assert row["target"] == 1
    assert "price" not in row.index and "helpful_vote" not in row.index


def test_embargo_uses_shared_product_dates():
    dates = pd.date_range("2019-01-01", periods=50, freq="7D", tz="UTC")
    snapshots = pd.DataFrame([{"as_of": date, "label_until": date + pd.Timedelta(days=30),
                               "parent_asin": f"SYNTH{target}", "target": target}
                              for date in dates for target in (0, 1)])
    splits = list(chronological_splits(snapshots).values())
    assert all(left["label_until"].max() < right["as_of"].min() for left, right in zip(splits, splits[1:]))
    assert all(split.groupby("as_of").size().eq(2).all() for split in splits)
