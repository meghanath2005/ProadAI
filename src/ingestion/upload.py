"""Validate a bounded CSV batch and summarize product reviews for the upload flow."""

import io
from collections import Counter

import pandas as pd

from src.nlp.aspects import analyze_aspects
from src.preprocessing.reviews import clean_review

MAX_CSV_BYTES = 2 * 1024 ** 2
MAX_CSV_ROWS = 5000


def analyze_csv(payload: bytes) -> dict:
    if len(payload) > MAX_CSV_BYTES:
        raise ValueError("CSV exceeds the 2 MiB upload limit.")
    raw = pd.read_csv(io.BytesIO(payload), nrows=MAX_CSV_ROWS + 1, encoding="utf-8-sig")
    if len(raw) > MAX_CSV_ROWS:
        raise ValueError("CSV exceeds the 5,000-row upload limit.")
    if not {"rating", "review_text", "timestamp"}.issubset(raw.columns):
        raise ValueError("CSV must include rating, review_text and timestamp columns.")
    timestamps = pd.to_numeric(raw["timestamp"], errors="coerce")
    dates = pd.to_datetime(raw["timestamp"].where(timestamps.isna()), errors="coerce", utc=True)
    dates_ms = dates.astype("int64") // 10 ** 6
    raw["timestamp"] = timestamps.where(timestamps.notna(), dates_ms.where(dates.notna()))
    records = {}
    for row in raw.to_dict("records"):
        verified = str(row.get("verified_purchase", "")).strip().lower()
        product_id = str(row.get("parent_asin", "UPLOADED"))
        review = clean_review({**row, "text": row["review_text"], "title": row.get("review_title", ""),
                               "verified_purchase": {"true": True, "false": False, "1": True, "0": False}.get(verified)}, product_id)
        if review:
            records.setdefault(review["review_id"], review)
    if not records:
        raise ValueError("CSV contains no valid reviews.")
    frame = pd.DataFrame(records.values())
    aspects = analyze_aspects(frame)
    return {"valid_reviews": len(frame), "invalid_or_duplicate": len(raw) - len(frame),
            "average_rating": float(frame["rating"].mean()), "ratings": dict(Counter(frame["rating"])),
            "aspects": aspects.groupby(["aspect", "sentiment"])["review_id"].nunique().rename("reviews").reset_index().to_dict("records"),
            "prediction": {"status": "insufficient_data", "reason": "Uploaded batches are exploratory and excluded from the trained forecast cohort."}}
