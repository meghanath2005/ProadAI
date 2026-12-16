"""Load a small prejoined public Amazon Reviews 2023 extract for the text pilot."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from src.preprocessing.reviews import clean_review, product_metadata

SAMPLE_REPO = "debolut/amazon-reviews-2023-sampled-electronics"
SAMPLE_URL = f"https://huggingface.co/datasets/{SAMPLE_REPO}/resolve/main/data/train-00000-of-00001.parquet"


def get_sample(path: Path, expected_sha256: str) -> Path:
    """Cache and verify the public sample with an upper bound of 5 MiB."""
    if path.is_file():
        if path.stat().st_size > 5 * 1024 ** 2:
            raise ValueError("The cached Electronics extract exceeds the 5 MiB budget.")
        payload = path.read_bytes()
    else:
        with urlopen(SAMPLE_URL, timeout=45) as response:
            payload = response.read(5 * 1024 ** 2 + 1)
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Unexpected checksum for the Electronics extract.")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".download")
        partial.write_bytes(payload)
        partial.replace(path)
    return path


def headphone_reviews(path: Path) -> pd.DataFrame:
    """Filter the prejoined extract by category and clean records for text classification."""
    rows = []
    for source in pd.read_parquet(path).to_dict("records"):
        product_id = source["parent_asin"]
        categories = source["product_categories"]
        if not isinstance(categories, str) or "Headphones & Earbuds" not in categories.split(" > "):
            continue
        product = product_metadata({"parent_asin": product_id, "title": source["product_title"],
                                    "categories": categories.split(" > ")})
        if product is None:
            continue
        review = clean_review({**source, "title": source["review_title"], "text": source["review_text"]}, product_id)
        if review:
            rows.append(review)
    if not rows:
        raise ValueError("No headphone reviews were identified in the public extract.")
    return pd.DataFrame(rows).drop_duplicates("review_id")
