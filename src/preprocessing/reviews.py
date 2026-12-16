"""Validate and join a bounded headphone review sample."""

import hashlib
import html
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

HEADPHONES = re.compile(r"\b(?:headphones?|headsets?|earphones?|earbud[s]?|ear buds?)\b", re.I)
ACCESSORY = re.compile(
    r"\b(?:replacement|ear ?pads?|ear ?tips?|carrying case|charging case|adapters?|"
    r"wall mount|headphone stand|headset holder|stand for|holder for|case for|protective case|storage case|"
    r"silicone case|case cover|cable for|compatible with)\b", re.I
)
HTML_TAG = re.compile(r"</?[A-Za-z][^<>]*>")
SPACE = re.compile(r"\s+")


def clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKC", html.unescape(value))
    return SPACE.sub(" ", HTML_TAG.sub(" ", value)).strip()


def product_metadata(record: dict) -> dict | None:
    product_id = clean_text(record.get("parent_asin"))
    title = clean_text(record.get("title"))
    categories = record.get("categories")
    categories = [clean_text(item) for item in categories if isinstance(item, str)] if isinstance(categories, list) else []
    if not product_id or not title or ACCESSORY.search(title):
        return None
    if not any(HEADPHONES.search(value) for value in [title, *categories]):
        return None
    features = record.get("features")
    try:
        price = float(record.get("price"))
    except (ValueError, TypeError, OverflowError):
        price = None
    if price is not None and (not math.isfinite(price) or price < 0):
        price = None
    return {
        "parent_asin": product_id,
        "product_title": title,
        "categories": categories,
        "product_features": [clean_text(value) for value in features if isinstance(value, str)] if isinstance(features, list) else [],
        "price": price,
    }


def clean_review(record: dict, product_id: str) -> dict | None:
    try:
        rating = float(record["rating"])
        if isinstance(record["rating"], bool) or rating not in (1, 2, 3, 4, 5):
            return None
        timestamp = datetime.fromtimestamp(int(record["timestamp"]) / 1000, tz=timezone.utc)
        if timestamp.year < 1995 or timestamp > datetime.now(timezone.utc):
            return None
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return None
    body = clean_text(record.get("text"))
    title = clean_text(record.get("title"))
    reviewer = clean_text(record.get("user_id"))
    key = json.dumps([product_id, reviewer, timestamp.isoformat(), rating, title.casefold(), body.casefold()])
    verified = record.get("verified_purchase")
    votes = record.get("helpful_vote")
    return {
        "review_id": hashlib.sha256(key.encode()).hexdigest(),
        "parent_asin": product_id,
        "rating": int(rating),
        "review_text": body,
        "review_title": title,
        "review_timestamp": timestamp,
        "verified_purchase": verified if isinstance(verified, bool) else None,
        "helpful_vote": votes if type(votes) is int and 0 <= votes <= 2 ** 63 - 1 else None,
    }


def build_sample(metadata_path: Path, reviews_path: Path, limit: int, scan_limit: int | None,
                 cohort_products: int | None = None, min_catalog_ratings: int = 0) -> tuple[list, list, dict]:
    """Prefer products with long review histories and cap the output size."""
    from src.ingestion.amazon import json_records

    if limit <= 0 or (scan_limit is not None and scan_limit <= 0):
        raise ValueError("Review and scan limits must be positive.")
    counts: Counter = Counter(dict.fromkeys(("metadata_scanned", "malformed_metadata", "reviews_scanned",
                                             "malformed_reviews", "unmatched_reviews", "invalid_matched_reviews",
                                             "duplicate_reviews"), 0))
    products = {}
    for raw in json_records(metadata_path):
        counts["metadata_scanned"] += 1
        if raw is None:
            counts["malformed_metadata"] += 1
            continue
        if min_catalog_ratings:
            try:
                if int(raw.get("rating_number") or 0) < min_catalog_ratings:
                    continue
            except (TypeError, ValueError, OverflowError):
                continue
        product = product_metadata(raw)
        if product:
            products.setdefault(product["parent_asin"], product)
    counts["matching_metadata_products"] = len(products)
    if cohort_products:
        cohort = sorted(products, key=lambda asin: hashlib.sha256(asin.encode()).digest())[:cohort_products]
        products = {asin: products[asin] for asin in cohort}
    counts["cohort_metadata_products"] = len(products)

    seen = set()
    by_product: dict[str, list[dict]] = defaultdict(list)
    # In full-file mode, avoid decoding the JSON body for products outside the fixed cohort.
    parent_ids = {asin.encode() for asin in products} if cohort_products and scan_limit is None else None
    for raw in islice(json_records(reviews_path, parent_ids), scan_limit):
        counts["reviews_scanned"] += 1
        if raw is None:
            counts["malformed_reviews"] += 1
            continue
        product_id = raw.get("parent_asin")
        if not isinstance(product_id, str) or product_id not in products:
            counts["unmatched_reviews"] += 1
            continue
        review = clean_review(raw, product_id)
        if review is None:
            counts["invalid_matched_reviews"] += 1
        elif review["review_id"] in seen:
            counts["duplicate_reviews"] += 1
        else:
            seen.add(review["review_id"])
            by_product[product_id].append(review)

    counts["valid_matched_reviews"] = len(seen)
    for reviews in by_product.values():
        reviews.sort(key=lambda row: (row["review_timestamp"], row["review_id"]))
    eligible = sorted(
        by_product,
        key=lambda key: (-(by_product[key][-1]["review_timestamp"] - by_product[key][0]["review_timestamp"]).days,
                         -len(by_product[key]), key),
    )
    selected_products, selected_reviews = [], []
    for key in eligible:
        reviews = by_product[key]
        available = limit - len(selected_reviews)
        if available == 0:
            break
        if len(reviews) > available and selected_reviews:
            continue
        # A single oversized product can contribute a contiguous trailing block.
        reviews = reviews[-available:]
        repeated = Counter(row["review_text"].casefold() for row in reviews if len(row["review_text"]) >= 25)
        for row in reviews:
            row["suspicious_review"] = repeated[row["review_text"].casefold()] > 1
        selected_products.append(products[key])
        selected_reviews.extend(reviews)

    counts["products"] = len(selected_products)
    counts["reviews"] = len(selected_reviews)
    counts["missing_text"] = sum(not row["review_text"] for row in selected_reviews)
    counts["missing_verified_purchase"] = sum(row["verified_purchase"] is None for row in selected_reviews)
    counts["verified_purchases"] = sum(row["verified_purchase"] is True for row in selected_reviews)
    counts["suspicious_reviews"] = sum(row["suspicious_review"] for row in selected_reviews)
    report = dict(counts)
    report["review_scan_limit_reached"] = counts["reviews_scanned"] == scan_limit
    report["review_scan_scope"] = "cohort-filtered rows" if parent_ids is not None else "all rows"
    report["product_history_truncated"] = any(
        row_count > limit for row_count in (len(by_product[product["parent_asin"]]) for product in selected_products)
    )
    known = counts["reviews"] - counts["missing_verified_purchase"]
    report["verified_share_among_known"] = counts["verified_purchases"] / known if known else None
    if selected_reviews:
        timestamps = [row["review_timestamp"] for row in selected_reviews]
        report["first_review_at"] = min(timestamps).isoformat()
        report["last_review_at"] = max(timestamps).isoformat()
    return selected_products, selected_reviews, report
