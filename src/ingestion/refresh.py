"""Build a refresh without changing the existing production database."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.ingestion.amazon import json_records
from src.preprocessing.reviews import clean_review, clean_text, product_metadata
from src.preprocessing.storage import store_sample

UK_URL = "https://www.kaggle.com/api/v1/datasets/download/jankirathore/amazon-co-uk-earphone-review-data"
UK_SHA = "4f3f3b15dc1d167719589b38df8b66ee22ac414e60a00e6279829bbe2bc31ba3"


def uk_sample(raw: Path):
    path = raw / "jankirathore.zip"
    if not path.exists():
        with urlopen(UK_URL, timeout=60) as stream:
            data = stream.read(4_000_000)
        if sha256(data).hexdigest() != UK_SHA:
            raise ValueError("UK archive changed. Verify the new version before import.")
        path.write_bytes(data)
    if sha256(path.read_bytes()).hexdigest() != UK_SHA:
        raise ValueError("Unexpected UK archive")
    with ZipFile(path) as z:
        with z.open("amazon-review-data.csv") as stream:
            df = pd.read_csv(stream, nrows=15000, keep_default_na=False)
    # Exclude an anomalous 2011-era block with a different date format on a modern earbud listing.
    df = df[df.reviewTime.str.fullmatch(r"\d{1,2}-[A-Za-z]{3}-\d{2}")].copy()
    df = df[df.productTitle.str.contains(r"earbud|earphone|headphone|headset|^Apple (?:New )?(?:AirPods|EarPods)|in-ear|^JBuds",case=False)]
    df = df[~df.productTitle.str.contains(r"cover|compatible with|charger|case for|replacement|clear case|charging stand|cleaning|ear tips|^case ",case=False)]
    df["date"] = pd.to_datetime(df.reviewTime, format="%d-%b-%y", utc=True)
    # Syndicated variant reviews must not count toward eligibility multiple times.
    df = df.drop_duplicates(["date", "reviewTitle", "reviewText", "overall"])
    products, rows = {}, []
    for r in df.itertuples():
        if not re.fullmatch("[A-Z0-9]{10}", r.asin):
            continue
        review = clean_review(dict(title=r.reviewTitle, text=r.reviewText, timestamp=r.date.value // 10**6,
                                   rating=r.overall, verified_purchase=r.verified_purchase == "Verified Purchase"), r.asin)
        if review:
            products[r.asin] = dict(parent_asin=r.asin, product_title=clean_text(r.productTitle),
                                    categories=["Headphones"], product_features=[], price=None)
            rows.append(review)
    return products, rows


def refresh(root, data, run, config):
    from src.pipeline import run_nlp, write_json
    from src.forecasting.text_pilot import train_text_pilot
    import torch

    base = root / "data/processed/production"
    raw = root / "data/raw"
    products = pd.read_parquet(base / "products.parquet").to_dict("records")
    old = pd.read_parquet(base / "reviews.parquet")
    uk, sample = uk_sample(raw)
    existing = {p["parent_asin"] for p in products}
    assert not existing.intersection(uk)
    meta = {r["parent_asin"]: product_metadata(r) for r in json_records(raw / "recent_meta.jsonl")}
    eligible = set(meta) - existing - set(uk)
    # Select by volume only, before looking at ratings. Keep entire histories.
    recent = Counter()
    total = Counter()
    cutoff = old.review_timestamp.max() - pd.Timedelta(days=89)
    for r in json_records(raw / "recent_reviews.jsonl"):
        key = r["parent_asin"]
        if key in eligible:
            total[key] += 1
            if r["timestamp"] >= cutoff.value // 10**6:
                recent[key] += 1
    keys = sorted(k for k in recent if recent[k] >= 12 and total[k] <= 250)
    keys = sorted(keys, key=lambda k: sha256(k.encode()).digest())[:180]
    if len(keys) < 10:
        raise ValueError("Not enough new US histories")
    extra = {}
    for r in json_records(raw / "recent_reviews.jsonl", {k.encode() for k in keys}):
        row = clean_review(r, r["parent_asin"])
        if row:
            extra[row["review_id"]] = row
    fresh = list(extra.values()) + sample
    repeats = Counter((r["parent_asin"], r["review_text"].casefold()) for r in fresh)
    for r in fresh:
        r["suspicious_review"] = len(r["review_text"]) >= 25 and repeats[r["parent_asin"], r["review_text"].casefold()] > 1
    products += [meta[k] for k in keys] + list(uk.values())
    rows = old.to_dict("records") + fresh
    quality = dict(sample_kind="local_files", source="Amazon Reviews 2023 US + Amazon UK sample",
                   reviews=len(rows), products=len(products), uk_asins=sorted(uk), uk_reviews=len(sample),
                   new_us_reviews=len(extra), new_us_products=len(keys), review_scan_limit_reached=False,
                   product_history_truncated=False, uk_scope="sampled, excluded from forecast fitting")
    store_sample(data, products, rows, quality)
    images = json.loads((raw / "images.json").read_text())
    write_json(data / "images.json", {p["parent_asin"]: images[p["parent_asin"]] for p in products if p["parent_asin"] in images})
    cache = json.loads((base / "quality.json").read_text())
    assert cache["aspect_method"] == "deberta_absa" and cache["embedding_method"] == "minilm"
    reviews = pd.read_parquet(data / "reviews.parquet")
    if not (data / "embeddings.npz").exists():
        run_nlp(data, run, root / "evaluation/manual_aspects.json", root / "models/pretrained",
                config, "cuda", root / "data/processed/reviews.parquet", reuse=base)
    uk_rows = reviews[reviews.parent_asin.isin(uk)]
    train_text_pilot(uk_rows, run / "uk_text", config["seed"], [UK_URL])
    torch.cuda.empty_cache()
    return publish(root, data, run, config)


def publish(root, data, run, config):
    import torch
    from src.pipeline import run_forecasting, write_json
    from src.features.snapshots import build_snapshots
    from src.forecasting.inference import RiskModel

    config = dict(config, recent_weeks=10)
    quality = json.loads((data / "quality.json").read_text())
    reviews = pd.read_parquet(data / "reviews.parquet")
    uk_rows = reviews[reviews.parent_asin.isin(quality["uk_asins"])]
    models = root / "models" / run.name
    report = run_forecasting(data, models, run, config, root / "evaluation/tracking")
    assert report["status"] == "trained", report
    bundle = models / report["artifacts"]
    snapshots = pd.read_parquet(bundle / "latest_snapshots.parquet")
    with np.load(data / "embeddings.npz", allow_pickle=False) as vec:
        embedding = pd.DataFrame(vec["vectors"], index=vec["review_ids"]).reindex(uk_rows.review_id)
    aspects = pd.read_parquet(data / "aspects.parquet")
    uk_latest = build_snapshots(uk_rows, config, aspects=aspects[aspects.review_id.isin(uk_rows.review_id)],
                                embeddings=embedding, as_of=uk_rows.review_timestamp.max())
    latest = pd.concat([snapshots.assign(market="US"), uk_latest.assign(market="UK")], ignore_index=True)
    assert latest.parent_asin.is_unique and len(snapshots) > 24 and len(uk_latest) > 0
    latest.to_parquet(bundle / "latest_snapshots.parquet", index=False)
    scores = RiskModel(bundle / "models.joblib").predict(latest)
    assert np.isfinite(scores).all()
    summary = dict(run=run.name, gpu=torch.cuda.get_device_name(), data=data.name, reviews=len(reviews), products=quality["products"],
                   us=len(snapshots), uk=len(uk_latest), uk_reviews=len(uk_rows), high=int((scores>=.5).sum()),
                   cutoffs={k:str(g.as_of.max()) for k,g in latest.groupby("market")},model=report["model"])
    write_json(run / "refresh.json", summary)
    write_json(root / "models/active.json", summary)
    return summary
