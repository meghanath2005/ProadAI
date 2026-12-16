"""Store validated review records in DuckDB and publish Parquet exports."""

import json
from pathlib import Path

import duckdb
import pandas as pd

PRODUCT_COLUMNS = {
    "parent_asin": "VARCHAR PRIMARY KEY", "product_title": "VARCHAR NOT NULL",
    "categories": "VARCHAR[]", "product_features": "VARCHAR[]", "price": "DOUBLE",
}
REVIEW_COLUMNS = {
    "review_id": "VARCHAR PRIMARY KEY", "parent_asin": "VARCHAR NOT NULL REFERENCES products(parent_asin)",
    "rating": "TINYINT NOT NULL CHECK (rating BETWEEN 1 AND 5)", "review_text": "VARCHAR NOT NULL",
    "review_title": "VARCHAR NOT NULL", "review_timestamp": "TIMESTAMPTZ NOT NULL",
    "verified_purchase": "BOOLEAN", "helpful_vote": "BIGINT", "suspicious_review": "BOOLEAN NOT NULL",
}


def store_sample(folder: Path, products: list, reviews: list, quality: dict) -> Path:
    """Build a fresh database, then publish it once validation and exports pass."""
    if not reviews:
        raise ValueError("No valid reviews matched the headphone metadata in this sample.")
    folder.mkdir(parents=True, exist_ok=True)
    database = folder / "reviews.duckdb"
    staging = folder / "reviews.staging.duckdb"
    staging.unlink(missing_ok=True)
    with duckdb.connect(str(staging)) as db:
        for table, columns, rows in (("products", PRODUCT_COLUMNS, products), ("reviews", REVIEW_COLUMNS, reviews)):
            schema = ", ".join(f"{name} {dtype}" for name, dtype in columns.items())
            db.execute(f"CREATE TABLE {table} ({schema})")
            frame = pd.DataFrame(rows, columns=list(columns))
            if table == "reviews":
                frame["helpful_vote"] = pd.array([row["helpful_vote"] for row in rows], dtype="Int64")
            db.register("incoming", frame)
            db.execute(f"INSERT INTO {table} SELECT * FROM incoming")
            db.unregister("incoming")
            db.table(table).write_parquet(str(folder / f"{table}.staging.parquet"))
    for table in ("products", "reviews"):
        (folder / f"{table}.staging.parquet").replace(folder / f"{table}.parquet")
    quality_path = folder / "quality.staging.json"
    quality_path.write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")
    quality_path.replace(folder / "quality.json")
    staging.replace(database)
    return database
