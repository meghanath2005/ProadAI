"""Read-only DuckDB queries behind the product intelligence API."""

from pathlib import Path

import duckdb


class ReviewStore:
    def __init__(self, folder: Path):
        self.folder = folder
        self.database = folder / "reviews.duckdb"
        self.aspect_path = folder / "aspects.parquet"
        self.topic_path = folder / "topics.parquet"

    def rows(self, sql: str, inputs: list | None = None) -> list[dict]:
        with duckdb.connect(str(self.database), read_only=True, config={"threads": 2}) as connection:
            query = connection.execute(sql, inputs or [])
            columns = [field[0] for field in query.description]
            return [dict(zip(columns, row, strict=True)) for row in query.fetchall()]

    def overview(self) -> dict:
        return self.rows("""SELECT count(*) AS total_reviews, count(DISTINCT parent_asin) AS total_products,
                             round(avg(rating), 3) AS average_rating, count(*) FILTER (rating >= 4) AS positive_ratings,
                             count(*) FILTER (rating <= 2) AS negative_ratings,
                             count(*) FILTER (verified_purchase) AS verified_reviews, max(review_timestamp) AS data_as_of
                             FROM reviews""")[0]

    def products(self, term: str, limit: int, offset: int) -> list[dict]:
        return self.rows("""SELECT parent_asin, product_title, count(*) AS review_count, round(avg(rating), 3) AS average_rating
                             FROM reviews JOIN products USING (parent_asin)
                             WHERE contains(lower(product_title), lower(?)) OR contains(upper(parent_asin), upper(?))
                             GROUP BY parent_asin, product_title ORDER BY review_count DESC, parent_asin LIMIT ? OFFSET ?""",
                         [term, term, limit, offset])

    def product(self, product_id: str) -> dict | None:
        records = self.rows("""SELECT parent_asin, product_title, categories, product_features, price,
                               count(*) AS review_count, round(avg(rating),3) AS average_rating,
                               round(avg((rating <= 2)::INT), 4) AS negative_rating_share,
                               sum(verified_purchase::INT) AS verified_reviews, min(review_timestamp) AS first_review,
                               max(review_timestamp) AS latest_review
                               FROM reviews JOIN products USING (parent_asin) WHERE parent_asin=?
                               GROUP BY ALL""", [product_id])
        return records[0] if records else None

    def reviews(self, product_id: str, limit: int, offset: int = 0) -> list[dict]:
        return self.rows("""SELECT review_id, rating, review_title, review_text, review_timestamp, verified_purchase,
                             helpful_vote, suspicious_review FROM reviews WHERE parent_asin=?
                             ORDER BY review_timestamp DESC, review_id LIMIT ? OFFSET ?""", [product_id, limit, offset])

    def history(self, product_id: str) -> dict:
        ratings = self.rows("""SELECT rating, count(*) AS reviews FROM reviews WHERE parent_asin=?
                               GROUP BY rating ORDER BY rating""", [product_id])
        months = self.rows("""SELECT strftime(review_timestamp AT TIME ZONE 'UTC', '%Y-%m') AS month,
                               round(avg(rating), 3) AS average_rating, count(*) AS reviews
                               FROM reviews WHERE parent_asin=? GROUP BY month ORDER BY month""", [product_id])
        return {"distribution": ratings, "months": months}

    def sentiment(self, product_id: str) -> dict:
        if not self.aspect_path.is_file():
            return {"status": "pending_nlp", "aspects": [], "topics": []}
        aspects = self.rows("""SELECT a.aspect, a.sentiment, count(DISTINCT a.review_id) AS reviews,
                                round(avg(a.confidence),3) AS mean_confidence
                                FROM read_parquet(?) a JOIN reviews r ON a.review_id=r.review_id
                                WHERE r.parent_asin=? GROUP BY a.aspect, a.sentiment
                                ORDER BY reviews DESC, a.aspect, a.sentiment""", [str(self.aspect_path), product_id])
        topics = self.rows("""SELECT t.topic_id, t.terms, count(DISTINCT t.review_id) AS reviews
                               FROM read_parquet(?) t JOIN reviews r ON t.review_id=r.review_id
                               WHERE r.parent_asin=? GROUP BY t.topic_id, t.terms
                               ORDER BY reviews DESC, t.topic_id LIMIT 8""", [str(self.topic_path), product_id]) if self.topic_path.is_file() else []
        return {"status": "ready", "aspects": aspects, "topics": topics}

    def tags(self, product_id: str, review_ids: list[str]) -> list[dict]:
        if not review_ids or not self.aspect_path.is_file():
            return []
        return self.rows("""SELECT a.review_id, a.aspect, a.sentiment, a.clause, a.confidence
                             FROM read_parquet(?) a JOIN reviews r ON a.review_id=r.review_id
                             WHERE r.parent_asin=? AND a.review_id IN (SELECT unnest(?))
                             QUALIFY row_number() OVER (PARTITION BY a.review_id, a.aspect, a.sentiment
                                                        ORDER BY a.confidence DESC, a.clause) = 1
                             ORDER BY a.review_id, a.confidence DESC""", [str(self.aspect_path), product_id, review_ids])

    def candidates(self, product_id: str, limit: int = 3000) -> list[dict]:
        return self.rows("""SELECT review_id, rating, review_text, review_timestamp FROM reviews
                             WHERE parent_asin=? AND LENGTH(review_text) >= 12
                             ORDER BY review_timestamp DESC, review_id LIMIT ?""", [product_id, limit])
