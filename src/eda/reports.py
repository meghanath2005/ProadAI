"""Export exploratory plots from a local DuckDB sample."""

from pathlib import Path

import duckdb
import plotly.express as px


def export_eda(database: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(database), read_only=True) as db:
        ratings = db.sql("""SELECT rating, count(*) AS reviews,
                            avg(verified_purchase::INT) AS verified_share
                            FROM reviews GROUP BY rating ORDER BY rating""").df()
        timeline = db.sql("""SELECT strftime(review_timestamp AT TIME ZONE 'UTC', '%Y-%m') AS month,
                              avg(rating) AS average_rating, count(*) AS reviews
                              FROM reviews GROUP BY month ORDER BY month""").df()
    sections = [px.bar(ratings, x="rating", y="reviews", hover_data=["verified_share"], title="Review volume by star rating"),
                px.scatter(timeline, x="month", y="average_rating", hover_data=["reviews"],
                           title="Monthly average rating in the sample", range_y=[1, 5])]
    page = '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Headphone Review EDA</title></head><body>'
    page += "<h1>Headphone Review EDA</h1><p>Exploratory charts for the bounded sample.</p>"
    page += "".join(chart.to_html(full_html=False, include_plotlyjs=(index == 0)) for index, chart in enumerate(sections))
    (output / "eda.html").write_text(page + "</body></html>", encoding="utf-8")
