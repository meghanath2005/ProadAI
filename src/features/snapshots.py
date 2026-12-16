"""Build point-in-time product snapshots and embargoed chronological splits."""

import math

import numpy as np
import pandas as pd

from src.nlp.aspects import TERMS

WINDOWS = (7, 14, 30, 90)
FEATURES = [f"{stat}_{days}d" for days in WINDOWS for stat in
            ("review_count", "mean_rating", "negative_share", "positive_share", "rating_variance", "verified_share")]
FEATURES += ["rating_trend_30d", "volume_growth_30d", "observed_age_days"]
ASPECT_FEATURES = [f"{name}_{metric}" for name in TERMS for metric in ("complaint_share_30d", "complaint_growth")]
ASPECT_FEATURES += ["aspect_sentiment_30d", "aspect_sentiment_change"]
SEMANTIC_FEATURES = ["semantic_drift_30_90"]


def build_snapshots(reviews: pd.DataFrame, config: dict, *, aspects: pd.DataFrame | None = None,
                    embeddings: pd.DataFrame | None = None, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Features use (as_of - window, as_of]. Labels use (as_of, as_of + 30 days]."""
    cadence = config["snapshots_every_days"]
    horizon = pd.Timedelta(days=config["label_horizon_days"])
    review_columns = ["parent_asin", "review_timestamp", "rating", "verified_purchase"]
    if aspects is not None or embeddings is not None:
        review_columns += ["review_id"]
    data = reviews[review_columns].copy()
    data["review_timestamp"] = pd.to_datetime(data["review_timestamp"], utc=True)
    columns = ["parent_asin", "as_of", "label_until", "target", "observed_rating_drop", "observed_future_negative_share", *FEATURES]
    if aspects is not None:
        columns += ASPECT_FEATURES
        complaints = aspects[aspects["sentiment"].eq("negative")][["review_id", "aspect"]].drop_duplicates()
        flags = pd.crosstab(complaints["review_id"], complaints["aspect"]).reindex(columns=TERMS, fill_value=0)
        polarity = (aspects.drop_duplicates(["review_id", "aspect", "sentiment"])
                    .assign(value=lambda frame: frame["sentiment"].map({"negative": -1, "neutral": 0, "positive": 1}))
                    .groupby("review_id")["value"].mean())
    if embeddings is not None:
        columns += SEMANTIC_FEATURES
    if data.empty:
        return pd.DataFrame(columns=columns)
    start = data["review_timestamp"].min().normalize() + pd.Timedelta(days=90)
    stop = data["review_timestamp"].max() - horizon
    grid = (pd.date_range(start, stop, freq=f"{cadence}D") if as_of is None
            else pd.DatetimeIndex([pd.to_datetime(as_of, utc=True)]))
    rows = []
    for product_id, group in data.groupby("parent_asin", sort=True):
        group = group.sort_values("review_timestamp")
        timestamps = pd.DatetimeIndex(group["review_timestamp"])
        ratings = group["rating"].to_numpy(dtype=float)
        verified = group["verified_purchase"].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
        history_end = timestamps.searchsorted(grid, side="right")
        future_end = timestamps.searchsorted(grid + horizon, side="right")
        starts = {days: timestamps.searchsorted(grid - pd.Timedelta(days=days), side="right") for days in WINDOWS}
        previous_month = timestamps.searchsorted(grid - pd.Timedelta(days=60), side="right")
        keep = (history_end - starts[90]) >= config["min_history_reviews"]
        if as_of is None:
            keep &= (future_end - history_end) >= config["min_future_reviews"]
        if not keep.any():
            continue
        if aspects is not None:
            group_flags = flags.reindex(group["review_id"], fill_value=0).to_numpy()
            group_polarity = polarity.reindex(group["review_id"]).to_numpy()
        if embeddings is not None:
            group_embeddings = embeddings.reindex(group["review_id"]).to_numpy(dtype=np.float32)
        for index in np.flatnonzero(keep):
            end = history_end[index]
            future = ratings[end:future_end[index]]
            row = {"parent_asin": product_id, "as_of": grid[index], "label_until": grid[index] + horizon if as_of is None else pd.NaT,
                   "target": None, "observed_rating_drop": None, "observed_future_negative_share": None}
            for days in WINDOWS:
                begin = starts[days][index]
                window = ratings[begin:end]
                verified_window = verified[begin:end]
                known = verified_window[~np.isnan(verified_window)]
                row[f"review_count_{days}d"] = len(window)
                row[f"mean_rating_{days}d"] = window.mean() if len(window) else np.nan
                row[f"negative_share_{days}d"] = (window <= 2).mean() if len(window) else np.nan
                row[f"positive_share_{days}d"] = (window >= 4).mean() if len(window) else np.nan
                row[f"rating_variance_{days}d"] = window.var() if len(window) else np.nan
                row[f"verified_share_{days}d"] = known.mean() if len(known) else np.nan
            previous = ratings[previous_month[index]:starts[30][index]]
            row["rating_trend_30d"] = row["mean_rating_30d"] - previous.mean() if len(previous) else np.nan
            row["volume_growth_30d"] = (row["review_count_30d"] - len(previous)) / max(len(previous), 1)
            row["observed_age_days"] = (grid[index] - timestamps[0]).days
            if as_of is None:
                drop = row["mean_rating_90d"] - future.mean()
                future_share = (future <= 2).mean()
                row["observed_rating_drop"] = drop
                row["observed_future_negative_share"] = future_share
                row["target"] = int(drop > config["rating_drop"] or math.isclose(drop, config["rating_drop"])
                                    or future_share >= config["negative_share"])
            if aspects is not None:
                recent = starts[30][index]
                earlier = previous_month[index]
                shares = group_flags[recent:end].sum(axis=0) / max(end - recent, 1)
                old_shares = group_flags[earlier:recent].sum(axis=0) / max(recent - earlier, 1)
                for aspect, new, old in zip(TERMS, shares, old_shares, strict=True):
                    row[f"{aspect}_complaint_share_30d"] = new
                    row[f"{aspect}_complaint_growth"] = new - old
                current_score = finite_mean(group_polarity[recent:end])
                older_score = finite_mean(group_polarity[earlier:recent])
                row["aspect_sentiment_30d"] = current_score
                row["aspect_sentiment_change"] = current_score - older_score
            if embeddings is not None:
                row["semantic_drift_30_90"] = cosine_drift(group_embeddings[starts[30][index]:end],
                                                          group_embeddings[starts[90][index]:starts[30][index]])
            rows.append(row)
    return pd.DataFrame(rows, columns=columns).sort_values(["as_of", "parent_asin"], ignore_index=True)


def finite_mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else np.nan


def cosine_drift(recent: np.ndarray, historical: np.ndarray) -> float:
    recent = recent[np.isfinite(recent).all(axis=1)]
    historical = historical[np.isfinite(historical).all(axis=1)]
    if not len(recent) or not len(historical):
        return np.nan
    a, b = recent.mean(axis=0), historical.mean(axis=0)
    length = np.linalg.norm(a) * np.linalg.norm(b)
    return float(1 - np.clip(np.dot(a, b) / length, -1, 1)) if length else np.nan


def chronological_splits(snapshots: pd.DataFrame, recent_weeks: int = 0) -> dict[str, pd.DataFrame]:
    """Split distinct dates 55/15/15/15 and purge labels crossing the next boundary."""
    dates = pd.DatetimeIndex(snapshots["as_of"].unique()).sort_values()
    if len(dates) < 12:
        raise ValueError(f"Insufficient data: {len(dates)} eligible dates for four chronological splits.")
    train_end, validation_end, calibration_end = (dates[int(len(dates) * fraction)] for fraction in (.55, .70, .85))
    if recent_weeks:
        if recent_weeks < 6:
            raise ValueError("Each holdout needs at least six weeks including the label embargo")
        train_end, validation_end, calibration_end = (dates[-1] - pd.Timedelta(weeks=recent_weeks * k)
                                                       + pd.Timedelta(days=1) for k in (3, 2, 1))
    bounds = (dates[0], train_end, validation_end, calibration_end, None)
    splits = {}
    for name, start, stop in zip(("train", "validation", "calibration", "test"), bounds, bounds[1:]):
        eligible = snapshots["as_of"].ge(start)
        if stop is not None:
            eligible &= snapshots["label_until"].lt(stop)
        frame = snapshots.loc[eligible].copy()
        if frame["target"].nunique() != 2:
            raise ValueError(f"Insufficient data: {name} has {len(frame)} rows and {frame['target'].nunique()} target classes after embargo.")
        splits[name] = frame
    return splits
