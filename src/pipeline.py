"""Release data, NLP artifacts and an evaluated 30-day forecast for serving."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.explainability.shapley import export_global
from src.features.snapshots import ASPECT_FEATURES, FEATURES, SEMANTIC_FEATURES, build_snapshots, chronological_splits
from src.forecasting.inference import RiskModel
from src.forecasting.train import fit_and_evaluate
from src.nlp.aspects import analyze_aspects
from src.nlp.embeddings import ReviewEncoder, complaint_topics
from src.nlp.evaluation import evaluate_aspects


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def dataset_fingerprint(reviews: pd.DataFrame) -> str:
    records = "\n".join(sorted(reviews["review_id"]))
    return hashlib.sha256(records.encode()).hexdigest()[:20]


def run_nlp(data: Path, output: Path, annotations: Path, weights: Path, config: dict,
            device: str = "cuda", annotation_reviews: Path | None = None, reuse: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Persist aspect mentions, review vectors and discovered complaint clusters."""
    reviews = pd.read_parquet(data / "reviews.parquet")
    review_id = dataset_fingerprint(reviews)
    quality = json.loads((data / "quality.json").read_text(encoding="utf-8"))
    quality["dataset_id"] = review_id
    output.mkdir(parents=True, exist_ok=True)
    weights_absa = weights / "deberta-absa"
    weights_embed = weights / "minilm"
    has_deberta = (weights_absa / "model.safetensors").is_file()
    metrics = {}
    evaluation_frame = None
    manual_ids = set()
    if annotations.is_file():
        manual_ids = {row["review_id"] for row in json.loads(annotations.read_text(encoding="utf-8"))}
        covered = manual_ids & set(reviews["review_id"])
        if covered == manual_ids:
            evaluation_frame = reviews[reviews["review_id"].isin(manual_ids)]
        elif annotation_reviews and annotation_reviews.is_file():
            labeled = pd.read_parquet(annotation_reviews, columns=["review_id", "review_text"])
            evaluation_frame = labeled[labeled["review_id"].isin(manual_ids)]
            if set(evaluation_frame["review_id"]) != manual_ids:
                evaluation_frame = None
        if evaluation_frame is None:
            metrics["baseline"] = {"status": "different_dataset", "covered_annotations": len(covered), "annotations": len(manual_ids)}
    pending = reviews
    if reuse:
        with np.load(reuse / "embeddings.npz", allow_pickle=False) as previous:
            cached = pd.DataFrame(previous["vectors"], index=previous["review_ids"])
        pending = reviews[~reviews.review_id.isin(cached.index)]
        if not has_deberta or not (weights_embed / "model.safetensors").is_file():
            raise ValueError("Refresh requires both original pretrained checkpoints")
    if has_deberta:
        aspects = analyze_aspects(pending, weights_absa, batch_size=config["transformer_batch_size"], device=device)
        if reuse:
            prior = pd.read_parquet(reuse / "aspects.parquet")
            aspects = pd.concat([prior[prior.review_id.isin(reviews.review_id)], aspects], ignore_index=True)
        absa_method = "deberta_absa"
    else:
        aspects = analyze_aspects(reviews)
        absa_method = "vader_clause"
    if evaluation_frame is not None:
        metrics["baseline"] = evaluate_aspects(analyze_aspects(evaluation_frame), annotations)
        if has_deberta:
            evaluation_aspects = (aspects if manual_ids <= set(reviews["review_id"]) else analyze_aspects(
                evaluation_frame, weights_absa, batch_size=config["transformer_batch_size"], device=device))
            metrics["deberta"] = evaluate_aspects(evaluation_aspects, annotations)
    encoder = ReviewEncoder(weights_embed if (weights_embed / "model.safetensors").is_file() else None, device=device)
    embeddings = encoder.encode(pending["review_text"].tolist(), batch_size=config["transformer_batch_size"])
    if reuse:
        embeddings = pd.concat([cached, pd.DataFrame(embeddings, index=pending.review_id)]).loc[reviews.review_id].to_numpy()
    topics = complaint_topics(aspects, encoder, config["topic_count"], config["seed"], config.get("topic_sample_cap", 24000))
    aspects.to_parquet(data / "aspects.parquet", index=False)
    topics.to_parquet(data / "topics.parquet", index=False)
    with (data / "embeddings.tmp").open("wb") as stream:
        np.savez_compressed(stream, vectors=embeddings, review_ids=reviews["review_id"].to_numpy(dtype=str),
                            parent_asin=reviews["parent_asin"].to_numpy(dtype=str), method=encoder.method, dataset_id=review_id)
    (data / "embeddings.tmp").replace(data / "embeddings.npz")
    quality.update(aspect_method=absa_method, embedding_method=encoder.method)
    write_json(data / "quality.json", quality)
    write_json(output / "nlp_metrics.json", {"dataset_id": review_id, "reviews": len(reviews),
                                             "aspect_mentions": len(aspects), "negative_topics": int(topics["topic_id"].nunique()),
                                             "topic_clauses_sampled": len(topics),
                                             "aspect_method": absa_method, "encoder": encoder.method, "evaluation": metrics})
    return aspects, pd.DataFrame(embeddings, index=reviews["review_id"])


def run_forecasting(data: Path, models: Path, output: Path, config: dict, tracking: Path) -> dict:
    """Train and compare ablations, then publish the validation-selected configuration."""
    reviews = pd.read_parquet(data / "reviews.parquet")
    aspects = pd.read_parquet(data / "aspects.parquet")
    with np.load(data / "embeddings.npz", allow_pickle=False) as artifacts:
        embeddings = pd.DataFrame(artifacts["vectors"], index=artifacts["review_ids"])
    quality = json.loads((data / "quality.json").read_text(encoding="utf-8"))
    dataset_id = dataset_fingerprint(reviews)
    if quality.get("uk_asins"):
        reviews = reviews[~reviews.parent_asin.isin(quality["uk_asins"])]
    snapshots = build_snapshots(reviews, config, aspects=aspects, embeddings=embeddings)
    models.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset_id": dataset_id, "eligible_snapshots": len(snapshots), "source_reviews": len(reviews)}
    try:
        splits = chronological_splits(snapshots, config.get("recent_weeks", 0))
        if (quality["sample_kind"] != "local_files" or quality["review_scan_limit_reached"]
                or quality["product_history_truncated"]):
            raise ValueError("30-day forecasts require product-complete review histories within the configured caps.")
    except ValueError as error:
        manifest.update(status="insufficient_data", reason=str(error))
        write_json(output / "forecast_readiness.json", manifest)
        if not (models / "manifest.json").is_file() or quality["sample_kind"] == "local_files":
            write_json(models / "manifest.json", manifest)
        return manifest

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    tracking.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking.resolve().as_uri())
    mlflow.set_experiment("30-day product risk")
    feature_sets = {"review_stats": FEATURES, "review_stats_and_aspects": FEATURES + ASPECT_FEATURES,
                    "review_stats_aspects_semantic": FEATURES + ASPECT_FEATURES + SEMANTIC_FEATURES}
    ablations = {}
    for name, features in feature_sets.items():
        with mlflow.start_run(run_name=name):
            report = fit_and_evaluate(splits, output / name, config["seed"], features, config["risk_threshold"])
            mlflow.log_params({**config, "dataset_id": dataset_id, "feature_count": len(features),
                               "winning_model": report["selected_model"], "feature_set": name})
            mlflow.log_metrics({key: value for key, value in report.items() if isinstance(value, (float, int))})
            mlflow.log_metrics({f"validation_ap_{model}": value for model, value in report["validation_average_precision"].items()})
            mlflow.log_artifact(str(output / name / "metrics.json"))
        ablations[name] = report
    threshold_audit = []
    for rating_drop, negative_share in ((.3, .25), (config["rating_drop"], config["negative_share"]), (.5, .35)):
        rates = {}
        for name, part in splits.items():
            drops = part["observed_rating_drop"].to_numpy(dtype=float)
            shares = part["observed_future_negative_share"].to_numpy(dtype=float)
            rates[name] = float(np.mean((drops >= rating_drop) | np.isclose(drops, rating_drop) | (shares >= negative_share)))
        threshold_audit.append({"rating_drop": rating_drop, "future_negative_share": negative_share, "positive_rate": rates})
    write_json(output / "label_threshold_audit.json", {"label_sensitivity": threshold_audit})
    winner = max(ablations, key=lambda key: max(ablations[key]["validation_average_precision"].values()))
    selected = ablations[winner]
    write_json(output / "ablations.json", {"selected_feature_set": winner, "ablations": ablations})
    background = splits["train"][feature_sets[winner]].sample(n=min(len(splits["train"]), 128), random_state=config["seed"])
    latest = build_snapshots(reviews, config, aspects=aspects, embeddings=embeddings,
                             as_of=reviews["review_timestamp"].max())
    model = RiskModel(output / winner / "models.joblib")
    export_global(model, background, splits["test"], output, config["seed"])
    bundle = models / output.name
    bundle.mkdir(exist_ok=True)
    for file in ("cuda_mlp.pt", "models.joblib"):
        shutil.copyfile(output / winner / file, bundle / file)
    background.to_parquet(bundle / "background.parquet", index=False)
    latest.to_parquet(bundle / "latest_snapshots.parquet", index=False)
    write_json(bundle / "metrics.json", {**selected, "selected_feature_set": winner, "ablations": ablations})
    shutil.copyfile(output / "shap_global.csv", bundle / "shap_global.csv")
    manifest.update(status="trained", config=config, selected_feature_set=winner, model=selected["selected_model"], artifacts=bundle.name)
    write_json(models / "manifest.json", manifest)
    write_json(output / "forecast_readiness.json", manifest)
    return manifest
