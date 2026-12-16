"""FastAPI entry point. Models and indexes load once during application startup."""

import logging
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.api.service import ROOT, IntelligenceService
from src.ingestion.upload import MAX_CSV_BYTES, analyze_csv

LOG = logging.getLogger(__name__)
ASIN = re.compile(r"[A-Z0-9]{10}")
AMAZON_HOST = re.compile(r"(?:www\.)?amazon\.(?:com|in|ca|de|fr|it|es|jp|co\.jp|co\.uk|com\.au|com\.mx|com\.br)", re.I)
PRODUCT_PATH = re.compile(r"/(?:dp|gp/product)/([A-Z0-9]{10})(?:/|$)", re.I)


class ProductRequest(BaseModel):
    product: str = Field(min_length=1, max_length=500)


class BlueprintRequest(ProductRequest):
    focus: str = Field(default="", max_length=250)


def parse_product(value: str) -> str:
    value = value.strip()
    if ASIN.fullmatch(value.upper()):
        return value.upper()
    try:
        parsed = urlsplit(value)
        amazon = AMAZON_HOST.fullmatch(parsed.hostname or "")
    except ValueError:
        amazon = None
    if amazon and parsed.scheme in {"http", "https"}:
        match = PRODUCT_PATH.search(parsed.path)
        if match:
            return match.group(1).upper()
    raise HTTPException(422, detail="Provide a valid ASIN or Amazon product URL.")


def create_app(data: Path | None = None, models: Path | None = None, provider: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        processed = ROOT / "data" / "processed"
        mode = "production" if (processed / "production" / "reviews.duckdb").is_file() else "sample"
        active = IntelligenceService.load_json(ROOT / "models/active.json")
        if active and data is None and models is None and not (os.getenv("PROADAI_DATA_DIR") or os.getenv("PROADAI_MODEL_DIR")):
            mode = active["run"]
            processed = processed / active.get("data", mode)
        else:
            processed = processed / mode if mode != "sample" else processed
        effective_data = data or Path(os.environ.get("PROADAI_DATA_DIR", processed))
        effective_models = models or Path(os.environ.get("PROADAI_MODEL_DIR", ROOT / "models" / mode))
        chosen_provider = provider or os.environ.get("PROADAI_LLM_PROVIDER", "checklist")
        service = await run_in_threadpool(IntelligenceService, effective_data, effective_models, chosen_provider)
        application.state.service = service
        try:
            yield
        finally:
            await run_in_threadpool(service.close)

    app = FastAPI(title="Product Risk Intelligence", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def timing(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - started) * 1000
        response.headers["X-Response-Time-Ms"] = f"{elapsed:.2f}"
        LOG.info("%s %s %s %.2f ms", request.method, request.url.path, response.status_code, elapsed)
        return response

    def service(request: Request) -> IntelligenceService:
        instance = request.app.state.service
        if not instance.store.database.is_file():
            raise HTTPException(503, detail="Run the data notebook and restart the API.")
        return instance

    def product(request: Request, key: str) -> tuple[IntelligenceService, dict]:
        instance = service(request)
        found = instance.store.product(parse_product(key))
        if found is None:
            raise HTTPException(404, detail="This product is outside the local review collection. Analyze a CSV to use your own reviews.")
        return instance, found

    @app.get("/health")
    def health(request: Request):
        instance = request.app.state.service
        return {"status": "ready" if instance.store.database.is_file() else "awaiting_data",
                "forecast_ready": instance.model is not None, "nlp_ready": instance.store.aspect_path.is_file(),
                "retrieval": "hybrid" if instance.index is not None and instance.encoder is not None else "lexical",
                "generation": instance.provider.provider if instance.provider else "checklist",
                "dataset": instance.quality.get("sample_kind")}

    @app.get("/overview")
    def overview(request: Request):
        instance = service(request)
        stats = instance.store.overview()
        stats["high_risk_products"] = None
        stats["forecast_products"] = 0
        stats["watchlist"] = []
        stats["risk_policy"] = {key: instance.config[key] for key in
                                ("rating_drop", "negative_share", "risk_threshold", "medium_risk_threshold")}
        if instance.model and instance.snapshots is not None and not instance.snapshots.empty:
            probabilities = instance.model.predict(instance.snapshots)
            stats["high_risk_products"] = int((probabilities >= instance.config["risk_threshold"]).sum())
            stats["forecast_products"] = len(probabilities)
            names = {r["parent_asin"]: r["product_title"] for r in instance.store.rows(
                "SELECT parent_asin, product_title FROM products WHERE parent_asin IN (SELECT unnest(?))",
                [instance.snapshots.index.tolist()])}
            stats["watchlist"] = sorted(
                ({"parent_asin": key, "product_title": names[key], "probability": float(score),
                  "reviews": int(count), "market": instance.market(key),
                  "image": instance.images.get(key),
                  "as_of": instance.snapshots.loc[key].get("as_of")} for key, score, count in zip(
                    instance.snapshots.index, probabilities, instance.snapshots["review_count_90d"], strict=True)),
                key=lambda row: (-row["probability"], row["parent_asin"]))
        return stats

    @app.get("/products")
    def products(request: Request, q: str = Query("", max_length=140), limit: int = Query(100, ge=1, le=250),
                 offset: int = Query(0, ge=0, le=10000)):
        return service(request).store.products(q, limit, offset)

    @app.get("/products/{product_id}")
    def details(request: Request, product_id: str):
        instance, found = product(request, product_id)
        key = found["parent_asin"]
        return {**found, **instance.store.history(key), "market": instance.market(key), "image": instance.images.get(key)}

    @app.get("/products/{product_id}/reviews")
    def reviews(request: Request, product_id: str, limit: int = Query(30, ge=1, le=100), offset: int = Query(0, ge=0, le=10000)):
        instance, found = product(request, product_id)
        return instance.store.reviews(found["parent_asin"], limit, offset)

    @app.get("/products/{product_id}/sentiment")
    def sentiment(request: Request, product_id: str):
        instance, found = product(request, product_id)
        return instance.store.sentiment(found["parent_asin"])

    @app.get("/products/{product_id}/prediction")
    def prediction(request: Request, product_id: str):
        instance, found = product(request, product_id)
        return instance.prediction(found["parent_asin"])

    @app.get("/products/{product_id}/explanation")
    def explanation(request: Request, product_id: str):
        instance, found = product(request, product_id)
        return instance.explanation(found["parent_asin"])

    @app.post("/analyze-product")
    def analyze(request: Request, body: ProductRequest):
        instance, found = product(request, body.product)
        key = found["parent_asin"]
        return {"product": found, "sentiment": instance.store.sentiment(key), "prediction": instance.prediction(key)}

    @app.post("/analyze-product/csv")
    async def upload(file: UploadFile):
        try:
            payload = await file.read(MAX_CSV_BYTES + 1)
            return await run_in_threadpool(analyze_csv, payload)
        except (ValueError, UnicodeError) as error:
            raise HTTPException(422, detail=str(error)) from error
        finally:
            await file.close()

    @app.post("/generate-blueprint")
    def blueprint(request: Request, body: BlueprintRequest):
        instance, found = product(request, body.product)
        return instance.blueprint(found, body.focus)

    @app.get("/model-metrics")
    def metrics(request: Request):
        instance = service(request)
        if instance.metrics is None:
            return {"status": "model_unavailable", "reason": instance.run.get("reason", "A qualified forecast run is pending.")}
        path = instance.models / "shap_global.csv"
        importance = pd.read_csv(path, nrows=12).to_dict("records") if path.is_file() else []
        return {"status": "ready", **instance.metrics, "global_importance": importance}

    return app


app = create_app()
