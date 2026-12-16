# Product Risk Intelligence

An end-to-end review intelligence platform for headphones, earphones and wireless earbuds. It links customer feedback to complaint themes, calibrated 30-day rating-risk forecasts, SHAP explanations and review-cited engineering recommendations.

| Component | Implementation |
| --- | --- |
| Historical data | McAuley Lab Amazon Reviews 2023 Electronics, streamed and joined on `parent_asin`; DuckDB and Parquet outputs |
| Review intelligence | Clause-level aspect extraction, VADER baseline, DeBERTa polarity, MiniLM vectors and complaint clustering |
| Forecasting | Heuristic, logistic regression, random forest, CPU LightGBM and CUDA MLP; temporal evaluation, calibration and MLflow tracking |
| Explanations | Global SHAP summary and per-product waterfall on calibrated risk probability |
| Strategist | Product-scoped lexical and Qdrant retrieval, Ollama or Gemini, Pydantic schema and citation validation |
| Application | FastAPI, Streamlit, CSV upload, tests, Docker Compose and GitHub Actions |

## Run locally

The project targets Python 3.11. The local RTX 5070 deployment uses the existing CUDA 12.8 PyTorch environment at `D:\DL\.venv\Scripts\python.exe`, which runs Python 3.13. To set up a new Windows environment, use a Python 3.11 installation and a matching CUDA-enabled PyTorch wheel. [PyTorch build matrix](https://pytorch.org/get-started/previous-versions/)

```powershell
py -3.11 -m venv .venv
$ProjectPython = '.\.venv\Scripts\python.exe'
& $ProjectPython -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
& $ProjectPython -m pip install -r requirements-nlp.txt
& $ProjectPython -m pytest -q
```

The Windows launcher starts the API and dashboard on localhost. Its default provider uses your installed Ollama `qwen3.5:4b` model. `-Provider checklist` provides an evidence-based report without a model server. Gemini requires `-Provider gemini` and an explicit `GEMINI_API_KEY` and can incur provider charges.

```powershell
pwsh -File scripts/start_local.ps1 -Python $ProjectPython
```

Open the [dashboard](http://127.0.0.1:8501) or [FastAPI documentation](http://127.0.0.1:8000/docs). The dashboard shows the forecast model's availability and the date of its review data. An Amazon product URL is parsed for its ASIN and matched against the local collection. The CSV form accepts `rating`, `review_text` and `timestamp`, plus optional `parent_asin`, `review_title` and `verified_purchase`.

## Build the release from notebooks

Full historical ingestion downloads about 7.8 GB from the dataset publisher. The downloader validates each byte-range response and resumes from completed chunks. The model files total about 830 MB and are cached independently. [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)

```powershell
& $ProjectPython scripts/fetch_assets.py official
& $ProjectPython scripts/fetch_assets.py models
& $ProjectPython scripts/run_notebooks.py --only 03_build_release
```

The existing CUDA environment on this machine can run the same commands by setting `$ProjectPython` to `D:\DL\.venv\Scripts\python.exe`. Set `PROADAI_METADATA_FILE` and `PROADAI_REVIEWS_FILE` to use local product-complete Electronics JSONL or JSONL.GZ files. The release notebook defaults to `production`. The bounded ingestion and EDA notebook can be run independently with `--only 01_ingest_eda`. Set `PROADAI_PROFILE=sample` to apply the release notebook's review intelligence to that bounded sample.

| Path | Contents |
| --- | --- |
| `data/processed/production` | Product and review tables, Parquet exports, aspect mentions, topic assignments and review vectors |
| `models/production` | Release manifest, calibrated estimator, PyTorch CUDA checkpoint, precomputed scoring snapshots and explanation background |
| `evaluation/runs` | Executed notebooks, data quality, NLP scores, ablations, forecast test predictions and SHAP plots |
| `evaluation/tracking` | Local MLflow experiments |

The release requires 10 or more reviews in the trailing 90 days and 5 or more in the following 30 days. A positive label indicates a future mean rating at least 0.4 stars below the historical mean or at least 30% of future reviews rated 1–2 stars. Future-window overlap is purged at every split boundary. The model and feature set are selected on validation average precision, calibrated on a distinct split and evaluated on held-out dates. Native Windows uses CPU LightGBM and PyTorch for CUDA training. [LightGBM installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html#build-cuda-version)

## Containers

Train or build the release on the host first. Docker Compose mounts the prepared data and model artifacts read-only. A local in-process Qdrant index is the default. For a separate Qdrant service, set `QDRANT_URL=http://qdrant:6333` and enable the `vector` profile. See `.env.example` for provider and vector settings.

```powershell
docker compose up --build
# With the optional vector service:
docker compose --profile vector up --build
```

See [the technical case study](docs/case-study.md) for model design and evaluation limits and [the progress log](PROGRESS.md) for the verified status and actual results.

## Using the risk watchlist

Open **Overview** and choose a product from the ranked list. **View forecast** shows the historical cutoff and risk definition. **Explain forecast** computes the product’s SHAP waterfall. **AI report** opens the strategist for the selected product. Choose **Generate report** to retrieve evidence and create a downloadable report. Search by ASIN in Product Analysis for products outside the forecast cohort.

The refreshed watchlist separates the September 2023 US archive and July 2024 UK sample. The high-risk count covers only eligible products. A missing forecast means insufficient evidence or an unavailable model. See [validation and planned improvements](PROGRESS.md#next-milestones).

## Expanded historical release

After notebook 03 and the local DeBERTa and MiniLM checkpoints are available, run these commands from the repository root in the CUDA environment with the project dependencies on PYTHONPATH.

```powershell
python scripts/extract_recent.py
python scripts/run_notebooks.py --only 04_refresh
```

Restart the API after publishing. The active release is selected by models/active.json. To rerun only forecasting, set PROADAI_REFRESH_CACHE to the existing processed refresh directory name. The [aggregate results](evaluation/refresh_summary.json) include the fitted model, time boundaries and GPU details.

The US archive adds full histories for 76 recently active listings with B0B or B0C prefixes, at least 12 recent records and at most 250 total records. Selection by activity favors active listings, so results need not transfer to the broader catalog. The minimum for scoring remains 10 reviews in 90 days. The final three ten-week intervals are reserved for validation, calibration and testing with a 30-day label embargo at each boundary.

The [Amazon UK earphone sample](https://www.kaggle.com/datasets/jankirathore/amazon-co-uk-earphone-review-data) contributes 5,194 reviews after filtering and deduplication. Day-level dates are represented at midnight UTC. The UK data supports a separate CUDA text classifier with star-derived weak labels. It lacks complete histories for forecast training. The UK watchlist applies the US model to sample observations, so scores are exploratory. Neither collection supports present-day claims.

The cover is [a photograph by Creatopy on Unsplash](https://unsplash.com/photos/a-pair-of-white-headphones-sitting-on-top-of-a-table-eI4dUz-AjuA). Product photographs load from Amazon image URLs supplied with the US metadata where available. Missing photos are omitted.
