# Progress

## Implemented

- Reproducible bounded and full Electronics ingestion, stable review IDs, review validation, metadata joins, DuckDB, Parquet and Plotly EDA.
- Clause-level aspect sentiment with VADER and pretrained DeBERTa, MiniLM review embeddings and clustering of negative review clauses.
- Point-in-time rating, sentiment and semantic-drift features, embargoed 30-day classification, CPU and CUDA model comparison, calibrated probabilities, ablations, MLflow and SHAP.
- Product-scoped Qdrant and lexical retrieval, Ollama or Gemini recommendation generation, programmatic review citations and a cited checklist fallback.
- Five-page Streamlit dashboard, FastAPI, CSV-upload analysis, one-command local startup, Docker Compose, GitHub Actions and a technical case study.

## Verified locally

- The local Python 3.13 environment uses PyTorch 2.8 with CUDA 12.8 on an NVIDIA GeForce RTX 5070 Laptop GPU. Both the bounded data notebook and the review-text pilot completed. The release notebook also ran DeBERTa and MiniLM on this GPU.
- The bounded official sample retained 71 reviews across 45 products, including 53 verified purchases. It produced zero eligible 30-day snapshots. The separate weak-label CUDA text pilot used 430 training reviews and 84 held-out reviews, with average precision 0.411 and macro F1 0.640.
- The first manual ABSA evaluation covered 34 real reviews. Aspect extraction F1 was 0.740. Joint aspect and polarity F1 was 0.519 for VADER and 0.629 for DeBERTa. End-to-end negative recall was 0.412 and 0.647 respectively.
- Ten automated tests passed, including the opt-in CUDA integration test for training, calibration, SHAP export and model reload using synthetic fixtures. Streamlit's headless smoke test opened all five pages against the live API. Dashboard and API endpoints are loopback-only.
- The installed Qwen model generated reports for three held-out products with 13 of 13 citations matching retrieved evidence tags. One manual reviewer rated 8 of 11 recommendations faithful and 10 of 11 relevant. The measured sample product-list latency was 32.38 ms median and 50.82 ms p95 across 12 local requests.
- The production cohort contains 143,906 validated reviews across 650 headphone products, with 131,323 verified purchases. The end-to-end release notebook finished and published the model bundle. It extracted 370,597 aspect mentions and found 12 complaint clusters from 24,000 sampled negative clauses.
- The production NLP evaluation on the revised 34-review annotations measured aspect extraction F1 of 0.772. Joint aspect and polarity F1 was 0.550 with VADER and 0.642 with DeBERTa. End-to-end negative recall was 0.412 and 0.647 respectively.
- Validation selected the random forest with rating and aspect features. On 5,967 held-out snapshots across 162 products, it achieved average precision 0.596, trapezoidal PR AUC 0.595, ROC AUC 0.675, F1 0.472, Brier score 0.219 and top-decile precision 0.727. The notebook trained the CUDA MLP in every ablation and saved its weights. Its validation average precision was 0.600 in the selected feature set, compared with 0.703 for the selected random forest.
- The production run is `evaluation/runs/20261216T110213872765Z/`. The matched release manifest and artifact bundle are in `models/production/`.
- The production dashboard and API loaded the release, and all five dashboard pages passed their live smoke checks. At the historical cutoff, 24 products met the current-history requirement and 10 cleared the high-risk threshold. A real API forecast and all 57 additive SHAP factors were verified. Production catalog latency across 12 requests was 40.9 ms median and 58.2 ms p95.
- The production Qwen check generated five recommendations for `B0C5RJYKN7` in 17.2 seconds. All 15 citations matched retrieved evidence tags. The generated report and standalone SHAP waterfall are saved with the production run.

## Scope and constraints

- One annotator reviewed the small aspect set. The product cohort uses historical catalog popularity as a sampling criterion, which favors well-reviewed products.
- Rating-based proxy metrics, aspect evaluation and 30-day forecast metrics apply to their respective targets.
- Docker Compose and CI configuration are included. The local deployment uses native Windows. Gemini remains available as a separately configured provider. The local generative path uses the existing Ollama model.

## Dashboard release

The overview ranks eligible products by calibrated 30-day risk and distinguishes forecast coverage from the full catalog. The local production snapshot has 24 eligible products out of 650, with 10 at or above 50%. Verified all five Streamlit pages against the API, including the V8 forecast to strategist transition. Checked the narrow browser layout. The local suite passed 9 tests with the opt-in CUDA training test skipped.

## Next milestones

1. Refresh the September 2023 history with authorized recent reviews. Measure the fraction of products meeting the trailing 90-day review minimum and show changes in eligibility over time.
2. Backtest on rolling time windows. Compare recall, top-decile precision and calibration against the current release before changing the alert threshold.
3. Expand human review of generated reports with a second reviewer. Measure claim support separately from citation validity and flag unsupported recommendations.
4. Add weekly risk changes and saved watchlists once consecutive dated forecasts are available.

## Expanded release with product photos

The active notebook 04 release contains 156,891 reviews across 810 products. The US archive supports 99 historical forecasts on September 11, 2023. A partial UK sample supports 35 exploratory estimates on July 30, 2024. Across both dated snapshots, 36 scores reach 50%. The separated market views show their respective cutoff dates. No verified 2025 or 2026 review-level histories were available from the checked sources.

The final CUDA 12.8 run on the RTX 5070 Laptop GPU used 19,327 training snapshots through December 4, 2022. Validation selected calibrated logistic regression on review statistics. On 589 later US snapshots, average precision was 0.635, ROC AUC 0.737, recall 0.486 and Brier score 0.179. The test window changed, precluding a direct performance comparison with the initial release. The separate UK text classifier achieved macro F1 0.815 on product-held-out weak labels. The UK forecast transfer needs independent validation.

Ten tests passed, with the optional synthetic CUDA integration test skipped. All four notebooks validated. Tested navigation through all five screens, the V8 selection and the UK market switch. Verified the cover and ASIN-linked product photos in the mobile browser. Next priority is a complete, authorized recent review feed with dated observations and stable product identifiers.
