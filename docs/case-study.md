# Product Risk Intelligence technical case study

## Problem

A review can praise one headphone feature and criticize another. The platform connects feature-level feedback to a forward-looking risk estimate and gives product teams source reviews when they investigate what to improve or preserve.

```mermaid
flowchart LR
    A[Amazon Electronics JSONL] --> B[Headphone metadata join and validation]
    B --> C[DuckDB and Parquet]
    C --> D[DeBERTa aspects and MiniLM embeddings]
    D --> E[Point-in-time features and chronological splits]
    E --> F[CUDA and CPU forecasting models]
    F --> G[Calibration and SHAP]
    D --> H[Qdrant and lexical retrieval]
    C --> H
    G --> I[FastAPI]
    H --> J[Evidence-backed strategist]
    J --> I
    I --> K[Streamlit dashboard]
```

## Cohort and label design

The historical pipeline streams complete source files and keeps per-product histories intact within the selected storage budget. A fixed hash samples qualifying catalog products with at least 150 aggregated ratings in the source metadata. This creates a higher-volume cohort. Catalog popularity is a sampling decision and can bias results toward products with more feedback. Catalog metadata and helpful-vote counts are excluded from forecast features. Verified-purchase status is treated as available with each review.

Features use reviews in trailing windows ending at each prediction date. Rating signals include mean, variance, shares of 1–2 and 4–5 stars, trend, volume, volume growth and observed product age. Sentiment features compare the recent and previous 30-day windows. Semantic drift is the cosine distance between recent and earlier review-vector centroids. ABSA and MiniLM weights are frozen before feature construction.

The target covers the next 30 days. It combines the requested trailing-average rating comparison and low-star share threshold. A 30-day embargo removes earlier snapshots whose label windows meet or cross the next split's first date. Training, validation, calibration and test follow one global timeline. Test results describe future dates for the historical cohort. Closely spaced snapshots for the same product are correlated, so per-snapshot metrics should be interpreted with split sizes and prevalence in mind.

## Evaluation

- **Aspect sentiment.** The production release extracted 370,597 mentions from 143,906 reviews. On 34 real reviews labeled by one annotator, aspect extraction F1 was 0.772. Joint aspect-and-polarity F1 rose from 0.550 with VADER to 0.642 with DeBERTa. End-to-end negative recall rose from 0.412 to 0.647. The small sample was selected for coverage and lacks an inter-annotator agreement measurement.
- **Risk forecasting.** Validation selected a random forest with rating and aspect features, with validation average precision of 0.703. On 5,967 held-out snapshots from 162 products, average precision was 0.596, trapezoidal PR AUC was 0.595, ROC AUC was 0.675, Brier score was 0.219 and top-decile precision was 0.727. The decision threshold of 0.50 gave precision of 0.618, recall of 0.382 and F1 of 0.472. The CUDA MLP candidate reached 0.600 validation average precision for the same feature set. The measured results and plots are saved with the executed release notebook.
- **Interpretation.** Permutation SHAP explains the final calibrated probability against a training background. It produces a global summary and per-product contributions. Product evidence gives context for related complaint features. SHAP associations do not establish causality.
- **Recommendations.** Fusion combines product-scoped TF-IDF and Qdrant semantic ranking. Every recommendation cites a retrieved review ID with a matching aspect and sentiment direction. The provider gets one revision attempt after an invalid draft. In the first three-product Qwen evaluation, all 13 citations passed the automated check. A manual reviewer rated 8 of 11 recommendations fully faithful and 10 of 11 relevant. One failure reversed a review's intended meaning, and two introduced details beyond the cited feedback. This shows why citation checks and manual review measure different properties.

## Deployment behavior

Startup loads the forecast bundle and retrieval index in FastAPI. The API checks that the model manifest matches the prepared dataset fingerprint. Missing artifacts and insufficient review history have explicit statuses. The dashboard never interpolates forecast metrics or emits synthetic evidence. Docker Compose runs the API and UI on localhost. Live scraping is unnecessary for the complete workflow; historical review sources and user-supplied CSV are supported.

### Held-out ablations

| Features | Average precision | Trapezoidal PR AUC |
| --- | ---: | ---: |
| Rating and review statistics | 0.579 | 0.579 |
| Rating statistics and aspect sentiment | 0.596 | 0.595 |
| Rating statistics, aspect sentiment and semantic drift | 0.594 | 0.593 |

Aspect features provided the strongest validation result in this historical cohort. Semantic drift produced a slightly lower held-out score in this run. Dataset coverage ends in September 2023, so product-level risk predictions are historical and should be read at their displayed snapshot date.
