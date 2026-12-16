"""Explain calibrated risk with permutation SHAP on an observed background set."""

from pathlib import Path

import numpy as np
import pandas as pd


def explain(model, background: pd.DataFrame, samples: pd.DataFrame, seed: int):
    import shap

    # Imputation is owned by the published model. Carry missing values through
    # the masker so explanations reflect the same behavior as inference.
    features = model.features
    values = background[features].sample(n=min(len(background), 12), random_state=seed).to_numpy(dtype=float)
    sentinel = -1e9
    masked_background = np.where(np.isfinite(values), values, sentinel)

    def predict(matrix):
        return model.predict(np.where(matrix == sentinel, np.nan, matrix))

    engine = shap.Explainer(predict, shap.maskers.Independent(masked_background), algorithm="permutation",
                            feature_names=features, seed=seed)
    matrix = samples[features].to_numpy(dtype=float)
    result = engine(np.where(np.isfinite(matrix), matrix, sentinel),
                    max_evals=3 * (2 * len(features) + 1), silent=True)
    result.data = matrix
    return result


def export_global(model, background: pd.DataFrame, samples: pd.DataFrame, folder: Path, seed: int) -> None:
    """Write a global SHAP summary using held-out observations."""
    import plotly.express as px

    chosen = samples.sample(n=min(len(samples), 30), random_state=seed)
    result = explain(model, background, chosen, seed)
    labels = model.features
    summary = pd.DataFrame({"feature": labels, "mean_abs_shap": np.abs(result.values).mean(axis=0)})
    summary = summary.sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    summary.to_csv(folder / "shap_global.csv", index=False)
    ordered = summary.head(16)["feature"].tolist()
    columns = [labels.index(label) for label in ordered]
    frame = pd.DataFrame({"feature": np.tile(ordered, len(chosen)),
                          "contribution": result.values[:, columns].reshape(-1),
                          "feature_value": result.data[:, columns].reshape(-1)})
    chart = px.strip(frame, x="contribution", y="feature", hover_data=["feature_value"],
                     category_orders={"feature": ordered}, title="SHAP summary for held-out product snapshots")
    chart.add_vline(x=0, line_dash="dot")
    chart.update_xaxes(title="Contribution to calibrated probability")
    chart.write_html(folder / "shap_summary.html", include_plotlyjs=True)


def product_factors(model, background: pd.DataFrame, snapshot: pd.DataFrame, seed: int) -> dict:
    result = explain(model, background, snapshot, seed)
    factors = [{"feature": key, "contribution": float(value),
                "feature_value": float(raw) if np.isfinite(raw) else None}
               for key, value, raw in zip(model.features, result.values[0], result.data[0], strict=True)]
    return {"base_probability": float(result.base_values[0]), "prediction": float(model.predict(snapshot)[0]),
            "factors": sorted(factors, key=lambda entry: -abs(entry["contribution"]))}
