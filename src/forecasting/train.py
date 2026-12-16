"""Fit temporal risk baselines and a CUDA classifier on point-in-time snapshots."""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.snapshots import FEATURES


def fit_cuda_network(matrix, train_y, seed: int, positive_weight: float = 1):
    """Fit a small nonlinear classifier with CUDA forward and backward passes."""
    import torch
    from torch import nn

    if not torch.cuda.is_available():
        raise RuntimeError("This notebook requires CUDA-enabled PyTorch and an NVIDIA GPU.")
    torch.manual_seed(seed)
    features = torch.as_tensor(matrix, dtype=torch.float32, device="cuda")
    labels = torch.as_tensor(np.asarray(train_y), dtype=torch.float32, device="cuda")
    model = nn.Sequential(nn.Linear(features.shape[1], 32), nn.ReLU(), nn.Linear(32, 1)).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device="cuda"))
    for _ in range(60):
        for batch in torch.randperm(len(labels), device="cuda").split(256):
            logits = model(features[batch]).squeeze(-1)
            loss = loss_fn(logits, labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    torch.cuda.synchronize()
    return model.eval(), torch.cuda.get_device_name()


def heuristic(frame):
    """Score a product by recent and trailing shares of one- and two-star reviews."""
    trailing = frame["negative_share_90d"]
    return (.65 * frame["negative_share_30d"].fillna(trailing) + .35 * trailing).to_numpy()


def probability_logit(probability):
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_and_evaluate(splits: dict, output: Path, seed: int, features: list[str] = FEATURES,
                     threshold: float = .5) -> dict:
    """Select by validation AP, calibrate separately, and evaluate on held-out dates."""
    import torch
    from lightgbm import LGBMClassifier

    output.mkdir(parents=True, exist_ok=True)
    train, validation, calibration, test = (splits[key] for key in ("train", "validation", "calibration", "test"))
    train_x, train_y = train[features], train["target"]
    cuda_transform = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    cuda_model, gpu = fit_cuda_network(cuda_transform.fit_transform(train_x), train_y, seed)
    models = {
        "logistic_regression": make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                             StandardScaler(), LogisticRegression(max_iter=1500, random_state=seed)),
        "random_forest": make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                       RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=4,
                                                              random_state=seed)),
        "lightgbm": LGBMClassifier(n_estimators=150, learning_rate=.04, min_child_samples=8, verbosity=-1,
                                  n_jobs=4, random_state=seed),
    }
    for model in models.values():
        model.fit(train_x, train_y)

    def predictions(name, frame):
        if name == "heuristic":
            return heuristic(frame)
        if name == "cuda_mlp":
            with torch.inference_mode():
                array = cuda_transform.transform(frame[features])
                tensor = torch.as_tensor(array, dtype=torch.float32, device="cuda")
                return cuda_model(tensor).sigmoid().squeeze(-1).cpu().numpy()
        return models[name].predict_proba(frame[features])[:, 1]

    validation_ap = {name: float(average_precision_score(validation["target"], predictions(name, validation)))
                     for name in ("heuristic", *models, "cuda_mlp")}
    winner = max(validation_ap, key=validation_ap.get)
    calibrator = LogisticRegression(random_state=seed).fit(
        probability_logit(predictions(winner, calibration)), calibration["target"])
    probability = calibrator.predict_proba(probability_logit(predictions(winner, test)))[:, 1]
    actual = test["target"].to_numpy()
    called = probability >= threshold
    top_count = max(1, int(np.ceil(len(test) * .10)))
    top = np.argsort(-probability, kind="stable")[:top_count]
    observed, predicted = calibration_curve(actual, probability, n_bins=10, strategy="quantile")
    pr_precision, pr_recall, _ = precision_recall_curve(actual, probability)
    report = {
        "gpu": gpu,
        "pytorch_cuda": torch.version.cuda,
        "validation_average_precision": validation_ap,
        "selected_model": winner,
        "test_average_precision": float(average_precision_score(actual, probability)),
        "test_pr_auc": float(auc(pr_recall, pr_precision)),
        "test_roc_auc": float(roc_auc_score(actual, probability)),
        "threshold": threshold,
        "test_precision": float(precision_score(actual, called, zero_division=0)),
        "test_recall": float(recall_score(actual, called, zero_division=0)),
        "test_f1": float(f1_score(actual, called, zero_division=0)),
        "test_confusion_matrix": confusion_matrix(actual, called, labels=[0, 1]).tolist(),
        "test_precision_at_top_10_percent": float(actual[top].mean()),
        "test_brier_score": float(brier_score_loss(actual, probability)),
        "calibration_curve": {"mean_probability": predicted.tolist(), "observed_fraction": observed.tolist()},
        "splits": {name: {"rows": len(split), "positives": int(split["target"].sum()),
                          "products": int(split["parent_asin"].nunique()), "first_snapshot": split["as_of"].min().isoformat(),
                          "last_snapshot": split["as_of"].max().isoformat()}
                   for name, split in splits.items()},
    }
    weights = cuda_model.cpu().state_dict()
    torch.save({"state_dict": weights, "features": features}, output / "cuda_mlp.pt")
    joblib.dump({"selected_model": winner, "cpu_models": models, "cuda_transform": cuda_transform,
                 "cuda_weights": {key: tensor.numpy() for key, tensor in weights.items()},
                 "calibrator": calibrator, "features": features}, output / "models.joblib")
    test[["parent_asin", "as_of", "target"]].assign(probability=probability).to_parquet(output / "test_predictions.parquet", index=False)
    temporary = output / "metrics.staging.json"
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "metrics.json")
    return report
