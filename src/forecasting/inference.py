"""CPU inference for the trained, calibrated forecast model."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from src.forecasting.train import heuristic, probability_logit


class RiskModel:
    def __init__(self, path: Path):
        artifact = joblib.load(path)
        self.name = artifact["selected_model"]
        self.features = artifact["features"]
        self.calibrator = artifact["calibrator"]
        self.pipeline = artifact["cpu_models"].get(self.name)
        self.transform = artifact["cuda_transform"]
        self.weights = artifact.get("cuda_weights")

    def predict(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return calibrated positive-class probabilities."""
        frame = pd.DataFrame(features, columns=self.features) if not isinstance(features, pd.DataFrame) else features[self.features]
        if self.name == "heuristic":
            probability = heuristic(frame)
        elif self.name == "cuda_mlp":
            weights = self.weights
            matrix = self.transform.transform(frame).astype(np.float32)
            hidden = np.maximum(matrix @ weights["0.weight"].T + weights["0.bias"], 0)
            probability = expit((hidden @ weights["2.weight"].T + weights["2.bias"]).reshape(-1))
        else:
            probability = self.pipeline.predict_proba(frame)[:, 1]
        return self.calibrator.predict_proba(probability_logit(probability))[:, 1]
