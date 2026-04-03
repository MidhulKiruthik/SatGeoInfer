"""India-vs-not-India classifier with trainable embedding support."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

try:
    from sklearn.linear_model import LogisticRegression
except Exception:  # pragma: no cover - optional dependency path
    LogisticRegression = None


@dataclass
class IndiaPrediction:
    probability: float
    source: str


class IndiaClassifier:
    """Binary India classifier used as a pipeline gate before retrieval."""

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = Path(model_path) if model_path else (Path(__file__).parent.parent / "data" / "india_classifier.json")
        self._weights: Optional[np.ndarray] = None
        self._bias: float = 0.0
        self._feature_type: str = "rgb_stats"
        self._feature_dim: int = 8
        self._load_or_default()

    def _load_or_default(self) -> None:
        if self.model_path.exists():
            try:
                payload = json.loads(self.model_path.read_text(encoding="utf-8"))
                w = np.asarray(payload.get("weights", []), dtype=np.float32)
                if w.size > 0:
                    self._weights = w
                    self._bias = float(payload.get("bias", 0.0))
                    self._feature_type = str(payload.get("feature_type", "rgb_stats"))
                    self._feature_dim = int(payload.get("feature_dim", int(w.size)))
                    return
            except Exception:
                pass

        # Default prior: conservative gate to avoid hard false rejections.
        self._weights = np.array([0.35, -0.22, -0.06, 0.28, 0.12, 0.05, 0.18, 0.09], dtype=np.float32)
        self._bias = 0.15
        self._feature_type = "rgb_stats"
        self._feature_dim = 8

    def _extract_features(self, image: Image.Image) -> np.ndarray:
        arr = np.asarray(image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        red = float(arr[..., 0].mean())
        green = float(arr[..., 1].mean())
        blue = float(arr[..., 2].mean())
        var = float(arr.var())
        rg = float(np.mean(arr[..., 0] - arr[..., 1]))
        gb = float(np.mean(arr[..., 1] - arr[..., 2]))

        grad_x = np.abs(np.diff(arr, axis=1)).mean()
        grad_y = np.abs(np.diff(arr, axis=0)).mean()

        return np.array([red, green, blue, var, rg, gb, float(grad_x), float(grad_y)], dtype=np.float32)

    def _extract_embedding_features(self, embedding: list[float] | np.ndarray) -> np.ndarray:
        dim = int(self._feature_dim)
        emb = np.atleast_1d(np.asarray(embedding, dtype=np.float32).reshape(-1))
        if int(emb.size) == 0:
            return np.zeros((self._feature_dim,), dtype=np.float32)

        norm = float(np.linalg.norm(emb))
        if norm > 0:
            emb = emb / norm

        if int(emb.shape[0]) == dim:
            return emb
        if int(emb.shape[0]) > dim:
            return np.asarray(emb[:dim], dtype=np.float32)
        return np.pad(emb, (0, dim - int(emb.shape[0])), mode="constant")

    def _predict_from_features(self, features: np.ndarray) -> float:
        if self._weights is None:
            return 0.5

        if features.shape[0] != self._weights.shape[0]:
            if features.shape[0] > self._weights.shape[0]:
                features = features[: self._weights.shape[0]]
            else:
                features = np.pad(features, (0, self._weights.shape[0] - features.shape[0]), mode="constant")

        logits = float(np.dot(self._weights, features) + self._bias)
        return float(1.0 / (1.0 + np.exp(-logits)))

    def predict(self, image: Image.Image, embedding: list[float] | np.ndarray | None = None) -> IndiaPrediction:
        if self._weights is None:
            return IndiaPrediction(probability=0.5, source="fallback")

        if self._feature_type == "embedding" and embedding is not None:
            prob = self._predict_from_features(self._extract_embedding_features(embedding))
            return IndiaPrediction(probability=float(np.clip(prob, 0.0, 1.0)), source="logistic_embedding")

        features = self._extract_features(image)
        prob = self._predict_from_features(features)

        if self._feature_type == "embedding" and embedding is None:
            return IndiaPrediction(probability=float(np.clip(prob, 0.0, 1.0)), source="rgb_fallback")
        return IndiaPrediction(probability=float(np.clip(prob, 0.0, 1.0)), source="logistic")

    def fit(self, feature_matrix: np.ndarray, labels: np.ndarray) -> None:
        if LogisticRegression is None:
            raise RuntimeError("scikit-learn is required to fit IndiaClassifier")

        clf = LogisticRegression(max_iter=500)
        clf.fit(feature_matrix, labels)

        self._weights = clf.coef_[0].astype(np.float32)
        self._bias = float(clf.intercept_[0])
        self.save()

    def save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "weights": self._weights.tolist() if self._weights is not None else [],
            "bias": self._bias,
            "feature_type": self._feature_type,
            "feature_dim": self._feature_dim,
        }
        self.model_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def create_india_classifier(model_path: Optional[str] = None) -> IndiaClassifier:
    return IndiaClassifier(model_path=model_path)
