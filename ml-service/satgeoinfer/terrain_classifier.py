"""Terrain classifier with linear-probe support and heuristic fallback."""

from dataclasses import dataclass
import json
from pathlib import Path
from PIL import Image
import numpy as np


TERRAINS = ["urban", "rural_agri", "desert", "forest", "coastal"]


@dataclass
class TerrainPrediction:
    terrain: str
    confidence: float


class TerrainClassifier:
    def __init__(self, model_path: str | None = None):
        self.model_path = Path(model_path) if model_path else (Path(__file__).parent.parent / "data" / "terrain_classifier.json")
        self._weights: np.ndarray | None = None
        self._bias: np.ndarray | None = None
        self._classes: list[str] = TERRAINS.copy()
        self._feature_type = "rgb_stats"
        self._feature_dim = 10
        self._load_model()

    def _load_model(self) -> None:
        if not self.model_path.exists():
            return
        try:
            payload = json.loads(self.model_path.read_text(encoding="utf-8"))
            if payload.get("model") != "terrain_linear_probe":
                return

            feature_type = str(payload.get("feature_type", "rgb_stats"))
            feature_dim = int(payload.get("feature_dim", 10))
            weights = np.asarray(payload.get("weights", []), dtype=np.float32)
            bias = np.asarray(payload.get("bias", []), dtype=np.float32)
            classes = [str(item) for item in payload.get("classes", [])]
            if weights.ndim == 2 and bias.ndim == 1 and weights.shape[0] == len(classes) and len(classes) >= 2:
                if set(classes).issubset(set(TERRAINS)):
                    self._weights = weights
                    self._bias = bias
                    self._classes = classes
                    self._feature_type = feature_type
                    self._feature_dim = feature_dim
        except Exception:
            self._weights = None
            self._bias = None
            self._classes = TERRAINS.copy()
            self._feature_type = "rgb_stats"
            self._feature_dim = 10

    def _extract_features(self, image: Image.Image) -> np.ndarray:
        arr = np.asarray(image.convert("RGB").resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
        red = float(arr[..., 0].mean())
        green = float(arr[..., 1].mean())
        blue = float(arr[..., 2].mean())
        var = float(arr.var())
        std_r = float(arr[..., 0].std())
        std_g = float(arr[..., 1].std())
        std_b = float(arr[..., 2].std())
        rg = float(np.mean(arr[..., 0] - arr[..., 1]))
        gb = float(np.mean(arr[..., 1] - arr[..., 2]))
        brightness = float(arr.mean())
        return np.asarray([red, green, blue, var, std_r, std_g, std_b, rg, gb, brightness], dtype=np.float32)

    def _extract_embedding_features(self, embedding: list[float] | np.ndarray) -> np.ndarray:
        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if emb.size == 0:
            return np.zeros((self._feature_dim,), dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 0:
            emb = emb / norm
        if emb.size == self._feature_dim:
            return emb
        if emb.size > self._feature_dim:
            return emb[: self._feature_dim]
        return np.pad(emb, (0, self._feature_dim - emb.size), mode="constant")

    def _predict_model(self, features: np.ndarray) -> TerrainPrediction | None:
        if self._weights is None or self._bias is None:
            return None

        if features.shape[0] != self._weights.shape[1]:
            if features.shape[0] > self._weights.shape[1]:
                features = features[: self._weights.shape[1]]
            else:
                features = np.pad(features, (0, self._weights.shape[1] - features.shape[0]), mode="constant")

        logits = self._weights @ features + self._bias
        logits = logits - np.max(logits)
        probs = np.exp(logits)
        probs = probs / (np.sum(probs) + 1e-8)
        idx = int(np.argmax(probs))
        terrain = self._classes[idx] if idx < len(self._classes) else TERRAINS[idx]
        return TerrainPrediction(terrain, float(probs[idx]))

    def predict(self, image: Image.Image, embedding: list[float] | np.ndarray | None = None) -> TerrainPrediction:
        model_pred = None
        if self._feature_type == "embedding" and embedding is not None:
            model_pred = self._predict_model(self._extract_embedding_features(embedding))
        elif self._feature_type == "rgb_stats":
            model_pred = self._predict_model(self._extract_features(image))

        if model_pred is None and embedding is not None:
            model_pred = self._predict_model(self._extract_embedding_features(embedding))

        if model_pred is not None:
            return model_pred

        arr = np.asarray(image.convert("RGB").resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
        green = float(arr[..., 1].mean())
        blue = float(arr[..., 2].mean())
        red = float(arr[..., 0].mean())
        var = float(arr.var())

        if blue > 0.45 and green > 0.35:
            return TerrainPrediction("coastal", 0.62)
        if red > 0.48 and green < 0.35:
            return TerrainPrediction("desert", 0.58)
        if green > 0.46 and var > 0.03:
            return TerrainPrediction("forest", 0.64)
        if var < 0.02:
            return TerrainPrediction("urban", 0.55)
        return TerrainPrediction("rural_agri", 0.57)


def create_terrain_classifier() -> TerrainClassifier:
    return TerrainClassifier()
