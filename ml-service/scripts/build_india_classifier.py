"""Train India-vs-not-India classifier from catalog embeddings."""

from __future__ import annotations

import argparse
import json
import importlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent.parent))

from satgeoinfer.embedder import Embedder
from satgeoinfer.utils import is_india_record


INDIA_BOUNDS = {
    "min_lat": 6.0,
    "max_lat": 38.5,
    "min_lon": 67.0,
    "max_lon": 98.5,
}


def _catalog_path() -> Path:
    return Path(__file__).parent.parent / "data" / "catalog.json"


def _load_catalog() -> list[dict]:
    path = _catalog_path()
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else []
    except Exception:
        return []


def _is_india(lat: float, lon: float) -> bool:
    return (
        INDIA_BOUNDS["min_lat"] <= lat <= INDIA_BOUNDS["max_lat"]
        and INDIA_BOUNDS["min_lon"] <= lon <= INDIA_BOUNDS["max_lon"]
    )


def _feature_from_embedding(item: dict, feature_dim: int) -> np.ndarray:
    emb = np.asarray(item.get("embedding", []), dtype=np.float32)
    if emb.size == 0:
        return np.zeros((feature_dim,), dtype=np.float32)

    norm = float(np.linalg.norm(emb))
    if norm > 0:
        emb = emb / norm

    if emb.size >= feature_dim:
        return emb[:feature_dim]
    return np.pad(emb, (0, feature_dim - emb.size), mode="constant")


def _train_model(x: np.ndarray, y: np.ndarray) -> dict:
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(x, y)

    weights = np.asarray(model.coef_[0], dtype=np.float32)
    bias = float(np.asarray(model.intercept_, dtype=np.float32).reshape(-1)[0])

    positives = int(y.sum())
    negatives = int(len(y) - positives)
    return {
        "weights": weights.tolist(),
        "bias": bias,
        "training_samples": int(len(y)),
        "india_samples": positives,
        "non_india_samples": negatives,
    }


def _train_from_catalog(min_samples: int, feature_dim: int) -> dict:
    rows = [item for item in _load_catalog() if item.get("embedding")]
    if len(rows) < min_samples:
        raise RuntimeError(f"Need at least {min_samples} catalog rows to train India classifier; found {len(rows)}")

    x = np.vstack([_feature_from_embedding(item, feature_dim) for item in rows])
    y = np.asarray([
        1 if _is_india(float(item.get("lat", 0.0)), float(item.get("lon", 0.0))) else 0
        for item in rows
    ], dtype=np.int64)

    positives = int(y.sum())
    negatives = int(len(y) - positives)
    if positives < 10 or negatives < 10:
        raise RuntimeError(
            "Need both India and non-India samples (>=10 each) in catalog for training; "
            f"got india={positives}, non_india={negatives}."
        )

    return _train_model(x, y)


def _train_from_dataset(feature_dim: int, max_samples_per_class: int = 1200) -> dict:
    if importlib.util.find_spec("datasets") is None:
        raise RuntimeError("datasets package is required to train India classifier from cached fMoW data")

    datasets_mod = importlib.import_module("datasets")
    cache_dir = str(Path(__file__).parent.parent / "data" / "fmow")
    dataset = datasets_mod.load_dataset("danielz01/fMoW", split="train", cache_dir=cache_dir)

    embedder = Embedder(use_tta=False)
    positives: list[np.ndarray] = []
    negatives: list[np.ndarray] = []

    for example in dataset:
        target = positives if is_india_record(example) else negatives
        if len(target) >= max_samples_per_class:
            if len(positives) >= max_samples_per_class and len(negatives) >= max_samples_per_class:
                break
            continue

        emb = np.asarray(embedder.embed_image(example["image"]), dtype=np.float32)
        if emb.size == 0:
            continue
        target.append(_feature_from_embedding({"embedding": emb}, feature_dim=feature_dim))

    if len(positives) < 50 or len(negatives) < 50:
        raise RuntimeError(
            "Cached fMoW train split does not contain enough samples for India classifier training; "
            f"got india={len(positives)}, non_india={len(negatives)}."
        )

    x = np.vstack(positives + negatives)
    y = np.asarray([1] * len(positives) + [0] * len(negatives), dtype=np.int64)
    return _train_model(x, y)


def train_and_save(
    min_samples: int = 200,
    feature_dim: int = 768,
    source: str = "auto",
    max_samples_per_class: int = 1200,
) -> Path:
    if source not in {"auto", "catalog", "dataset"}:
        raise RuntimeError(f"Unsupported source '{source}'")

    if source == "catalog":
        learned = _train_from_catalog(min_samples=min_samples, feature_dim=feature_dim)
    elif source == "dataset":
        learned = _train_from_dataset(feature_dim=feature_dim, max_samples_per_class=max_samples_per_class)
    else:
        try:
            learned = _train_from_catalog(min_samples=min_samples, feature_dim=feature_dim)
        except RuntimeError:
            learned = _train_from_dataset(feature_dim=feature_dim, max_samples_per_class=max_samples_per_class)

    artifact = {
        "model": "india_logistic_probe",
        "version": "0.2.0",
        "feature_type": "embedding",
        "feature_dim": int(feature_dim),
        "weights": learned["weights"],
        "bias": learned["bias"],
        "training_samples": learned["training_samples"],
        "india_samples": learned["india_samples"],
        "non_india_samples": learned["non_india_samples"],
    }

    out_path = Path(__file__).parent.parent / "data" / "india_classifier.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train India-vs-not classifier from catalog embeddings")
    parser.add_argument("--min-samples", type=int, default=200, help="Minimum catalog rows required")
    parser.add_argument("--feature-dim", type=int, default=768, help="Embedding dimensions to use")
    parser.add_argument("--source", type=str, default="auto", choices=["auto", "catalog", "dataset"], help="Training source")
    parser.add_argument("--max-samples-per-class", type=int, default=1200, help="Dataset samples per class when using cached fMoW training data")
    args = parser.parse_args()

    out_path = train_and_save(
        min_samples=int(args.min_samples),
        feature_dim=int(args.feature_dim),
        source=str(args.source),
        max_samples_per_class=int(args.max_samples_per_class),
    )
    print(f"Saved trained India classifier: {out_path}")


if __name__ == "__main__":
    main()
