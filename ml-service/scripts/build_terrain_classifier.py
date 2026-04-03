"""Train/save a linear terrain classifier over index embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


TERRAINS = ["urban", "rural_agri", "desert", "forest", "coastal"]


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


def _feature_from_item(item: dict, feature_dim: int) -> np.ndarray:
    emb = np.asarray(item.get("embedding", []), dtype=np.float32)
    if emb.size == 0:
        return np.zeros((feature_dim,), dtype=np.float32)

    norm = float(np.linalg.norm(emb))
    if norm > 0:
        emb = emb / norm

    if emb.size >= feature_dim:
        return emb[:feature_dim]
    return np.pad(emb, (0, feature_dim - emb.size), mode="constant")


def _label_for_item(item: dict) -> int:
    terrain = str(item.get("terrain") or "rural_agri")
    if terrain not in TERRAINS:
        terrain = "rural_agri"
    return TERRAINS.index(terrain)


def train_and_save(min_samples: int = 100, feature_dim: int = 768) -> Path:
    catalog = _load_catalog()
    rows = [item for item in catalog if item.get("embedding")]
    if len(rows) < min_samples:
        raise RuntimeError(f"Need at least {min_samples} catalog rows to train terrain classifier; found {len(rows)}")

    x = np.vstack([_feature_from_item(item, feature_dim=feature_dim) for item in rows])
    y = np.asarray([_label_for_item(item) for item in rows], dtype=np.int64)

    unique_labels = np.unique(y)
    if unique_labels.size < 2:
        raise RuntimeError("Need at least 2 terrain classes in catalog to train terrain classifier")

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(x, y)

    coef = np.asarray(model.coef_, dtype=np.float32)
    intercept = np.atleast_1d(np.asarray(model.intercept_, dtype=np.float32))
    classes = [TERRAINS[int(idx)] for idx in np.asarray(model.classes_, dtype=np.int64).tolist()]

    artifact = {
        "model": "terrain_linear_probe",
        "version": "0.2.0",
        "classes": classes,
        "feature_type": "embedding",
        "feature_dim": int(x.shape[1]),
        "weights": coef.tolist(),
        "bias": intercept.tolist(),
        "training_samples": int(len(rows)),
    }

    out_path = Path(__file__).parent.parent / "data" / "terrain_classifier.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train terrain linear probe from catalog embeddings")
    parser.add_argument("--min-samples", type=int, default=100, help="Minimum catalog rows required")
    parser.add_argument("--feature-dim", type=int, default=768, help="Embedding dimensions to use")
    args = parser.parse_args()

    out_path = train_and_save(min_samples=int(args.min_samples), feature_dim=int(args.feature_dim))
    print(f"Saved trained terrain classifier: {out_path}")


if __name__ == "__main__":
    main()
