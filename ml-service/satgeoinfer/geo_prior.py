"""Geographic priors for terrain-aware reranking."""

from __future__ import annotations

import json
from pathlib import Path


DEFAULT_PRIOR = {
    "urban": {"North India": 0.22, "West India": 0.26, "South India": 0.24, "Central India": 0.18, "East India": 0.10},
    "rural_agri": {"North India": 0.32, "West India": 0.18, "South India": 0.20, "Central India": 0.18, "East India": 0.12},
    "desert": {"West India": 0.62, "North India": 0.15, "Central India": 0.11, "South India": 0.05, "East India": 0.07},
    "forest": {"Central India": 0.28, "South India": 0.23, "North India": 0.17, "West India": 0.14, "East India": 0.18},
    "coastal": {"South India": 0.35, "West India": 0.24, "East India": 0.30, "North India": 0.04, "Central India": 0.07},
}


def _prior_file_path() -> Path:
    return Path(__file__).parent.parent / "data" / "geo_priors.json"


def load_geo_priors() -> dict[str, dict[str, float]]:
    path = _prior_file_path()
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                normalized: dict[str, dict[str, float]] = {}
                for terrain, region_map in payload.items():
                    if not isinstance(region_map, dict):
                        continue
                    normalized[str(terrain)] = {
                        str(region): float(weight)
                        for region, weight in region_map.items()
                    }
                if normalized:
                    return normalized
        except Exception:
            pass
    return DEFAULT_PRIOR


def _bucket_region(lat: float, lon: float) -> str:
    if lon >= 88.0:
        return "East India"
    if lon < 74:
        return "West India"
    if lon < 82:
        return "Central India"
    if lat > 28:
        return "North India"
    return "South India"


def apply_geographic_prior(candidates: list[dict], terrain: str) -> list[dict]:
    prior = load_geo_priors().get(terrain, {})
    reranked = []
    for candidate in candidates:
        region = _bucket_region(float(candidate.get("lat", 0.0)), float(candidate.get("lon", 0.0)))
        region_prior = prior.get(region, 0.12)
        geo_score = float(candidate.get("similarity", 0.0)) * (0.6 + region_prior)
        reranked.append({**candidate, "geo_prior_score": geo_score, "region_bucket": region})

    reranked.sort(key=lambda x: x.get("geo_prior_score", 0.0), reverse=True)
    return reranked
