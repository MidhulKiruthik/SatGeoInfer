"""Candidate reranking helpers."""

from typing import Iterable
import numpy as np

from .geo_prior import apply_geographic_prior
from .clustering import haversine_km


def scene_coherence_filter(candidates: list[dict], terrain: str) -> list[dict]:
    if not candidates:
        return candidates

    token_map = {
        "urban": {"airport", "building", "residential", "office", "industrial", "parking", "terminal", "interchange", "mall", "stadium", "tower", "station"},
        "rural_agri": {"farm", "field", "crop", "barn", "greenhouse", "aquaculture", "water_treatment"},
        "forest": {"forest", "park", "wood", "tree", "reserve"},
        "coastal": {"coast", "beach", "port", "harbor", "water", "aquaculture", "ship", "dock"},
        "desert": {"desert", "sand", "arid", "quarry"},
    }

    relevant_tokens = token_map.get(terrain, set())
    ranked = []
    for candidate in candidates:
        scene = str(candidate.get("scene_label", "unknown")).lower()
        scene_score = 1.0
        if scene != "unknown" and relevant_tokens:
            hits = sum(1 for token in relevant_tokens if token in scene)
            if hits:
                scene_score = 1.0 + 0.12 * hits
            elif terrain in {"urban", "rural_agri", "forest", "coastal", "desert"}:
                scene_score = 0.88
        ranked.append({**candidate, "scene_relevance": float(scene_score)})

    ranked.sort(
        key=lambda item: float(item.get("similarity", 0.0)) * float(item.get("scene_relevance", 1.0)),
        reverse=True,
    )
    return ranked


def geographic_outlier_removal(candidates: list[dict], max_zscore: float = 2.0) -> list[dict]:
    """Remove geographically implausible candidates using median+std filtering."""
    if len(candidates) < 6:
        return candidates

    lats = np.asarray([float(c.get("lat", 0.0)) for c in candidates], dtype=float)
    lons = np.asarray([float(c.get("lon", 0.0)) for c in candidates], dtype=float)
    median_lat = float(np.median(lats))
    median_lon = float(np.median(lons))

    distances = np.asarray(
        [haversine_km((median_lat, median_lon), (float(c.get("lat", 0.0)), float(c.get("lon", 0.0)))) for c in candidates],
        dtype=float,
    )

    dist_median = float(np.median(distances))
    dist_std = float(np.std(distances))
    if dist_std <= 1e-6:
        return candidates

    threshold = dist_median + max_zscore * dist_std
    filtered = [candidate for candidate, dist in zip(candidates, distances) if float(dist) <= threshold]
    return filtered if len(filtered) >= max(3, len(candidates) // 3) else candidates


def reciprocal_rank_fusion(*ranked_lists: Iterable[list[dict]], k: int = 60) -> list[dict]:
    scores: dict[str, float] = {}
    docs: dict[str, dict] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            image_id = doc["image_id"]
            scores[image_id] = scores.get(image_id, 0.0) + 1.0 / (k + rank)
            docs[image_id] = doc

    merged = []
    for image_id, score in sorted(scores.items(), key=lambda it: it[1], reverse=True):
        merged.append({**docs[image_id], "rrf_score": score, "similarity": docs[image_id].get("similarity", 0.0)})
    return merged


def rerank_candidates(
    candidates: list[dict],
    terrain: str,
    use_geo_prior: bool = True,
    use_outlier_removal: bool = True,
) -> list[dict]:
    filtered = scene_coherence_filter(candidates, terrain)
    if use_outlier_removal:
        filtered = geographic_outlier_removal(filtered)
    if use_geo_prior:
        filtered = apply_geographic_prior(filtered, terrain)
    reranked = []
    for rank, candidate in enumerate(filtered, start=1):
        sim = float(candidate.get("similarity", 0.0))
        scene_score = float(candidate.get("scene_relevance", 1.0))
        geo_score = float(candidate.get("geo_prior_score", sim)) / max(sim, 1e-6)
        score = sim * scene_score * geo_score
        reranked.append({**candidate, "rrf_score": float(score), "rerank_rank": rank})

    reranked.sort(key=lambda item: float(item.get("rrf_score", 0.0)), reverse=True)
    return reranked
