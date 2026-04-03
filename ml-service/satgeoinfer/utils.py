"""Utility functions for satellite geolocation inference."""

from collections import Counter
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Any

import numpy as np

from .clustering import haversine_km, weighted_centroid_3d, rad_to_deg


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return haversine_km((lat1, lon1), (lat2, lon2))


def is_india_country_code(country_code: Any) -> bool:
    code = str(country_code or "").strip().upper()
    return code in {"IND", "IN"}


def is_india_record(record: dict[str, Any]) -> bool:
    country_code = str(record.get("country_code") or "").strip()
    if country_code:
        return is_india_country_code(country_code)

    lat = float(record.get("lat", 0.0))
    lon = float(record.get("lon", 0.0))
    return 6.0 <= lat <= 38.5 and 67.0 <= lon <= 98.5


def fmow_image_id(record: dict[str, Any], default_prefix: str = "sample") -> str:
    image_id = str(record.get("image_id") or "").strip()
    if image_id:
        return image_id

    img_path = str(record.get("img_path") or "").strip()
    if img_path:
        return img_path.replace("/", "__")

    img_filename = str(record.get("img_filename") or "").strip()
    if img_filename:
        return img_filename

    return f"{default_prefix}_unknown"


def fmow_site_id(record: dict[str, Any]) -> str:
    img_path = str(record.get("img_path") or "").strip()
    if img_path:
        path = PurePosixPath(img_path)
        if path.parent.name:
            return path.parent.name
    return fmow_image_id(record)


@lru_cache(maxsize=1000)
def reverse_geocode(lat: float, lon: float) -> dict:
    if 5 <= lat <= 37 and 68 <= lon <= 97.5:
        return {
            "country": "India",
            "country_code": "IN",
            "region": _guess_indian_region(lat, lon),
            "city": "",
            "continent": "Asia",
        }

    return {
        "country": "",
        "country_code": "",
        "region": "",
        "city": "",
        "continent": _estimate_continent(lat, lon),
    }


def _guess_indian_region(lat: float, lon: float) -> str:
    if lon < 74:
        return "West India"
    if lon < 82:
        return "Central India"
    if lat > 28:
        return "North India"
    return "South India"


def _estimate_continent(lat: float, lon: float) -> str:
    if 35 <= lat <= 72 and -10 <= lon <= 40:
        return "Europe"
    if -55 <= lat <= 60 and -130 <= lon <= -35:
        return "North America"
    if -55 <= lat <= 15 and -80 <= lon <= -35:
        return "South America"
    if -35 <= lat <= 35 and -20 <= lon <= 55:
        return "Africa"
    if 10 <= lat <= 55 and 60 <= lon <= 150:
        return "Asia"
    if -50 <= lat <= -10 and 110 <= lon <= 180:
        return "Oceania"
    return "Unknown"


def _get_continent_from_code(code: str) -> str:
    code = code.upper()
    if code == "IN":
        return "Asia"
    return _estimate_continent(0, 0)


def get_country_distribution(candidates: list[dict]) -> dict[str, int]:
    countries = []
    for c in candidates:
        geo_info = reverse_geocode(c.get("lat", 0), c.get("lon", 0))
        if geo_info.get("country"):
            countries.append(geo_info["country"])
    return dict(Counter(countries))


def get_scene_distribution(candidates: list[dict], labels: np.ndarray) -> dict[str, int]:
    scene_labels = [c.get("scene_label", "unknown") for c in candidates]
    return dict(Counter(scene_labels))


def get_secondary_clusters(labels: np.ndarray, coords_rad: np.ndarray) -> list[dict]:
    unique_labels = sorted(set(labels))
    if len(unique_labels) <= 1:
        return []

    clusters = []
    for label in unique_labels:
        if label == -1:
            continue
        indices = np.where(labels == label)[0]
        if len(indices) < 2:
            continue

        cluster_coords = coords_rad[indices]
        weights = np.ones(len(indices))
        centroid_rad = weighted_centroid_3d(cluster_coords, weights)
        if len(centroid_rad) > 0:
            clusters.append({
                "centroid_lat": float(rad_to_deg(centroid_rad[0])),
                "centroid_lon": float(rad_to_deg(centroid_rad[1])),
                "size": int(len(indices)),
            })

    clusters.sort(key=lambda x: x["size"], reverse=True)
    return clusters[1:6]


def validate_coordinates(lat: float, lon: float) -> bool:
    return -90 <= lat <= 90 and -180 <= lon <= 180
