"""Geographic clustering utilities with adaptive agglomerative clustering."""

from typing import Optional, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors


EARTH_RADIUS_KM = 6371.0


def deg_to_rad(deg):
    return np.radians(deg).astype(float)


def rad_to_deg(rad):
    return np.degrees(rad).astype(float)


def haversine_km(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    lat1, lon1 = np.radians(point_a)
    lat2, lon2 = np.radians(point_b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a)))


def pairwise_haversine_rad(coords_rad: np.ndarray) -> np.ndarray:
    """Compute pairwise haversine distances in radians."""
    lat = coords_rad[:, 0][:, None]
    lon = coords_rad[:, 1][:, None]

    dlat = lat - lat.T
    dlon = lon - lon.T

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2.0) ** 2
    return 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def weighted_centroid_3d(coords_rad: np.ndarray, weights: np.ndarray) -> np.ndarray:
    if len(coords_rad) == 0:
        return np.array([])

    weights = np.asarray(weights, dtype=float)
    if weights.sum() == 0:
        weights = np.ones_like(weights)
    weights = weights / weights.sum()

    lat_rad = coords_rad[:, 0]
    lon_rad = coords_rad[:, 1]

    x = np.cos(lat_rad) * np.cos(lon_rad)
    y = np.cos(lat_rad) * np.sin(lon_rad)
    z = np.sin(lat_rad)

    x_mean = np.sum(weights * x)
    y_mean = np.sum(weights * y)
    z_mean = np.sum(weights * z)

    lon_mean = np.arctan2(y_mean, x_mean)
    hyp = np.sqrt(x_mean**2 + y_mean**2)
    lat_mean = np.arctan2(z_mean, hyp)
    return np.array([lat_mean, lon_mean])


def compute_adaptive_epsilon(coords_rad: np.ndarray, k: int = 5, percentile: float = 80.0) -> float:
    if len(coords_rad) < k + 1:
        return 300.0 / EARTH_RADIUS_KM

    nn = NearestNeighbors(metric="haversine", n_neighbors=min(k + 1, len(coords_rad)))
    nn.fit(coords_rad)
    distances, _ = nn.kneighbors(coords_rad)
    kth_distances = distances[:, k] if distances.shape[1] > k else distances[:, -1]
    adaptive = float(np.percentile(kth_distances, percentile))
    min_threshold = 40.0 / EARTH_RADIUS_KM
    max_threshold = 350.0 / EARTH_RADIUS_KM
    return float(np.clip(adaptive, min_threshold, max_threshold))


def remove_outliers_by_distance(
    coords_rad: np.ndarray,
    weights: np.ndarray,
    max_distance_km: float = 1000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(coords_rad) < 3:
        return coords_rad, weights

    centroid = weighted_centroid_3d(coords_rad, weights)
    centroid_lat = rad_to_deg(centroid[0])
    centroid_lon = rad_to_deg(centroid[1])

    distances = []
    for coord in coords_rad:
        lat = rad_to_deg(coord[0])
        lon = rad_to_deg(coord[1])
        distances.append(haversine_km((centroid_lat, centroid_lon), (lat, lon)))

    distances = np.asarray(distances)
    mask = distances <= max_distance_km
    return coords_rad[mask], weights[mask]


def iterative_outlier_removal(
    coords_rad: np.ndarray,
    weights: np.ndarray,
    threshold_km: float = 500.0,
    min_points: int = 3,
    max_iterations: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    current_coords = coords_rad.copy()
    current_weights = weights.copy()

    for _ in range(max_iterations):
        if len(current_coords) <= min_points:
            break

        centroid = weighted_centroid_3d(current_coords, current_weights)
        centroid_lat = rad_to_deg(centroid[0])
        centroid_lon = rad_to_deg(centroid[1])

        distances = []
        for coord in current_coords:
            lat = rad_to_deg(coord[0])
            lon = rad_to_deg(coord[1])
            distances.append(haversine_km((centroid_lat, centroid_lon), (lat, lon)))

        distances = np.asarray(distances)
        if np.all(distances <= threshold_km):
            break

        mask = distances <= threshold_km
        current_coords = current_coords[mask]
        current_weights = current_weights[mask]

    return current_coords, current_weights


def cluster_coordinates(
    candidates: list[dict],
    use_adaptive_eps: bool = True,
    base_eps_km: float = 220.0,
    min_samples: int = 2,
) -> Optional[tuple]:
    if len(candidates) < 2:
        return None

    lats = np.asarray([c["lat"] for c in candidates], dtype=float)
    lons = np.asarray([c["lon"] for c in candidates], dtype=float)
    similarities = np.asarray([c["similarity"] for c in candidates], dtype=float)

    coords_rad = np.column_stack([deg_to_rad(lats), deg_to_rad(lons)])
    weights = similarities ** 2

    if len(candidates) < max(min_samples, 3):
        labels = np.zeros(len(candidates), dtype=int)
        return coords_rad, weights, labels, coords_rad

    if use_adaptive_eps:
        threshold_rad = compute_adaptive_epsilon(coords_rad, k=min(max(min_samples, 2), len(candidates) - 1))
        max_rad = max(40.0 / EARTH_RADIUS_KM, float(base_eps_km) / EARTH_RADIUS_KM)
        threshold_rad = float(np.clip(threshold_rad, 40.0 / EARTH_RADIUS_KM, max_rad))
    else:
        threshold_rad = base_eps_km / EARTH_RADIUS_KM

    pairwise_dist = pairwise_haversine_rad(coords_rad)
    try:
        labels = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=threshold_rad,
        ).fit_predict(pairwise_dist)
    except TypeError:
        labels = AgglomerativeClustering(
            n_clusters=None,
            affinity="precomputed",
            linkage="average",
            distance_threshold=threshold_rad,
        ).fit_predict(pairwise_dist)
    unique_labels = set(labels)

    if len(unique_labels) <= 1 or (len(unique_labels) == 2 and -1 in labels):
        dominant_indices = np.arange(len(candidates))
    else:
        label_scores = {}
        for lab in unique_labels:
            idx = np.where(labels == lab)[0]
            sim_weight = float(weights[idx].sum())
            rrf_weight = float(sum(float(candidates[int(i)].get("rrf_score", 0.0)) for i in idx))
            label_scores[int(lab)] = sim_weight + rrf_weight

        if label_scores:
            dominant_label = sorted(label_scores.items(), key=lambda item: item[1], reverse=True)[0][0]
            dominant_indices = np.where(labels == dominant_label)[0]
        else:
            dominant_indices = np.arange(len(candidates))

    dominant_coords_rad = coords_rad[dominant_indices]
    dominant_weights = weights[dominant_indices]
    dominant_coords_rad, dominant_weights = iterative_outlier_removal(
        dominant_coords_rad,
        dominant_weights,
        threshold_km=400.0,
        min_points=3,
    )

    return dominant_coords_rad, dominant_weights, labels, coords_rad


def weighted_centroid(coords: list[tuple], weights: list[float]) -> tuple:
    if not coords:
        return (0.0, 0.0)

    coords_rad = np.asarray([[deg_to_rad(lat), deg_to_rad(lon)] for lat, lon in coords], dtype=float)
    weights_arr = np.asarray(weights, dtype=float)
    centroid_rad = weighted_centroid_3d(coords_rad, weights_arr)
    if len(centroid_rad) == 0:
        return (0.0, 0.0)
    return float(rad_to_deg(centroid_rad[0])), float(rad_to_deg(centroid_rad[1]))


def compute_cluster_statistics(
    coords_rad: np.ndarray,
    weights: np.ndarray,
    centroid_rad: np.ndarray,
) -> dict:
    if len(coords_rad) == 0:
        return {}

    centroid_lat = rad_to_deg(centroid_rad[0])
    centroid_lon = rad_to_deg(centroid_rad[1])

    distances = []
    for coord in coords_rad:
        lat = rad_to_deg(coord[0])
        lon = rad_to_deg(coord[1])
        distances.append(haversine_km((centroid_lat, centroid_lon), (lat, lon)))

    distances = np.asarray(distances)
    weights_norm = weights / weights.sum() if weights.sum() != 0 else np.ones_like(weights) / len(weights)

    return {
        "mean_distance": float(np.mean(distances)),
        "std_distance": float(np.std(distances)),
        "median_distance": float(np.median(distances)),
        "max_distance": float(np.max(distances)),
        "weighted_mean_distance": float(np.sum(weights_norm * distances)),
        "compactness_score": float(1.0 / (1.0 + np.mean(distances))),
    }
