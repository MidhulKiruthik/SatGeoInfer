"""SatGeoInfer - Satellite Image Geolocation Inference System."""

from .embedder import Embedder, create_embedder
from .retriever import Retriever, create_retriever
from .pipeline import SatGeoInfer, create_pipeline
from .clustering import cluster_coordinates, weighted_centroid
from .confidence import geographic_inference, compute_confidence_radius, classify_confidence
from .utils import get_scene_distribution, get_secondary_clusters, haversine_distance
from .satclip_embedder import SatCLIPEmbedder, create_satclip_embedder
from .ensemble import fuse_embeddings
from .terrain_classifier import TerrainClassifier, create_terrain_classifier
from .terrain_index import TerrainIndex, create_terrain_index
from .coverage_map import CoverageMap, create_coverage_map
from .reranker import rerank_candidates
from .india_classifier import IndiaClassifier, create_india_classifier

__version__ = "1.0.0"

__all__ = [
    "Embedder",
    "create_embedder",
    "Retriever",
    "create_retriever",
    "SatGeoInfer",
    "create_pipeline",
    "cluster_coordinates",
    "weighted_centroid",
    "geographic_inference",
    "compute_confidence_radius",
    "classify_confidence",
    "get_scene_distribution",
    "get_secondary_clusters",
    "haversine_distance",
    "SatCLIPEmbedder",
    "create_satclip_embedder",
    "fuse_embeddings",
    "TerrainClassifier",
    "create_terrain_classifier",
    "TerrainIndex",
    "create_terrain_index",
    "CoverageMap",
    "create_coverage_map",
    "rerank_candidates",
    "IndiaClassifier",
    "create_india_classifier",
]
