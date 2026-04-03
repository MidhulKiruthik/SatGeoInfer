"""Vector retrieval with offline catalog and optional ChromaDB persistence."""

import json
import os
from pathlib import Path
from typing import Optional, Literal
from collections import defaultdict
import math
import numpy as np
import hashlib

try:
    import chromadb
    from chromadb.config import Settings
except Exception:  # pragma: no cover - optional dependency path
    chromadb = None
    Settings = None

try:
    import faiss
except Exception:  # pragma: no cover - optional dependency path
    faiss = None


def get_project_root() -> Path:
    """Get the project root directory (parent of ml-service)."""
    return Path(__file__).parent.parent


class Retriever:
    """ChromaDB-based image retrieval with ensemble support."""

    COLLECTION_NAME = "fmow_embeddings"
    PERSIST_DIR = "./chroma_index"
    TERRAIN_CLASSES = ["urban", "rural_agri", "desert", "forest", "coastal"]

    DEFAULT_RETRY_SCHEDULE = [
        {"top_k": 100, "threshold": 0.65},
        {"top_k": 200, "threshold": 0.55},
        {"top_k": 500, "threshold": 0.45},
    ]
    
    MIN_CANDIDATES = 10
    MAX_RETRIES = 3

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        retry_schedule: Optional[list[dict]] = None,
        ensemble_strategy: Literal["rrf", "weighted", "hybrid"] = "rrf"
    ):
        """Initialize retriever with ChromaDB client.

        Args:
            persist_dir: Directory for persistent storage
            retry_schedule: List of retry configurations with top_k and threshold
            ensemble_strategy: Fusion strategy for multiple retrieval passes
                - 'rrf': Reciprocal Rank Fusion
                - 'weighted': Weighted score fusion
                - 'hybrid': Combination of both
        """
        if persist_dir is None:
            project_root = get_project_root()
            persist_dir = str(project_root / "chroma_index")
        
        self.persist_dir = persist_dir
        self.retry_schedule = retry_schedule or self.DEFAULT_RETRY_SCHEDULE
        self.ensemble_strategy = ensemble_strategy
        self._catalog: list[dict] = []
        self._dim: Optional[int] = None
        self._faiss_enabled = faiss is not None
        self._global_index = None
        self._terrain_indexes: dict[str, object] = {}
        self._global_lookup: list[int] = []
        self._terrain_lookup: dict[str, list[int]] = {t: [] for t in self.TERRAIN_CLASSES}

        os.makedirs(self.persist_dir, exist_ok=True)

        self.client = None
        self.collection = None
        self._load_catalog()
        if chromadb is not None:
            try:
                self.client = chromadb.PersistentClient(path=self.persist_dir)
                self.collection = self.client.get_or_create_collection(
                    name=self.COLLECTION_NAME,
                    metadata={"description": "satellite image embeddings"}
                )
            except Exception:
                self.client = None
                self.collection = None

        self.build_faiss_indexes(force_rebuild=False)

    def _catalog_path(self) -> Path:
        return get_project_root() / "data" / "catalog.json"

    def _faiss_dir(self) -> Path:
        return get_project_root() / "faiss_indexes"

    def _global_faiss_path(self) -> Path:
        return self._faiss_dir() / "global.index"

    def _terrain_faiss_path(self, terrain: str) -> Path:
        return self._faiss_dir() / f"terrain_{terrain}.index"

    def _coverage_path(self) -> Path:
        return get_project_root() / "data" / "coverage_map.json"

    def _sample_dir(self) -> Path:
        return get_project_root() / "sample_images"

    def _load_catalog(self) -> None:
        catalog_path = self._catalog_path()
        if catalog_path.exists():
            try:
                loaded = json.loads(catalog_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    self._catalog = []
                    for item in loaded:
                        if not isinstance(item, dict):
                            continue
                        normalized = {
                            **item,
                            "terrain": item.get("terrain") or self._infer_terrain(str(item.get("scene_label", ""))),
                        }
                        self._catalog.append(normalized)
                    if self._catalog and "embedding" in self._catalog[0]:
                        self._dim = len(self._catalog[0]["embedding"])
                    return
                self._catalog = []
            except Exception:
                self._catalog = []

        sample_dir = self._sample_dir()
        if not sample_dir.exists():
            return

        for meta_file in sorted(sample_dir.glob("*_metadata.txt")):
            meta = self._parse_metadata(meta_file)
            stem_prefix = meta_file.name.replace("_metadata.txt", "")
            matched = sorted(sample_dir.glob(f"{stem_prefix}_*.jpg"))
            if not matched:
                continue
            image_path = matched[0]
            image_name = image_path.name
            self._catalog.append({
                "image_id": image_name.replace(".jpg", ""),
                "lat": meta.get("Latitude", 0.0),
                "lon": meta.get("Longitude", 0.0),
                "scene_label": meta.get("Category", "unknown"),
                "terrain": self._infer_terrain(str(meta.get("Category", "unknown"))),
                "embedding": self._embedding_from_metadata(meta, image_name),
                "source": "sample"
            })

        if self._catalog:
            self._dim = len(self._catalog[0]["embedding"])

    def _persist_catalog(self) -> None:
        catalog_path = self._catalog_path()
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "image_id": item["image_id"],
                "embedding": item.get("embedding", []),
                "lat": float(item.get("lat", 0.0)),
                "lon": float(item.get("lon", 0.0)),
                "scene_label": item.get("scene_label", "unknown"),
                "terrain": item.get("terrain", self._infer_terrain(item.get("scene_label", "unknown"))),
                "source": item.get("source", "indexed"),
                "season": item.get("season"),
                "acquisition_date": item.get("acquisition_date"),
                "grid_cell": item.get("grid_cell"),
                "country_code": item.get("country_code"),
                "site_id": item.get("site_id"),
            }
            for item in self._catalog
        ]
        catalog_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _persist_coverage_map(self) -> None:
        coverage = self.get_coverage_map()
        coverage_path = self._coverage_path()
        coverage_path.parent.mkdir(parents=True, exist_ok=True)
        coverage_path.write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    def _parse_metadata(self, meta_file: Path) -> dict:
        data = {}
        for line in meta_file.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            if key in {"Latitude", "Longitude"}:
                try:
                    data[key] = float(value)
                except ValueError:
                    data[key] = 0.0
            else:
                data[key] = value
        return data

    def _embedding_from_metadata(self, meta: dict, seed_text: str) -> list[float]:
        dim = self._dim or 768
        seed_hash = hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:8]
        seed = int(seed_hash, 16)
        rng = np.random.default_rng(seed)
        base = rng.normal(0, 1, dim)
        lat = float(meta.get("Latitude", 0.0))
        lon = float(meta.get("Longitude", 0.0))
        base[:4] = np.array([lat / 90.0, lon / 180.0, math.sin(math.radians(lat)), math.cos(math.radians(lon))])
        norm = np.linalg.norm(base) or 1.0
        return (base / norm).astype(np.float32).tolist()

    def _infer_terrain(self, scene_label: str) -> str:
        label = (scene_label or "").lower()
        if any(token in label for token in ["airport", "building", "residential", "industrial", "urban"]):
            return "urban"
        if any(token in label for token in ["forest", "wood", "jungle", "tree"]):
            return "forest"
        if any(token in label for token in ["desert", "sand", "arid"]):
            return "desert"
        if any(token in label for token in ["coast", "beach", "port", "harbor", "sea", "water"]):
            return "coastal"
        return "rural_agri"

    def _build_index_from_embeddings(self, embeddings: np.ndarray):
        if faiss is None:
            return None
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings.astype(np.float32))
        return index

    def build_faiss_indexes(self, force_rebuild: bool = True) -> dict[str, int]:
        """Build or reload global/terrain FAISS indexes from catalog embeddings."""
        if not self._faiss_enabled or not self._catalog:
            return {"global": 0, **{terrain: 0 for terrain in self.TERRAIN_CLASSES}}

        self._faiss_dir().mkdir(parents=True, exist_ok=True)
        self._global_lookup = []
        self._terrain_lookup = {t: [] for t in self.TERRAIN_CLASSES}

        all_embeddings = []
        terrain_embeddings: dict[str, list[np.ndarray]] = {t: [] for t in self.TERRAIN_CLASSES}

        for idx, item in enumerate(self._catalog):
            emb = np.asarray(item.get("embedding", []), dtype=np.float32)
            if emb.size == 0:
                continue
            norm = np.linalg.norm(emb) or 1.0
            emb = (emb / norm).astype(np.float32)
            all_embeddings.append(emb)
            self._global_lookup.append(idx)

            terrain = str(item.get("terrain") or self._infer_terrain(str(item.get("scene_label", ""))))
            if terrain not in terrain_embeddings:
                terrain = "rural_agri"
            terrain_embeddings[terrain].append(emb)
            self._terrain_lookup[terrain].append(idx)

        if not all_embeddings:
            self._global_index = None
            self._terrain_indexes = {}
            return {"global": 0, **{terrain: 0 for terrain in self.TERRAIN_CLASSES}}

        global_matrix = np.vstack(all_embeddings)
        self._global_index = self._build_index_from_embeddings(global_matrix)
        if self._global_index is not None:
            faiss.write_index(self._global_index, str(self._global_faiss_path()))

        self._terrain_indexes = {}
        terrain_sizes: dict[str, int] = {}
        for terrain in self.TERRAIN_CLASSES:
            vectors = terrain_embeddings.get(terrain, [])
            if vectors:
                terrain_matrix = np.vstack(vectors)
                terrain_index = self._build_index_from_embeddings(terrain_matrix)
                self._terrain_indexes[terrain] = terrain_index
                if terrain_index is not None:
                    faiss.write_index(terrain_index, str(self._terrain_faiss_path(terrain)))
                terrain_sizes[terrain] = int(len(vectors))
            else:
                self._terrain_indexes[terrain] = None
                terrain_sizes[terrain] = 0

        return {"global": int(len(all_embeddings)), **terrain_sizes}

    def _l2_to_cosine(self, l2_distance: float) -> float:
        """Convert squared L2 distance to cosine similarity for normalized vectors."""
        return 1.0 - (l2_distance / 2.0)

    def store(
        self,
        image_id: str,
        embedding: list[float],
        lat: float,
        lon: float,
        scene_label: str,
        terrain: Optional[str] = None,
        source: str = "indexed",
        season: Optional[str] = None,
        acquisition_date: Optional[str] = None,
        grid_cell: Optional[str] = None,
        country_code: Optional[str] = None,
        site_id: Optional[str] = None,
    ) -> None:
        """Store an image embedding with metadata."""
        resolved_terrain = terrain or self._infer_terrain(scene_label)
        entry = {
            "image_id": image_id,
            "embedding": list(embedding),
            "lat": float(lat),
            "lon": float(lon),
            "scene_label": scene_label,
            "terrain": resolved_terrain,
            "source": source,
            "season": season,
            "acquisition_date": acquisition_date,
            "grid_cell": grid_cell,
            "country_code": country_code,
            "site_id": site_id,
        }
        self._catalog = [c for c in self._catalog if c["image_id"] != image_id]
        self._catalog.append(entry)
        self._dim = len(embedding)
        self._persist_catalog()
        self._persist_coverage_map()
        self.build_faiss_indexes(force_rebuild=True)

        if self.collection is not None:
            try:
                self.collection.upsert(
                    ids=[image_id],
                    embeddings=[embedding],
                    metadatas=[{
                        "lat": lat,
                        "lon": lon,
                        "scene_label": scene_label
                    }],
                    documents=[scene_label]
                )
            except Exception:
                pass

    def store_many(self, entries: list[dict]) -> int:
        """Store multiple catalog entries and rebuild indexes once."""
        if not entries:
            return 0

        by_id = {item["image_id"]: item for item in self._catalog if item.get("image_id")}
        for item in entries:
            image_id = str(item.get("image_id", "")).strip()
            embedding = item.get("embedding")
            if not image_id or not embedding:
                continue

            scene_label = str(item.get("scene_label") or "unknown")
            resolved = {
                "image_id": image_id,
                "embedding": list(embedding),
                "lat": float(item.get("lat", 0.0)),
                "lon": float(item.get("lon", 0.0)),
                "scene_label": scene_label,
                "terrain": str(item.get("terrain") or self._infer_terrain(scene_label)),
                "source": str(item.get("source") or "indexed"),
                "season": item.get("season"),
                "acquisition_date": item.get("acquisition_date"),
                "grid_cell": item.get("grid_cell"),
                "country_code": item.get("country_code"),
                "site_id": item.get("site_id"),
            }
            by_id[image_id] = resolved

        self._catalog = list(by_id.values())
        first = next((x for x in self._catalog if x.get("embedding")), None)
        if first is not None:
            self._dim = len(first["embedding"])

        self._persist_catalog()
        self._persist_coverage_map()
        self.build_faiss_indexes(force_rebuild=True)
        return len(entries)

    def _reciprocal_rank_fusion(
        self,
        result_lists: list[list[dict]],
        k: int = 60
    ) -> list[dict]:
        """Apply Reciprocal Rank Fusion to combine multiple result sets.
        
        RRF formula: 1 / (k + rank)
        
        Args:
            result_lists: List of ranked result lists
            k: RRF constant (higher = less weight to rank)
            
        Returns:
            Fused and reranked results
        """
        scores = defaultdict(float)
        doc_scores = {}

        for result_list in result_lists:
            for rank, doc in enumerate(result_list, 1):
                doc_id = doc["image_id"]
                rrf_score = 1.0 / (k + rank)
                scores[doc_id] += rrf_score
                doc_scores[doc_id] = doc

        reranked = sorted(
            [(doc_id, score) for doc_id, score in scores.items()],
            key=lambda x: x[1],
            reverse=True
        )

        fused_results = []
        for doc_id, score in reranked:
            doc = doc_scores[doc_id].copy()
            doc["rrf_score"] = float(score)
            fused_results.append(doc)

        return fused_results

    def _weighted_score_fusion(
        self,
        result_lists: list[list[dict]],
        weights: Optional[list[float]] = None
    ) -> list[dict]:
        """Apply weighted score fusion to combine results.
        
        Args:
            result_lists: List of result lists with similarity scores
            weights: Weights for each result list (default: equal weights)
            
        Returns:
            Fused and reranked results
        """
        if weights is None:
            weights = [1.0 / len(result_lists)] * len(result_lists)
        
        weights = [float(w) / float(sum(weights)) for w in weights]
        
        scores = defaultdict(float)
        doc_scores = {}

        for result_list, weight in zip(result_lists, weights):
            for doc in result_list:
                doc_id = doc["image_id"]
                scores[doc_id] += weight * doc["similarity"]
                doc_scores[doc_id] = doc

        reranked = sorted(
            [(doc_id, score) for doc_id, score in scores.items()],
            key=lambda x: x[1],
            reverse=True
        )

        fused_results = []
        for doc_id, score in reranked:
            doc = doc_scores[doc_id].copy()
            doc["fused_score"] = float(score)
            fused_results.append(doc)

        return fused_results

    def _apply_ensemble_fusion(
        self,
        result_lists: list[list[dict]]
    ) -> list[dict]:
        """Apply ensemble fusion strategy to combine results."""
        if len(result_lists) == 1:
            return result_lists[0]
        
        if self.ensemble_strategy == "rrf":
            return self._reciprocal_rank_fusion(result_lists)
        elif self.ensemble_strategy == "weighted":
            return self._weighted_score_fusion(result_lists)
        else:
            rrf_results = self._reciprocal_rank_fusion(result_lists)
            weighted_results = self._weighted_score_fusion(result_lists)
            
            combined = {}
            for i, doc in enumerate(rrf_results):
                doc_id = doc["image_id"]
                combined[doc_id] = {
                    **doc,
                    "hybrid_score": 0.5 * (1.0 / (60 + i + 1)) + 0.5 * doc.get("fused_score", 0)
                }
            
            for doc in weighted_results:
                doc_id = doc["image_id"]
                if doc_id in combined:
                    combined[doc_id]["hybrid_score"] = (
                        0.5 * combined[doc_id].get("rrf_score", 0) / (combined[doc_id].get("rrf_score", 1) or 1) +
                        0.5 * doc.get("fused_score", 0)
                    )
            
            return sorted(
                combined.values(),
                key=lambda x: x.get("hybrid_score", 0),
                reverse=True
            )

    def retrieve(
        self,
        query_embedding: list[float],
        top_k: int = 100,
        sim_threshold: float = 0.65,
        use_ensemble: bool = True
    ) -> list[dict]:
        """Retrieve similar images with optional ensemble fusion.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to retrieve
            sim_threshold: Minimum similarity threshold
            use_ensemble: Use ensemble fusion with multiple retrieval passes
            
        Returns:
            List of candidate dictionaries with image_id, similarity, lat, lon, scene_label
        """
        if not use_ensemble or len(self.retry_schedule) <= 1:
            return self._retrieve_single_pass(query_embedding, top_k, sim_threshold)
        
        result_lists = []
        for config in self.retry_schedule[:2]:
            result_list = self._retrieve_single_pass(
                query_embedding,
                config["top_k"],
                config["threshold"]
            )
            result_lists.append(result_list)
        
        fused_results = self._apply_ensemble_fusion(result_lists)
        
        filtered = [
            {**r, "similarity": r.get("similarity", r.get("fused_score", 0))}
            for r in fused_results
            if r.get("similarity", 0) >= sim_threshold
        ]
        
        seen_ids = set()
        unique_results = []
        for r in filtered:
            if r["image_id"] not in seen_ids:
                seen_ids.add(r["image_id"])
                unique_results.append(r)
        
        return unique_results[:top_k] if len(unique_results) >= self.MIN_CANDIDATES else fused_results[:self.MIN_CANDIDATES]

    def _candidate_from_catalog_idx(self, catalog_idx: int, similarity: float) -> dict:
        item = self._catalog[int(catalog_idx)]
        return {
            "image_id": item["image_id"],
            "similarity": float(similarity),
            "lat": float(item.get("lat", 0.0)),
            "lon": float(item.get("lon", 0.0)),
            "scene_label": item.get("scene_label", "unknown"),
            "terrain": item.get("terrain", "rural_agri"),
            "country_code": item.get("country_code"),
            "site_id": item.get("site_id"),
        }

    def _retrieve_single_pass(
        self,
        query_embedding: list[float],
        top_k: int,
        sim_threshold: float,
        terrain: Optional[str] = None,
    ) -> list[dict]:
        """Single-pass retrieval over FAISS index with scan fallback."""
        if not self._catalog:
            return []

        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q) or 1.0
        q = (q / q_norm).astype(np.float32)

        if self._faiss_enabled:
            if terrain and terrain in self._terrain_indexes and self._terrain_indexes.get(terrain) is not None:
                index = self._terrain_indexes[terrain]
                lookup = self._terrain_lookup.get(terrain, [])
            else:
                index = self._global_index
                lookup = self._global_lookup

            if index is not None and lookup:
                search_k = min(max(top_k * 2, top_k), len(lookup))
                scores, indices = index.search(q.reshape(1, -1), int(search_k))
                results = []
                for score, raw_idx in zip(scores[0], indices[0]):
                    if raw_idx < 0:
                        continue
                    sim = float(score)
                    if sim < sim_threshold:
                        continue
                    catalog_idx = lookup[int(raw_idx)]
                    results.append(self._candidate_from_catalog_idx(catalog_idx, sim))
                if results:
                    return results[:top_k]

        scored = []
        for item in self._catalog:
            if terrain and item.get("terrain") != terrain:
                continue
            emb = np.asarray(item.get("embedding", []), dtype=np.float32)
            if emb.size == 0:
                continue
            emb_norm = np.linalg.norm(emb) or 1.0
            sim = float(np.dot(q, emb / emb_norm))
            if sim >= sim_threshold:
                scored.append({
                    "image_id": item["image_id"],
                    "similarity": sim,
                    "lat": float(item.get("lat", 0.0)),
                    "lon": float(item.get("lon", 0.0)),
                    "scene_label": item.get("scene_label", "unknown"),
                    "terrain": item.get("terrain", "rural_agri"),
                    "country_code": item.get("country_code"),
                    "site_id": item.get("site_id"),
                })

        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:top_k]

    def retrieve_terrain(
        self,
        query_embedding: list[float],
        terrain: str,
        top_k: int = 30,
        sim_threshold: float = 0.4,
    ) -> list[dict]:
        return self._retrieve_single_pass(
            query_embedding=query_embedding,
            top_k=top_k,
            sim_threshold=sim_threshold,
            terrain=terrain,
        )

    def retrieve_by_region(
        self,
        query_embedding: list[float],
        region_bounds: dict,
        top_k: int = 50
    ) -> list[dict]:
        """Retrieve images within a geographic region.
        
        Args:
            query_embedding: Query embedding vector
            region_bounds: Dict with min_lat, max_lat, min_lon, max_lon
            top_k: Maximum results to return
            
        Returns:
            Filtered candidate list within region
        """
        min_lat = region_bounds.get("min_lat", -90)
        max_lat = region_bounds.get("max_lat", 90)
        min_lon = region_bounds.get("min_lon", -180)
        max_lon = region_bounds.get("max_lon", 180)
        candidates = self._retrieve_single_pass(query_embedding, top_k * 3, sim_threshold=0.0)
        filtered = [
            c for c in candidates
            if min_lat <= c["lat"] <= max_lat and min_lon <= c["lon"] <= max_lon
        ]
        return filtered[:top_k]

    def get_collection_size(self) -> int:
        """Get the number of items in the collection."""
        if self.collection is not None:
            try:
                count = int(self.collection.count())
                if count > 0:
                    return count
            except Exception:
                pass
        return len(self._catalog)

    def get_all_ids(self) -> set[str]:
        """Get all IDs currently in the collection."""
        if self.collection is not None:
            try:
                result = self.collection.get()
                return set(result["ids"]) if result and result.get("ids") else set()
            except Exception:
                return set()
        return {item["image_id"] for item in self._catalog}

    def get_coverage_map(self) -> dict[str, int]:
        coverage: dict[str, int] = {}
        for item in self._catalog:
            lat_bucket = round(float(item.get("lat", 0.0)) * 2) / 2
            lon_bucket = round(float(item.get("lon", 0.0)) * 2) / 2
            key = f"lat_{lat_bucket:.1f}_lon_{lon_bucket:.1f}"
            coverage[key] = coverage.get(key, 0) + 1
        return coverage

    def build_sample_catalog(self) -> int:
        self._load_catalog()
        self._persist_catalog()
        self._persist_coverage_map()
        self.build_faiss_indexes(force_rebuild=True)
        return len(self._catalog)

    def get_catalog(self) -> list[dict]:
        return [
            {
                "image_id": item["image_id"],
                "lat": item.get("lat", 0.0),
                "lon": item.get("lon", 0.0),
                "scene_label": item.get("scene_label", "unknown"),
                "terrain": item.get("terrain", "rural_agri"),
                "source": item.get("source", "indexed"),
            }
            for item in self._catalog
        ]


def create_retriever(
    persist_dir: Optional[str] = None,
    retry_schedule: Optional[list[dict]] = None,
    ensemble_strategy: Literal["rrf", "weighted", "hybrid"] = "rrf"
) -> Retriever:
    """Factory function to create a Retriever instance."""
    return Retriever(
        persist_dir=persist_dir,
        retry_schedule=retry_schedule,
        ensemble_strategy=ensemble_strategy
    )
