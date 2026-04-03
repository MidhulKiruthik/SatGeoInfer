"""Terrain index wrappers built on top of base retriever."""

from .retriever import Retriever


class TerrainIndex:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def search(self, query_embedding: list[float], terrain: str, k: int = 30) -> list[dict]:
        terrain = terrain if terrain in Retriever.TERRAIN_CLASSES else "rural_agri"
        terrain_results = self.retriever.retrieve_terrain(
            query_embedding=query_embedding,
            terrain=terrain,
            top_k=k,
            sim_threshold=0.35,
        )

        if len(terrain_results) >= max(5, k // 3):
            return terrain_results[:k]

        global_results = self.retriever.retrieve(
            query_embedding=query_embedding,
            top_k=max(k, 30),
            sim_threshold=0.35,
            use_ensemble=True,
        )

        merged = []
        seen = set()
        for candidate in terrain_results + global_results:
            image_id = candidate.get("image_id")
            if not image_id or image_id in seen:
                continue
            seen.add(image_id)
            merged.append(candidate)
            if len(merged) >= k:
                break
        return merged


def create_terrain_index(retriever: Retriever) -> TerrainIndex:
    return TerrainIndex(retriever)
