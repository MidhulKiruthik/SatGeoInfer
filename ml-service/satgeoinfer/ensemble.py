"""Embedding fusion helpers."""

import numpy as np


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def fuse_embeddings(
    remote_embedding: list[float],
    satclip_embedding: list[float] | None = None,
    remote_weight: float = 0.65,
    satclip_weight: float = 0.35,
) -> list[float]:
    remote = l2_normalize(np.asarray(remote_embedding, dtype=np.float32))
    if satclip_embedding is None:
        return remote.tolist()

    satclip = l2_normalize(np.asarray(satclip_embedding, dtype=np.float32))
    if remote.shape != satclip.shape:
        max_dim = max(remote.size, satclip.size)
        remote = np.pad(remote, (0, max_dim - remote.size), mode="constant")
        satclip = np.pad(satclip, (0, max_dim - satclip.size), mode="constant")

    fused = remote_weight * remote + satclip_weight * satclip
    return l2_normalize(fused).astype(np.float32).tolist()
