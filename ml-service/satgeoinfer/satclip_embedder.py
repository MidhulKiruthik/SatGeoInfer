"""Optional SatCLIP-style embedding branch with safe fallbacks."""

from typing import Optional

import numpy as np
from PIL import Image


class SatCLIPEmbedder:
    """Lightweight geographic embedding proxy.

    This keeps the interface ready for real SatCLIP integration while
    remaining runnable without heavyweight checkpoints.
    """

    def __init__(self, embedding_dim: int = 512):
        self.embedding_dim = embedding_dim

    def embed_image(self, image: Image.Image) -> list[float]:
        rgb = image.convert("RGB").resize((32, 32), Image.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0

        h, w, _ = arr.shape
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
        features = [
            float(arr[..., 0].mean()),
            float(arr[..., 1].mean()),
            float(arr[..., 2].mean()),
            float(arr[..., 1].std()),
            float((arr[..., 1] - arr[..., 0]).mean()),
            float((arr[..., 2] - arr[..., 0]).mean()),
            float((arr[..., 0] * xx).mean()),
            float((arr[..., 1] * yy).mean()),
            float((arr[..., 2] * np.sqrt(xx**2 + yy**2)).mean()),
        ]

        vec = np.array(features, dtype=np.float32)
        if vec.size < self.embedding_dim:
            repeats = int(np.ceil(self.embedding_dim / vec.size))
            vec = np.tile(vec, repeats)[: self.embedding_dim]
        else:
            vec = vec[: self.embedding_dim]

        norm = np.linalg.norm(vec) or 1.0
        return (vec / norm).astype(np.float32).tolist()


def create_satclip_embedder(embedding_dim: int = 512) -> SatCLIPEmbedder:
    return SatCLIPEmbedder(embedding_dim=embedding_dim)
