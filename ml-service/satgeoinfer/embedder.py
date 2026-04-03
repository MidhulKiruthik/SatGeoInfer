"""Image embedding module using RemoteCLIP with safe offline fallbacks."""

from pathlib import Path
from typing import Optional, Callable
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from PIL import Image, ImageOps, ImageEnhance

try:
    from huggingface_hub import hf_hub_download
    import open_clip
except Exception:  # pragma: no cover - optional dependency path
    hf_hub_download = None
    open_clip = None

try:
    from torchvision.models import resnet18, ResNet18_Weights
except Exception:  # pragma: no cover - optional dependency path
    resnet18 = None
    ResNet18_Weights = None


def get_project_root() -> Path:
    """Get the project root directory (parent of ml-service)."""
    return Path(__file__).parent.parent


class TTATransform:
    """Test-Time Augmentation transforms for more robust embeddings."""

    def __init__(self, base_transform: Callable, sizes: list[int] = None):
        self.base_transform = base_transform
        self.sizes = sizes or [224]

    def __call__(self, image: Image.Image) -> list[torch.Tensor]:
        transforms = []

        for size in self.sizes:
            resized = image.resize((size, size), Image.BILINEAR)
            transforms.append(self.base_transform(resized))

        return transforms


class Embedder:
    """RemoteCLIP-based image embedder with TTA support."""

    def __init__(
        self,
        device: Optional[str] = None,
        use_tta: bool = True,
        tta_augmentations: int = 8
    ):
        """Initialize embedder with RemoteCLIP model.

        Args:
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
            use_tta: Enable Test-Time Augmentation for more robust embeddings
            tta_augmentations: Number of TTA augmentations (8 = full set, 4 = basic)
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.use_tta = use_tta
        self.tta_augmentations = min(max(tta_augmentations, 1), 8)

        self.model = None
        self._preprocess_fn = None
        self._model_ready = False
        self._tv_model = None
        self._tv_preprocess_fn = None
        self._tv_ready = False
        self._fallback_dim = 768

    def _load_model(self) -> bool:
        if self._model_ready:
            return self.model is not None and self._preprocess_fn is not None

        self._model_ready = True
        if hf_hub_download is None or open_clip is None:
            return False

        try:
            project_root = get_project_root()
            checkpoint_dir = project_root / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            checkpoint_path = hf_hub_download(
                "chendelong/RemoteCLIP",
                "RemoteCLIP-ViT-L-14.pt",
                cache_dir=str(checkpoint_dir)
            )

            model, _, preprocess_fn = open_clip.create_model_and_transforms(
                "ViT-L-14",
                pretrained="openai"
            )

            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            if hasattr(ckpt, 'state_dict'):
                ckpt = ckpt.state_dict()
            model.load_state_dict(ckpt, strict=False)

            self.model = model.to(self.device).eval()
            self._preprocess_fn = preprocess_fn
            return True
        except Exception:
            self.model = None
            self._preprocess_fn = None
            return False

    def _fallback_vector(self, image: Image.Image) -> torch.Tensor:
        if self._load_torchvision_model() and self._tv_model is not None and self._tv_preprocess_fn is not None:
            try:
                processed = self._tv_preprocess_fn(image.convert("RGB")).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    visual_features = self._tv_model(processed).squeeze(0)
                visual_features = F.normalize(visual_features, dim=0)

                handcrafted = torch.tensor(self._handcrafted_fallback_features(image), dtype=torch.float32, device=self.device)
                combined = torch.cat([visual_features, handcrafted], dim=0)
                if combined.numel() < self._fallback_dim:
                    combined = F.pad(combined, (0, self._fallback_dim - combined.numel()))
                else:
                    combined = combined[: self._fallback_dim]
                return F.normalize(combined, dim=0)
            except Exception:
                pass

        vec = self._handcrafted_fallback_features(image)
        tensor = torch.tensor(vec, dtype=torch.float32, device=self.device)
        return F.normalize(tensor, dim=0)

    def _handcrafted_fallback_features(self, image: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB")

        # Blend low-resolution structure with simple color/texture statistics so
        # retrieval remains usable even when RemoteCLIP weights are unavailable.
        rgb_small = np.asarray(rgb.resize((12, 12), Image.BILINEAR), dtype=np.float32) / 255.0
        gray_small = np.asarray(rgb.convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float32) / 255.0

        gx = np.diff(gray_small, axis=1, prepend=gray_small[:, :1])
        gy = np.diff(gray_small, axis=0, prepend=gray_small[:1, :])
        grad_mag = np.sqrt(gx**2 + gy**2)

        channel_hists = []
        for channel_idx in range(3):
            hist, _ = np.histogram(rgb_small[..., channel_idx], bins=16, range=(0.0, 1.0), density=True)
            channel_hists.append(hist.astype(np.float32))

        quadrant_means = []
        h_mid = rgb_small.shape[0] // 2
        w_mid = rgb_small.shape[1] // 2
        for tile in (
            rgb_small[:h_mid, :w_mid],
            rgb_small[:h_mid, w_mid:],
            rgb_small[h_mid:, :w_mid],
            rgb_small[h_mid:, w_mid:],
        ):
            quadrant_means.extend(tile.mean(axis=(0, 1)).astype(np.float32).tolist())

        stats = np.array(
            [
                float(rgb_small[..., 0].mean()),
                float(rgb_small[..., 1].mean()),
                float(rgb_small[..., 2].mean()),
                float(rgb_small[..., 0].std()),
                float(rgb_small[..., 1].std()),
                float(rgb_small[..., 2].std()),
                float(gray_small.mean()),
                float(gray_small.std()),
                float(grad_mag.mean()),
                float(grad_mag.std()),
                float(np.mean(rgb_small[..., 0] - rgb_small[..., 1])),
                float(np.mean(rgb_small[..., 1] - rgb_small[..., 2])),
            ],
            dtype=np.float32,
        )

        vec = np.concatenate(
            [
                rgb_small.reshape(-1),
                gray_small.reshape(-1),
                np.concatenate(channel_hists, axis=0),
                stats,
                np.asarray(quadrant_means, dtype=np.float32),
            ]
        )

        if vec.shape[0] < self._fallback_dim:
            vec = np.pad(vec, (0, self._fallback_dim - vec.shape[0]), mode="constant")
        else:
            vec = vec[: self._fallback_dim]
        return vec.astype(np.float32)

    def _load_torchvision_model(self) -> bool:
        if self._tv_ready:
            return self._tv_model is not None and self._tv_preprocess_fn is not None

        self._tv_ready = True
        if resnet18 is None or ResNet18_Weights is None:
            return False

        try:
            torch_home = get_project_root() / "data" / "torch-cache"
            torch_home.mkdir(parents=True, exist_ok=True)
            os_env_torch_home = str(torch_home)
            import os
            os.environ.setdefault("TORCH_HOME", os_env_torch_home)

            weights = ResNet18_Weights.DEFAULT
            model = resnet18(weights=weights)
            model.fc = nn.Identity()
            self._tv_model = model.to(self.device).eval()
            self._tv_preprocess_fn = weights.transforms()
            return True
        except Exception:
            self._tv_model = None
            self._tv_preprocess_fn = None
            return False

    def _apply_tta_augmentations(self, image: Image.Image) -> list[Image.Image]:
        """Generate TTA augmented views of the image."""
        augmented = []

        augmented.append(image.copy())
        augmented.append(ImageOps.flip(image))
        augmented.append(ImageOps.mirror(image))
        augmented.append(ImageOps.grayscale(image).convert("RGB"))

        rotations = [90, 180, 270] if self.tta_augmentations >= 8 else [180]
        for angle in rotations:
            augmented.append(image.rotate(angle, expand=True))

        if self.tta_augmentations >= 4:
            brightnesses = [0.9, 1.1]
            for brightness in brightnesses:
                enhanced = ImageOps.autocontrast(image)
                enhanced = ImageEnhance.Brightness(enhanced).enhance(brightness)
                augmented.append(enhanced)

        return augmented[:self.tta_augmentations]

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for RemoteCLIP.

        Args:
            image: PIL Image (224x224 expected)

        Returns:
            Preprocessed pixel values tensor with batch dimension
        """
        if not self._load_model() or self._preprocess_fn is None:
            resized = image.convert("RGB").resize((16, 16), Image.BILINEAR)
            tensor = torch.tensor(np.asarray(resized, dtype=np.float32) / 255.0)
            tensor = tensor.permute(2, 0, 1).reshape(1, -1)
            return F.normalize(tensor, dim=-1).to(self.device)

        processed = self._preprocess_fn(image)
        return processed.unsqueeze(0).to(self.device)

    def embed(self, pixel_values: torch.Tensor) -> list[float]:
        """Generate embedding from preprocessed image.

        Args:
            pixel_values: Preprocessed image tensor

        Returns:
            L2-normalized embedding vector as list of floats
        """
        if not self._load_model() or self.model is None:
            return F.normalize(pixel_values.squeeze(0), dim=-1).cpu().tolist()

        with torch.no_grad():
            image_features = self.model.encode_image(pixel_values)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            embedding = image_features.squeeze().cpu().tolist()

        return embedding

    def embed_batch(self, pixel_values: torch.Tensor) -> list[list[float]]:
        """Generate embeddings from a batch of preprocessed images.

        Args:
            pixel_values: Batch of preprocessed images [B, C, H, W]

        Returns:
            List of L2-normalized embedding vectors
        """
        if not self._load_model() or self.model is None:
            return [F.normalize(p, dim=-1).cpu().tolist() for p in pixel_values]

        with torch.no_grad():
            image_features = self.model.encode_image(pixel_values)
            image_features = F.normalize(image_features, dim=-1)
            embeddings = image_features.cpu().tolist()

        return embeddings

    def embed_with_tta(self, image: Image.Image) -> list[float]:
        """Generate embedding with Test-Time Augmentation.

        Applies multiple augmentations and averages embeddings for more robust results.

        Args:
            image: PIL Image

        Returns:
            L2-normalized embedding vector as list of floats
        """
        if not self.use_tta or self.tta_augmentations <= 1:
            return self.embed_image(image)

        augmented_images = self._apply_tta_augmentations(image)

        if not self._load_model() or self.model is None:
            vectors = [self._fallback_vector(aug_img) for aug_img in augmented_images]
            stacked = torch.stack(vectors, dim=0)
            mean_embedding = stacked.mean(dim=0)
            return F.normalize(mean_embedding, dim=-1).cpu().tolist()

        with torch.no_grad():
            embeddings = []
            for aug_img in augmented_images:
                processed = self._preprocess_fn(aug_img).unsqueeze(0).to(self.device)
                features = self.model.encode_image(processed)
                features = features / features.norm(dim=-1, keepdim=True)
                embeddings.append(features)

            stacked = torch.cat(embeddings, dim=0)
            mean_embedding = stacked.mean(dim=0)
            mean_embedding = mean_embedding / mean_embedding.norm(dim=-1, keepdim=True)

        return mean_embedding.squeeze().cpu().tolist()

    def embed_image(self, image: Image.Image) -> list[float]:
        """Convenience method to preprocess and embed an image in one call.

        Args:
            image: PIL Image

        Returns:
            L2-normalized embedding vector as list of floats
        """
        if not self._load_model() or self.model is None:
            return self._fallback_vector(image).cpu().tolist()
        pixel_values = self.preprocess(image)
        return self.embed(pixel_values)

    def embed_image_multiscale(
        self,
        image: Image.Image,
        scales: list[int] = None
    ) -> list[float]:
        """Generate embedding with multi-scale processing.

        Args:
            image: PIL Image
            scales: List of image sizes to process (default: [224, 336])

        Returns:
            L2-normalized embedding vector as list of floats
        """
        if scales is None:
            scales = [224, 336]

        if not self._load_model() or self.model is None:
            vectors = []
            for size in scales:
                resized = image.convert("RGB").resize((size, size), Image.BILINEAR)
                vectors.append(self._fallback_vector(resized))
            stacked = torch.stack(vectors, dim=0)
            mean_embedding = stacked.mean(dim=0)
            return F.normalize(mean_embedding, dim=-1).cpu().tolist()

        with torch.no_grad():
            scale_embeddings = []
            for size in scales:
                resized = image.resize((size, size), Image.BILINEAR)
                processed = self._preprocess_fn(resized).unsqueeze(0).to(self.device)
                features = self.model.encode_image(processed)
                features = features / features.norm(dim=-1, keepdim=True)
                scale_embeddings.append(features)

            stacked = torch.cat(scale_embeddings, dim=0)
            mean_embedding = stacked.mean(dim=0)
            mean_embedding = mean_embedding / mean_embedding.norm(dim=-1, keepdim=True)

        return mean_embedding.squeeze().cpu().tolist()


def create_embedder(
    device: Optional[str] = None,
    use_tta: bool = True,
    tta_augmentations: int = 8
) -> Embedder:
    """Factory function to create an Embedder instance.

    Args:
        device: Device to use ('cuda', 'cpu', or None for auto-detect)
        use_tta: Enable Test-Time Augmentation for more robust embeddings
        tta_augmentations: Number of TTA augmentations (1-8)

    Returns:
        Configured Embedder instance
    """
    return Embedder(device=device, use_tta=use_tta, tta_augmentations=tta_augmentations)
