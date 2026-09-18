"""The embedding space every generator metric is computed in.

One extractor serves FID, KID, precision/recall, nearest-neighbour distance and
the memorisation audit. Using a single declared space matters: these metrics are
not comparable across embeddings, and a paper that reports FID in one space and
a memorisation threshold in another is reporting two unrelated quantities.

The network is built once per instance rather than once per call, which matters
because the main pool is scored in several passes (per class and overall).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

FEATURE_EXTRACTOR_NAME = "inception_v3 (ImageNet, pool 2048-d)"


class InceptionFeatureExtractor:
    """InceptionV3 pool features (2048-d), ImageNet weights.

    Grayscale ultrasound is replicated to three channels and resized to 299x299,
    the input the ImageNet weights were trained for. Both real and synthetic
    images take exactly this path, so any difference in their features is a
    difference in the images and not in the preprocessing.
    """

    INPUT_SIZE = (299, 299)
    FEATURE_DIM = 2048

    def __init__(self, device: str, batch_size: int = 8):
        self.device = device
        self.batch_size = batch_size
        self._model: torch.nn.Module | None = None
        self._cache: dict[tuple[str, ...], np.ndarray] = {}
        self.transform = transforms.Compose([
            transforms.Resize(self.INPUT_SIZE),
            transforms.Grayscale(3),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    @property
    def model(self) -> torch.nn.Module:
        if self._model is None:
            net = models.inception_v3(weights="DEFAULT", aux_logits=True)
            net.fc = torch.nn.Identity()
            self._model = net.eval().to(self.device)
        return self._model

    @torch.no_grad()
    def extract(self, paths: list[str | Path]) -> np.ndarray:
        """Features for a list of image paths, as `(n, 2048)`."""
        if not paths:
            return np.empty((0, self.FEATURE_DIM), dtype=np.float32)
        model = self.model
        batches = []
        for start in range(0, len(paths), self.batch_size):
            chunk = paths[start:start + self.batch_size]
            images = torch.stack([self.transform(Image.open(p).convert("L")) for p in chunk])
            batches.append(model(images.to(self.device)).cpu().numpy())
        return np.concatenate(batches, axis=0)

    def extract_cached(self, paths: list[str | Path]) -> np.ndarray:
        """`extract`, memoised on the exact path list.

        The real reference set is over a thousand images and is scored against
        several generators and pools in a row. Without this it would be pushed
        through Inception once per evaluation, which is the single most wasteful
        thing the evaluation stage could do.

        Only sets that genuinely repeat -- the reference and the memorisation
        hold-out -- go through here. Synthetic paths differ on every call and
        would only grow the cache.
        """
        key = tuple(str(p) for p in paths)
        if key not in self._cache:
            self._cache[key] = self.extract(paths)
        return self._cache[key]

    def clear_cache(self) -> None:
        self._cache.clear()

    @property
    def name(self) -> str:
        return FEATURE_EXTRACTOR_NAME
