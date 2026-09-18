"""Torch datasets for real, synthetic and replicated training images.

All three yield the same tuple shape -- `(image, label, image_id, patient)` --
so a condition can concatenate them freely and the training loop never needs to
know where a given sample came from. The DDPM is the one consumer that needs
masks, and asks for them explicitly with `return_mask=True`, which widens the
tuple to `(image, mask, label, image_id, patient)`.

Plain tuples rather than a record class: `torch.utils.data.default_collate`
handles tuples of tensors and strings without a custom collate function, and a
custom one is one more thing that can silently reorder a batch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

from .metadata import LABEL_COLUMN, PATIENT_COLUMN

SYNTHETIC_PATIENT = "synthetic"
"""Placeholder patient id for synthetic images. It cannot collide with a real
patient, which keeps patient-level analyses honest about what is real."""


class GrayscaleImageLoader:
    """Loads a PNG as a single-channel tensor scaled to [-1, 1].

    One class owns this so that real and synthetic images are guaranteed to be
    normalised identically -- a mismatch here would show up as a spurious
    difference between conditions rather than as an error.
    """

    def __init__(self, size: int):
        self.size = size

    def load_image(self, path: str | Path) -> torch.Tensor:
        image = Image.open(path).convert("L")
        if image.size != (self.size, self.size):
            image = image.resize((self.size, self.size), Image.BICUBIC)
        return torch.from_numpy(np.asarray(image, np.float32))[None] / 127.5 - 1.0

    def load_mask(self, path: str | Path) -> torch.Tensor:
        """Binary mask in {0, 1}, nearest-neighbour resized so the boundary is
        not smeared into intermediate values."""
        mask = Image.open(path).convert("L")
        if mask.size != (self.size, self.size):
            mask = mask.resize((self.size, self.size), Image.NEAREST)
        tensor = torch.from_numpy(np.asarray(mask, np.float32))[None] / 255.0
        return (tensor > 0.5).float()


class BUSDataset(Dataset):
    """Real BUS-BRA images, with the segmentation mask on request.

    `augment=True` applies the horizontal flip used during training. It is
    deliberately the *only* built-in augmentation: the `aug_classica` condition
    exists to measure what a fuller augmentation pipeline buys, so it must not
    leak into the baseline.
    """

    def __init__(self, dataset_paths, frame: pd.DataFrame, size: int, id_col: str,
                 augment: bool = False, return_mask: bool = False):
        self.dataset_paths = dataset_paths
        self.frame = frame.reset_index(drop=True)
        self.id_col = id_col
        self.augment = augment
        self.return_mask = return_mask
        self.loader = GrayscaleImageLoader(size)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image_id = row[self.id_col]
        image = self.loader.load_image(self.dataset_paths.image(image_id))

        mask = None
        if self.return_mask:
            mask = self.loader.load_mask(self.dataset_paths.mask(image_id))

        if self.augment and torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[2])
            if mask is not None:
                mask = torch.flip(mask, dims=[2])

        label = int(row[LABEL_COLUMN])
        patient = str(row[PATIENT_COLUMN])
        if self.return_mask:
            return image, mask, label, image_id, patient
        return image, label, image_id, patient


class SyntheticImageDataset(Dataset):
    """Synthetic images already rendered to disk, read from a pool manifest.

    Takes the manifest records rather than a directory listing so that the
    provenance of every sample -- which mask, which patient, which sampling
    seed -- stays attached to the image that was trained on.
    """

    def __init__(self, records: list[dict], size: int):
        self.records = list(records)
        self.loader = GrayscaleImageLoader(size)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = self.loader.load_image(record["path"])
        image_id = record.get("image_id", Path(record["path"]).stem)
        return image, int(record["label"]), image_id, SYNTHETIC_PATIENT


class ReplicatedRealDataset(Dataset):
    """Real images drawn with replacement up to a per-class target.

    This is the machinery behind the three oversampling conditions. Which rows
    are drawn is fixed by `seed`, so the replication is identical across
    backbones for a given seed, and comparable across conditions.

    When `augmenter` is supplied (the `aug_classica` condition) it replaces the
    plain flip and is driven by a per-sample seed, so the augmentation a given
    index receives does not depend on the order the DataLoader visits it.
    """

    def __init__(self, dataset_paths, frame: pd.DataFrame, target_per_class: dict[int, int],
                 size: int, id_col: str, seed: int, augmenter=None):
        self.augmenter = augmenter
        rng = np.random.default_rng(seed)

        drawn = []
        for label, target_n in sorted(target_per_class.items()):
            class_rows = frame[frame[LABEL_COLUMN] == label]
            if len(class_rows) == 0:
                continue
            indices = rng.choice(len(class_rows), size=target_n, replace=True)
            drawn.append(class_rows.iloc[indices])

        self.frame = pd.concat(drawn, ignore_index=True) if drawn else frame.iloc[0:0]
        self._base = BUSDataset(
            dataset_paths, self.frame, size=size, id_col=id_col,
            augment=augmenter is None, return_mask=False,
        )
        self._sample_seeds = rng.integers(0, 2 ** 31 - 1, size=len(self.frame))

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        image, label, image_id, patient = self._base[index]
        if self.augmenter is not None:
            rng = np.random.default_rng(int(self._sample_seeds[index]))
            image = self.augmenter(image, rng)
        return image, label, image_id, patient


__all__ = [
    "BUSDataset",
    "ConcatDataset",
    "GrayscaleImageLoader",
    "ReplicatedRealDataset",
    "SyntheticImageDataset",
    "SYNTHETIC_PATIENT",
]
