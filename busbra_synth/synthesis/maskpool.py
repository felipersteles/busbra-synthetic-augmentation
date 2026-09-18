"""The pool of real segmentation masks used to condition sampling.

Masks come exclusively from the training split (Section 3.2.1). Drawing them
from validation or test would leak lesion shapes the classifier is later scored
on into the images it is trained on -- a subtle leak that no patient-level check
would catch, because the synthetic image carries no patient id of its own.

Each drawn mask keeps its source image id and patient in the sampled record, so
the provenance of every synthetic image remains auditable after the fact.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.datasets import GrayscaleImageLoader
from ..data.metadata import BENIGN, LABEL_COLUMN, MALIGNANT, PATIENT_COLUMN


@dataclass(frozen=True)
class MaskRecord:
    """One real mask available for conditioning."""

    image_id: str
    patient: str
    path: Path

    def to_dict(self) -> dict:
        return {"image_id": self.image_id, "patient": self.patient, "path": str(self.path)}


class MaskPool:
    """Real masks, grouped by class, with class-aware sampling.

    The pool is small relative to the number of images sampled from it -- each
    mask conditions several synthetic images. That ratio is recorded in the pool
    manifest because it bounds the shape diversity the generator can express,
    and it is the reason the evaluation reports recall (diversity) separately
    from precision (fidelity).
    """

    def __init__(self, by_class: dict[int, list[MaskRecord]], image_size: int):
        self.by_class = by_class
        self.loader = GrayscaleImageLoader(image_size)

    @classmethod
    def from_train_frame(cls, dataset_paths, train_frame: pd.DataFrame, id_col: str,
                         image_size: int) -> "MaskPool":
        by_class: dict[int, list[MaskRecord]] = {BENIGN: [], MALIGNANT: []}
        for _, row in train_frame.iterrows():
            path = dataset_paths.mask(row[id_col])
            if path.exists():
                by_class[int(row[LABEL_COLUMN])].append(
                    MaskRecord(image_id=row[id_col], patient=str(row[PATIENT_COLUMN]), path=path)
                )
        return cls(by_class, image_size)

    def candidates(self, label: int) -> list[MaskRecord]:
        records = self.by_class.get(label, [])
        if not records:
            raise ValueError(f"Mask pool for class {label} is empty.")
        return records

    def draw(self, label: int, n: int, rng: np.random.Generator) -> list[MaskRecord]:
        """Draw `n` masks of `label`, with replacement."""
        records = self.candidates(label)
        indices = rng.choice(len(records), size=n, replace=True)
        return [records[i] for i in indices]

    def load_batch(self, records: list[MaskRecord]) -> torch.Tensor:
        """Stack drawn masks into a `(n, 1, H, W)` batch."""
        return torch.stack([self.loader.load_mask(record.path) for record in records])

    def count(self, label: int) -> int:
        return len(self.by_class.get(label, []))

    def __len__(self) -> int:
        return sum(len(v) for v in self.by_class.values())
