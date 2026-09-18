"""Building, persisting and resuming the synthetic pools.

Four pools exist. The main pool (and its mask-augmented twin) supplies
conditions 5 and 6; two ablation pools supply the negative controls, 7 and 8.
All four are sampled from the same class+mask generator and sized from the same
`TrainingTargets`, so they differ only in how the conditioning was formed.

Sampling a pool costs hours, so every pool is written with a manifest and reused
when the manifest still matches the current configuration. The match is on the
requested counts and the split identity, not on the file being present: a pool
sampled for a different split would be silently wrong rather than merely stale.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm.auto import tqdm

from ..augmentation import MaskAugmenter
from ..data.metadata import BENIGN, MALIGNANT
from ..diffusion.trainer import GeneratorCheckpoint
from ..enums import LabelSource
from ..targets import TrainingTargets
from .maskpool import MaskPool
from .sampler import PoolSampler


def _string_keyed(counts: dict[int, int]) -> dict[str, int]:
    """JSON object keys are strings, so `{0: n}` round-trips as `{"0": n}`.

    Normalising before both writing and comparing is what keeps the resume check
    from failing against a manifest this same code wrote.
    """
    return {str(k): int(v) for k, v in counts.items()}


@dataclass
class PoolManifest:
    """A sampled pool plus everything needed to decide whether to resample it."""

    payload: dict[str, Any] = field(default_factory=dict)

    @property
    def records(self) -> list[dict]:
        return self.payload.get("records", [])

    @property
    def n_needed(self) -> dict[str, int]:
        return self.payload.get("n_needed", {})

    @property
    def test_fold(self) -> int | None:
        return self.payload.get("test_fold")

    def matches(self, n_needed: dict[int, int], test_fold: int) -> bool:
        return self.n_needed == _string_keyed(n_needed) and self.test_fold == test_fold

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.payload, handle, indent=2, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PoolManifest | None":
        path = Path(path)
        if not path.exists():
            return None
        with open(path, encoding="utf-8") as handle:
            return cls(json.load(handle))

    def __len__(self) -> int:
        return len(self.records)


class _PoolBuilder:
    """Shared resume-or-sample flow for the concrete pool builders."""

    def __init__(self, config, paths, dataset_paths, checkpoint: GeneratorCheckpoint):
        self.config = config
        self.paths = paths
        self.dataset_paths = dataset_paths
        self.checkpoint = checkpoint

    def _mask_pool(self, train_frame: pd.DataFrame) -> MaskPool:
        return MaskPool.from_train_frame(
            self.dataset_paths, train_frame,
            id_col=self.config.data.id_col, image_size=self.config.data.img_size,
        )

    def _sampler(self, mask_pool: MaskPool, mask_augment: bool) -> PoolSampler:
        augmenter = MaskAugmenter.from_config(self.config) if mask_augment else None
        return PoolSampler(self.config, self.checkpoint, mask_pool, mask_augmenter=augmenter)

    def _reuse(self, manifest_path: Path, n_needed: dict[int, int], tag: str) -> PoolManifest | None:
        existing = PoolManifest.load(manifest_path)
        if existing is not None and existing.matches(n_needed, self.config.data.test_fold):
            tqdm.write(f"[pool:{tag}] reusing existing manifest ({len(existing)} images).")
            return existing
        return None


class MainPoolBuilder(_PoolBuilder):
    """The pool that backs the proposed method (Section 3.2.3).

    Sampled at `synth_boost` x the majority class, once without mask
    augmentation and once with it. Only the un-augmented pool trains the
    classifier grid; the augmented one is sampled and scored so the effect of
    mask augmentation on generator quality is reported rather than assumed.
    """

    def build(self, train_frame: pd.DataFrame, mask_augment: bool, seed: int = 0) -> PoolManifest:
        tag = "aug" if mask_augment else "noaug"
        manifest_path = self.paths.pool_manifest(tag)
        targets = TrainingTargets.from_config(self.config, train_frame)

        reused = self._reuse(manifest_path, targets.n_synthetic_needed, tag)
        if reused is not None:
            return reused

        mask_pool = self._mask_pool(train_frame)
        sampler = self._sampler(mask_pool, mask_augment)

        started = time.time()
        records = sampler.sample(
            targets.n_synthetic_needed, self.paths.pool_dir(tag), seed, LabelSource.MATCHED,
        )
        elapsed = time.time() - started

        manifest = PoolManifest({
            "test_fold": self.config.data.test_fold,
            "mask_augment": mask_augment,
            "n_train_benign": targets.n_benign_train,
            "n_train_malignant": targets.n_malignant_train,
            "target_per_class": targets.target_per_class,
            "n_needed": _string_keyed(targets.n_synthetic_needed),
            "n_distinct_masks_used": self._distinct_masks(records),
            "images_per_mask_ratio": self._images_per_mask(records, targets),
            "sampling_time_s": elapsed,
            "records": records,
        })
        manifest.save(manifest_path)

        ratio = manifest.payload["images_per_mask_ratio"]
        tqdm.write(f"[pool:{tag}] {len(records)} synthetic images | images per mask: "
                   f"benign={ratio[str(BENIGN)]:.2f} malignant={ratio[str(MALIGNANT)]:.2f}")
        return manifest

    @staticmethod
    def _distinct_masks(records: list[dict]) -> dict[str, int]:
        return {
            str(label): len({r["mask_source_image_id"] for r in records if r["label"] == label})
            for label in (BENIGN, MALIGNANT)
        }

    def _images_per_mask(self, records: list[dict], targets: TrainingTargets) -> dict[str, float]:
        """How many images each distinct mask had to produce.

        Reported because it bounds the shape diversity achievable: a high ratio
        means many images share one lesion outline, which the generator
        evaluation should show up as reduced recall.
        """
        distinct = self._distinct_masks(records)
        return {
            str(label): (targets.n_synthetic_needed[label] / distinct[str(label)]
                         if distinct[str(label)] else float("nan"))
            for label in (BENIGN, MALIGNANT)
        }


class AblationPoolBuilder(_PoolBuilder):
    """The two negative-control pools, conditions 7 and 8.

    Same generator, same counts, same seed as the main pool -- only the
    conditioning is deliberately broken. Holding everything else fixed is what
    makes a drop in classifier performance attributable to the conditioning.
    """

    def build(self, train_frame: pd.DataFrame, n_needed: dict[int, int],
              label_source: LabelSource, seed: int = 0) -> PoolManifest:
        tag = label_source.value
        manifest_path = self.paths.pool_manifest(tag)

        reused = self._reuse(manifest_path, n_needed, tag)
        if reused is not None:
            return reused

        mask_pool = self._mask_pool(train_frame)
        sampler = self._sampler(mask_pool, mask_augment=False)

        started = time.time()
        records = sampler.sample(n_needed, self.paths.pool_dir(tag), seed, label_source)
        elapsed = time.time() - started

        manifest = PoolManifest({
            "test_fold": self.config.data.test_fold,
            "n_needed": _string_keyed(n_needed),
            "label_source": tag,
            "sampling_time_s": elapsed,
            "records": records,
        })
        manifest.save(manifest_path)
        tqdm.write(f"[pool:{tag}] {len(records)} synthetic images.")
        return manifest
