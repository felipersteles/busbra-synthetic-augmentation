"""Patient-level partitioning, serialised once and reused for the whole study.

The split is the foundation the entire design rests on: every condition, every
backbone and every seed is trained and evaluated on exactly the same partition,
so any difference between conditions is attributable to the condition. It is
built once, written to `data/splits.json`, and reloaded thereafter -- a
regenerated split would silently invalidate every result already on disk.

Fold 1 of the published 5-fold assignment is the test partition (376 images =
254 benign + 122 malignant). The validation partition is 15% of the *patients*
of the remainder, drawn with a fixed seed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ..environment import FileHasher
from .metadata import LABEL_COLUMN, PATIENT_COLUMN, MetadataTable


class PatientLeakageError(AssertionError):
    """A patient appears in more than one partition."""


class DuplicateImageError(AssertionError):
    """The same image bytes appear under two different image ids."""


@dataclass(frozen=True)
class PartitionSummary:
    """One partition, in the form that is serialised to `splits.json`."""

    n_total: int
    n_benign: int
    n_malignant: int
    n_patients: int
    image_ids: tuple[str, ...]
    patients: tuple[str, ...]
    labels: tuple[int, ...]

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, id_col: str) -> "PartitionSummary":
        n_malignant = int(frame[LABEL_COLUMN].sum())
        return cls(
            n_total=int(len(frame)),
            n_benign=int(len(frame) - n_malignant),
            n_malignant=n_malignant,
            n_patients=int(frame[PATIENT_COLUMN].nunique()),
            image_ids=tuple(frame[id_col].tolist()),
            patients=tuple(frame[PATIENT_COLUMN].tolist()),
            labels=tuple(int(v) for v in frame[LABEL_COLUMN].tolist()),
        )

    def to_frame(self, id_col: str) -> pd.DataFrame:
        return pd.DataFrame({
            id_col: list(self.image_ids),
            PATIENT_COLUMN: list(self.patients),
            LABEL_COLUMN: list(self.labels),
        })

    def to_dict(self) -> dict:
        return {
            "n_total": self.n_total,
            "n_benign": self.n_benign,
            "n_malignant": self.n_malignant,
            "n_patients": self.n_patients,
            "image_ids": list(self.image_ids),
            "patients": list(self.patients),
            "labels": list(self.labels),
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "PartitionSummary":
        return cls(
            n_total=raw["n_total"],
            n_benign=raw["n_benign"],
            n_malignant=raw["n_malignant"],
            n_patients=raw["n_patients"],
            image_ids=tuple(raw["image_ids"]),
            patients=tuple(raw["patients"]),
            labels=tuple(raw["labels"]),
        )

    def __str__(self) -> str:
        return (f"{self.n_total:5d} images | {self.n_patients:4d} patients | "
                f"benign={self.n_benign} malignant={self.n_malignant}")


@dataclass(frozen=True)
class DatasetSplits:
    """The three partitions plus the parameters that determine them."""

    train: PartitionSummary
    val: PartitionSummary
    test: PartitionSummary
    test_fold: int
    split_seed: int
    val_frac: float

    def __getitem__(self, name: str) -> PartitionSummary:
        return {"train": self.train, "val": self.val, "test": self.test}[name]

    def frames(self, id_col: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """The three partitions as DataFrames, in train/val/test order."""
        return (self.train.to_frame(id_col), self.val.to_frame(id_col), self.test.to_frame(id_col))

    def to_dict(self) -> dict:
        return {
            "test_fold": self.test_fold,
            "split_seed": self.split_seed,
            "val_frac": self.val_frac,
            "train": self.train.to_dict(),
            "val": self.val.to_dict(),
            "test": self.test.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "DatasetSplits":
        return cls(
            train=PartitionSummary.from_dict(raw["train"]),
            val=PartitionSummary.from_dict(raw["val"]),
            test=PartitionSummary.from_dict(raw["test"]),
            test_fold=raw["test_fold"],
            split_seed=raw["split_seed"],
            val_frac=raw["val_frac"],
        )

    def matches(self, test_fold: int, split_seed: int) -> bool:
        """Whether a persisted split was produced by the current configuration."""
        return self.test_fold == test_fold and self.split_seed == split_seed

    def assert_expected_test_composition(self, expected: dict[str, int] | None) -> None:
        """Check the test partition against the composition declared in config.

        The manuscript quotes a specific composition; if the dataset on disk
        does not reproduce it, every downstream number is incomparable with the
        published ones. `None` skips the check, which is what a different fold
        or a different dataset needs.
        """
        if not expected:
            return
        actual = (self.test.n_total, self.test.n_benign, self.test.n_malignant)
        wanted = (expected["n_total"], expected["n_benign"], expected["n_malignant"])
        if actual != wanted:
            raise AssertionError(
                f"Test partition is {actual[0]} = {actual[1]} benign + {actual[2]} malignant, "
                f"but config.yaml declares {wanted[0]} = {wanted[1]} + {wanted[2]}."
            )


@dataclass(frozen=True)
class SplitFrames:
    """The three partitions as DataFrames, passed around as one object.

    Carrying them together rather than as three positional arguments removes a
    whole category of mistake: a run that trains on the training split and
    validates on the test split would still typecheck, and would quietly
    invalidate the study.
    """

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    @classmethod
    def from_splits(cls, splits: "DatasetSplits", id_col: str) -> "SplitFrames":
        train, val, test = splits.frames(id_col)
        return cls(train=train, val=val, test=test)

    def as_dict(self) -> dict[str, pd.DataFrame]:
        return {"train": self.train, "val": self.val, "test": self.test}

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.as_dict()[name]


class LeakageAuditor:
    """Verifies the two properties a patient-level split must have."""

    def assert_no_patient_overlap(self, frames: dict[str, pd.DataFrame]) -> None:
        patient_sets = {name: set(frame[PATIENT_COLUMN]) for name, frame in frames.items()}
        names = list(patient_sets)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                shared = patient_sets[names[i]] & patient_sets[names[j]]
                if shared:
                    raise PatientLeakageError(
                        f"Patient leakage {names[i]} <-> {names[j]}: {sorted(shared)[:5]}"
                    )

    def assert_no_duplicate_files(self, frame: pd.DataFrame, dataset_paths, id_col: str) -> None:
        """Hash every image file and reject the same bytes under two ids.

        Two different images of one patient (left and right breast, say) are
        expected and are not duplicates; what must not happen is one file
        appearing under two image ids, which would put the same pixels on both
        sides of the split.
        """
        hasher = FileHasher()
        seen: dict[str, str] = {}
        duplicates: list[tuple[str, str]] = []
        for image_id in frame[id_col]:
            path = dataset_paths.image(image_id)
            if not path.exists():
                continue
            digest = hasher.sha256(path)
            if digest in seen:
                duplicates.append((seen[digest], image_id))
            else:
                seen[digest] = image_id
        if duplicates:
            raise DuplicateImageError(f"Duplicate image files by hash: {duplicates[:5]}")


class SplitBuilder:
    """Builds the three partitions deterministically from `config.yaml`.

    Given the same dataset and the same configuration, this produces the same
    split on any machine: the test partition comes from the published fold
    assignment, and the validation patients are drawn with `split_seed`.
    """

    def __init__(self, config, dataset_paths, auditor: LeakageAuditor | None = None,
                 verify_duplicates: bool = True):
        self.config = config
        self.dataset_paths = dataset_paths
        self.auditor = auditor or LeakageAuditor()
        self.verify_duplicates = verify_duplicates

    def build(self) -> DatasetSplits:
        data_cfg = self.config.data
        table = MetadataTable.load(self.dataset_paths, data_cfg).with_folds(self.dataset_paths)
        test_frame, rest_frame = table.split_on_fold(data_cfg.test_fold)

        val_frame, train_frame = self._carve_validation(rest_frame, data_cfg)

        frames = {"train": train_frame, "val": val_frame, "test": test_frame}
        self.auditor.assert_no_patient_overlap(frames)
        if self.verify_duplicates:
            self.auditor.assert_no_duplicate_files(
                pd.concat(frames.values()), self.dataset_paths, data_cfg.id_col
            )

        return DatasetSplits(
            train=PartitionSummary.from_frame(train_frame, data_cfg.id_col),
            val=PartitionSummary.from_frame(val_frame, data_cfg.id_col),
            test=PartitionSummary.from_frame(test_frame, data_cfg.id_col),
            test_fold=int(data_cfg.test_fold),
            split_seed=int(data_cfg.split_seed),
            val_frac=float(data_cfg.val_frac),
        )

    def _carve_validation(self, rest: pd.DataFrame, data_cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Draw validation *patients* -- not images -- from the non-test pool."""
        rng = np.random.default_rng(data_cfg.split_seed)
        patients = rest[PATIENT_COLUMN].unique()
        n_val = max(1, int(data_cfg.val_frac * len(patients)))
        val_patients = set(rng.choice(patients, size=n_val, replace=False))
        is_val = rest[PATIENT_COLUMN].isin(val_patients)
        return rest[is_val].copy(), rest[~is_val].copy()


class SplitRepository:
    """Persists the split and reuses it whenever it still matches the config.

    A split that was built under a different `test_fold` or `split_seed` is
    rebuilt rather than trusted, because reusing it would put results from two
    different partitions into the same `results/` tree.
    """

    def __init__(self, path: str | Path, builder: SplitBuilder):
        self.path = Path(path)
        self.builder = builder

    def load(self) -> DatasetSplits | None:
        if not self.path.exists():
            return None
        with open(self.path, encoding="utf-8") as handle:
            return DatasetSplits.from_dict(json.load(handle))

    def save(self, splits: DatasetSplits) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(splits.to_dict(), handle, indent=2, ensure_ascii=False)
        return self.path

    def load_or_build(self) -> DatasetSplits:
        data_cfg = self.builder.config.data
        existing = self.load()
        if existing is not None and existing.matches(data_cfg.test_fold, data_cfg.split_seed):
            return existing
        splits = self.builder.build()
        self.save(splits)
        return splits
