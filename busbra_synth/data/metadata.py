"""The BUS-BRA metadata table, normalised into the columns the pipeline uses.

Two derived columns are added once, here, and every downstream component relies
on them rather than re-deriving the label encoding or the patient key:

* `_y`        -- 1 for malignant, 0 for benign.
* `_patient`  -- the patient identifier as a string, which is the unit the
                 train/validation/test split is taken over.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

LABEL_COLUMN = "_y"
PATIENT_COLUMN = "_patient"
MALIGNANT = 1
BENIGN = 0


class MetadataTable:
    """Wraps `bus_data.csv` and the fold assignment file.

    The fold column is looked up by name with a positional fallback because the
    published BUS-BRA `5-fold-cv.csv` is not consistent across releases about
    whether the column is called `kFold`.
    """

    FOLD_COLUMN_CANDIDATES = ("kFold",)

    def __init__(self, frame: pd.DataFrame, id_col: str):
        self.frame = frame
        self.id_col = id_col

    @classmethod
    def load(cls, dataset_paths, data_config) -> "MetadataTable":
        frame = pd.read_csv(dataset_paths.metadata_csv)
        frame[LABEL_COLUMN] = (
            frame[data_config.label_col].astype(str).str.lower() == "malignant"
        ).astype(int)
        frame[PATIENT_COLUMN] = frame[data_config.patient_col].astype(str)
        return cls(frame, data_config.id_col)

    def with_folds(self, dataset_paths) -> "MetadataTable":
        """Join the cross-validation fold assignment onto the metadata."""
        folds = pd.read_csv(dataset_paths.folds_csv)
        fold_col = self._fold_column(folds)
        merged = self.frame.merge(folds[[self.id_col, fold_col]], on=self.id_col, how="left")
        merged = merged.rename(columns={fold_col: "_fold"})
        return MetadataTable(merged, self.id_col)

    def _fold_column(self, folds: pd.DataFrame) -> str:
        for candidate in self.FOLD_COLUMN_CANDIDATES:
            if candidate in folds.columns:
                return candidate
        return folds.columns[-1]

    def split_on_fold(self, test_fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (held-out test rows, everything else)."""
        if "_fold" not in self.frame.columns:
            raise RuntimeError("Fold assignment not joined; call with_folds() first.")
        is_test = self.frame["_fold"] == test_fold
        return self.frame[is_test].copy(), self.frame[~is_test].copy()

    def __len__(self) -> int:
        return len(self.frame)
