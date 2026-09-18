"""Dataset access: metadata, the patient-level split, and the torch datasets."""
from __future__ import annotations

from .datasets import (
    BUSDataset,
    GrayscaleImageLoader,
    ReplicatedRealDataset,
    SyntheticImageDataset,
)
from .metadata import BENIGN, LABEL_COLUMN, MALIGNANT, PATIENT_COLUMN, MetadataTable
from .splits import (
    DatasetSplits,
    DuplicateImageError,
    LeakageAuditor,
    PartitionSummary,
    PatientLeakageError,
    SplitBuilder,
    SplitFrames,
    SplitRepository,
)

__all__ = [
    "BENIGN",
    "BUSDataset",
    "DatasetSplits",
    "DuplicateImageError",
    "GrayscaleImageLoader",
    "LABEL_COLUMN",
    "LeakageAuditor",
    "MALIGNANT",
    "MetadataTable",
    "PATIENT_COLUMN",
    "PartitionSummary",
    "PatientLeakageError",
    "ReplicatedRealDataset",
    "SplitBuilder",
    "SplitFrames",
    "SplitRepository",
    "SyntheticImageDataset",
]
