"""The per-class sample counts that tie the experimental design together.

This small object carries the single most important arithmetic in the study.
The synthetic pool and the N-matched oversampling condition are both sized from
the *same* `target_per_class`, which is why conditions 3 and 5 end up with an
identical number of training images by construction rather than by coincidence.
That identity is what makes their comparison a clean test of "does correct
conditioning help, beyond simply having more images?" -- and it is checked
against the persisted results by `MatchedSampleSizeCheck`.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data.metadata import BENIGN, LABEL_COLUMN, MALIGNANT


@dataclass(frozen=True)
class TrainingTargets:
    """Real class counts, the shared per-class target, and the resulting need."""

    n_benign_train: int
    n_malignant_train: int
    target_per_class: int
    n_synthetic_needed: dict[int, int]

    @classmethod
    def from_frame(cls, train_frame: pd.DataFrame, synth_boost: float) -> "TrainingTargets":
        n_malignant = int(train_frame[LABEL_COLUMN].sum())
        n_benign = int(len(train_frame) - n_malignant)
        target = int(max(n_malignant, n_benign) * synth_boost)
        return cls(
            n_benign_train=n_benign,
            n_malignant_train=n_malignant,
            target_per_class=target,
            n_synthetic_needed={
                BENIGN: max(0, target - n_benign),
                MALIGNANT: max(0, target - n_malignant),
            },
        )

    @classmethod
    def from_config(cls, config, train_frame: pd.DataFrame) -> "TrainingTargets":
        return cls.from_frame(train_frame, config.sampling.synth_boost)

    @property
    def real_per_class(self) -> dict[int, int]:
        return {BENIGN: self.n_benign_train, MALIGNANT: self.n_malignant_train}

    @property
    def balanced_per_class(self) -> dict[int, int]:
        """Target for the plain class-balancing condition: the majority class
        count, with no 1.5x boost."""
        majority = max(self.n_benign_train, self.n_malignant_train)
        return {BENIGN: majority, MALIGNANT: majority}

    @property
    def matched_per_class(self) -> dict[int, int]:
        """Target shared by `oversample_n_pareado` and `real_sintetico_1.5x`."""
        return {BENIGN: self.target_per_class, MALIGNANT: self.target_per_class}

    def real_plus_synthetic_per_class(self, scale: float = 1.0) -> dict[int, int]:
        """Real counts plus `scale` of the synthetic need, used by the sweep."""
        return {
            label: self.real_per_class[label] + int(round(scale * self.n_synthetic_needed[label]))
            for label in (BENIGN, MALIGNANT)
        }

    @property
    def total_synthetic_needed(self) -> int:
        return sum(self.n_synthetic_needed.values())

    def __str__(self) -> str:
        return (f"real: benign={self.n_benign_train} malignant={self.n_malignant_train} | "
                f"target/class: {self.target_per_class} | "
                f"synthetic needed: {self.n_synthetic_needed}")
