"""Whether the generator is copying its training images.

The question matters for a medical generator: a model that reproduces training
lesions would inflate downstream classifier scores while adding no information,
and would carry patient data into anything the images are shared with.

The test is comparative rather than absolute. Synthetic-to-training distances
are compared against real-to-training distances measured on held-out real images
that the generator never saw. The copy threshold is then read off the real
distribution -- its 1st percentile -- so "suspiciously close" means "closer than
genuine unseen data typically gets", not a number chosen to pass.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .manifold import NearestNeighbourDistance


@dataclass(frozen=True)
class MemorizationResult:
    """Both distance distributions, plus the threshold derived from them."""

    synth_to_train_mean: float
    synth_to_train_min: float
    real_to_train_mean: float
    real_to_train_min: float
    copy_threshold_p1_real_to_real: float
    n_synth_below_threshold: int
    frac_synth_below_threshold: float
    closest_pair_distance: float
    closest_pair_synth_idx: int
    closest_pair_train_idx: int
    distances_synth_to_train: list[float]
    distances_real_to_train: list[float]

    def to_dict(self) -> dict:
        return {
            "synth_to_train_mean": self.synth_to_train_mean,
            "synth_to_train_min": self.synth_to_train_min,
            "real_to_train_mean": self.real_to_train_mean,
            "real_to_train_min": self.real_to_train_min,
            "copy_threshold_p1_real_to_real": self.copy_threshold_p1_real_to_real,
            "n_synth_below_threshold": self.n_synth_below_threshold,
            "frac_synth_below_threshold": self.frac_synth_below_threshold,
            "closest_pair_distance": self.closest_pair_distance,
            "closest_pair_synth_idx": self.closest_pair_synth_idx,
            "closest_pair_train_idx": self.closest_pair_train_idx,
            "distances_synth_to_train": self.distances_synth_to_train,
            "distances_real_to_train": self.distances_real_to_train,
        }


class MemorizationAudit:
    """Compares synthetic-to-reference against heldout-real-to-reference distances."""

    COPY_THRESHOLD_PERCENTILE = 1

    def __init__(self, nearest_neighbour: NearestNeighbourDistance | None = None):
        self.nearest_neighbour = nearest_neighbour or NearestNeighbourDistance()

    def run(self, features_synthetic: np.ndarray, features_reference: np.ndarray,
            features_holdout_real: np.ndarray) -> MemorizationResult:
        synth_distances, synth_neighbour_idx = self.nearest_neighbour.compute_with_index(
            features_synthetic, features_reference
        )
        real_distances = self.nearest_neighbour.compute(features_holdout_real, features_reference)

        threshold = float(np.percentile(real_distances, self.COPY_THRESHOLD_PERCENTILE))
        n_below = int((synth_distances < threshold).sum())
        closest_synth = int(np.argmin(synth_distances))

        return MemorizationResult(
            synth_to_train_mean=float(synth_distances.mean()),
            synth_to_train_min=float(synth_distances.min()),
            real_to_train_mean=float(real_distances.mean()),
            real_to_train_min=float(real_distances.min()),
            copy_threshold_p1_real_to_real=threshold,
            n_synth_below_threshold=n_below,
            frac_synth_below_threshold=n_below / max(len(synth_distances), 1),
            closest_pair_distance=float(synth_distances.min()),
            closest_pair_synth_idx=closest_synth,
            closest_pair_train_idx=int(synth_neighbour_idx[closest_synth]),
            distances_synth_to_train=synth_distances.tolist(),
            distances_real_to_train=real_distances.tolist(),
        )
