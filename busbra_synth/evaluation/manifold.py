"""Manifold-level metrics: precision/recall, and nearest-neighbour distance.

FID and KID collapse fidelity and diversity into one number, which is exactly
the wrong summary here: the pool is sampled from a limited set of real masks, so
a generator that reproduces a handful of lesion shapes very convincingly is a
predictable failure mode. Precision and recall separate those two axes.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class PairwiseDistances:
    """Euclidean distances via `torch.cdist`.

    Not the naive broadcast subtraction: that materialises an `(n, m, 2048)`
    intermediate and exhausts memory at these feature dimensions, while `cdist`
    stays at `(n, m)`.
    """

    def compute(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return torch.cdist(torch.tensor(a), torch.tensor(b)).numpy()

    def self_distances(self, features: np.ndarray) -> np.ndarray:
        """Pairwise distances within one set, with the diagonal masked out so a
        point is never its own neighbour."""
        distances = self.compute(features, features)
        np.fill_diagonal(distances, np.inf)
        return distances


class NearestNeighbourDistance:
    """Distance from each query embedding to its closest reference embedding.

    Features are L2-normalised first, so the distance measures direction rather
    than activation magnitude and is comparable across sets of different size.
    """

    def compute(self, features_query: np.ndarray, features_reference: np.ndarray) -> np.ndarray:
        return self.compute_with_index(features_query, features_reference)[0]

    def compute_with_index(self, features_query: np.ndarray,
                           features_reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Also returns which reference row was closest, which is what lets the
        qualitative figure show the actual nearest real/synthetic pair."""
        query = F.normalize(torch.tensor(features_query), dim=1)
        reference = F.normalize(torch.tensor(features_reference), dim=1)
        distances = torch.cdist(query, reference)
        values, indices = distances.min(dim=1)
        return values.numpy(), indices.numpy()


class ManifoldPrecisionRecall:
    """Improved precision and recall (Kynkaanniemi et al., 2019).

    Each set defines a manifold as the union of balls around its samples, each
    ball reaching that sample's k-th nearest neighbour. Precision is the
    fraction of synthetic samples falling inside the real manifold (fidelity);
    recall is the fraction of real samples inside the synthetic manifold
    (coverage).
    """

    def __init__(self, k: int = 5):
        self.k = k
        self.distances = PairwiseDistances()

    def compute(self, features_real: np.ndarray, features_synthetic: np.ndarray) -> dict:
        real_radius = self._knn_radius(features_real)
        synthetic_radius = self._knn_radius(features_synthetic)

        precision = self._fraction_inside(features_synthetic, features_real, real_radius)
        recall = self._fraction_inside(features_real, features_synthetic, synthetic_radius)
        return {"precision": precision, "recall": recall, "k": self.k}

    def _knn_radius(self, features: np.ndarray) -> np.ndarray:
        distances = self.distances.self_distances(features)
        return np.sort(distances, axis=1)[:, self.k - 1]

    def _fraction_inside(self, query: np.ndarray, manifold: np.ndarray,
                         manifold_radius: np.ndarray) -> float:
        """Fraction of `query` points inside the manifold defined by the balls
        around `manifold` points."""
        distances = self.distances.compute(query, manifold)
        nearest = distances.argmin(axis=1)
        inside = distances[np.arange(len(query)), nearest] <= manifold_radius[nearest]
        return float(inside.mean())

    @classmethod
    def from_config(cls, config) -> "ManifoldPrecisionRecall":
        return cls(k=config.generator_eval.precision_recall_k)
