"""Binary classification metrics, computed from one confusion matrix.

Malignant is the positive class throughout, and the primary metric is its F1 --
the clinically costly error here is a missed malignancy, so accuracy on a
2:1-imbalanced test set would be the wrong thing to optimise or report.

Every rate is derived from a single stored confusion matrix rather than
recomputed from predictions in several places, so `f1 = 2PR/(P+R)` holds exactly
per run. That identity is checked against the persisted results by
`F1IdentityCheck` -- and it holds *per run only*: averaging F1 across seeds is
not the harmonic mean of the averaged precision and recall.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import rankdata


class RankAuc:
    """AUC via the Mann-Whitney rank-sum identity, with no sklearn dependency.

    Ties are resolved with mid-ranks, which is what makes the estimator agree
    with `sklearn.roc_auc_score`: a model that assigns every sample the same
    score must score 0.5, not an arbitrary value determined by how the sort
    happened to break the tie. Exact ties are rare among softmax outputs, but a
    degenerate model producing them is precisely the case where the metric must
    not flatter it.

    Returns NaN when only one class is present -- a real possibility for a
    per-subgroup breakdown, and not something to report as 0.5.
    """

    def compute(self, y_true: np.ndarray, y_score: np.ndarray) -> float:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        ranks = rankdata(y_score)  # 1-based, averaged over ties
        n_positive = int(y_true.sum())
        n_negative = len(y_true) - n_positive
        rank_sum_positive = ranks[y_true == 1].sum()
        return float((rank_sum_positive - n_positive * (n_positive + 1) / 2)
                     / (n_positive * n_negative))


@dataclass(frozen=True)
class Predictions:
    """Per-image test predictions, kept so any metric can be recomputed later.

    Persisting these rather than only the summary metrics is what makes the
    paired statistical tests and the error analysis possible without retraining.
    """

    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray
    image_id: np.ndarray
    patient: np.ndarray

    def __len__(self) -> int:
        return len(self.y_true)


@dataclass(frozen=True)
class BinaryClassificationMetrics:
    """One confusion matrix and everything derived from it."""

    tp: int
    fp: int
    fn: int
    tn: int
    n: int
    auc: float

    _EPSILON = 1e-9

    @property
    def recall_mal(self) -> float:
        return self.tp / max(self.tp + self.fn, 1)

    @property
    def prec_mal(self) -> float:
        return self.tp / max(self.tp + self.fp, 1)

    @property
    def f1_mal(self) -> float:
        precision, recall = self.prec_mal, self.recall_mal
        return 2 * precision * recall / max(precision + recall, self._EPSILON)

    @property
    def specificity(self) -> float:
        return self.tn / max(self.tn + self.fp, 1)

    @property
    def acc(self) -> float:
        return (self.tp + self.tn) / max(self.n, 1)

    @classmethod
    def from_predictions(cls, predictions: Predictions) -> "BinaryClassificationMetrics":
        y_true, y_pred = predictions.y_true, predictions.y_pred
        return cls(
            tp=int(((y_pred == 1) & (y_true == 1)).sum()),
            fp=int(((y_pred == 1) & (y_true == 0)).sum()),
            fn=int(((y_pred == 0) & (y_true == 1)).sum()),
            tn=int(((y_pred == 0) & (y_true == 0)).sum()),
            n=int(len(y_true)),
            auc=RankAuc().compute(y_true, predictions.y_prob),
        )

    def to_dict(self) -> dict:
        """The exact key set persisted in every run's metadata and index row."""
        return {
            "recall_mal": self.recall_mal,
            "prec_mal": self.prec_mal,
            "f1_mal": self.f1_mal,
            "specificity": self.specificity,
            "acc": self.acc,
            "auc": self.auc,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "n": self.n,
        }

    def __str__(self) -> str:
        return (f"recall={self.recall_mal:.3f} f1={self.f1_mal:.3f} "
                f"auc={self.auc:.3f} acc={self.acc:.3f}")
