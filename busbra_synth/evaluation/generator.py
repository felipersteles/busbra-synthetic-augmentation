"""The full generator evaluation protocol (Section 7), per class and overall.

Everything the protocol leaves open is stated in the result rather than left to
the reader: which embedding space, which real split is the reference, how many
images on each side. Two generator evaluations are only comparable when those
match, and recording them is what lets a reader check that they do.

The per-class breakdown is not decoration. A conditional generator can score
well overall while collapsing on the minority class, which is the class the
whole study is about.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..data.metadata import BENIGN, MALIGNANT
from .distribution import FrechetInceptionDistance, KernelInceptionDistance
from .features import FEATURE_EXTRACTOR_NAME, InceptionFeatureExtractor
from .manifold import ManifoldPrecisionRecall, NearestNeighbourDistance
from .memorization import MemorizationAudit


class GeneratorEvaluator:
    """Scores one generator, or one sampled pool, against a real reference set."""

    def __init__(self, config, feature_extractor: InceptionFeatureExtractor | None = None):
        self.config = config
        self.features = feature_extractor or InceptionFeatureExtractor(config.execution.device)
        self.fid = FrechetInceptionDistance()
        self.kid = KernelInceptionDistance.from_config(config)
        self.precision_recall = ManifoldPrecisionRecall.from_config(config)
        self.memorization = MemorizationAudit(NearestNeighbourDistance())

    def evaluate(self, reference_paths: list[str], synthetic_records: list[dict],
                 holdout_paths: list[str]) -> dict:
        """`reference_paths` is the declared real reference (Section 7.1);
        `holdout_paths` is a disjoint real set used only for the memorisation
        comparison (Section 7.5)."""
        result = {
            "feature_extractor": FEATURE_EXTRACTOR_NAME,
            "fid_reference_split": self.config.generator_eval.fid_reference_split,
            "n_reference": len(reference_paths),
            "n_holdout": len(holdout_paths),
            "reference_paths": list(reference_paths),
        }

        # Cached: these two sets are the same across every generator and pool
        # scored by this evaluator, while the synthetic set changes each time.
        reference_features = self.features.extract_cached(reference_paths)
        holdout_features = self.features.extract_cached(holdout_paths)

        for label in (BENIGN, MALIGNANT):
            class_paths = [r["path"] for r in synthetic_records if r["label"] == label]
            if not class_paths:
                continue
            result[f"class_{label}"] = self._score(class_paths, reference_features, holdout_features)

        all_paths = [r["path"] for r in synthetic_records]
        result["overall"] = self._score(all_paths, reference_features, holdout_features)
        return result

    def _score(self, synthetic_paths: list[str], reference_features: np.ndarray,
               holdout_features: np.ndarray) -> dict:
        synthetic_features = self.features.extract(synthetic_paths)
        return {
            "n_synth": len(synthetic_paths),
            "synth_paths": synthetic_paths,
            "fid": self.fid.compute(reference_features, synthetic_features),
            "kid": self.kid.compute(reference_features, synthetic_features),
            "precision_recall": self.precision_recall.compute(reference_features, synthetic_features),
            "memorization": self.memorization.run(
                synthetic_features, reference_features, holdout_features
            ).to_dict(),
        }

    @staticmethod
    def save(result: dict, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
        return path


class ReferenceSetBuilder:
    """Chooses the two real image sets the evaluation needs.

    The reference set is whichever split `config.yaml` declares. The
    memorisation hold-out is a fixed random half of the test split -- images the
    generator never saw, drawn with the split seed so the same half is used
    every time the evaluation runs.
    """

    def __init__(self, config, dataset_paths):
        self.config = config
        self.dataset_paths = dataset_paths

    def reference_paths(self, frames: dict[str, "object"]) -> list[str]:
        split_name = self.config.generator_eval.fid_reference_split
        frame = frames[split_name]
        return [str(self.dataset_paths.image(i)) for i in frame[self.config.data.id_col]]

    def holdout_paths(self, test_frame) -> list[str]:
        rng = np.random.default_rng(self.config.data.split_seed)
        ids = test_frame[self.config.data.id_col].tolist()
        n_holdout = int(self.config.generator_eval.memorization_holdout_frac * len(ids))
        chosen = rng.choice(ids, size=n_holdout, replace=False)
        return [str(self.dataset_paths.image(i)) for i in chosen]
