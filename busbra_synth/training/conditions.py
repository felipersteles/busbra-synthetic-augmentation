"""The eight experimental conditions, one class each.

This module is where the experimental design lives. Each condition assembles a
training set from the same real split and, where relevant, the same synthetic
pool; everything else about training is held identical, so a difference in the
final metric is attributable to the condition and to nothing else.

The design is built around two comparisons:

* `oversample_n_pareado` (3) against `real_sintetico_1.5x` (5) -- the same total
  N by construction, so this isolates *what the extra images are* from *how many
  there are*. Both draw their per-class target from the same `TrainingTargets`.
* the two shuffled conditions (7, 8) against (5) -- the same generator, the same
  counts, the same seeds, with only the conditioning deliberately broken.

Each condition is a class rather than a branch in a conditional because each one
is a claim about the design that deserves its own name, its own docstring and
its own place to be checked.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import pandas as pd
from torch.utils.data import ConcatDataset, Dataset

from ..augmentation import ClassicAugmenter
from ..data.datasets import BUSDataset, ReplicatedRealDataset, SyntheticImageDataset
from ..data.metadata import BENIGN, MALIGNANT
from ..targets import TrainingTargets


@dataclass(frozen=True)
class BuiltCondition:
    """A training set plus the metadata persisted alongside its results."""

    dataset: Dataset
    metadata: dict

    def __len__(self) -> int:
        return len(self.dataset)


class ConditionBuilder(ABC):
    """Base class for the eight conditions.

    Subclasses declare their canonical `name` -- which must match `config.yaml`
    and the keys already used by the persisted results -- and implement how the
    training set is assembled and what per-class counts that implies.
    """

    name: ClassVar[str]

    def __init__(self, config, dataset_paths):
        self.config = config
        self.dataset_paths = dataset_paths

    # --------------------------------------------------------------- interface

    @abstractmethod
    def build_dataset(self, train_frame: pd.DataFrame, seed: int, pools: dict,
                      targets: TrainingTargets) -> Dataset:
        """Assemble this condition's training set."""

    @abstractmethod
    def expected_per_class(self, targets: TrainingTargets) -> dict[int, int]:
        """Images per class this condition is designed to train on."""

    def build(self, train_frame: pd.DataFrame, seed: int, pools: dict) -> BuiltCondition:
        targets = TrainingTargets.from_config(self.config, train_frame)
        dataset = self.build_dataset(train_frame, seed, pools, targets)
        per_class = self.expected_per_class(targets)
        return BuiltCondition(
            dataset=dataset,
            metadata={
                "condition": self.name,
                "seed": seed,
                "n_total": len(dataset),
                "n_per_class": {str(k): int(v) for k, v in per_class.items()},
            },
        )

    # ---------------------------------------------------------------- helpers

    @property
    def image_size(self) -> int:
        return self.config.classifier.img_size

    def real_dataset(self, train_frame: pd.DataFrame, augment: bool = True) -> BUSDataset:
        return BUSDataset(
            self.dataset_paths, train_frame, size=self.image_size,
            id_col=self.config.data.id_col, augment=augment, return_mask=False,
        )

    def replicated_dataset(self, train_frame: pd.DataFrame, target_per_class: dict[int, int],
                           seed: int, augmenter=None) -> ReplicatedRealDataset:
        return ReplicatedRealDataset(
            self.dataset_paths, train_frame, target_per_class, size=self.image_size,
            id_col=self.config.data.id_col, seed=seed, augmenter=augmenter,
        )

    def synthetic_dataset(self, pools: dict, key: str) -> SyntheticImageDataset:
        if key not in pools:
            raise KeyError(f"Condition {self.name!r} needs pool {key!r}; got {sorted(pools)}")
        return SyntheticImageDataset(pools[key].records, self.image_size)


# --------------------------------------------------------------------------- #
# 1-4: real images only
# --------------------------------------------------------------------------- #

class RealCondition(ConditionBuilder):
    """1. The baseline: the real training split, unmodified.

    Its size sets the step budget every other condition is held to, so that no
    condition trains longer simply because it has more images.
    """

    name = "real"

    def build_dataset(self, train_frame, seed, pools, targets) -> Dataset:
        return self.real_dataset(train_frame)

    def expected_per_class(self, targets) -> dict[int, int]:
        return targets.real_per_class


class ClassOversampleCondition(ConditionBuilder):
    """2. Class balance alone: the minority class replicated up to the majority.

    Separates "the classes were unbalanced" from "there were too few images",
    which conditions 3 and 5 go on to address.
    """

    name = "oversample_classe"

    def build_dataset(self, train_frame, seed, pools, targets) -> Dataset:
        return self.replicated_dataset(train_frame, targets.balanced_per_class, seed)

    def expected_per_class(self, targets) -> dict[int, int]:
        return targets.balanced_per_class


class MatchedOversampleCondition(ConditionBuilder):
    """3. Sample count alone: duplicates up to the same N the synthetic
    condition reaches.

    This is the control that makes the central claim testable. It carries no new
    information -- every image is a copy of one already present -- while matching
    condition 5 image for image.
    """

    name = "oversample_n_pareado"

    def build_dataset(self, train_frame, seed, pools, targets) -> Dataset:
        return self.replicated_dataset(train_frame, targets.matched_per_class, seed)

    def expected_per_class(self, targets) -> dict[int, int]:
        return targets.matched_per_class


class ClassicAugmentationCondition(ConditionBuilder):
    """4. Conventional augmentation, at the same N as conditions 3 and 5.

    The augmentation replaces the plain flip used elsewhere, so this measures
    what a standard geometric and photometric pipeline achieves when it is given
    the same image budget as the synthetic one.
    """

    name = "aug_classica"

    def build_dataset(self, train_frame, seed, pools, targets) -> Dataset:
        return self.replicated_dataset(train_frame, targets.matched_per_class, seed,
                                       augmenter=ClassicAugmenter())

    def expected_per_class(self, targets) -> dict[int, int]:
        return targets.matched_per_class


# --------------------------------------------------------------------------- #
# 5-8: conditions that consume a synthetic pool
# --------------------------------------------------------------------------- #

class _RealPlusPoolCondition(ConditionBuilder):
    """Real images concatenated with one synthetic pool.

    Conditions 5, 7 and 8 differ *only* in which pool they read, which is what
    makes the two negative controls interpretable: identical code, identical
    counts, identical seeds, and a pool whose conditioning was deliberately
    broken.
    """

    pool_key: ClassVar[str]

    def build_dataset(self, train_frame, seed, pools, targets) -> Dataset:
        return ConcatDataset([
            self.real_dataset(train_frame),
            self.synthetic_dataset(pools, self.pool_key),
        ])

    def expected_per_class(self, targets) -> dict[int, int]:
        return targets.real_plus_synthetic_per_class(1.0)


class RealPlusSyntheticCondition(_RealPlusPoolCondition):
    """5. The proposed method: real images plus the correctly conditioned pool.

    Matched image for image with condition 3, so the difference between them is
    the contribution of the synthetic images themselves.
    """

    name = "real_sintetico_1.5x"
    pool_key = "main"


class SyntheticOnlyCondition(ConditionBuilder):
    """6. Synthetic images with no real ones.

    An upper bound on how much of the real distribution the generator captured:
    whatever a classifier can learn here, it learned from the generator alone.
    """

    name = "somente_sintetico"

    def build_dataset(self, train_frame, seed, pools, targets) -> Dataset:
        return self.synthetic_dataset(pools, "main")

    def expected_per_class(self, targets) -> dict[int, int]:
        return dict(targets.n_synthetic_needed)


class ShuffledMaskCondition(_RealPlusPoolCondition):
    """7. Negative control: each image generated from a mask of the wrong class.

    If synthetic images helped merely by adding plausible texture, this would
    help just as much as condition 5. It is drawn from the opposite class's mask
    pool, so the mismatch is guaranteed rather than incidental.
    """

    name = "sintetico_mascara_embaralhada"
    pool_key = "shuffled_mask"


class ShuffledClassCondition(_RealPlusPoolCondition):
    """8. Negative control: the correct mask, with the class label flipped at
    generation time.

    Isolates the class conditioning specifically: the lesion outline is right,
    only the label the generator was asked to render is wrong.
    """

    name = "sintetico_classe_embaralhada"
    pool_key = "shuffled_class"


# --------------------------------------------------------------------------- #
# Quantity sweep
# --------------------------------------------------------------------------- #

class QuantitySweepBuilder(ConditionBuilder):
    """The dose-response curve: a fraction of the synthetic pool (Section 5.1).

    The two endpoints are constructed to be the *same objects* as the
    corresponding conditions, not merely similar ones:

    * `fraction = 0` returns exactly the `real` dataset;
    * `fraction = 1` uses the complete manifest in its stored order, bypassing
      the subsampling RNG entirely, so it matches `real_sintetico_1.5x`
      batch for batch under the same seed.

    That is what turns the endpoint check in `validation.py` into a genuine
    test of the sweep rather than a tolerance comparison of two similar runs.
    """

    name = "quantity_sweep"

    def __init__(self, config, dataset_paths, fraction: float):
        super().__init__(config, dataset_paths)
        self.fraction = float(fraction)

    def build_dataset(self, train_frame, seed, pools, targets) -> Dataset:
        real = self.real_dataset(train_frame)
        if self.fraction <= 0.0:
            return real
        if self.fraction >= 1.0:
            return ConcatDataset([real, self.synthetic_dataset(pools, "main")])

        subset = self._subsample(pools["main"].records, seed)
        if not subset:
            return real
        return ConcatDataset([real, SyntheticImageDataset(subset, self.image_size)])

    def _subsample(self, records: list[dict], seed: int) -> list[dict]:
        """Draw `fraction` of each class without replacement, so the class
        proportion of the full pool is preserved at every point on the curve."""
        import numpy as np

        rng = np.random.default_rng(seed)
        by_class: dict[int, list[dict]] = {BENIGN: [], MALIGNANT: []}
        for record in records:
            by_class[record["label"]].append(record)

        subset: list[dict] = []
        for class_records in by_class.values():
            n = int(round(self.fraction * len(class_records)))
            if n > 0:
                indices = rng.choice(len(class_records), size=n, replace=False)
                subset.extend([class_records[i] for i in indices])
        return subset

    def expected_per_class(self, targets) -> dict[int, int]:
        return targets.real_plus_synthetic_per_class(self.fraction)

    def build(self, train_frame: pd.DataFrame, seed: int, pools: dict) -> BuiltCondition:
        built = super().build(train_frame, seed, pools)
        built.metadata["fraction"] = self.fraction
        return built


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

class ConditionRegistry:
    """Maps a condition name from `config.yaml` to the class that builds it.

    Registration is explicit rather than discovered by introspection: an
    experimental condition appearing or disappearing should be a visible edit,
    not a side effect of how a module was imported.
    """

    BUILDERS: tuple[type[ConditionBuilder], ...] = (
        RealCondition,
        ClassOversampleCondition,
        MatchedOversampleCondition,
        ClassicAugmentationCondition,
        RealPlusSyntheticCondition,
        SyntheticOnlyCondition,
        ShuffledMaskCondition,
        ShuffledClassCondition,
    )

    def __init__(self, config, dataset_paths):
        self.config = config
        self.dataset_paths = dataset_paths
        self._by_name = {builder.name: builder for builder in self.BUILDERS}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._by_name)

    def builder(self, condition: str) -> ConditionBuilder:
        if condition not in self._by_name:
            raise ValueError(
                f"Unknown condition {condition!r}. Known: {', '.join(sorted(self._by_name))}"
            )
        return self._by_name[condition](self.config, self.dataset_paths)

    def build(self, condition: str, train_frame: pd.DataFrame, seed: int,
              pools: dict) -> BuiltCondition:
        return self.builder(condition).build(train_frame, seed, pools)

    def sweep_builder(self, fraction: float) -> QuantitySweepBuilder:
        return QuantitySweepBuilder(self.config, self.dataset_paths, fraction)

    def validate_config(self) -> None:
        """Fail at startup if `config.yaml` names a condition with no builder,
        rather than several hours into the grid."""
        declared = set(self.config.conditions.order)
        missing = declared - set(self._by_name)
        if missing:
            raise ValueError(
                f"config.yaml declares conditions with no builder: {sorted(missing)}"
            )
