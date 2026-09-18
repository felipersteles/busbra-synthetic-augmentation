"""Closed vocabularies shared across the pipeline.

These identifiers are contracts, not labels. `ConditionMode` fixes the three
generator conditioning variants of Section 3.1; `LabelSource` fixes how a
sampled image's mask and class label relate, which is what makes the two
negative-control conditions (7 and 8) distinguishable from the main one.

Experimental condition names are deliberately *not* an enum: they are read
verbatim from `config.yaml` and are keyed into the persisted result files under
`results/`, so they must stay exactly as written there (in Portuguese).
"""
from __future__ import annotations

from enum import Enum


class ConditionMode(str, Enum):
    """How a DDPM variant is conditioned (Section 3.1)."""

    NONE = "none"
    """Unconditional: neither class label nor mask reaches the UNet."""

    CLASS = "class"
    """Class-conditional: the label is embedded and added to the time embedding."""

    CLASS_MASK = "class_mask"
    """Class- and mask-conditional: the binary mask enters as an extra input
    channel. This is the main generator that populates every synthetic pool."""

    @property
    def uses_mask(self) -> bool:
        return self is ConditionMode.CLASS_MASK


class LabelSource(str, Enum):
    """The relationship between the sampled mask and the conditioning label.

    The two shuffled variants are negative controls: they hold the number of
    synthetic images identical to the main pool and change *only* whether the
    conditioning is coherent, which separates the effect of correct
    conditioning from the effect of training on more images.
    """

    MATCHED = "matched"
    """Mask and label come from the same class -- the ordinary pool."""

    SHUFFLED_MASK = "shuffled_mask"
    """Mask is drawn from the opposite class (condition 7). Guaranteed
    mismatched, rather than mismatched by chance."""

    SHUFFLED_CLASS = "shuffled_class"
    """Mask is drawn from the correct class but the label handed to the UNet is
    flipped (condition 8)."""

    def mask_class_for(self, label: int) -> int:
        """Class whose mask pool a sample of `label` is drawn from."""
        return 1 - label if self is LabelSource.SHUFFLED_MASK else label

    def model_class_for(self, label: int) -> int:
        """Class label actually passed to the UNet for a sample of `label`."""
        return 1 - label if self is LabelSource.SHUFFLED_CLASS else label
