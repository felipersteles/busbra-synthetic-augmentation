"""Classifier training: the experimental conditions, the budget, the loop."""
from __future__ import annotations

from .backbones import BackboneFactory, GrayscaleToRgb
from .budget import StepBudget
from .conditions import (
    BuiltCondition,
    ClassicAugmentationCondition,
    ClassOversampleCondition,
    ConditionBuilder,
    ConditionRegistry,
    MatchedOversampleCondition,
    QuantitySweepBuilder,
    RealCondition,
    RealPlusSyntheticCondition,
    ShuffledClassCondition,
    ShuffledMaskCondition,
    SyntheticOnlyCondition,
)
from .metrics import BinaryClassificationMetrics, Predictions, RankAuc
from .trainer import ClassifierEvaluator, ClassifierTrainer, TrainingOutcome

__all__ = [
    "BackboneFactory",
    "BinaryClassificationMetrics",
    "BuiltCondition",
    "ClassOversampleCondition",
    "ClassicAugmentationCondition",
    "ClassifierEvaluator",
    "ClassifierTrainer",
    "ConditionBuilder",
    "ConditionRegistry",
    "GrayscaleToRgb",
    "MatchedOversampleCondition",
    "Predictions",
    "QuantitySweepBuilder",
    "RankAuc",
    "RealCondition",
    "RealPlusSyntheticCondition",
    "ShuffledClassCondition",
    "ShuffledMaskCondition",
    "StepBudget",
    "SyntheticOnlyCondition",
    "TrainingOutcome",
]
