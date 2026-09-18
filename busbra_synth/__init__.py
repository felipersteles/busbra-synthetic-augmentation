"""Conditional diffusion-based synthetic augmentation for breast ultrasound.

Public entry points for the training pipeline. Everything heavy lives behind
`TrainingPipeline`; every hyperparameter and path lives in `config.yaml`.

    from busbra_synth import TrainingPipeline

    pipeline = TrainingPipeline()
    pipeline.run_all()              # or one stage at a time
    pipeline.run("full_grid")

Imports are lazy through `__getattr__` so that reading the configuration, or
importing the package for documentation, does not pull in torch.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

__version__ = "1.0.0"

if TYPE_CHECKING:  # pragma: no cover
    from .config import Config, ConfigLoader, load_config
    from .enums import ConditionMode, LabelSource
    from .paths import DatasetPaths, ProjectPaths
    from .pipeline import ExperimentContext, PipelineStage, TrainingPipeline
    from .targets import TrainingTargets

_EXPORTS = {
    "Config": "config",
    "ConfigLoader": "config",
    "load_config": "config",
    "ConditionMode": "enums",
    "LabelSource": "enums",
    "DatasetPaths": "paths",
    "ProjectPaths": "paths",
    "TrainingTargets": "targets",
    "ExperimentContext": "pipeline",
    "PipelineStage": "pipeline",
    "TrainingPipeline": "pipeline",
}

__all__ = sorted(_EXPORTS) + ["__version__"]


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(f".{_EXPORTS[name]}", __name__)
    return getattr(module, name)
