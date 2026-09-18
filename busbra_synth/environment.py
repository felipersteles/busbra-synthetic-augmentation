"""Reproducibility plumbing: seeding, environment capture, timing, cost estimates.

Everything in this module exists so that a number in the manuscript can be
traced back to the machine and the code state that produced it.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


class SeedController:
    """Seeds `random`, `numpy` and `torch` together, and pins cuDNN.

    Called twice with different scopes: once for the pipeline's setup phase
    (`config.execution.torch_seed`), and once per classifier run with that run's
    own seed, so weight initialisation, data order and augmentation are all
    reproducible per run (Section 5.2).
    """

    def __init__(self, cudnn_deterministic: bool = True):
        self.cudnn_deterministic = cudnn_deterministic

    def seed_everything(self, seed: int) -> int:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if self.cudnn_deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.benchmark = True
        return seed

    @classmethod
    def from_config(cls, config) -> "SeedController":
        return cls(cudnn_deterministic=config.execution.cudnn_deterministic)


class FileHasher:
    """SHA-256 of a file, read in chunks so a large image set does not need to
    fit in memory. Used by the duplicate-file check (Section 2.5)."""

    def __init__(self, chunk_size: int = 1 << 20):
        self.chunk_size = chunk_size

    def sha256(self, path: str | Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(self.chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()


@dataclass(frozen=True)
class EnvironmentSnapshot:
    """What produced a result: interpreter, libraries, GPU and commit.

    Written once to `results/environment.json` and again into every run's
    metadata, so a single run can be traced even if the global file is
    overwritten by a later session.
    """

    python: str
    platform: str
    torch: str
    cuda_available: bool
    cudnn_version: int | None
    gpu: str | None
    gpu_mem_gb: float | None
    git_commit: str
    libraries: dict[str, str] = field(default_factory=dict)

    @classmethod
    def capture(cls) -> "EnvironmentSnapshot":
        has_cuda = torch.cuda.is_available()
        return cls(
            python=sys.version,
            platform=platform.platform(),
            torch=torch.__version__,
            cuda_available=has_cuda,
            cudnn_version=torch.backends.cudnn.version() if has_cuda else None,
            gpu=torch.cuda.get_device_name(0) if has_cuda else None,
            gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if has_cuda else None,
            git_commit=cls._git_commit(),
            libraries=cls._library_versions(),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Flatten the optional libraries so the JSON keeps the shape readers expect.
        libraries = data.pop("libraries")
        data.update(libraries)
        return data

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False)
        return path

    @staticmethod
    def _git_commit() -> str:
        try:
            out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            return out.decode().strip()
        except Exception:
            return "no-git-repo"

    @staticmethod
    def _library_versions() -> dict[str, str]:
        """Best-effort version capture. A missing optional library is recorded
        by its absence rather than by crashing the run that wanted to report it."""
        versions: dict[str, str] = {}
        for name in ("torchvision", "numpy", "pandas", "scipy"):
            try:
                versions[name] = __import__(name).__version__
            except Exception:
                pass
        try:
            import sklearn
            versions["sklearn"] = sklearn.__version__
        except Exception:
            pass
        return versions


class Timer:
    """Context-manager stopwatch; `elapsed_s` is available after the block."""

    def __init__(self) -> None:
        self.elapsed_s: float = 0.0
        self._started: float = 0.0

    def __enter__(self) -> "Timer":
        self._started = time.time()
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.elapsed_s = time.time() - self._started
        return False

    @property
    def elapsed_h(self) -> float:
        return self.elapsed_s / 3600.0


@dataclass(frozen=True)
class GpuBudget:
    """Rough cost of the study, by stage."""

    generator_training_hours: float
    pool_sampling_hours: float
    classifier_runs: int
    classifier_hours: float
    total_hours: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"generators: {self.generator_training_hours:.1f} h | "
            f"sampling: {self.pool_sampling_hours:.1f} h | "
            f"{self.classifier_runs} classifier runs: {self.classifier_hours:.1f} h | "
            f"total: {self.total_hours:.1f} h"
        )


class GpuBudgetEstimator:
    """Order-of-magnitude cost of the full study, printed before committing to it.

    The per-step constants are wall-clock measurements taken on the reference
    machine (RTX 3070 Laptop, 8 GB, 224x224 images). They are meant to answer
    "is this an overnight run or a two-week run?", not to be a precise budget.
    """

    SEC_PER_GENERATOR_STEP = 0.28
    SEC_PER_CLASSIFIER_STEP = 0.09
    SEC_PER_SAMPLED_IMAGE = 1.1

    REFERENCE_N_TRAIN = 1278
    """Size of the real training split for fold 1, used when the split has not
    been built yet at estimation time."""

    REFERENCE_POOL_SIZE = 857 + 427
    """Synthetic images in the main pool (benign + malignant) for fold 1."""

    def __init__(self, config, n_train_real: int | None = None, total_steps: int | None = None):
        self.config = config
        self.n_train_real = n_train_real or self.REFERENCE_N_TRAIN
        self._total_steps = total_steps

    def estimate(self) -> GpuBudget:
        cfg = self.config
        generator_hours = (
            len(cfg.generator.variants)
            * cfg.generator.epochs
            * max(1, self.n_train_real // cfg.generator.batch_size)
            * self.SEC_PER_GENERATOR_STEP / 3600
        )
        sampling_hours = (
            self.REFERENCE_POOL_SIZE
            * len(cfg.sampling.mask_augmentation.enabled_variants)
            * self.SEC_PER_SAMPLED_IMAGE / 3600
        )
        n_runs = self._n_classifier_runs()
        classifier_hours = n_runs * self._steps_per_run() * self.SEC_PER_CLASSIFIER_STEP / 3600
        return GpuBudget(
            generator_training_hours=round(generator_hours, 1),
            pool_sampling_hours=round(sampling_hours, 1),
            classifier_runs=n_runs,
            classifier_hours=round(classifier_hours, 1),
            total_hours=round(generator_hours + sampling_hours + classifier_hours, 1),
        )

    def _n_classifier_runs(self) -> int:
        cfg = self.config
        full = len(cfg.conditions.full_grid_conditions) * len(cfg.classifier.archs)
        reduced = len(cfg.conditions.reduced_grid_conditions) * len(cfg.conditions.reduced_grid_backbones)
        sweep = len(cfg.quantity_sweep.fractions) * len(cfg.quantity_sweep.seeds)
        return (full + reduced) * len(cfg.classifier.seeds) + sweep

    def _steps_per_run(self) -> int:
        if self._total_steps is not None:
            return self._total_steps
        steps_per_epoch = max(1, math.ceil(self.n_train_real / self.config.classifier.batch_size))
        return self.config.classifier.baseline_epochs * steps_per_epoch
