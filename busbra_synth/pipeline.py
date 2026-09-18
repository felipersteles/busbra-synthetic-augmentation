"""The training pipeline: eleven stages over one shared context.

Each stage is a class with a name, its prerequisites, and a `run` method that
reads from and writes to a single `ExperimentContext`. The notebook executes one
stage per cell, so a run that takes days stays inspectable and resumable.

Two properties make that practical. Stages declare what they depend on, and
requesting a stage runs whatever it needs first -- so in a fresh kernel,
`pipeline.run("full_grid")` reconstitutes the split, the budget, the generators
and the pools without the caller sequencing them by hand. And every expensive
stage resumes from disk, so the reconstitution is cheap: checkpoints, pool
manifests and finished runs are reused rather than recomputed.

This pipeline produces **no figure and no table**. It writes artifacts to
`results/`; turning those into the manuscript is a separate, GPU-free step.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from itertools import product
from typing import Any, ClassVar, Iterator

import pandas as pd
from tqdm.auto import tqdm

from .config import Config, load_config
from .data.splits import DatasetSplits, SplitBuilder, SplitFrames, SplitRepository
from .diffusion.trainer import GeneratorCheckpoint, GeneratorTrainer
from .enums import ConditionMode, LabelSource
from .environment import EnvironmentSnapshot, GpuBudgetEstimator, SeedController
from .evaluation.generator import GeneratorEvaluator, ReferenceSetBuilder
from .paths import DatasetPaths, ProjectPaths
from .persistence import ResultStore
from .runner import RunExecutor
from .synthesis.maskpool import MaskPool
from .synthesis.pools import AblationPoolBuilder, MainPoolBuilder, PoolManifest
from .synthesis.sampler import EvaluationSampler
from .targets import TrainingTargets
from .training.budget import StepBudget
from .training.conditions import ConditionRegistry
from .training.trainer import ClassifierTrainer
from .validation import ConsistencyChecker, ConsistencyReport


class PipelineStateError(RuntimeError):
    """A stage was asked for something an earlier stage had not produced."""


@dataclass
class ExperimentContext:
    """Shared state, built up stage by stage.

    Deliberately one mutable object rather than values threaded through
    arguments: the notebook runs stages in separate cells, minutes or days
    apart, and the context is what survives between them.
    """

    config: Config
    paths: ProjectPaths
    dataset_paths: DatasetPaths
    store: ResultStore

    splits: DatasetSplits | None = None
    frames: SplitFrames | None = None
    targets: TrainingTargets | None = None
    budget: StepBudget | None = None
    checkpoints: dict[str, GeneratorCheckpoint] = field(default_factory=dict)
    pools: dict[str, PoolManifest] = field(default_factory=dict)
    augmented_pool: PoolManifest | None = None
    generator_eval: dict[str, dict] = field(default_factory=dict)
    consistency: ConsistencyReport | None = None

    @classmethod
    def from_config(cls, config: Config) -> "ExperimentContext":
        paths = ProjectPaths.from_config(config.project_root, config.project)
        dataset_paths = DatasetPaths.from_config(config.data)
        return cls(config=config, paths=paths, dataset_paths=dataset_paths,
                   store=ResultStore(config, paths))

    # Accessors that turn "used too early" into a clear message rather than an
    # AttributeError on None several frames deeper.

    def require_frames(self) -> SplitFrames:
        if self.frames is None:
            raise PipelineStateError("Data splits not built yet; run the 'data' stage first.")
        return self.frames

    def require_budget(self) -> StepBudget:
        if self.budget is None:
            raise PipelineStateError("Step budget not resolved yet; run the 'budget' stage first.")
        return self.budget

    def require_checkpoint(self, variant_name: str) -> GeneratorCheckpoint:
        if variant_name not in self.checkpoints:
            raise PipelineStateError(
                f"Generator {variant_name!r} not trained yet; run the 'generators' stage first."
            )
        return self.checkpoints[variant_name]

    def require_pools(self) -> dict[str, PoolManifest]:
        if not self.pools:
            raise PipelineStateError("Synthetic pools not built yet; run the 'pools' stage first.")
        return self.pools

    def mask_pool(self) -> MaskPool:
        """Masks for conditioning, always from the training split (Section 3.2.1)."""
        return MaskPool.from_train_frame(
            self.dataset_paths, self.require_frames().train,
            id_col=self.config.data.id_col, image_size=self.config.data.img_size,
        )


class PipelineStage(ABC):
    """One step of the pipeline."""

    name: ClassVar[str]
    description: ClassVar[str] = ""
    requires: ClassVar[tuple[str, ...]] = ()

    def __init__(self, context: ExperimentContext):
        self.context = context

    @property
    def config(self) -> Config:
        return self.context.config

    @property
    def paths(self) -> ProjectPaths:
        return self.context.paths

    @abstractmethod
    def run(self) -> Any:
        ...

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r}>"


# --------------------------------------------------------------------------- #
# 0-1: setup, data, budget
# --------------------------------------------------------------------------- #

class EnvironmentStage(PipelineStage):
    """Create the output tree, fix the global seeds, record the environment."""

    name = "setup"
    description = "Directory layout, global seeding, environment snapshot"

    def run(self) -> EnvironmentSnapshot:
        self.paths.create()
        self.context.dataset_paths.check_available()
        SeedController.from_config(self.config).seed_everything(self.config.execution.torch_seed)
        snapshot = EnvironmentSnapshot.capture()
        snapshot.save(self.paths.environment_json)
        print(f"device: {self.config.execution.device}")
        print(f"smoke test: {self.config.is_smoke_test}")
        print(f"runs dir: {self.paths.runs_dir}")
        return snapshot


class DataSplitStage(PipelineStage):
    """Build or reload the patient-level split, and assert its composition."""

    name = "data"
    description = "Patient-level split, fixed test partition (fold 1)"
    requires = ("setup",)

    def run(self) -> DatasetSplits:
        builder = SplitBuilder(self.config, self.context.dataset_paths)
        repository = SplitRepository(self.paths.splits_json, builder)
        splits = repository.load_or_build()

        self.context.splits = splits
        self.context.frames = SplitFrames.from_splits(splits, self.config.data.id_col)
        self.context.targets = TrainingTargets.from_config(self.config, self.context.frames.train)

        for name in ("train", "val", "test"):
            print(f"{name:5s}: {splits[name]}")

        expected = self.config.data.expected_test_composition
        splits.assert_expected_test_composition(expected)
        if expected:
            print(f"\n[ok] test composition matches config.yaml ({expected['n_total']} = "
                  f"{expected['n_benign']} benign + {expected['n_malignant']} malignant).")
        return splits


class TrainingBudgetStage(PipelineStage):
    """Resolve the step budget every run in the study is held to."""

    name = "budget"
    description = "Fixed optimisation-step budget, derived from the real condition"
    requires = ("data",)

    def run(self) -> StepBudget:
        frames = self.context.require_frames()
        budget = StepBudget.from_config(self.config, len(frames.train))
        self.context.budget = budget
        print(f"step budget (fixed for EVERY run in the study): {budget}")
        estimate = GpuBudgetEstimator(self.config, n_train_real=len(frames.train),
                                      total_steps=budget.total_steps).estimate()
        print(f"\n[GPU estimate] {estimate}")
        return budget


# --------------------------------------------------------------------------- #
# 2-4: generators, their evaluation, the synthetic pools
# --------------------------------------------------------------------------- #

class GeneratorTrainingStage(PipelineStage):
    """Train the three DDPM variants, reusing compatible checkpoints."""

    name = "generators"
    description = "Three conditioning variants (Section 3.1)"
    requires = ("data",)

    def run(self) -> dict[str, GeneratorCheckpoint]:
        trainer = GeneratorTrainer(self.config, self.paths, self.context.dataset_paths)
        frames = self.context.require_frames()
        for variant_name in self.config.generator.variant_names:
            self.context.checkpoints[variant_name] = trainer.train_or_load(variant_name, frames.train)
        return self.context.checkpoints


class AuxiliaryGeneratorEvaluationStage(PipelineStage):
    """Score the two auxiliary generators (Section 7).

    These exist only to be measured: nothing sampled here ever trains a
    classifier. They are what makes the conditioning ablation quantitative --
    without them, "class+mask conditioning produces better images" would be a
    claim with nothing to compare against.
    """

    name = "generator_eval_aux"
    description = "FID / KID / precision-recall / memorisation for the auxiliary generators"
    requires = ("generators",)

    AUXILIARY_VARIANTS = ("ddpm_incondicional", "ddpm_classe")

    def run(self) -> dict[str, dict]:
        context = self.context
        frames = context.require_frames()
        references = ReferenceSetBuilder(self.config, context.dataset_paths)
        reference_paths = references.reference_paths(frames.as_dict())
        holdout_paths = references.holdout_paths(frames.test)

        evaluator = GeneratorEvaluator(self.config)
        mask_pool = context.mask_pool()
        n_per_class = self.config.generator_eval.eval_samples_per_class

        for variant_name in self.AUXILIARY_VARIANTS:
            if variant_name not in context.checkpoints:
                continue
            checkpoint = context.checkpoints[variant_name]
            sampler = EvaluationSampler(self.config, checkpoint)
            records = sampler.sample(
                {0: n_per_class, 1: n_per_class},
                self.paths.eval_samples_dir(variant_name), seed=0, mask_pool=mask_pool,
            )
            result = evaluator.evaluate(reference_paths, records, holdout_paths)
            evaluator.save(result, self.paths.generator_eval_json(variant_name))
            context.generator_eval[variant_name] = result
            print(f"[eval:{variant_name}] FID(overall)={result['overall']['fid']:.2f}")

        return context.generator_eval


class SyntheticPoolStage(PipelineStage):
    """Sample the four synthetic pools (Section 3.2).

    The main pool is sampled twice, with and without mask augmentation; only the
    un-augmented one trains the classifier grid, so that the augmentation is
    something the study measures rather than something it assumes.
    """

    name = "pools"
    description = "Main pool (with and without mask augmentation) and the two ablation pools"
    requires = ("generators",)

    def run(self) -> dict[str, PoolManifest]:
        context = self.context
        frames = context.require_frames()
        checkpoint = context.require_checkpoint(self.config.conditions.generator_for_conditions)

        main_builder = MainPoolBuilder(self.config, self.paths, context.dataset_paths, checkpoint)
        ablation_builder = AblationPoolBuilder(self.config, self.paths, context.dataset_paths, checkpoint)

        main_pool = main_builder.build(frames.train, mask_augment=False, seed=0)
        context.augmented_pool = main_builder.build(frames.train, mask_augment=True, seed=0)

        targets = TrainingTargets.from_config(self.config, frames.train)
        context.targets = targets

        context.pools = {
            "main": main_pool,
            "shuffled_mask": ablation_builder.build(
                frames.train, targets.n_synthetic_needed, LabelSource.SHUFFLED_MASK, seed=0),
            "shuffled_class": ablation_builder.build(
                frames.train, targets.n_synthetic_needed, LabelSource.SHUFFLED_CLASS, seed=0),
        }
        print(f"targets: {targets}")
        return context.pools


class MainGeneratorEvaluationStage(PipelineStage):
    """Score the main generator on the pool the classifiers actually train on.

    Measuring the training pool itself rather than a small dedicated sample is
    both more faithful -- it is the distribution the classifier sees -- and
    statistically stronger, since the pool already holds over a thousand images.
    """

    name = "generator_eval_main"
    description = "FID / KID / precision-recall / memorisation for the main pool"
    requires = ("pools",)

    def run(self) -> dict[str, dict]:
        context = self.context
        frames = context.require_frames()
        references = ReferenceSetBuilder(self.config, context.dataset_paths)
        reference_paths = references.reference_paths(frames.as_dict())
        holdout_paths = references.holdout_paths(frames.test)
        evaluator = GeneratorEvaluator(self.config)

        main_tag = self.config.conditions.generator_for_conditions
        main_result = evaluator.evaluate(
            reference_paths, context.require_pools()["main"].records, holdout_paths)
        evaluator.save(main_result, self.paths.generator_eval_json(main_tag))
        context.generator_eval[main_tag] = main_result
        print(f"[eval:{main_tag}] FID(overall)={main_result['overall']['fid']:.2f} "
              f"KID(overall)={main_result['overall']['kid']['kid_mean']:.5f}")

        if context.augmented_pool is not None:
            aug_result = evaluator.evaluate(
                reference_paths, context.augmented_pool.records, holdout_paths)
            evaluator.save(aug_result, self.paths.generator_eval_json(f"{main_tag}_aug"))
            context.generator_eval[f"{main_tag}_aug"] = aug_result
            print(f"[eval:{main_tag}+mask_aug] FID(overall)={aug_result['overall']['fid']:.2f} "
                  f"(against {main_result['overall']['fid']:.2f} without augmentation)")

        return context.generator_eval


# --------------------------------------------------------------------------- #
# 5-7: classifier grids
# --------------------------------------------------------------------------- #

class _ClassifierStage(PipelineStage):
    """Shared wiring for the stages that train classifiers."""

    requires = ("pools", "budget")

    def executor(self) -> RunExecutor:
        registry = ConditionRegistry(self.config, self.context.dataset_paths)
        registry.validate_config()
        trainer = ClassifierTrainer(self.config, self.context.dataset_paths)
        return RunExecutor(self.config, self.context.dataset_paths, registry, trainer,
                           self.context.store)


class ConditionGridStage(_ClassifierStage):
    """A grid of (condition x backbone x seed) runs.

    Used twice, with different condition lists: the full grid of conditions 1-5
    across four backbones, and the ablation grid of conditions 6-8 across two.
    One class rather than two because the two differ only in their arguments,
    and a divergence between them would be a silent confound.
    """

    def __init__(self, context: ExperimentContext, conditions: tuple[str, ...],
                 backbones: tuple[str, ...], label: str):
        super().__init__(context)
        self.conditions = conditions
        self.backbones = backbones
        self.label = label

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(self.config.classifier.seeds)

    def combinations(self) -> list[tuple[str, str, int]]:
        return list(product(self.conditions, self.backbones, self.seeds))

    def run(self) -> int:
        frames = self.context.require_frames()
        pools = self.context.require_pools()
        budget = self.context.require_budget()
        executor = self.executor()

        combinations = self.combinations()
        completed = 0
        for condition, arch, seed in tqdm(combinations, desc=self.label, unit="run", leave=True):
            if executor.run_condition(condition, arch, seed, frames, pools, budget) is not None:
                completed += 1
        print(f"[{self.name}] {completed} new run(s); {len(combinations)} total in this grid.")
        return completed


class FullGridStage(ConditionGridStage):
    """Conditions 1-5 across all four backbones (Sections 4-5)."""

    name = "full_grid"
    description = "Conditions 1-5 x 4 backbones x 10 seeds"

    def __init__(self, context: ExperimentContext):
        super().__init__(
            context,
            conditions=tuple(context.config.conditions.full_grid_conditions),
            backbones=tuple(context.config.classifier.archs),
            label="Full grid (conditions 1-5)",
        )


class AblationGridStage(ConditionGridStage):
    """Conditions 6-8, the negative controls, across two backbones."""

    name = "ablations"
    description = "Conditions 6-8 x 2 backbones x 10 seeds"

    def __init__(self, context: ExperimentContext):
        super().__init__(
            context,
            conditions=tuple(context.config.conditions.reduced_grid_conditions),
            backbones=tuple(context.config.conditions.reduced_grid_backbones),
            label="Ablations (conditions 6-8)",
        )


class QuantitySweepStage(_ClassifierStage):
    """The dose-response curve over synthetic fraction (Section 5.1).

    Run on one backbone with the same seeds as the main conditions, so each
    sweep point is paired with its counterpart in the grid.
    """

    name = "quantity_sweep"
    description = "5 synthetic fractions x 10 seeds, one backbone"

    def combinations(self) -> list[tuple[float, int]]:
        return list(product(self.config.quantity_sweep.fractions, self.config.quantity_sweep.seeds))

    def run(self) -> int:
        frames = self.context.require_frames()
        pools = self.context.require_pools()
        budget = self.context.require_budget()
        executor = self.executor()
        arch = self.config.quantity_sweep.arch

        combinations = self.combinations()
        completed = 0
        for fraction, seed in tqdm(combinations, desc="Quantity sweep", unit="run", leave=True):
            if executor.run_sweep_point(fraction, arch, seed, frames, pools, budget) is not None:
                completed += 1
        print(f"[{self.name}] {completed} new run(s); {len(combinations)} total in the sweep.")
        return completed


# --------------------------------------------------------------------------- #
# 8: checks
# --------------------------------------------------------------------------- #

class ConsistencyCheckStage(PipelineStage):
    """Verify the persisted results against the claims of the design.

    Runs last and raises on failure, so a study cannot quietly finish in a state
    the manuscript could not honestly describe.
    """

    name = "checks"
    description = "Automatic consistency checks over results/ (Section 8)"
    requires = ("data",)

    def run(self) -> ConsistencyReport:
        if self.context.splits is None:
            raise PipelineStateError("Splits not available; run the 'data' stage first.")
        checker = ConsistencyChecker(self.config, self.paths, self.context.store)
        self.context.consistency = checker.run(self.context.splits)
        return self.context.consistency


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #

class TrainingPipeline:
    """Owns the stages, their order, and what has already run."""

    STAGE_TYPES: tuple[type[PipelineStage], ...] = (
        EnvironmentStage,
        DataSplitStage,
        TrainingBudgetStage,
        GeneratorTrainingStage,
        AuxiliaryGeneratorEvaluationStage,
        SyntheticPoolStage,
        MainGeneratorEvaluationStage,
        FullGridStage,
        QuantitySweepStage,
        AblationGridStage,
        ConsistencyCheckStage,
    )

    def __init__(self, config: Config | None = None, config_path: str | None = None):
        self.config = config or load_config(config_path)
        self.context = ExperimentContext.from_config(self.config)
        self._stages: dict[str, PipelineStage] = {
            stage_type.name: stage_type(self.context) for stage_type in self.STAGE_TYPES
        }
        self._completed: set[str] = set()

    # ------------------------------------------------------------------ access

    @property
    def stage_names(self) -> tuple[str, ...]:
        return tuple(self._stages)

    def __getitem__(self, name: str) -> PipelineStage:
        if name not in self._stages:
            raise KeyError(f"Unknown stage {name!r}. Stages: {', '.join(self.stage_names)}")
        return self._stages[name]

    def __iter__(self) -> Iterator[PipelineStage]:
        return iter(self._stages.values())

    # --------------------------------------------------------------- execution

    def run(self, name: str, _seen: set[str] | None = None) -> Any:
        """Run one stage, running any missing prerequisites first.

        Prerequisites are cheap to re-satisfy because every expensive stage
        resumes from disk, so this makes a fresh kernel able to jump straight to
        the stage the user cares about.
        """
        stage = self[name]
        _seen = _seen or set()
        if name in _seen:
            raise PipelineStateError(f"Circular stage dependency involving {name!r}.")
        _seen.add(name)

        for requirement in stage.requires:
            if requirement not in self._completed:
                self.run(requirement, _seen)

        result = stage.run()
        self._completed.add(name)
        return result

    def run_all(self) -> None:
        """Run every stage in order. Safe to re-run: finished work is skipped."""
        for name in self.stage_names:
            print(f"\n{'=' * 70}\n== {name}\n{'=' * 70}")
            self.run(name)

    @property
    def completed(self) -> tuple[str, ...]:
        return tuple(name for name in self.stage_names if name in self._completed)

    # ----------------------------------------------------------------- summary

    def summary(self) -> pd.DataFrame:
        """A table of the stages, what they do, and whether they have run."""
        rows = [{
            "stage": stage.name,
            "description": stage.description,
            "requires": ", ".join(stage.requires) or "-",
            "done": stage.name in self._completed,
        } for stage in self]
        frame = pd.DataFrame(rows)
        print(f"config: {self.config.config_path}")
        print(f"device: {self.config.execution.device} | smoke test: {self.config.is_smoke_test}")
        return frame
