"""A typed, immutable view over `config.yaml`.

No hyperparameter and no path is written anywhere else in the code. The YAML
file is the single source of truth; this module turns it into frozen dataclasses
so that a typo becomes an error at load time instead of an `AttributeError`
somewhere inside hour twelve of a training run.

Two behaviours are deliberately applied at load time rather than at use time:

* **Smoke-test overrides.** When `smoke_test.enabled` is true the reduced values
  are folded into the sections they belong to, so the rest of the code never
  branches on "are we rehearsing?". Real dataset sizes are untouched -- only the
  things that cost GPU time shrink.
* **Device fallback.** `cuda` degrades to `cpu` when no GPU is visible, so the
  same configuration file runs on a workstation and on a laptop.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .enums import ConditionMode

ENV_CONFIG_PATH = "BUSBRA_CONFIG_PATH"
"""Environment variable that overrides which config file is loaded. Useful for
running an isolated smoke test from another directory without editing the real
`config.yaml` or the notebooks."""


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ProjectConfig:
    """Names of the output directories, relative to the project root."""

    root: str
    data_dir: str
    results_dir: str
    reports_dir: str
    output_dir: str
    docs_dir: str
    runs_dir: str


@dataclass(frozen=True)
class DataConfig:
    """Dataset location, column names and the partitioning contract.

    `test_fold`, `split_seed` and `val_frac` together determine `splits.json`
    exactly; changing any of them invalidates a persisted split, which
    `SplitRepository` detects and rebuilds.
    """

    data_root: str
    images_dir: str
    masks_dir: str
    meta_csv: str
    fold_csv: str
    test_fold: int
    id_col: str
    label_col: str
    patient_col: str
    val_frac: float
    split_seed: int
    img_size: int
    expected_test_composition: dict[str, int] | None = None
    """Composition the fixed test partition must have, as quoted in the
    manuscript. Declared once here so the split builder and the consistency
    checks assert the same numbers; `None` skips the assertion."""


@dataclass(frozen=True)
class GeneratorVariant:
    """One DDPM conditioning variant (Section 3.1)."""

    name: str
    condition_mode: ConditionMode


@dataclass(frozen=True)
class GeneratorConfig:
    """UNet shape and DDPM training schedule, shared by all three variants."""

    variants: tuple[GeneratorVariant, ...]
    in_channels: int
    base_channels: int
    channel_mults: tuple[int, ...]
    timesteps: int
    cfg_dropout: float
    epochs: int
    batch_size: int
    lr: float
    ema_decay: float
    num_workers: int

    def variant(self, name: str) -> GeneratorVariant:
        for v in self.variants:
            if v.name == name:
                return v
        known = ", ".join(v.name for v in self.variants)
        raise KeyError(f"Unknown generator variant {name!r}. Known variants: {known}")

    @property
    def variant_names(self) -> tuple[str, ...]:
        return tuple(v.name for v in self.variants)


@dataclass(frozen=True)
class MaskAugmentationConfig:
    """Light elastic + affine jitter applied to a mask *before* it conditions
    the DDPM (Section 3.2.2), to raise lesion-shape diversity without changing
    the identity of the source mask."""

    enabled_variants: tuple[bool, ...]
    elastic_alpha: float
    elastic_sigma: float
    rotation_deg: float
    scale_range: tuple[float, float]


@dataclass(frozen=True)
class SamplingConfig:
    """DDIM sampling and the size of the synthetic pool."""

    guidance_scale: float
    ddim_steps: int
    synth_boost: float
    """Pool target = `synth_boost` x the majority class of the real training
    split. 1.5 in the paper."""
    mask_source_split: str
    mask_augmentation: MaskAugmentationConfig


@dataclass(frozen=True)
class ConditionsConfig:
    """Canonical condition names and which grid each one belongs to.

    These strings are kept in Portuguese on purpose: the result files already
    persisted under `results/` are keyed by them, and renaming them would orphan
    every run of the study.
    """

    order: tuple[str, ...]
    full_grid_conditions: tuple[str, ...]
    reduced_grid_conditions: tuple[str, ...]
    reduced_grid_backbones: tuple[str, ...]
    generator_for_conditions: str


@dataclass(frozen=True)
class ClassifierConfig:
    """Backbones, optimisation and the fixed-step budget contract.

    `step_control_mode="fixed_steps"` is what makes "more data" and "more
    training" separable: every run in the study -- every condition, every sweep
    fraction -- takes the same number of gradient steps, derived once from the
    `real` condition.
    """

    archs: tuple[str, ...]
    img_size: int
    pretrained: bool
    batch_size: int
    lr: float
    seeds: tuple[int, ...]
    step_control_mode: str
    baseline_epochs: int
    early_stopping_patience: int
    val_eval_every_steps: int | None


@dataclass(frozen=True)
class QuantitySweepConfig:
    """Dose-response sweep over the fraction of the synthetic pool used."""

    fractions: tuple[float, ...]
    arch: str
    seeds: tuple[int, ...]


@dataclass(frozen=True)
class GeneratorEvalConfig:
    """Generator quality protocol (Section 7), with every choice declared."""

    eval_samples_per_class: int
    feature_extractor: str
    fid_reference_split: str
    kid_subset_size: int
    kid_n_subsets: int
    nn_embedding_space: str
    precision_recall_k: int
    memorization_holdout_frac: float


@dataclass(frozen=True)
class StatsConfig:
    """The statistical protocol, declared before the results are looked at."""

    primary_metric: str
    primary_comparison: tuple[str, str]
    primary_backbones: tuple[str, ...]
    alpha: float
    bootstrap_n: int
    bootstrap_seed: int


@dataclass(frozen=True)
class FiguresConfig:
    """Figure rendering contract for the manuscript."""

    figure_language: str
    formats: tuple[str, ...]
    png_dpi: int
    single_col_in: float
    double_col_in: float
    min_font_pt: int


@dataclass(frozen=True)
class ExecutionConfig:
    """Global seeding and device."""

    torch_seed: int
    cudnn_deterministic: bool
    device: str


@dataclass(frozen=True)
class SmokeTestConfig:
    """Reduced settings used to rehearse the whole pipeline in minutes.

    Only GPU cost shrinks: epochs, DDIM steps, evaluation sample sizes and the
    number of seeds. The real dataset sizes and `splits.json` are untouched, so
    a rehearsal exercises the same code paths as the full study.
    """

    enabled: bool
    generator_epochs: int
    generator_timesteps: int
    ddim_steps: int
    classifier_baseline_epochs: int
    seeds: tuple[int, ...]
    archs: tuple[str, ...]
    eval_samples_per_class: int
    kid_subset_size: int
    kid_n_subsets: int
    precision_recall_k: int
    bootstrap_n: int


# --------------------------------------------------------------------------- #
# Root
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Config:
    """The whole configuration tree, plus where it was loaded from."""

    project: ProjectConfig
    data: DataConfig
    generator: GeneratorConfig
    sampling: SamplingConfig
    conditions: ConditionsConfig
    classifier: ClassifierConfig
    quantity_sweep: QuantitySweepConfig
    generator_eval: GeneratorEvalConfig
    stats: StatsConfig
    figures: FiguresConfig
    execution: ExecutionConfig
    smoke_test: SmokeTestConfig
    config_path: Path
    project_root: Path

    @property
    def is_smoke_test(self) -> bool:
        return self.smoke_test.enabled

    def with_device(self, device: str) -> "Config":
        """Return a copy pinned to `device`. Used by the CPU-only tests."""
        return replace(self, execution=replace(self.execution, device=device))


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

class SmokeTestProfile:
    """Folds the smoke-test overrides into the raw mapping before it is typed.

    Doing it here, once, keeps every other class free of "am I rehearsing?"
    branches -- they simply receive smaller numbers.
    """

    def __init__(self, raw_smoke: Mapping[str, Any]):
        self._smoke = dict(raw_smoke or {})

    @property
    def enabled(self) -> bool:
        return bool(self._smoke.get("enabled", False))

    def apply(self, raw: dict) -> dict:
        if not self.enabled:
            return raw
        s = self._smoke
        first_arch = s["archs"][0]
        raw["generator"]["epochs"] = s["generator_epochs"]
        raw["generator"]["timesteps"] = s["generator_timesteps"]
        raw["sampling"]["ddim_steps"] = s["ddim_steps"]
        raw["classifier"]["baseline_epochs"] = s["classifier_baseline_epochs"]
        raw["classifier"]["seeds"] = s["seeds"]
        raw["classifier"]["archs"] = s["archs"]
        raw["quantity_sweep"]["seeds"] = s["seeds"]
        raw["quantity_sweep"]["arch"] = first_arch
        raw["conditions"]["reduced_grid_backbones"] = [first_arch]
        raw["stats"]["primary_backbones"] = [first_arch]
        raw["stats"]["bootstrap_n"] = s["bootstrap_n"]
        raw["generator_eval"]["eval_samples_per_class"] = s["eval_samples_per_class"]
        raw["generator_eval"]["kid_subset_size"] = s["kid_subset_size"]
        raw["generator_eval"]["kid_n_subsets"] = s["kid_n_subsets"]
        raw["generator_eval"]["precision_recall_k"] = s["precision_recall_k"]
        return raw


class ConfigLoader:
    """Reads `config.yaml` and builds the typed tree.

    Resolution order for the file: an explicit path, then `$BUSBRA_CONFIG_PATH`,
    then `config.yaml` next to the package's parent directory (the project root).
    """

    DEFAULT_FILENAME = "config.yaml"

    def __init__(self, path: str | os.PathLike | None = None, *, resolve_device: bool = True):
        self._explicit_path = Path(path) if path is not None else None
        self._resolve_device = resolve_device

    def resolve_path(self) -> Path:
        if self._explicit_path is not None:
            return self._explicit_path
        env_path = os.environ.get(ENV_CONFIG_PATH)
        if env_path:
            return Path(env_path)
        return Path(__file__).resolve().parent.parent / self.DEFAULT_FILENAME

    def load(self) -> Config:
        path = self.resolve_path()
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with open(path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)

        smoke = SmokeTestProfile(raw.get("smoke_test", {}))
        raw = smoke.apply(raw)

        device = raw["execution"]["device"]
        if self._resolve_device:
            device = self._available_device(device)

        return Config(
            project=ProjectConfig(**raw["project"]),
            data=self._data(raw["data"]),
            generator=self._generator(raw["generator"]),
            sampling=self._sampling(raw["sampling"]),
            conditions=self._conditions(raw["conditions"]),
            classifier=self._classifier(raw["classifier"]),
            quantity_sweep=self._quantity_sweep(raw["quantity_sweep"]),
            generator_eval=GeneratorEvalConfig(**raw["generator_eval"]),
            stats=self._stats(raw["stats"]),
            figures=self._figures(raw["figures"]),
            execution=ExecutionConfig(
                torch_seed=raw["execution"]["torch_seed"],
                cudnn_deterministic=raw["execution"]["cudnn_deterministic"],
                device=device,
            ),
            smoke_test=self._smoke(raw.get("smoke_test", {})),
            config_path=path.resolve(),
            project_root=path.resolve().parent,
        )

    # ----------------------------------------------------------- section builders

    @staticmethod
    def _data(raw: Mapping[str, Any]) -> DataConfig:
        """Built field by field rather than by splatting, so a configuration
        written before `expected_test_composition` existed still loads."""
        return DataConfig(
            data_root=raw["data_root"],
            images_dir=raw["images_dir"],
            masks_dir=raw["masks_dir"],
            meta_csv=raw["meta_csv"],
            fold_csv=raw["fold_csv"],
            test_fold=raw["test_fold"],
            id_col=raw["id_col"],
            label_col=raw["label_col"],
            patient_col=raw["patient_col"],
            val_frac=float(raw["val_frac"]),
            split_seed=raw["split_seed"],
            img_size=raw["img_size"],
            expected_test_composition=raw.get("expected_test_composition"),
        )

    @staticmethod
    def _generator(raw: Mapping[str, Any]) -> GeneratorConfig:
        variants = tuple(
            GeneratorVariant(name=name, condition_mode=ConditionMode(spec["condition_mode"]))
            for name, spec in raw["variants"].items()
        )
        return GeneratorConfig(
            variants=variants,
            in_channels=raw["in_channels"],
            base_channels=raw["base_channels"],
            channel_mults=tuple(raw["channel_mults"]),
            timesteps=raw["timesteps"],
            cfg_dropout=raw["cfg_dropout"],
            epochs=raw["epochs"],
            batch_size=raw["batch_size"],
            lr=float(raw["lr"]),
            ema_decay=raw["ema_decay"],
            num_workers=raw["num_workers"],
        )

    @staticmethod
    def _sampling(raw: Mapping[str, Any]) -> SamplingConfig:
        aug = raw["mask_augmentation"]
        return SamplingConfig(
            guidance_scale=float(raw["guidance_scale"]),
            ddim_steps=raw["ddim_steps"],
            synth_boost=float(raw["synth_boost"]),
            mask_source_split=raw["mask_source_split"],
            mask_augmentation=MaskAugmentationConfig(
                enabled_variants=tuple(aug["enabled_variants"]),
                elastic_alpha=float(aug["elastic_alpha"]),
                elastic_sigma=float(aug["elastic_sigma"]),
                rotation_deg=float(aug["rotation_deg"]),
                scale_range=tuple(aug["scale_range"]),
            ),
        )

    @staticmethod
    def _conditions(raw: Mapping[str, Any]) -> ConditionsConfig:
        return ConditionsConfig(
            order=tuple(raw["order"]),
            full_grid_conditions=tuple(raw["full_grid_conditions"]),
            reduced_grid_conditions=tuple(raw["reduced_grid_conditions"]),
            reduced_grid_backbones=tuple(raw["reduced_grid_backbones"]),
            generator_for_conditions=raw["generator_for_conditions"],
        )

    @staticmethod
    def _classifier(raw: Mapping[str, Any]) -> ClassifierConfig:
        return ClassifierConfig(
            archs=tuple(raw["archs"]),
            img_size=raw["img_size"],
            pretrained=raw["pretrained"],
            batch_size=raw["batch_size"],
            lr=float(raw["lr"]),
            seeds=tuple(raw["seeds"]),
            step_control_mode=raw["step_control_mode"],
            baseline_epochs=raw["baseline_epochs"],
            early_stopping_patience=raw["early_stopping_patience"],
            val_eval_every_steps=raw["val_eval_every_steps"],
        )

    @staticmethod
    def _quantity_sweep(raw: Mapping[str, Any]) -> QuantitySweepConfig:
        return QuantitySweepConfig(
            fractions=tuple(float(f) for f in raw["fractions"]),
            arch=raw["arch"],
            seeds=tuple(raw["seeds"]),
        )

    @staticmethod
    def _stats(raw: Mapping[str, Any]) -> StatsConfig:
        comparison = tuple(raw["primary_comparison"])
        return StatsConfig(
            primary_metric=raw["primary_metric"],
            primary_comparison=(comparison[0], comparison[1]),
            primary_backbones=tuple(raw["primary_backbones"]),
            alpha=float(raw["alpha"]),
            bootstrap_n=raw["bootstrap_n"],
            bootstrap_seed=raw["bootstrap_seed"],
        )

    @staticmethod
    def _figures(raw: Mapping[str, Any]) -> FiguresConfig:
        return FiguresConfig(
            figure_language=raw["figure_language"],
            formats=tuple(raw["formats"]),
            png_dpi=raw["png_dpi"],
            single_col_in=float(raw["single_col_in"]),
            double_col_in=float(raw["double_col_in"]),
            min_font_pt=raw["min_font_pt"],
        )

    @staticmethod
    def _smoke(raw: Mapping[str, Any]) -> SmokeTestConfig:
        return SmokeTestConfig(
            enabled=bool(raw.get("enabled", False)),
            generator_epochs=raw.get("generator_epochs", 0),
            generator_timesteps=raw.get("generator_timesteps", 0),
            ddim_steps=raw.get("ddim_steps", 0),
            classifier_baseline_epochs=raw.get("classifier_baseline_epochs", 0),
            seeds=tuple(raw.get("seeds", ())),
            archs=tuple(raw.get("archs", ())),
            eval_samples_per_class=raw.get("eval_samples_per_class", 0),
            kid_subset_size=raw.get("kid_subset_size", 0),
            kid_n_subsets=raw.get("kid_n_subsets", 0),
            precision_recall_k=raw.get("precision_recall_k", 0),
            bootstrap_n=raw.get("bootstrap_n", 0),
        )

    @staticmethod
    def _available_device(requested: str) -> str:
        """Degrade `cuda` to `cpu` when no GPU is visible, so one config file
        runs anywhere. Torch is imported lazily to keep config loading (and the
        tests that only touch configuration) independent of it."""
        if requested != "cuda":
            return requested
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Convenience wrapper around `ConfigLoader` for notebooks and scripts."""
    return ConfigLoader(path).load()
