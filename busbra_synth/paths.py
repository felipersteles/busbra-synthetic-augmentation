"""Filesystem layout, resolved once and passed around as objects.

Two separate concerns live here. `ProjectPaths` owns everything the pipeline
*writes* and is anchored at the directory holding `config.yaml`, so a fresh
clone works with no absolute path anywhere in the code. `DatasetPaths` owns
everything the pipeline *reads* from the BUS-BRA distribution, which lives
outside the repository and is pointed at by `config.yaml: data.data_root`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Output tree, anchored at the project root."""

    root: Path
    data_dir: Path
    results_dir: Path
    reports_dir: Path
    output_dir: Path
    docs_dir: Path
    runs_dir: Path

    @classmethod
    def from_config(cls, project_root: Path, project_cfg) -> "ProjectPaths":
        root = Path(project_root)
        return cls(
            root=root,
            data_dir=root / project_cfg.data_dir,
            results_dir=root / project_cfg.results_dir,
            reports_dir=root / project_cfg.reports_dir,
            output_dir=root / project_cfg.output_dir,
            docs_dir=root / project_cfg.docs_dir,
            runs_dir=root / project_cfg.runs_dir,
        )

    # ---------------------------------------------------------------- results

    @property
    def predictions_dir(self) -> Path:
        return self.results_dir / "predictions"

    @property
    def metadata_dir(self) -> Path:
        return self.results_dir / "metadata"

    @property
    def generator_results_dir(self) -> Path:
        return self.results_dir / "generator"

    @property
    def index_csv(self) -> Path:
        return self.results_dir / "index.csv"

    @property
    def environment_json(self) -> Path:
        return self.results_dir / "environment.json"

    @property
    def splits_json(self) -> Path:
        return self.data_dir / "splits.json"

    @property
    def consistency_report(self) -> Path:
        return self.reports_dir / "consistency_report.md"

    # ------------------------------ generator checkpoints and synthetic pools

    def generator_checkpoint(self, variant_name: str) -> Path:
        return self.runs_dir / f"{variant_name}_ema.pt"

    def generator_train_metadata(self, variant_name: str) -> Path:
        return self.generator_results_dir / f"{variant_name}_train_metadata.json"

    def generator_eval_json(self, tag: str) -> Path:
        return self.generator_results_dir / f"{tag}_eval.json"

    def pool_dir(self, tag: str) -> Path:
        return self.runs_dir / "synth_pool" / tag

    def pool_manifest(self, tag: str) -> Path:
        return self.generator_results_dir / f"pool_manifest_{tag}.json"

    def eval_samples_dir(self, variant_name: str) -> Path:
        return self.runs_dir / "eval_samples" / variant_name

    def create(self) -> "ProjectPaths":
        """Create every directory the pipeline writes into. Idempotent."""
        for directory in (
            self.data_dir, self.results_dir, self.reports_dir, self.output_dir,
            self.docs_dir, self.runs_dir, self.predictions_dir, self.metadata_dir,
            self.generator_results_dir,
            self.output_dir / "figures", self.output_dir / "tables",
        ):
            directory.mkdir(parents=True, exist_ok=True)
        return self


@dataclass(frozen=True)
class DatasetPaths:
    """Read-only view over the BUS-BRA distribution on disk.

    Masks follow the dataset's own naming: image `bus_0123-l` pairs with
    `mask_0123-l.png`, so the `bus_` prefix is dropped rather than replaced.
    """

    data_root: Path
    images_dir: str
    masks_dir: str
    meta_csv: str
    fold_csv: str

    @classmethod
    def from_config(cls, data_cfg) -> "DatasetPaths":
        return cls(
            data_root=Path(data_cfg.data_root),
            images_dir=data_cfg.images_dir,
            masks_dir=data_cfg.masks_dir,
            meta_csv=data_cfg.meta_csv,
            fold_csv=data_cfg.fold_csv,
        )

    def image(self, image_id: str) -> Path:
        return self.data_root / self.images_dir / f"{image_id}.png"

    def mask(self, image_id: str) -> Path:
        stem = str(image_id).replace("bus_", "")
        return self.data_root / self.masks_dir / f"mask_{stem}.png"

    @property
    def metadata_csv(self) -> Path:
        return self.data_root / self.meta_csv

    @property
    def folds_csv(self) -> Path:
        return self.data_root / self.fold_csv

    def check_available(self) -> None:
        """Fail early, naming the missing path, rather than deep inside a
        DataLoader worker hours into a run."""
        missing = [
            p for p in (
                self.data_root, self.metadata_csv, self.folds_csv,
                self.data_root / self.images_dir, self.data_root / self.masks_dir,
            ) if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "BUS-BRA dataset not found. Point config.yaml: data.data_root at a local "
                "copy of the dataset. Missing: " + ", ".join(str(p) for p in missing)
            )
