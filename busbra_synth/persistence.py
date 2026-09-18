"""Persisting runs, and the resume behaviour that depends on it.

Each run writes two files: per-image test predictions as Parquet, and a metadata
JSON holding the configuration, the metrics and the environment that produced
them. A consolidated `index.csv` is appended for convenience, but it is a
derived view -- the per-run files are the record.

Storing predictions rather than only summary metrics is what makes the
statistical protocol possible after the fact: paired tests, patient-level
bootstrap and error analysis all re-read these files, and none of them requires
retraining.

Resume is deliberately file-based: a run whose two files both exist is skipped.
A study of 310 runs across many sessions will be interrupted, and rerunning what
is already on disk wastes GPU time and, worse, appends duplicate index rows.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .environment import EnvironmentSnapshot
from .training.trainer import TrainingOutcome


@dataclass(frozen=True)
class RunId:
    """The identity of one (condition, backbone, seed) run.

    The string form is the filename stem under `results/`. It is append-only
    history: renaming the scheme would orphan every run already persisted, which
    is why condition names stay exactly as `config.yaml` declares them.
    """

    condition: str
    arch: str
    seed: int
    extra: str = ""

    def __str__(self) -> str:
        stem = f"{self.condition}__{self.arch}__seed{self.seed}"
        return f"{stem}__{self.extra}" if self.extra else stem

    @classmethod
    def sweep(cls, arch: str, seed: int, fraction: float) -> "RunId":
        """Sweep points share one condition name and are separated by fraction."""
        return cls("quantity_sweep", arch, seed, extra=f"qty{fraction:.2f}")


class ResultStore:
    """Reads and writes the `results/` tree."""

    INDEX_COLUMNS = (
        "run_id", "condition", "arch", "seed", "n_total_train", "total_steps",
        "best_step", "train_time_s", "recall_mal", "prec_mal", "f1_mal", "auc",
        "acc", "specificity", "n_test", "fraction", "timestamp",
    )

    def __init__(self, config, paths):
        self.config = config
        self.paths = paths

    # ------------------------------------------------------------------ paths

    def predictions_path(self, run_id: RunId) -> Path:
        return self.paths.predictions_dir / f"{run_id}.parquet"

    def metadata_path(self, run_id: RunId) -> Path:
        return self.paths.metadata_dir / f"{run_id}.json"

    def exists(self, run_id: RunId) -> bool:
        """A run counts as done only when *both* files are present; a crash
        between the two writes must not be mistaken for a finished run."""
        return self.predictions_path(run_id).exists() and self.metadata_path(run_id).exists()

    # ----------------------------------------------------------------- writing

    def save(self, run_id: RunId, outcome: TrainingOutcome, condition_metadata: dict,
             extra_fields: dict | None = None) -> RunId:
        self._save_predictions(run_id, outcome)
        metadata = self._build_metadata(run_id, outcome, condition_metadata, extra_fields)
        self._save_metadata(run_id, metadata)
        self._append_index(metadata)
        return run_id

    def _save_predictions(self, run_id: RunId, outcome: TrainingOutcome) -> Path:
        predictions = outcome.test_predictions
        frame = pd.DataFrame({
            "y_true": predictions.y_true,
            "y_pred": predictions.y_pred,
            "y_prob": predictions.y_prob,
            "image_id": predictions.image_id,
            "patient": predictions.patient,
        })
        path = self.predictions_path(run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        return path

    def _build_metadata(self, run_id: RunId, outcome: TrainingOutcome,
                        condition_metadata: dict, extra_fields: dict | None) -> dict:
        classifier = self.config.classifier
        metadata = {
            "run_id": str(run_id),
            "condition": run_id.condition,
            "arch": run_id.arch,
            "seed": run_id.seed,
            "n_total_train": condition_metadata.get("n_total"),
            "n_per_class_train": condition_metadata.get("n_per_class"),
            "total_steps": outcome.total_steps,
            "best_step": outcome.best_step,
            "best_val_f1_mal": outcome.best_val_f1_mal,
            "train_time_s": outcome.train_time_s,
            "test_metrics": outcome.test_metrics.to_dict(),
            "val_metrics": outcome.val_metrics.to_dict(),
            "hyperparameters": {
                "batch_size": classifier.batch_size,
                "lr": classifier.lr,
                "pretrained": classifier.pretrained,
                "img_size": classifier.img_size,
                "baseline_epochs": classifier.baseline_epochs,
                "step_control_mode": classifier.step_control_mode,
            },
            # Captured per run, not only globally: a single run stays traceable
            # even if a later session overwrites results/environment.json.
            "environment": EnvironmentSnapshot.capture().to_dict(),
            "timestamp": time.time(),
        }
        if extra_fields:
            metadata.update(extra_fields)
        return metadata

    def _save_metadata(self, run_id: RunId, metadata: dict) -> Path:
        path = self.metadata_path(run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, ensure_ascii=False, default=str)
        return path

    def _append_index(self, metadata: dict) -> None:
        test_metrics = metadata["test_metrics"]
        row = {
            "run_id": metadata["run_id"],
            "condition": metadata["condition"],
            "arch": metadata["arch"],
            "seed": metadata["seed"],
            "n_total_train": metadata["n_total_train"],
            "total_steps": metadata["total_steps"],
            "best_step": metadata["best_step"],
            "train_time_s": metadata["train_time_s"],
            "recall_mal": test_metrics["recall_mal"],
            "prec_mal": test_metrics["prec_mal"],
            "f1_mal": test_metrics["f1_mal"],
            "auc": test_metrics["auc"],
            "acc": test_metrics["acc"],
            "specificity": test_metrics["specificity"],
            "n_test": test_metrics["n"],
            "fraction": metadata.get("fraction"),
            "timestamp": metadata["timestamp"],
        }
        path = self.paths.index_csv
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame([row], columns=list(self.INDEX_COLUMNS))
        header = not path.exists()
        frame.to_csv(path, mode="a" if not header else "w", header=header, index=False)

    # ----------------------------------------------------------------- reading

    def load_index(self) -> pd.DataFrame:
        if not self.paths.index_csv.exists():
            return pd.DataFrame(columns=list(self.INDEX_COLUMNS))
        return pd.read_csv(self.paths.index_csv)

    def load_predictions(self, run_id: RunId | str) -> pd.DataFrame:
        path = self.paths.predictions_dir / f"{run_id}.parquet"
        return pd.read_parquet(path)

    def load_metadata(self, run_id: RunId | str) -> dict:
        path = self.paths.metadata_dir / f"{run_id}.json"
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
