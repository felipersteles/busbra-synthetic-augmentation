"""Training the three DDPM variants, with checkpoint reuse.

A generator is the most expensive artifact in the study, so a checkpoint is
reused whenever it was produced under the same split and the same architecture,
and retrained otherwise. The compatibility check is explicit rather than
filename-based: a checkpoint carries the split identity it was trained under, so
changing `test_fold` or `split_seed` invalidates it automatically instead of
silently contaminating the next run.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..data.datasets import BUSDataset
from ..enums import ConditionMode
from ..environment import SeedController, Timer
from .ema import ExponentialMovingAverage
from .process import GaussianDiffusion
from .unet import UNet, UNetFactory


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict:
    """Read a generator checkpoint.

    `weights_only=True` because these files hold nothing but tensors and plain
    scalars. It refuses to unpickle arbitrary objects, and it is the default
    torch is moving towards -- opting in now keeps the repository working
    unchanged when that switch lands.
    """
    return torch.load(path, map_location=map_location, weights_only=True)


@dataclass(frozen=True)
class GeneratorCheckpoint:
    """A trained generator on disk, with the identity of what produced it."""

    path: Path
    variant_name: str
    condition_mode: ConditionMode

    def load_model(self, factory: UNetFactory, device: str) -> UNet:
        model = factory.build(self.condition_mode).to(device)
        model.load_state_dict(load_checkpoint(self.path, device)["model"])
        model.eval()
        return model

    def __str__(self) -> str:
        return f"{self.variant_name} ({self.condition_mode.value}) -> {self.path}"


class CheckpointCompatibility:
    """Decides whether an existing checkpoint may be reused.

    Kept as its own object because the rule is a scientific claim, not an
    implementation detail: a checkpoint is interchangeable with a freshly
    trained one only if the split, the image size and the conditioning mode all
    match.
    """

    FIELDS = ("test_fold", "split_seed", "img_size", "condition_mode")

    def __init__(self, config):
        self.config = config

    def expected(self, condition_mode: ConditionMode) -> dict:
        return {
            "test_fold": self.config.data.test_fold,
            "split_seed": self.config.data.split_seed,
            "img_size": self.config.data.img_size,
            "condition_mode": condition_mode.value,
        }

    def is_compatible(self, state: dict, condition_mode: ConditionMode) -> bool:
        expected = self.expected(condition_mode)
        return all(state.get(field) == expected[field] for field in self.FIELDS)


class GeneratorTrainer:
    """Trains one DDPM variant, or reuses its checkpoint.

    The three variants share every hyperparameter and differ only in how they
    are conditioned, which is what lets the conditioning ablation attribute a
    difference in sample quality to conditioning rather than to capacity or
    schedule.
    """

    def __init__(self, config, paths, dataset_paths):
        self.config = config
        self.paths = paths
        self.dataset_paths = dataset_paths
        self.factory = UNetFactory(config)
        self.compatibility = CheckpointCompatibility(config)
        self.seeds = SeedController.from_config(config)

    def train_or_load(self, variant_name: str, train_frame: pd.DataFrame) -> GeneratorCheckpoint:
        variant = self.config.generator.variant(variant_name)
        checkpoint_path = self.paths.generator_checkpoint(variant_name)

        if checkpoint_path.exists():
            state = load_checkpoint(checkpoint_path)
            if self.compatibility.is_compatible(state, variant.condition_mode):
                tqdm.write(f"[generator:{variant_name}] reusing checkpoint {checkpoint_path}")
                return GeneratorCheckpoint(checkpoint_path, variant_name, variant.condition_mode)
            tqdm.write(f"[generator:{variant_name}] checkpoint does not match the current "
                       f"split/config -- retraining")

        return self._train(variant_name, variant.condition_mode, train_frame, checkpoint_path)

    def _train(self, variant_name: str, condition_mode: ConditionMode,
               train_frame: pd.DataFrame, checkpoint_path: Path) -> GeneratorCheckpoint:
        cfg = self.config
        device = cfg.execution.device
        self.seeds.seed_everything(cfg.execution.torch_seed)

        loader = self._build_loader(train_frame)
        model = self.factory.build_on_device(condition_mode)
        diffusion = GaussianDiffusion.from_config(cfg)
        ema = ExponentialMovingAverage(model, cfg.generator.ema_decay)
        optimiser = torch.optim.AdamW(model.parameters(), lr=cfg.generator.lr)

        with Timer() as timer:
            progress = tqdm(range(cfg.generator.epochs), desc=f"[generator:{variant_name}]",
                            unit="epoch", mininterval=1.0, leave=True)
            for _epoch in progress:
                model.train()
                epoch_loss, n_batches = 0.0, 0
                for images, masks, labels, _image_id, _patient in loader:
                    images, labels = images.to(device), labels.to(device)
                    mask_input = masks.to(device) if condition_mode.uses_mask else None

                    loss = diffusion.training_loss(model, images, labels, mask=mask_input,
                                                   cfg_dropout=cfg.generator.cfg_dropout)
                    optimiser.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimiser.step()
                    ema.update(model)

                    epoch_loss += loss.item()
                    n_batches += 1
                progress.set_postfix(loss=f"{epoch_loss / max(n_batches, 1):.4f}")

        self._save_checkpoint(checkpoint_path, condition_mode, ema)
        self._save_metadata(variant_name, condition_mode, checkpoint_path, len(train_frame), timer)
        tqdm.write(f"[generator:{variant_name}] saved {checkpoint_path} ({timer.elapsed_h:.2f} h)")
        return GeneratorCheckpoint(checkpoint_path, variant_name, condition_mode)

    def _build_loader(self, train_frame: pd.DataFrame) -> DataLoader:
        cfg = self.config
        dataset = BUSDataset(
            self.dataset_paths, train_frame, size=cfg.data.img_size,
            id_col=cfg.data.id_col, augment=True, return_mask=True,
        )
        return DataLoader(
            dataset, batch_size=cfg.generator.batch_size, shuffle=True,
            num_workers=cfg.generator.num_workers, drop_last=True, pin_memory=True,
        )

    def _save_checkpoint(self, path: Path, condition_mode: ConditionMode,
                         ema: ExponentialMovingAverage) -> None:
        ema_model = self.factory.build_on_device(condition_mode)
        ema.copy_to(ema_model)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {"model": ema_model.state_dict(), "epochs": self.config.generator.epochs}
        state.update(self.compatibility.expected(condition_mode))
        torch.save(state, path)

    def _save_metadata(self, variant_name: str, condition_mode: ConditionMode,
                       checkpoint_path: Path, n_train_images: int, timer: Timer) -> None:
        cfg = self.config
        metadata_path = self.paths.generator_train_metadata(variant_name)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump({
                "variant": variant_name,
                "condition_mode": condition_mode.value,
                "epochs": cfg.generator.epochs,
                "batch_size": cfg.generator.batch_size,
                "lr": cfg.generator.lr,
                "n_train_images": n_train_images,
                "training_time_s": timer.elapsed_s,
                "checkpoint": str(checkpoint_path),
            }, handle, indent=2, ensure_ascii=False)
