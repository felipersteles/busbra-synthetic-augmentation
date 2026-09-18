"""Training and evaluating one classifier, identically for every condition.

Three things are held fixed here, and holding them fixed is what makes the
conditions comparable:

* the **step budget**, so no condition trains longer for having more images;
* the **checkpoint selection rule** -- best malignant F1 on the *real*
  validation split -- so no condition is allowed to select on data the others
  did not have. Synthetic images never appear in validation;
* the **seed**, which drives weight initialisation, data order and augmentation
  together, so a paired comparison across conditions at the same seed is a
  genuine pairing.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from ..data.datasets import BUSDataset
from ..environment import SeedController
from .backbones import BackboneFactory, GrayscaleToRgb
from .budget import StepBudget
from .metrics import BinaryClassificationMetrics, Predictions


@dataclass
class TrainingOutcome:
    """Everything one run produced, ready to be persisted."""

    arch: str
    seed: int
    total_steps: int
    best_step: int
    best_val_f1_mal: float
    train_time_s: float
    test_metrics: BinaryClassificationMetrics
    val_metrics: BinaryClassificationMetrics
    test_predictions: Predictions


class ClassifierEvaluator:
    """Runs a model over a loader and collects per-image predictions."""

    def __init__(self, device: str):
        self.device = device
        self.to_rgb = GrayscaleToRgb()

    @torch.no_grad()
    def predict(self, net: nn.Module, loader: DataLoader) -> Predictions:
        net.eval()
        y_true, y_pred, y_prob, image_ids, patients = [], [], [], [], []
        for images, labels, batch_ids, batch_patients in loader:
            logits = net(self.to_rgb(images).to(self.device))
            y_prob.extend(logits.softmax(1)[:, 1].cpu().numpy())
            y_pred.extend(logits.argmax(1).cpu().numpy())
            y_true.extend(labels.numpy())
            image_ids.extend(batch_ids)
            patients.extend(batch_patients)
        return Predictions(
            y_true=np.array(y_true), y_pred=np.array(y_pred), y_prob=np.array(y_prob),
            image_id=np.array(image_ids), patient=np.array(patients),
        )

    def evaluate(self, net: nn.Module, loader: DataLoader) -> tuple[BinaryClassificationMetrics, Predictions]:
        predictions = self.predict(net, loader)
        return BinaryClassificationMetrics.from_predictions(predictions), predictions


class ClassifierTrainer:
    """Trains one (condition dataset, backbone, seed) to the shared step budget."""

    def __init__(self, config, dataset_paths):
        self.config = config
        self.dataset_paths = dataset_paths
        self.device = config.execution.device
        self.backbones = BackboneFactory(config)
        self.evaluator = ClassifierEvaluator(self.device)
        self.seeds = SeedController.from_config(config)
        self.to_rgb = GrayscaleToRgb()

    def train(self, train_dataset: Dataset, val_frame: pd.DataFrame, test_frame: pd.DataFrame,
              arch: str, seed: int, budget: StepBudget) -> TrainingOutcome:
        self._guard_dataset_size(train_dataset)
        self.seeds.seed_everything(seed)

        train_loader = self._train_loader(train_dataset, seed)
        val_loader = self._eval_loader(val_frame)
        test_loader = self._eval_loader(test_frame)

        net = self.backbones.build(arch)
        criterion = nn.CrossEntropyLoss()
        optimiser = torch.optim.Adam(net.parameters(), lr=self.config.classifier.lr)

        best = _BestCheckpoint(patience=self.config.classifier.early_stopping_patience)
        started = time.time()

        step = 0
        batches = iter(train_loader)
        progress = tqdm(total=budget.total_steps, desc=f"[classifier:{arch}] seed={seed}",
                        unit="step", mininterval=2.0, leave=False)
        while step < budget.total_steps:
            net.train()
            try:
                images, labels, _ids, _patients = next(batches)
            except StopIteration:
                # The budget is counted in steps, not epochs, so the loader is
                # simply restarted whenever it is exhausted.
                batches = iter(train_loader)
                images, labels, _ids, _patients = next(batches)

            optimiser.zero_grad()
            loss = criterion(net(self.to_rgb(images).to(self.device)), labels.to(self.device))
            loss.backward()
            optimiser.step()
            step += 1
            progress.update(1)

            if step % budget.val_eval_every == 0 or step == budget.total_steps:
                val_metrics, _ = self.evaluator.evaluate(net, val_loader)
                if not best.consider(net, val_metrics.f1_mal, step):
                    break
                progress.set_postfix(best_val_f1=f"{best.score:.3f}")

        progress.close()
        best.restore(net)
        train_time_s = time.time() - started

        test_metrics, test_predictions = self.evaluator.evaluate(net, test_loader)
        val_metrics, _ = self.evaluator.evaluate(net, val_loader)

        return TrainingOutcome(
            arch=arch, seed=seed, total_steps=budget.total_steps,
            best_step=best.step, best_val_f1_mal=best.score, train_time_s=train_time_s,
            test_metrics=test_metrics, val_metrics=val_metrics,
            test_predictions=test_predictions,
        )

    # ---------------------------------------------------------------- loaders

    def _train_loader(self, dataset: Dataset, seed: int) -> DataLoader:
        """Shuffling is driven by a seeded generator so that two conditions run
        at the same seed see their data in a comparable order."""
        generator = torch.Generator()
        generator.manual_seed(seed)
        return DataLoader(
            dataset, batch_size=self.config.classifier.batch_size, shuffle=True,
            num_workers=0, pin_memory=True, generator=generator, drop_last=True,
        )

    def _eval_loader(self, frame: pd.DataFrame) -> DataLoader:
        dataset = BUSDataset(
            self.dataset_paths, frame, size=self.config.classifier.img_size,
            id_col=self.config.data.id_col, augment=False, return_mask=False,
        )
        return DataLoader(dataset, batch_size=self.config.classifier.batch_size,
                          shuffle=False, num_workers=0)

    def _guard_dataset_size(self, dataset: Dataset) -> None:
        """With `drop_last=True` a dataset smaller than one batch yields nothing,
        and the step loop would spin forever. Fail loudly instead of hanging."""
        batch_size = self.config.classifier.batch_size
        if len(dataset) < batch_size:
            raise ValueError(
                f"Training set has {len(dataset)} samples, fewer than batch_size={batch_size}. "
                f"With drop_last=True the loader would never yield a batch and the step loop "
                f"would not terminate."
            )


class _BestCheckpoint:
    """Keeps the best-scoring weights seen so far and counts patience.

    Selection is on malignant F1 over the real validation split, the same rule
    for every condition -- letting a condition select on its own synthetic data
    would be an advantage the baseline never had.
    """

    def __init__(self, patience: int):
        self.patience = patience
        self.remaining = patience
        self.score = -1.0
        self.step = 0
        self._state: dict | None = None

    def consider(self, net: nn.Module, score: float, step: int) -> bool:
        """Record `net` if it improved. Returns False when patience runs out."""
        if score > self.score:
            self.score = score
            self.step = step
            self._state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            self.remaining = self.patience
            return True
        self.remaining -= 1
        return self.remaining > 0

    def restore(self, net: nn.Module) -> nn.Module:
        if self._state is not None:
            net.load_state_dict(self._state)
        return net
