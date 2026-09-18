"""The optimisation-step budget shared by every run in the study.

This is the design decision that keeps "more data" from being confounded with
"more training". Conditions differ in how many images they hold -- from 1278 to
over 2500 -- so training each for a fixed number of *epochs* would hand the
larger conditions more gradient steps and make any improvement uninterpretable.

Instead the budget is computed once, from the baseline condition, and every run
takes exactly that many steps: every condition, every backbone, every sweep
fraction. Larger conditions therefore make fewer passes over their data, which
is the correct trade for the comparison this study is making.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class StepBudget:
    """How long a run trains, and how often it is validated."""

    total_steps: int
    val_eval_every: int
    steps_per_epoch: int
    baseline_epochs: int
    n_real_train: int

    @classmethod
    def from_config(cls, config, n_real_train: int) -> "StepBudget":
        """Derive the budget from the `real` condition's size.

        `val_eval_every` defaults to one baseline-epoch-equivalent, so early
        stopping counts in comparable units across conditions even though a
        larger condition covers less of its data in that many steps.
        """
        classifier = config.classifier
        steps_per_epoch = max(1, math.ceil(n_real_train / classifier.batch_size))
        return cls(
            total_steps=classifier.baseline_epochs * steps_per_epoch,
            val_eval_every=classifier.val_eval_every_steps or steps_per_epoch,
            steps_per_epoch=steps_per_epoch,
            baseline_epochs=classifier.baseline_epochs,
            n_real_train=n_real_train,
        )

    @property
    def n_validations(self) -> int:
        return max(1, self.total_steps // self.val_eval_every)

    def __str__(self) -> str:
        return (f"{self.total_steps} steps ({self.baseline_epochs} baseline epochs x "
                f"{self.steps_per_epoch} steps), validating every {self.val_eval_every}")
