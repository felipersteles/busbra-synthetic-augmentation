"""Exponential moving average of the generator weights.

Every synthetic image in this study is sampled from the EMA weights, never from
the live ones. On a dataset this size the raw training trajectory is noisy
enough that consecutive checkpoints produce visibly different sample quality,
which would make "the generator" an ambiguous object to evaluate.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ExponentialMovingAverage:
    """Shadow copy of a module's state, updated after every optimiser step.

    Integer buffers (batch-norm counters and similar) are copied rather than
    averaged: averaging them would produce a value the module never held and,
    for integer dtypes, would fail outright.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9995):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for key, value in model.state_dict().items():
            if value.dtype.is_floating_point:
                self.shadow[key].mul_(self.decay).add_(value.detach(), alpha=1 - self.decay)
            else:
                self.shadow[key] = value.detach().clone()

    def copy_to(self, model: nn.Module) -> nn.Module:
        model.load_state_dict(self.shadow, strict=True)
        return model
