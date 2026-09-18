"""Classifier backbones, built the same way for every condition.

Four ImageNet-pretrained architectures, each with its classification head
replaced by a two-way linear layer. The study runs all four so that a result is
not an artifact of one architecture's inductive bias; nothing else about them
varies between conditions.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
from torchvision import models


class BackboneFactory:
    """Builds a two-class classifier from a torchvision backbone.

    Each entry knows how to swap that family's head: ResNet exposes `fc`,
    EfficientNet a `classifier` sequence, DenseNet a single `classifier` layer.
    Keeping the three in a registry rather than a conditional means adding a
    backbone is one line and one head-swap function.
    """

    def __init__(self, config):
        self.config = config
        self._builders: dict[str, Callable[[bool], nn.Module]] = {
            "resnet18": self._resnet18,
            "resnet50": self._resnet50,
            "efficientnet_b0": self._efficientnet_b0,
            "densenet121": self._densenet121,
        }

    @property
    def available(self) -> tuple[str, ...]:
        return tuple(self._builders)

    def build(self, arch: str) -> nn.Module:
        if arch not in self._builders:
            raise ValueError(f"Unknown backbone {arch!r}. Known: {', '.join(self.available)}")
        net = self._builders[arch](self.config.classifier.pretrained)
        return net.to(self.config.execution.device)

    # ------------------------------------------------------------- backbones

    @staticmethod
    def _weights(pretrained: bool):
        return "DEFAULT" if pretrained else None

    def _resnet18(self, pretrained: bool) -> nn.Module:
        net = models.resnet18(weights=self._weights(pretrained))
        net.fc = nn.Linear(net.fc.in_features, 2)
        return net

    def _resnet50(self, pretrained: bool) -> nn.Module:
        net = models.resnet50(weights=self._weights(pretrained))
        net.fc = nn.Linear(net.fc.in_features, 2)
        return net

    def _efficientnet_b0(self, pretrained: bool) -> nn.Module:
        net = models.efficientnet_b0(weights=self._weights(pretrained))
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 2)
        return net

    def _densenet121(self, pretrained: bool) -> nn.Module:
        net = models.densenet121(weights=self._weights(pretrained))
        net.classifier = nn.Linear(net.classifier.in_features, 2)
        return net


class GrayscaleToRgb:
    """Replicates the single ultrasound channel to three.

    The backbones are ImageNet-pretrained and expect three channels. Replication
    rather than a modified first convolution keeps the pretrained weights intact,
    which is the point of using them at this dataset size.
    """

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x.repeat(1, 3, 1, 1)
