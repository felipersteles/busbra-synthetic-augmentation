"""The denoising UNet, in its three conditioning variants.

One architecture serves all three variants of Section 3.1; what changes is how
the conditioning reaches it:

* the **class label** is embedded and added to the timestep embedding, which is
  what makes classifier-free guidance possible -- a reserved null class stands
  in for "unconditional" during both training dropout and sampling;
* the **mask** is concatenated as a second input channel, so spatial
  conditioning enters where spatial information belongs rather than being
  squeezed through a global embedding.

The unconditional variant shares the class-embedding machinery but forces every
label to the null class, so the three variants differ in conditioning alone and
not in parameter count or capacity.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..enums import ConditionMode


class SinusoidalTimestepEmbedding(nn.Module):
    """Transformer-style sinusoidal embedding of the diffusion timestep."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=timesteps.device) / half)
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return F.pad(embedding, (0, 1)) if self.dim % 2 else embedding


class ResBlock(nn.Module):
    """Pre-activation residual block with the conditioning embedding injected
    between the two convolutions."""

    def __init__(self, channels_in: int, channels_out: int, embedding_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels_in)
        self.conv1 = nn.Conv2d(channels_in, channels_out, 3, padding=1)
        self.embedding = nn.Linear(embedding_dim, channels_out)
        self.norm2 = nn.GroupNorm(8, channels_out)
        self.conv2 = nn.Conv2d(channels_out, channels_out, 3, padding=1)
        self.skip = (nn.Conv2d(channels_in, channels_out, 1)
                     if channels_in != channels_out else nn.Identity())

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.embedding(embedding)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Noise-prediction network for the conditional DDPM.

    Predicts the noise added at timestep `t`, optionally conditioned on a class
    label and a binary lesion mask.
    """

    def __init__(self, condition_mode: ConditionMode = ConditionMode.CLASS_MASK,
                 in_channels: int = 1, base_channels: int = 64,
                 channel_mults: tuple[int, ...] = (1, 2, 2, 4),
                 num_classes: int = 2, embedding_dim: int = 256):
        super().__init__()
        self.condition_mode = ConditionMode(condition_mode)
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.null_class = num_classes
        """Reserved label meaning "unconditional", used by classifier-free
        guidance during both training dropout and sampling."""

        self.timestep_embedding = SinusoidalTimestepEmbedding(embedding_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim), nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.class_embedding = nn.Embedding(num_classes + 1, embedding_dim)

        mask_channels = 1 if self.condition_mode.uses_mask else 0
        channels = [base_channels * m for m in channel_mults]

        self.stem = nn.Conv2d(in_channels + mask_channels, base_channels, 3, padding=1)

        self.down_blocks, self.down_samplers = nn.ModuleList(), nn.ModuleList()
        current = base_channels
        for channel in channels:
            self.down_blocks.append(ResBlock(current, channel, embedding_dim))
            self.down_samplers.append(nn.Conv2d(channel, channel, 3, stride=2, padding=1))
            current = channel

        self.middle = ResBlock(current, current, embedding_dim)

        self.up_blocks, self.up_samplers = nn.ModuleList(), nn.ModuleList()
        for channel in reversed(channels):
            self.up_samplers.append(nn.ConvTranspose2d(current, channel, 4, stride=2, padding=1))
            self.up_blocks.append(ResBlock(channel + channel, channel, embedding_dim))
            current = channel

        self.out_norm = nn.GroupNorm(8, current)
        self.out_conv = nn.Conv2d(current, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, labels: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.condition_mode.uses_mask:
            if mask is None:
                raise ValueError("condition_mode='class_mask' requires a mask tensor.")
            inputs = torch.cat([x, mask], dim=1)
        else:
            inputs = x

        if self.condition_mode is ConditionMode.NONE:
            labels = torch.full_like(labels, self.null_class)

        embedding = self.time_mlp(self.timestep_embedding(timesteps)) + self.class_embedding(labels)

        h = self.stem(inputs)
        skips = [h]
        for block, downsample in zip(self.down_blocks, self.down_samplers):
            h = block(h, embedding)
            skips.append(h)
            h = downsample(h)

        h = self.middle(h, embedding)

        for block, upsample in zip(self.up_blocks, self.up_samplers):
            h = upsample(h)
            h = block(torch.cat([h, skips.pop()], dim=1), embedding)

        return self.out_conv(F.silu(self.out_norm(h)))


class UNetFactory:
    """Builds a UNet from configuration, so the shape of the network is stated
    in `config.yaml` and nowhere else."""

    def __init__(self, config):
        self.config = config

    def build(self, condition_mode: ConditionMode | str) -> UNet:
        generator = self.config.generator
        return UNet(
            condition_mode=ConditionMode(condition_mode),
            in_channels=generator.in_channels,
            base_channels=generator.base_channels,
            channel_mults=tuple(generator.channel_mults),
            num_classes=2,
        )

    def build_on_device(self, condition_mode: ConditionMode | str) -> UNet:
        return self.build(condition_mode).to(self.config.execution.device)
