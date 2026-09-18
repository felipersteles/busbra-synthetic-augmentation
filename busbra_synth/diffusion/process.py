"""The forward noising process, the training objective, and DDIM sampling.

Split into two collaborating objects: `GaussianDiffusion` owns the noise
schedule and the training loss, and `DDIMSampler` owns inference. They are
separate because they have different lifetimes -- the schedule is fixed when the
generator is trained, while sampling parameters (number of DDIM steps, guidance
strength) are chosen later, per pool.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .unet import UNet


class GaussianDiffusion:
    """Linear-beta DDPM: forward noising and the noise-prediction objective."""

    BETA_START = 1e-4
    BETA_END = 0.02

    def __init__(self, timesteps: int = 1000, device: str = "cpu"):
        self.timesteps = timesteps
        self.device = device
        self.betas = torch.linspace(self.BETA_START, self.BETA_END, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    @classmethod
    def from_config(cls, config) -> "GaussianDiffusion":
        return cls(config.generator.timesteps, device=config.execution.device)

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Sample `x_t` from `x_0` in closed form."""
        alpha = self.alphas_cumprod[t][:, None, None, None]
        return alpha.sqrt() * x_start + (1 - alpha).sqrt() * noise

    def training_loss(self, model: UNet, x_start: torch.Tensor, labels: torch.Tensor,
                      mask: torch.Tensor | None = None, cfg_dropout: float = 0.1) -> torch.Tensor:
        """Noise-prediction MSE at a uniformly drawn timestep.

        `cfg_dropout` replaces a fraction of the labels with the null class, so
        the same network learns both the conditional and the unconditional score
        and classifier-free guidance can interpolate between them at sampling
        time.
        """
        batch_size = x_start.size(0)
        t = torch.randint(0, self.timesteps, (batch_size,), device=x_start.device)
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)

        labels_in = labels.clone()
        dropped = torch.rand(batch_size, device=x_start.device) < cfg_dropout
        labels_in[dropped] = model.null_class

        predicted_noise = model(x_noisy, t, labels_in, mask=mask)
        return F.mse_loss(predicted_noise, noise)


class DDIMSampler:
    """Deterministic DDIM sampling with classifier-free guidance.

    Guidance extrapolates away from the unconditional prediction
    (`eps_u + s * (eps_c - eps_u)`), which sharpens adherence to the class and
    mask at some cost in diversity -- the trade-off the generator evaluation in
    Section 7 is there to quantify.
    """

    def __init__(self, diffusion: GaussianDiffusion, steps: int = 100, guidance_scale: float = 2.0):
        self.diffusion = diffusion
        self.steps = steps
        self.guidance_scale = guidance_scale

    @classmethod
    def from_config(cls, config, diffusion: GaussianDiffusion) -> "DDIMSampler":
        return cls(diffusion, steps=config.sampling.ddim_steps,
                   guidance_scale=config.sampling.guidance_scale)

    @property
    def uses_guidance(self) -> bool:
        return self.guidance_scale not in (None, 1.0)

    @torch.no_grad()
    def sample(self, model: UNet, n: int, image_size: int, labels: torch.Tensor,
               mask: torch.Tensor | None = None) -> torch.Tensor:
        """Generate `n` images. Returns a `(n, 1, H, W)` tensor in [-1, 1]."""
        model.eval()
        device = self.diffusion.device
        x = torch.randn(n, 1, image_size, image_size, device=device)
        schedule = torch.linspace(self.diffusion.timesteps - 1, 0, self.steps, device=device).long()

        labels = labels.to(device)
        null_labels = torch.full_like(labels, model.null_class)

        for i in range(self.steps):
            t = schedule[i].expand(n)
            noise_conditional = model(x, t, labels, mask=mask)
            if self.uses_guidance:
                noise_unconditional = model(x, t, null_labels, mask=mask)
                noise = noise_unconditional + self.guidance_scale * (noise_conditional - noise_unconditional)
            else:
                noise = noise_conditional

            alpha_t = self.diffusion.alphas_cumprod[t][:, None, None, None]
            x_start = ((x - (1 - alpha_t).sqrt() * noise) / alpha_t.sqrt()).clamp(-1, 1)

            if i < self.steps - 1:
                alpha_next = self.diffusion.alphas_cumprod[schedule[i + 1].expand(n)][:, None, None, None]
                x = alpha_next.sqrt() * x_start + (1 - alpha_next).sqrt() * noise
            else:
                x = x_start

        return x
