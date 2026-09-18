"""Augmentation, in the two distinct roles it plays in this study.

`ClassicAugmenter` is a *baseline under test*: the `aug_classica` condition
exists to answer whether a conventional geometric and photometric pipeline
explains whatever the synthetic images achieve. `MaskAugmenter` is a *generator
input*: it perturbs a segmentation mask before that mask conditions the DDPM,
raising lesion-shape diversity without inventing a new mask identity.

Both are driven by an explicit `numpy.random.Generator` rather than global
state, so the augmentation a sample receives is a function of its seed and not
of the order in which a DataLoader happened to reach it.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, map_coordinates


class ElasticDeformation:
    """Simard-style elastic deformation driven by a smoothed random field.

    `binary=True` re-thresholds the result, which is what a mask needs;
    interpolating a binary mask and keeping the intermediate values would hand
    the UNet a soft boundary it never sees at training time.
    """

    def __init__(self, alpha: float, sigma: float, binary: bool = False,
                 fill_mode: str = "constant"):
        self.alpha = alpha
        self.sigma = sigma
        self.binary = binary
        self.fill_mode = fill_mode

    def __call__(self, array: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        shape = array.shape
        dx = gaussian_filter(rng.random(shape) * 2 - 1, self.sigma, mode="constant", cval=0) * self.alpha
        dy = gaussian_filter(rng.random(shape) * 2 - 1, self.sigma, mode="constant", cval=0) * self.alpha
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
        kwargs = {"order": 1, "mode": self.fill_mode}
        if self.fill_mode == "constant":
            kwargs["cval"] = 0
        warped = map_coordinates(array, indices, **kwargs).reshape(shape)
        return (warped > 0.5).astype(np.float32) if self.binary else warped


class AffineJitter:
    """Rotation and isotropic scale through a sampling grid.

    The matrix is inverted relative to the intuitive one (`cos/scale` rather
    than `cos*scale`) because `affine_grid` maps output coordinates back into
    the input, so scaling up means sampling a smaller region.
    """

    def __init__(self, rotation_deg: float, scale_range: tuple[float, float],
                 interpolation: str = "bilinear", padding_mode: str = "reflection"):
        self.rotation_deg = rotation_deg
        self.scale_range = scale_range
        self.interpolation = interpolation
        self.padding_mode = padding_mode

    def __call__(self, image: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        angle = rng.uniform(-self.rotation_deg, self.rotation_deg)
        scale = rng.uniform(*self.scale_range)
        theta = self.theta(angle, scale)
        batched = image[None]
        grid = F.affine_grid(theta, batched.shape, align_corners=False)
        warped = F.grid_sample(batched, grid, mode=self.interpolation,
                               align_corners=False, padding_mode=self.padding_mode)
        return warped[0]

    @staticmethod
    def theta(angle_deg: float, scale: float) -> torch.Tensor:
        radians = np.deg2rad(angle_deg)
        cos_a, sin_a = np.cos(radians) / scale, np.sin(radians) / scale
        matrix = torch.tensor([[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0]], dtype=torch.float32)
        return matrix[None]


class ClassicAugmenter:
    """Geometric and photometric augmentation for the `aug_classica` condition.

    Operates on an already normalised `(1, H, W)` tensor in [-1, 1] and returns
    the same shape. The final clamp keeps the output inside the range the
    backbone was calibrated on, so brightness and contrast jitter cannot push
    pixels outside it.
    """

    FLIP_PROBABILITY = 0.5
    ELASTIC_PROBABILITY = 0.5
    ROTATION_DEG = 15.0
    SCALE_RANGE = (0.9, 1.1)
    ELASTIC_ALPHA = 15.0
    ELASTIC_SIGMA = 4.0
    BRIGHTNESS_RANGE = (-0.1, 0.1)
    CONTRAST_RANGE = (0.85, 1.15)

    def __init__(self) -> None:
        self.affine = AffineJitter(self.ROTATION_DEG, self.SCALE_RANGE,
                                   interpolation="bilinear", padding_mode="reflection")
        self.elastic = ElasticDeformation(self.ELASTIC_ALPHA, self.ELASTIC_SIGMA,
                                          binary=False, fill_mode="reflect")

    def __call__(self, image: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        if rng.random() < self.FLIP_PROBABILITY:
            image = torch.flip(image, dims=[2])

        image = self.affine(image, rng)

        if rng.random() < self.ELASTIC_PROBABILITY:
            deformed = self.elastic(image[0].numpy(), rng)
            image = torch.from_numpy(deformed.astype(np.float32))[None]

        brightness = rng.uniform(*self.BRIGHTNESS_RANGE)
        contrast = rng.uniform(*self.CONTRAST_RANGE)
        return (image * contrast + brightness).clamp(-1.0, 1.0)


class MaskAugmenter:
    """Perturbs a segmentation mask before it conditions the DDPM (Section 3.2.2).

    Elastic deformation first, then rotation and scale, both re-thresholded to
    stay binary. The magnitudes come from `config.yaml` because this is an
    experimental knob: the study samples the main pool both with and without it
    and reports the difference in generator quality.
    """

    def __init__(self, mask_augmentation_config):
        cfg = mask_augmentation_config
        self.elastic = ElasticDeformation(cfg.elastic_alpha, cfg.elastic_sigma,
                                          binary=True, fill_mode="constant")
        self.affine = AffineJitter(cfg.rotation_deg, tuple(cfg.scale_range),
                                   interpolation="nearest", padding_mode="zeros")

    def __call__(self, mask: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        """`mask`: `(1, H, W)` in {0, 1}. Returns the same shape, still binary."""
        deformed = self.elastic(mask[0].cpu().numpy(), rng)
        tensor = torch.from_numpy(deformed).float()[None]
        warped = self.affine(tensor, rng)
        return (warped > 0.5).float()

    @classmethod
    def from_config(cls, config) -> "MaskAugmenter":
        return cls(config.sampling.mask_augmentation)
