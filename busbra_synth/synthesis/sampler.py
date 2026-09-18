"""Turning a trained generator into images on disk, with provenance attached.

Every sampled image carries a record saying which mask conditioned it, which
patient that mask came from, which class was passed to the UNet, and under which
seed and sampling settings it was produced. That record is what makes the two
negative-control conditions auditable: `sintetico_mascara_embaralhada` and
`sintetico_classe_embaralhada` differ from the main pool only in fields recorded
here, and nothing downstream has to trust that the right thing was sampled.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from ..data.metadata import BENIGN, MALIGNANT
from ..diffusion.process import DDIMSampler, GaussianDiffusion
from ..diffusion.trainer import GeneratorCheckpoint, load_checkpoint
from ..diffusion.unet import UNetFactory
from ..enums import ConditionMode, LabelSource
from .maskpool import MaskPool, MaskRecord


class SyntheticImageWriter:
    """Writes a sampled tensor to an 8-bit PNG.

    The [-1, 1] to [0, 255] mapping is the exact inverse of the one
    `GrayscaleImageLoader` applies when reading, so an image round-trips through
    disk without a systematic shift between real and synthetic intensities.
    """

    def __init__(self, out_dir: str | Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def to_pil(image: torch.Tensor) -> Image.Image:
        array = ((image.clamp(-1, 1) + 1) * 127.5).byte().cpu().numpy()[0]
        return Image.fromarray(array, mode="L")

    def write(self, image: torch.Tensor, image_id: str) -> Path:
        path = self.out_dir / f"{image_id}.png"
        self.to_pil(image).save(path)
        return path


class _GeneratorSampler:
    """Shared machinery: load the EMA weights once, then sample in batches."""

    def __init__(self, config, checkpoint: GeneratorCheckpoint,
                 condition_mode: ConditionMode | None = None):
        self.config = config
        self.device = config.execution.device
        self.condition_mode = ConditionMode(condition_mode or checkpoint.condition_mode)

        factory = UNetFactory(config)
        self.model = factory.build(self.condition_mode).to(self.device)
        self.model.load_state_dict(load_checkpoint(checkpoint.path, self.device)["model"])
        self.model.eval()

        diffusion = GaussianDiffusion.from_config(config)
        self.sampler = DDIMSampler.from_config(config, diffusion)

    @property
    def batch_size(self) -> int:
        return self.config.generator.batch_size

    def _sample_batch(self, n: int, model_class: int, masks: torch.Tensor | None) -> torch.Tensor:
        labels = torch.full((n,), model_class, dtype=torch.long, device=self.device)
        return self.sampler.sample(self.model, n, self.config.data.img_size, labels, mask=masks)


class PoolSampler(_GeneratorSampler):
    """Samples a synthetic training pool from the class+mask generator.

    `label_source` decides the relationship between the drawn mask and the label
    handed to the UNet; see `LabelSource`. The label written into the record is
    always the *nominal* class the image is meant to represent in the training
    set, which is what the classifier will be told -- for the shuffled variants
    that is precisely the point, since the image was generated incoherently.
    """

    def __init__(self, config, checkpoint: GeneratorCheckpoint, mask_pool: MaskPool,
                 mask_augmenter=None):
        super().__init__(config, checkpoint, ConditionMode.CLASS_MASK)
        self.mask_pool = mask_pool
        self.mask_augmenter = mask_augmenter

    def sample(self, n_per_class: dict[int, int], out_dir: str | Path, seed: int,
               label_source: LabelSource = LabelSource.MATCHED) -> list[dict]:
        writer = SyntheticImageWriter(out_dir)
        rng = np.random.default_rng(seed)
        records: list[dict] = []

        for label, n_images in sorted(n_per_class.items()):
            if n_images <= 0:
                continue
            mask_class = label_source.mask_class_for(label)
            model_class = label_source.model_class_for(label)

            produced = 0
            progress = tqdm(total=n_images, desc=f"[sample:{label_source.value}] label={label}",
                            unit="img", mininterval=1.0, leave=True)
            while produced < n_images:
                batch_n = min(self.batch_size, n_images - produced)
                drawn = self.mask_pool.draw(mask_class, batch_n, rng)
                masks = self._prepare_masks(drawn, rng).to(self.device)
                images = self._sample_batch(batch_n, model_class, masks)

                for offset in range(batch_n):
                    image_id = f"synth_{label_source.value}_{label}_{produced + offset:05d}_s{seed}"
                    path = writer.write(images[offset], image_id)
                    records.append(self._record(image_id, path, label, drawn[offset],
                                                mask_class, model_class, label_source, seed))
                produced += batch_n
                progress.update(batch_n)
            progress.close()

        return records

    def _prepare_masks(self, drawn: list[MaskRecord], rng: np.random.Generator) -> torch.Tensor:
        masks = self.mask_pool.load_batch(drawn)
        if self.mask_augmenter is not None:
            masks = torch.stack([self.mask_augmenter(mask, rng) for mask in masks])
        return masks

    def _record(self, image_id: str, path: Path, label: int, mask: MaskRecord,
                mask_class: int, model_class: int, label_source: LabelSource, seed: int) -> dict:
        return {
            "image_id": image_id,
            "path": str(path),
            "label": int(label),
            "mask_source_image_id": mask.image_id,
            "mask_source_patient": mask.patient,
            "mask_class_used": int(mask_class),
            "model_class_used": int(model_class),
            "label_source": label_source.value,
            "mask_augmented": self.mask_augmenter is not None,
            "sampling_seed": int(seed),
            "ddim_steps": int(self.config.sampling.ddim_steps),
            "guidance_scale": float(self.config.sampling.guidance_scale),
        }


class EvaluationSampler(_GeneratorSampler):
    """Samples a small set purely to score a generator (Section 7).

    Accepts all three conditioning modes, unlike `PoolSampler`, because the two
    auxiliary generators exist only to be measured. Nothing sampled here ever
    reaches a classifier, and no training manifest is written.

    For the unconditional variant the class label is nominal -- the image is not
    in fact conditioned on it -- and is kept only so the per-class sample sizes
    stay comparable across the three variants.
    """

    def sample(self, n_per_class: dict[int, int], out_dir: str | Path, seed: int,
               mask_pool: MaskPool | None = None) -> list[dict]:
        if self.condition_mode.uses_mask and mask_pool is None:
            raise ValueError("condition_mode='class_mask' requires a mask pool.")

        writer = SyntheticImageWriter(out_dir)
        rng = np.random.default_rng(seed)
        records: list[dict] = []

        for label, n_images in sorted(n_per_class.items()):
            if n_images <= 0:
                continue
            produced = 0
            progress = tqdm(total=n_images, desc=f"[sample_eval:{self.condition_mode.value}] label={label}",
                            unit="img", mininterval=1.0, leave=True)
            while produced < n_images:
                batch_n = min(self.batch_size, n_images - produced)
                masks, mask_ids = None, [None] * batch_n
                if self.condition_mode.uses_mask:
                    drawn = mask_pool.draw(label, batch_n, rng)
                    masks = mask_pool.load_batch(drawn).to(self.device)
                    mask_ids = [record.image_id for record in drawn]

                images = self._sample_batch(batch_n, label, masks)
                for offset in range(batch_n):
                    image_id = f"eval_{self.condition_mode.value}_{label}_{produced + offset:05d}_s{seed}"
                    path = writer.write(images[offset], image_id)
                    records.append({
                        "image_id": image_id,
                        "path": str(path),
                        "label": int(label),
                        "mask_source_image_id": mask_ids[offset],
                        "sampling_seed": int(seed),
                    })
                produced += batch_n
                progress.update(batch_n)
            progress.close()

        return records
