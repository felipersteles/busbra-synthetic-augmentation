# Conditional Diffusion-Based Synthetic Augmentation for Breast Ultrasound Lesion Classification

Code for the paper *"Conditional Diffusion-Based Synthetic Augmentation for
Breast Ultrasound Lesion Classification"* — a study on conditional diffusion
augmentation for benign/malignant lesion classification on the public,
patient-split **BUS-BRA** dataset.

The question is not whether synthetic images help, but *why*. The design
separates the effect of **correct generator conditioning** from the effect of
**simply training on more images** — which is what the N-matched and shuffled
conditioning conditions exist to test.

---

## Experimental design

Eight training conditions, all evaluated on one fixed test partition
(376 images = 254 benign + 122 malignant, patient-level split, fold 1):

| # | Condition | What it isolates |
|---|---|---|
| 1 | `real` | baseline |
| 2 | `oversample_classe` | class balance alone |
| 3 | `oversample_n_pareado` | sample count alone (duplicates) |
| 4 | `aug_classica` | classic geometric/photometric augmentation |
| 5 | `real_sintetico_1.5x` | **the proposed method** |
| 6 | `somente_sintetico` | synthetic images without any real ones |
| 7 | `sintetico_mascara_embaralhada` | negative control: mask from the wrong class |
| 8 | `sintetico_classe_embaralhada` | negative control: flipped class label |

Two comparisons carry the argument:

- **3 against 5.** Both are sized from the same `TrainingTargets` object, so
  they hold an identical number of training images *by construction*, not by
  coincidence. Condition 3 adds duplicates, which carry no new information;
  condition 5 adds synthetic images. The difference between them is what the
  synthetic images contributed.
- **7 and 8 against 5.** Same generator, same image counts, same seeds — only
  the conditioning is deliberately broken. If synthetic images helped merely by
  adding plausible ultrasound texture, these would help just as much.

Every condition runs under the **same fixed optimisation-step budget**, derived
once from the baseline condition. Larger conditions therefore make fewer passes
over their data rather than taking more gradient steps, so "more data" is never
confounded with "more training".

**310 runs in total:** the full grid (5 conditions × 4 backbones × 10 seeds),
the quantity sweep (5 fractions × 10 seeds) and the ablations
(3 conditions × 2 backbones × 10 seeds).

---

## Repository layout

```
busbra_synth/
  config.py              typed, frozen view over config.yaml
  paths.py               ProjectPaths (what is written), DatasetPaths (what is read)
  enums.py               ConditionMode, LabelSource
  targets.py             TrainingTargets — the arithmetic tying conditions 3 and 5
  environment.py         SeedController, EnvironmentSnapshot, GpuBudgetEstimator
  augmentation.py        ClassicAugmenter (a baseline), MaskAugmenter (a generator input)
  pipeline.py            PipelineStage hierarchy + TrainingPipeline
  runner.py              RunExecutor: one (condition, backbone, seed) run
  persistence.py         RunId, ResultStore
  validation.py          ConsistencyCheck hierarchy — the automatic result audits
  cli.py                 python -m busbra_synth

  data/
    metadata.py          MetadataTable
    splits.py            SplitBuilder, SplitRepository, LeakageAuditor
    datasets.py          BUSDataset, SyntheticImageDataset, ReplicatedRealDataset
  diffusion/
    unet.py              UNet, UNetFactory
    process.py           GaussianDiffusion, DDIMSampler
    ema.py               ExponentialMovingAverage
    trainer.py           GeneratorTrainer, checkpoint compatibility
  synthesis/
    maskpool.py          MaskPool — masks from the training split only
    sampler.py           PoolSampler, EvaluationSampler
    pools.py             MainPoolBuilder, AblationPoolBuilder, PoolManifest
  evaluation/
    features.py          InceptionFeatureExtractor — one declared embedding space
    distribution.py      FID, unbiased KID
    manifold.py          precision/recall, nearest-neighbour distance
    memorization.py      MemorizationAudit
    generator.py         GeneratorEvaluator
  training/
    conditions.py        one ConditionBuilder subclass per experimental condition
    backbones.py         BackboneFactory
    budget.py            StepBudget — the fixed-step contract
    metrics.py           BinaryClassificationMetrics
    trainer.py           ClassifierTrainer

notebooks/training_pipeline.ipynb   the training driver, one stage per cell
config.yaml                         every hyperparameter and path
docs/design_decisions.md            the choices the experimental design did not fix
```

**A note on naming.** Condition identifiers (`aug_classica`,
`real_sintetico_1.5x`, …) are kept in Portuguese because the persisted result
files under `results/` are keyed by them; renaming them would orphan every run
of the study. Everything else — code, comments, generated reports — is English.

---

## Installation

```bash
pip install -e .
```

Install `torch` matching your CUDA version first; see
<https://pytorch.org/get-started/locally/>.

The dataset is not in this repository. Point `config.yaml: data.data_root` at a
local copy of BUS-BRA containing `Images/`, `Masks/`, `bus_data.csv` and
`5-fold-cv.csv`.

---

## Running

### Rehearse first

Set `smoke_test.enabled: true` in `config.yaml` and run the whole pipeline. It
exercises every code path in minutes — two epochs, two seeds, one backbone — at
the real dataset sizes. Far cheaper than discovering a problem twenty hours into
the grid.

### From Python

```python
from busbra_synth import TrainingPipeline

pipeline = TrainingPipeline()
pipeline.run_all()
```

### Stage by stage

```python
pipeline.run("data")        # setup -> data
pipeline.run("pools")       # ... -> generators -> pools
pipeline.run("full_grid")   # ... -> budget -> full_grid
```

Stages declare their prerequisites, so requesting one runs whatever it needs
first. Because every expensive stage resumes from disk, a fresh kernel can jump
straight to the stage you care about.

### From the command line

```bash
python -m busbra_synth --list
python -m busbra_synth --stage full_grid
python -m busbra_synth --all
```

### The eleven stages

| Stage | What it does |
|---|---|
| `setup` | directory layout, global seeding, environment snapshot |
| `data` | patient-level split, fixed test partition, leakage audit |
| `budget` | the fixed optimisation-step budget, plus a GPU-hour estimate |
| `generators` | the three DDPM conditioning variants |
| `generator_eval_aux` | FID / KID / precision-recall / memorisation, auxiliary generators |
| `pools` | the four synthetic pools, with provenance manifests |
| `generator_eval_main` | the same metrics on the pool the classifiers train on |
| `full_grid` | conditions 1–5 × 4 backbones × 10 seeds |
| `quantity_sweep` | 5 synthetic fractions × 10 seeds |
| `ablations` | conditions 6–8 × 2 backbones × 10 seeds |
| `checks` | the automatic consistency audits |

Every run already present in `results/predictions/` and `results/metadata/` is
skipped, so an interrupted study resumes exactly where it stopped.

**The pipeline produces no figure and no table.** It writes artifacts to
`results/`; turning those into the manuscript is a separate step that needs no
GPU and retrains nothing.

---

## Reproducibility

- `data/splits.json` is fixed by `data.split_seed`; classifier seeds are `0..9`.
- `torch`, `numpy` and `random` are seeded per run, with `cudnn.deterministic`.
- The seed drives weight initialisation, data order *and* augmentation together,
  so a paired comparison across conditions at the same seed is a genuine pairing.
- `results/environment.json` records the Python, torch, CUDA, GPU and commit that
  produced the results — and each run's metadata carries its own copy, so a
  single run stays traceable even if the global file is later overwritten.
- Per-image test predictions are persisted as Parquet, so paired tests, bootstrap
  and error analysis can be redone without retraining.

### The consistency checks

`busbra_synth/validation.py` verifies the claimed invariants against what was
actually persisted, and fails loudly rather than reporting a number it cannot
support:

- `F1IdentityCheck` — `F1 = 2PR/(P+R)` within every individual run.
- `QuantitySweepEndpointsCheck` — fraction 0 reproduces `real`, fraction 1
  reproduces `real_sintetico_1.5x`.
- `MatchedSampleSizeCheck` — conditions 3 and 5 hold the same N.
- `TestCompositionCheck` — every run was scored on the same fixed test partition.
- `PatientLeakageCheck` — no patient in two partitions.
- `MetricRangeCheck` — metrics in [0, 1], NaN accounted for.

Report written to `reports/consistency_report.md`.

---

## Weights and synthetic pools

Generator checkpoints and the sampled pools (several hundred MB) are excluded
from the repository; the pipeline regenerates them from `config.yaml`.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{teles-ribeiro-busbra-synth,
  title   = {Conditional Diffusion-Based Synthetic Augmentation for Breast Ultrasound Lesion Classification},
  author  = {Teles, Felipe and Ribeiro, Neilson Pereira},
  year    = {2026}
}
```

(Full venue and BibTeX key to be updated once the paper is accepted.) Citation
metadata is also machine-readable in [`CITATION.cff`](CITATION.cff) — GitHub
surfaces it as a "Cite this repository" button once the repo is pushed.

## License

MIT. See `LICENSE`.
