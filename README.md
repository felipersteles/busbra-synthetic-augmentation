# Conditional Diffusion-Based Synthetic Augmentation for Breast Ultrasound Lesion Classification

**IEEE Latin America Transactions — Submission ID: 11240**

**Authors**

Neilson Pereira Ribeiro, Celso Luiz Silva Soares Filho, Marcos Raffael Almeida Amorim,
Felipe Rogerio Silva Teles, João Otávio Bandeira Diniz, Anselmo Cardoso de Paiva and
Aristófanes Corrêa Silva are with the Applied Computing Center (NCA), Federal University
of Maranhão (UFMA), Brazil. Neilson Pereira Ribeiro and João Otávio Bandeira Diniz are
also with the Federal Institute of Maranhão (IFMA), Brazil.

Corresponding author: Neilson Pereira Ribeiro (neilson.ribeiro@discente.ufma.br)

---

## Overview

This repository contains everything needed to reproduce the results of the paper:

1. **Training pipeline** (`busbra_synth/`): trains the class- and mask-conditioned
   DDPM, samples the synthetic pools, evaluates the generators and trains the
   classifiers under the eight training conditions (310 runs).
2. **Analysis script** (`reproduce_paper_analyses.py`): recomputes, from the
   saved per-run results and the images, every statistical and generator
   analysis reported in the paper: paired t-tests with Holm-Bonferroni
   correction, patient-level bootstrap, SSIM/RMSE memorization checks,
   lesion-contrast assessment and FID-versus-sample-size analyses.
3. **Per-run results** (`results/`, written by the training pipeline): the
   metrics and per-image predictions of all 310 runs, from which every table
   and statistical test can be recomputed without retraining. This folder is
   not versioned in the repository; it is created when the pipeline runs.

## Included Scripts

This repository contains all scripts required to reproduce the numerical and
statistical results presented in the article.

| Script | Related Table(s) / Figure(s) | Description |
|--------|------------------------------|-------------|
| `busbra_synth/` (`python -m busbra_synth --all`) | Tables II, III; Fig. 6 | Trains the conditional DDPM (unconditional, class and class + mask), samples the main and negative-control synthetic pools, evaluates the generators and trains the four classifiers under the eight training conditions (310 runs). Writes `results/`. |
| `notebooks/training_pipeline.ipynb` | Tables II, III; Fig. 6 | Step-by-step version of the same pipeline; a run started in the notebook can be continued from the command line and vice versa. |
| `reproduce_paper_analyses.py stats` | Tables IV, V, VI | Paired t-tests over seeds (with Wilcoxon, 95% CI and Cohen's d_z), Holm-Bonferroni correction and linear trend of the quantity sweep. |
| `reproduce_paper_analyses.py bootstrap` | Table IV, Fig. 7 | Patient-level paired bootstrap of the seed-averaged difference between conditions. |
| `reproduce_paper_analyses.py gains` | Table VII | Gain of real + synthetic over real-only data, by architecture. |
| `reproduce_paper_analyses.py errors` | Fig. 9 | Test images misclassified by every seed of a condition (persistent false negatives). |
| `reproduce_paper_analyses.py generators` | Table II | FID, KID and precision/recall of each generator at matched N, per class, and real-vs-real floor. |
| `reproduce_paper_analyses.py fidn` | Fig. 4, Table II | FID/KID versus sample size N. |
| `reproduce_paper_analyses.py pixel` | Fig. 5a | Maximum SSIM and minimum RMSE of each synthetic image to all training images (pixel-space memorization check). |
| `reproduce_paper_analyses.py contrast` | Fig. 5b | Lesion-contrast assessment over the whole synthetic pool (lesion omission). |

### Required files

- `config.yaml`: all experimental settings used by `busbra_synth/` and the notebook.
- The BUS-BRA images and masks (see [Dataset](#dataset)): required by the training
  pipeline and by the `generators`, `fidn`, `pixel` and `contrast` analyses.
- `results/`: required by the `stats`, `bootstrap`, `gains` and `errors` analyses
  (produced by the training pipeline; no images or GPU needed).
- `data/manifest.csv`: image list required by the generator analyses. It is not
  included in the repository and must be written by the user, with one row per
  image and the columns `path`, `mask_path`, `label` (0 benign, 1 malignant),
  `split` (`train` | `holdout` | `synthetic`) and, optionally for synthetic
  images, `generator` (`unconditional` | `class` | `class_mask`; defaults to
  `class_mask`).

### Requirements

- Python 3.10 or later with the packages in `requirements.txt`, plus `scikit-image` and
  `matplotlib` for `reproduce_paper_analyses.py` (without `matplotlib`, `fidn`
  writes the CSV files but not `fid_vs_n.png`).
- A CUDA GPU for training and for the `generators` and `fidn` analyses
  (`--device cpu` also works, but is slow).

## Included Scripts

This repository contains all scripts required to reproduce the numerical and
statistical results presented in the article.

| Script | Related Table(s) / Figure(s) | Description |
|--------|------------------------------|-------------|
| `busbra_synth/` (`python -m busbra_synth --all`) | Tables II, III; Fig. 6 | Trains the conditional DDPM (unconditional, class and class + mask), samples the main and negative-control synthetic pools, evaluates the generators and trains the four classifiers under the eight training conditions (310 runs). Writes `results/`. |
| `notebooks/training_pipeline.ipynb` | Tables II, III; Fig. 6 | Step-by-step version of the same pipeline; a run started in the notebook can be continued from the command line and vice versa. |
| `reproduce_paper_analyses.py stats` | Tables IV, V, VI | Paired t-tests over seeds (with Wilcoxon, 95% CI and Cohen's d_z), Holm-Bonferroni correction and linear trend of the quantity sweep. |
| `reproduce_paper_analyses.py bootstrap` | Table IV, Fig. 7 | Patient-level paired bootstrap of the seed-averaged difference between conditions. |
| `reproduce_paper_analyses.py gains` | Table VII | Gain of real + synthetic over real-only data, by architecture. |
| `reproduce_paper_analyses.py errors` | Fig. 9 | Test images misclassified by every seed of a condition (persistent false negatives). |
| `reproduce_paper_analyses.py generators` | Table II | FID, KID and precision/recall of each generator at matched N, per class, and real-vs-real floor. |
| `reproduce_paper_analyses.py fidn` | Fig. 4, Table II | FID/KID versus sample size N. |
| `reproduce_paper_analyses.py pixel` | Fig. 5a | Maximum SSIM and minimum RMSE of each synthetic image to all training images (pixel-space memorization check). |
| `reproduce_paper_analyses.py contrast` | Fig. 5b | Lesion-contrast assessment over the whole synthetic pool (lesion omission). |

### Required files

- `config.yaml`: all experimental settings used by `busbra_synth/` and the notebook.
- The BUS-BRA images and masks (see [Dataset](#dataset)): required by the training
  pipeline and by the `generators`, `fidn`, `pixel` and `contrast` analyses.
- `results/`: required by the `stats`, `bootstrap`, `gains` and `errors` analyses
  (produced by the training pipeline; no images or GPU needed).
- `data/manifest.csv`: image list required by the generator analyses.

### Requirements

- Python 3.10 or later with the packages in `requirements.txt`, plus `scikit-image` and
  `pyarrow` for `reproduce_paper_analyses.py`.
- A CUDA GPU for training and for the `generators` and `fidn` analyses
  (`--device cpu` also works, but is slow).

## Dataset

The experiments use the public **BUS-BRA** dataset (1,875 images, 1,064 patients),
available at <https://doi.org/10.5281/zenodo.8231412> (article:
<https://doi.org/10.1002/mp.16812>). Fold 1 of the official patient-level
partition is the fixed test set (376 images: 254 benign, 122 malignant).
All images and masks are resized to 224 × 224 pixels.

The dataset is not included in the repository. Download it and set
`data.data_root` in `config.yaml` to the local folder containing `Images/`,
`Masks/`, `bus_data.csv` and `5-fold-cv.csv`.

## Installation

```bash
git clone https://github.com/felipersteles/busbra-synthetic-augmentation
cd busbra-synthetic-augmentation
pip install -r requirements.txt
pip install scikit-image matplotlib   # used by reproduce_paper_analyses.py
```

## Reproducing the results

### 1. Training (generators, synthetic pools and classifiers)

```bash
python -m busbra_synth --all --config config.yaml
```

The settings of every experiment are in `config.yaml`. Results are written to
`results/` (see below). The notebook `notebooks/training_pipeline.ipynb` runs
the same pipeline step by step. `python -m busbra_synth --list` lists the
stages, and `--stage NAME` runs a single stage (its prerequisites run
automatically).

### 2. Statistical analyses (no retraining needed)

```bash
python reproduce_paper_analyses.py stats     --results results   # Tables IV, V, VI
python reproduce_paper_analyses.py bootstrap --results results   # Table IV (bootstrap), Fig. 7
python reproduce_paper_analyses.py gains     --results results   # Table VII
python reproduce_paper_analyses.py errors    --results results   # Fig. 9 (persistent errors)
```

### 3. Generator analyses (need the images)

```bash
python reproduce_paper_analyses.py generators --manifest data/manifest.csv # Table II
python reproduce_paper_analyses.py pixel    --manifest data/manifest.csv   # Fig. 5a
python reproduce_paper_analyses.py contrast --manifest data/manifest.csv   # Fig. 5b
python reproduce_paper_analyses.py fidn     --manifest data/manifest.csv   # Fig. 4, Table II
```

or everything at once:

```bash
python reproduce_paper_analyses.py all --results results --manifest data/manifest.csv
```

All outputs are written to `analysis_outputs/`.

### Where each result of the paper comes from

| Paper | Command | Output file |
|---|---|---|
| Table II (FID, KID, precision/recall per generator, matched N, per class, real-vs-real floor) | `generators` | `generator_table.csv` |
| Fig. 4 (FID versus N) | `fidn` | `fid_vs_n.png`, `fid_vs_n.csv`, `kid_full_pool.csv` |
| Table III (classification results) | — | `results/index.csv` |
| Table IV (paired t-tests, Holm-Bonferroni, bootstrap) | `stats`, `bootstrap` | `paired_tests_holm.csv`, `patient_bootstrap.csv` |
| Table V (negative-control ablation, Holm) | `stats` | `paired_tests_holm.csv` (family `tableV_f1`) |
| Table VI (quantity sweep, linear trend) | `stats` | `paired_tests_holm.csv`, `tableVI_linear_trend.csv` |
| Table VII (gain by architecture) | `gains` | `gain_by_architecture.csv` |
| Fig. 5a (SSIM / RMSE memorization check) | `pixel` | `pixel_memorization.csv`, `pixel_memorization_summary.csv` |
| Fig. 5b (lesion-contrast / lesion omission) | `contrast` | `lesion_contrast.csv` |
| Fig. 6 (nearest-neighbour distance, embedding space) | training pipeline | `results/generator/` |
| Fig. 7 (patient-level bootstrap) | `bootstrap` | `patient_bootstrap.csv` |
| Fig. 9 (persistent false negatives) | `errors` | `persistent_errors.csv` |

## Description of the files

```
busbra-synthetic-augmentation/
├── README.md                       this file
├── LICENSE                         license of the code
├── CITATION.cff                    how to cite this work
├── requirements.txt / pyproject.toml   Python dependencies
├── config.yaml                     all experimental settings (paths, generator,
│                                   pools, conditions, seeds, step budget)
├── reproduce_paper_analyses.py     statistical and generator analyses of the paper
├── docs/
│   └── design_decisions.md         rationale of the main design choices
├── notebooks/
│   └── training_pipeline.ipynb     step-by-step version of the pipeline
├── busbra_synth/                   training pipeline (Python package)
│   ├── __main__.py, cli.py         command-line entry point
│   ├── config.py                   typed view of config.yaml
│   ├── paths.py                    input and output paths
│   ├── enums.py                    conditioning modes and label sources
│   ├── environment.py              records library versions and hardware
│   ├── targets.py                  image counts that tie the N-matched and
│   │                               synthetic conditions together
│   ├── augmentation.py             classic augmentation (condition 4)
│   ├── pipeline.py, runner.py      orchestration of the 310 runs
│   ├── persistence.py              writes results/index.csv, predictions and metadata
│   ├── validation.py               consistency checks of the inputs and outputs
│   ├── data/
│   │   ├── datasets.py             image/mask loading (224 × 224, [-1, 1])
│   │   ├── metadata.py             BUS-BRA metadata (patients, classes, folds)
│   │   └── splits.py               patient-level train/validation/test split
│   ├── diffusion/
│   │   ├── unet.py                 conditional U-Net (class label + mask channel)
│   │   ├── process.py              DDPM forward/reverse process, DDIM sampling,
│   │   │                           classifier-free guidance
│   │   ├── trainer.py              generator training (training split only)
│   │   └── ema.py                  exponential moving average of the weights
│   ├── synthesis/
│   │   ├── maskpool.py             masks drawn from the training split
│   │   ├── pools.py                main pool and negative-control pools
│   │   └── sampler.py              sampling of the synthetic images
│   ├── training/                   classifiers (4 backbones), fixed step budget,
│   │                               early stopping on the validation split
│   └── evaluation/
│       ├── features.py             InceptionV3 embedding (2048-d)
│       ├── distribution.py         FID and unbiased KID
│       ├── manifold.py             precision/recall and nearest-neighbour distances
│       ├── memorization.py         embedding-space memorization audit
│       └── generator.py            generator evaluation and reference sets
├── results/                        per-run results of the 310 runs
│                                   (written by the pipeline, not versioned)
│   ├── index.csv                   one row per run: run_id, condition, arch,
│   │                               seed, fraction, f1_mal, auc, ...
│   ├── predictions/<run_id>.parquet per-image predictions: image_id, patient,
│   │                               y_true, y_pred, y_prob
│   ├── metadata/<run_id>.json      configuration and checkpoint of each run
│   └── generator/                  generator metrics (FID, KID, precision/recall)
└── data/
    └── manifest.csv                image list for the generator analyses
                                    (written by the user, not versioned):
                                    path, mask_path, label (0 benign, 1 malignant),
                                    split (train | holdout | synthetic) and, for
                                    synthetic images, generator
                                    (unconditional | class | class_mask)
```

### Training conditions

| # | Identifier in `index.csv` | Condition |
|---|---|---|
| 1 | `real` | real images only (baseline) |
| 2 | `oversample_classe` | class oversampling |
| 3 | `oversample_n_pareado` | oversampling to the same number of images as condition 5 |
| 4 | `aug_classica` | classic augmentation |
| 5 | `real_sintetico_1.5x` | real + synthetic (proposed) |
| 6 | `somente_sintetico` | synthetic images only |
| 7 | `sintetico_mascara_embaralhada` | negative control: shuffled mask |
| 8 | `sintetico_classe_embaralhada` | negative control: inverted label |
| — | `quantity_sweep` | proportion of the synthetic pool (DenseNet-121) |

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).
