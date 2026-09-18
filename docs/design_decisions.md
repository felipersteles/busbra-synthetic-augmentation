# Design decisions

The experimental design leaves a number of things open. This is a record of how
each was resolved and why, so that a reader can tell which properties of the
results follow from the design and which follow from a choice made here.

Scope: this repository is the **training pipeline**. Statistical analysis,
figures and tables are produced separately from the artifacts it writes to
`results/`.

---

## Data partitioning

Test is fold 1 of `5-fold-cv.csv`; validation is `val_frac = 0.15` of the
remaining **patients**, drawn with `split_seed = 42`.

This combination reproduces the composition quoted in the manuscript exactly:
train 1278 (854 benign / 424 malignant), validation 221 (160 / 61), test 376
(254 / 122). It also reproduces the synthetic pool size: `int(854 × 1.5) − 424 =
857` malignant images needed. The split is therefore fixed in `data/splits.json`
rather than re-derived, and `SplitRepository` rebuilds it only if `test_fold` or
`split_seed` changes.

The composition the manuscript claims is declared in
`config.yaml: data.expected_test_composition` and asserted in two places — when
the split is built, and against the persisted predictions of every run. Having
it in configuration rather than hardcoded in both means the two cannot drift.

**Splitting is by patient, not by image.** BUS-BRA carries several images per
patient; an image-level split would place the same anatomy on both sides and
inflate every number in the study. `LeakageAuditor` also hashes every image file
and rejects the same bytes appearing under two image ids — two different images
of one patient are expected and are not duplicates, but one file under two ids
would be a leak no patient-level check would catch.

---

## Condition 7 — `sintetico_mascara_embaralhada`

"A mask from another patient, mismatched to the class" is operationalised as:
when conditioning a sample on class `L`, the mask is drawn from the training
mask pool of the **opposite** class — not from an unrestricted random draw that
would occasionally land on the correct class.

This makes the mismatch deterministic across 100% of the samples, which makes
the ablation cleaner: any attenuation of the benefit is attributable to the
mismatch, not to a partial mixture. See `LabelSource.SHUFFLED_MASK`.

## Condition 8 — `sintetico_classe_embaralhada`

"The correct mask, the class label flipped": the mask is drawn from the lesion's
own class (anatomically coherent), but the label handed to the UNet's class
embedding is the opposite one. See `LabelSource.SHUFFLED_CLASS`.

## Conditions 7 and 8 are combined with real data, not run in isolation

Both are trained as `real + ablation pool`, at the same per-class target as
condition 5, rather than as synthetic-only conditions.

This isolates exactly one variable — whether the conditioning is correct — while
holding "there is real data" and "the total N matches the main condition"
constant. Run in isolation, a drop in `sintetico_mascara_embaralhada` could be
attributed either to the mismatch or to the absence of real data, which would
weaken the central argument.

---

## Optimisation-step control

`step_control_mode = "fixed_steps"` is the only mode used. `total_steps` is
computed **once**, as `baseline_epochs × ceil(N_real / batch_size)`, and reused
literally by every run in the study — every condition, every backbone, every
sweep fraction. See `training/budget.py`.

This has a consequence worth stating: it makes "fraction 0 ≡ `real`" and
"fraction 1 ≡ `real_sintetico_1.5x`" true *by construction* — the same number of
steps at any N — rather than numerically close by coincidence of
hyperparameters. `QuantitySweepEndpointsCheck` verifies it against the persisted
results.

The sweep endpoints go further than matching parameters: `QuantitySweepBuilder`
returns the `real` dataset itself at fraction 0, and at fraction 1 uses the
complete pool manifest in its stored order, bypassing the subsampling RNG
entirely. The endpoints are the same objects, not similar ones.

---

## Synthetic pool with and without mask augmentation

The design asks to run both and record the difference. Running the entire
310-run grid twice would double the GPU budget without changing the central
question.

Decision: the pool **without** mask augmentation is the main pool, used by every
condition. The pool **with** augmentation is sampled and scored (FID, KID,
precision/recall, memorisation) for comparison, but does not enter the
classifier grid. It is treated as a complementary result about the *generator*,
not about classification.

`config.yaml: sampling.mask_augmentation.enabled_variants: [false, true]`
reflects this: the pipeline builds both manifests, and only the un-augmented one
reaches a condition builder.

---

## Three generators

All three conditioning variants (`ddpm_incondicional`, `ddpm_classe`,
`ddpm_classe_mascara`) are kept. They share every hyperparameter and differ only
in conditioning: the unconditional and class variants are the *same network*
(the unconditional one forces every label to the reserved null class), and the
mask variant adds exactly one input channel at the stem and nothing else.
Without that, a difference in sample quality could be a capacity difference
rather than a conditioning one.

If the GPU budget cannot accommodate three generators at 400 epochs each,
training only `ddpm_classe_mascara` and `ddpm_classe` and recording the absence
of the unconditional variant as a limitation is a budget decision, not an
implementation one — the code supports all three modes identically.

---

## Generator evaluation

**One embedding space for everything.** FID, KID, precision/recall,
nearest-neighbour distance and the memorisation audit all use InceptionV3 pool
features (2048-d, ImageNet). These metrics are not comparable across embeddings,
and reporting FID in one space and a memorisation threshold in another would be
reporting two unrelated quantities. The space is named in every result.

**Both FID and KID.** They fail differently at this sample size: FID estimates a
2048×2048 covariance from about a thousand images and is biased upward when it
cannot, while KID is a U-statistic with no such bias and reports a spread across
resamplings.

**Precision and recall separately.** The pool is sampled from a limited set of
real masks, so a generator that reproduces a handful of lesion shapes very
convincingly is a predictable failure mode — one that a single distribution
distance would hide. The images-per-mask ratio is recorded in each pool manifest
for the same reason.

**The memorisation threshold is derived, not chosen.** Synthetic-to-training
distances are compared against real-to-training distances measured on held-out
real images the generator never saw, and the copy threshold is the 1st
percentile of *that* distribution. "Suspiciously close" therefore means "closer
than genuine unseen data typically gets", not a number picked to pass.

**The main generator is scored on the training pool itself**, not on a small
dedicated sample. It is the distribution the classifier actually sees, and with
over a thousand images it is the stronger estimate.

---

## Classifier checkpoint selection

Best malignant F1 on the **real** validation split, the same rule for every
condition. Synthetic images never appear in validation: letting a condition
select on its own synthetic data would be an advantage the baseline never had.

Malignant F1 rather than accuracy, because the clinically costly error is a
missed malignancy and the test set is imbalanced roughly 2:1.

---

## AUC with ties

`RankAuc` resolves ties with mid-ranks, matching `sklearn.roc_auc_score`. Exact
ties among softmax outputs are rare, but a degenerate model that assigns every
sample the same score must score 0.5 — not a value determined by how the sort
happened to break the tie. AUC is NaN, not 0.5, when only one class is present:
a subgroup with one class has no AUC to report, and recording that honestly
matters more than filling the cell.

---

## Resumption

A run counts as complete only when **both** its prediction and metadata files
exist, so a crash between the two writes is not mistaken for a finished run.
Generator checkpoints and pool manifests carry the split identity they were
produced under, so a checkpoint from a different `test_fold` or `split_seed` is
retrained rather than silently reused.

A 310-run study across many sessions will be interrupted. Resumption is what
makes that survivable, and file-based resumption is what makes it verifiable.

---

## Cost estimation

`GpuBudgetEstimator` uses per-step wall-clock constants measured on the
reference machine (RTX 3070 Laptop, 8 GB, 224×224 images). It answers "is this
an overnight run or a two-week run?" before the run starts. It is not a precise
budget and is not used for anything but that.

Batch sizes in `config.yaml` (generator 8, classifier 32, both at 224×224) are
sized for 8 GB of VRAM.

---

## Dataset licensing

The BUS-BRA distribution ships a permissive (MIT-style) licence allowing use,
copying, modification and distribution, conditioned on citing Gómez-Flores et
al. (2023). Reproducing real images in a figure is permitted provided the
citation appears in the paper. The released crops carry no visible annotation
and no patient identifier burned into the pixels, so no anonymisation beyond
what the dataset already applies was necessary.
