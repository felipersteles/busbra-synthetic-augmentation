"""Reproduce the statistical and generator analyses reported in the paper.

IEEE Latin America Transactions, submission ID 11240
"Conditional Diffusion-Based Synthetic Augmentation for Breast Ultrasound
Lesion Classification"

This script complements the training pipeline (``python -m busbra_synth``).
It does not train any model: it reads the per-run results written by the
pipeline (``results/index.csv`` and ``results/predictions/*.parquet``) and the
image files, and recomputes every analysis added in the revision:

  stats      paired t-tests over seeds with Holm-Bonferroni correction
             (Tables IV, V and VI), plus Wilcoxon signed-rank as a check
  bootstrap  patient-level paired bootstrap of the same contrasts, resampling
             patients only and patients + seeds (Table IV, Fig. 7)
  gains      gain of the proposed condition by architecture (Table VII)
  errors     test images misclassified by every seed (persistent errors, Fig. 9)
  generators FID, KID and precision/recall of each generator, full pool,
             matched N, per class and real-vs-real floor (Table II)
  pixel     pixel-level memorization check: maximum SSIM (7x7 window) and
            minimum RMSE of each image to the training images (Fig. 5a)
  contrast  lesion-contrast (lesion omission) assessment (Fig. 5b)
  fidn      FID/KID as a function of the number of samples N, matched-N
            comparison and real-vs-real floors (Fig. 4, Table II)
  all       everything above

Usage examples
--------------
  python reproduce_paper_analyses.py stats     --results results
  python reproduce_paper_analyses.py bootstrap --results results
  python reproduce_paper_analyses.py pixel     --manifest data/manifest.csv
  python reproduce_paper_analyses.py contrast  --manifest data/manifest.csv
  python reproduce_paper_analyses.py fidn      --manifest data/manifest.csv
  python reproduce_paper_analyses.py all --results results --manifest data/manifest.csv

Outputs (CSV files and figures) are written to ``analysis_outputs/``.

The image manifest is a CSV with one row per image and the columns
  path        image file (PNG, grayscale)
  mask_path   lesion mask file (PNG, 0/255)
  label       0 = benign, 1 = malignant
  split       train | holdout | synthetic
where ``train`` are the 1,278 training images, ``holdout`` is the real
hold-out (50% of the test set, never used in training or as FID/KID
reference) and ``synthetic`` is the main class+mask synthetic pool.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

OUT = Path("analysis_outputs")
ARCHS = ["resnet18", "resnet50", "efficientnet_b0", "densenet121"]
NICE = {"resnet18": "ResNet-18", "resnet50": "ResNet-50",
        "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121"}
# Condition identifiers as stored in results/index.csv (see config.yaml)
REAL = "real"
PROPOSED = "real_sintetico_1.5x"
N_MATCHED = "oversample_n_pareado"
CLASSIC = "aug_classica"
SHUFFLED_MASK = "sintetico_mascara_embaralhada"
INVERTED_LABEL = "sintetico_classe_embaralhada"
SWEEP = "quantity_sweep"
ABLATION_ARCHS = ["densenet121", "efficientnet_b0"]
BOOT_B = 2000
BOOT_SEED = 20261116
IMG_SIZE = 224


# =====================================================================
# Part 1 - statistics on the classification results
# =====================================================================
class Results:
    """Per-run metrics (index.csv) and per-image predictions (parquet)."""

    def __init__(self, results_dir: str | Path):
        self.dir = Path(results_dir)
        self.index = pd.read_csv(self.dir / "index.csv")
        ref = self._load(self.index.run_id.iloc[0])
        self.images = ref["image_id"].tolist()
        self.y = ref["y_true"].to_numpy()
        patients = ref["patient"].astype(str).to_numpy()
        self.patients, self.patient_idx = np.unique(patients, return_inverse=True)
        self.pos = np.where(self.y == 1)[0]
        self.neg = np.where(self.y == 0)[0]
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _load(self, run_id: str) -> pd.DataFrame:
        return pd.read_parquet(self.dir / "predictions" / f"{run_id}.parquet")

    def run(self, run_id: str):
        """(predicted label, malignant probability) in a fixed image order."""
        if run_id not in self._cache:
            d = self._load(run_id).set_index("image_id").loc[self.images]
            assert (d["y_true"].to_numpy() == self.y).all(), run_id
            self._cache[run_id] = (d["y_pred"].to_numpy(),
                                   d["y_prob"].to_numpy().astype(float))
        return self._cache[run_id]

    def runs(self, condition: str, arch: str, fraction: float | None = None):
        q = self.index[(self.index.condition == condition) & (self.index.arch == arch)]
        if fraction is not None:
            q = q[np.isclose(q.fraction, fraction)]
        return q.sort_values("seed")

    # ---- metrics with optional image weights (bootstrap) -------------
    def f1(self, pred, w):
        y = self.y
        tp = w @ ((y == 1) & (pred == 1)).astype(float)
        fp = w @ ((y == 0) & (pred == 1)).astype(float)
        fn = w @ ((y == 1) & (pred == 0)).astype(float)
        den = 2 * tp + fp + fn
        return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), np.nan)

    def auc(self, prob, w):
        sp, sn = prob[self.pos], prob[self.neg]
        c = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
        wp, wn = w[:, self.pos], w[:, self.neg]
        return np.einsum("bi,ij,bj->b", wp, c.astype(float), wn) / (wp.sum(1) * wn.sum(1))

    def metric(self, run_id, name, w=None):
        w = np.ones((1, len(self.y))) if w is None else w
        pred, prob = self.run(run_id)
        return self.f1(pred, w) if name == "f1" else self.auc(prob, w)

    def patient_weights(self, b, rng):
        """b bootstrap replicates of the test set, resampled by patient."""
        n = len(self.patients)
        counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(b)])
        return counts[:, self.patient_idx].astype(float)

    def check(self):
        """Recompute F1/AUC of every run from its predictions."""
        bad = sum(abs(self.metric(r.run_id, "f1")[0] - r.f1_mal) > 1e-6 or
                  abs(self.metric(r.run_id, "auc")[0] - r.auc) > 1e-6
                  for r in self.index.itertuples())
        print(f"test images={len(self.y)} malignant={len(self.pos)} patients={len(self.patients)}; "
              f"runs whose metrics differ from index.csv: {bad}/{len(self.index)}")


def holm(p):
    """Holm-Bonferroni adjusted p-values (NaN entries are left as NaN)."""
    p = np.asarray(p, float)
    adj = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    prev = 0.0
    for rank, i in enumerate(ok[np.argsort(p[ok])]):
        prev = max(prev, min((len(ok) - rank) * p[i], 1.0))
        adj[i] = prev
    return adj


def paired_test(a, b):
    """Paired t-test over seeds (+ Wilcoxon, 95% CI and Cohen's d_z)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    t, p = sps.ttest_rel(a, b)
    se = d.std(ddof=1) / np.sqrt(n)
    tc = sps.t.ppf(0.975, n - 1)
    try:
        wp = sps.wilcoxon(a, b).pvalue if not np.allclose(a, b) else 1.0
    except ValueError:
        wp = np.nan
    return dict(n_seeds=n, diff=d.mean(), ci_lo=d.mean() - tc * se, ci_hi=d.mean() + tc * se,
                cohen_dz=d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan,
                t=t, p=p, wilcoxon_p=wp)


def contrasts():
    """(family, arch, condition A, condition B, metric) for every reported test."""
    rows = []
    for m in ("f1", "auc"):
        # Table IV: proposed method against each control, all four backbones
        for b in (REAL, N_MATCHED, CLASSIC):
            for arch in ARCHS:
                rows.append((f"tableIV_{m}_vs_{b}", arch, PROPOSED, b, m))
    # Table V: ablation with the negative controls (F1, 8 tests, Holm)
    for arch in ABLATION_ARCHS:
        for ctrl in (SHUFFLED_MASK, INVERTED_LABEL):
            for b in (PROPOSED, REAL):
                rows.append(("tableV_f1", arch, ctrl, b, "f1"))
    return rows


def run_stats(res: Results):
    out = []
    for fam, arch, ca, cb, m in contrasts():
        ra, rb = res.runs(ca, arch), res.runs(cb, arch)
        seeds = sorted(set(ra.seed) & set(rb.seed))
        if not seeds:
            continue
        col = "f1_mal" if m == "f1" else "auc"
        a = ra.set_index("seed").loc[seeds, col]
        b = rb.set_index("seed").loc[seeds, col]
        out.append(dict(family=fam, arch=NICE[arch], a=ca, b=cb, metric=m, **paired_test(a, b)))
    df = pd.DataFrame(out)
    df["p_holm"] = df.groupby("family")["p"].transform(lambda s: holm(s.to_numpy()))
    # Table VI: quantity sweep (DenseNet-121), each fraction vs real-only, plus linear trend
    sweep = res.index[(res.index.condition == SWEEP)]
    rows = []
    if len(sweep):
        arch = sweep.arch.iloc[0]
        base = res.runs(REAL, arch).set_index("seed")
        for fr in sorted(sweep.fraction.unique()):
            s = res.runs(SWEEP, arch, fr).set_index("seed")
            seeds = sorted(set(s.index) & set(base.index))
            for m, col in (("f1", "f1_mal"), ("auc", "auc")):
                rows.append(dict(family=f"tableVI_{m}", arch=NICE[arch], a=f"sweep_{fr:.2f}", b=REAL,
                                 metric=m, **paired_test(s.loc[seeds, col], base.loc[seeds, col])))
        sw = pd.DataFrame(rows)
        sw["p_holm"] = sw.groupby("family")["p"].transform(lambda s: holm(s.to_numpy()))
        trend = []
        for m, col in (("f1", "f1_mal"), ("auc", "auc")):
            lr = sps.linregress(sweep.fraction, sweep[col])
            trend.append(dict(metric=m, slope=lr.slope, p=lr.pvalue, r=lr.rvalue))
        pd.DataFrame(trend).to_csv(OUT / "tableVI_linear_trend.csv", index=False)
        df = pd.concat([df, sw], ignore_index=True)
    df.to_csv(OUT / "paired_tests_holm.csv", index=False)
    print(df[["family", "arch", "a", "b", "diff", "p", "p_holm"]].to_string(index=False))


def run_bootstrap(res: Results, b=BOOT_B, seed=BOOT_SEED):
    """Patient-level paired bootstrap of the seed-averaged difference (Fig. 7)."""
    rng = np.random.default_rng(seed)
    w = res.patient_weights(b, rng)
    out = []
    for fam, arch, ca, cb, m in contrasts():
        ra, rb = res.runs(ca, arch), res.runs(cb, arch)
        seeds = sorted(set(ra.seed) & set(rb.seed))
        if not seeds:
            continue
        ida = ra.set_index("seed").loc[seeds, "run_id"]
        idb = rb.set_index("seed").loc[seeds, "run_id"]
        da = np.stack([res.metric(r, m, w) for r in ida])
        db = np.stack([res.metric(r, m, w) for r in idb])
        diff = da - db                                   # (seeds, B)
        row = dict(family=fam, arch=NICE[arch], a=ca, b=cb, metric=m)
        # one level: patients resampled, seed average kept fixed
        # two levels: patients and seeds resampled (Table IV)
        pick = rng.integers(0, diff.shape[0], size=(diff.shape[1], diff.shape[0]))
        two = np.array([diff[pick[k], k].mean() for k in range(diff.shape[1])])
        for tag, dist in (("patients", diff.mean(0)), ("patients_seeds", two)):
            lo, hi = np.nanpercentile(dist, [2.5, 97.5])
            row.update({f"mean_{tag}": np.nanmean(dist), f"ci_lo_{tag}": lo, f"ci_hi_{tag}": hi,
                        f"p_{tag}": min(2 * min((dist <= 0).mean(), (dist >= 0).mean()), 1.0),
                        f"frac_positive_{tag}": (dist > 0).mean()})
        out.append(row)
    df = pd.DataFrame(out)
    df.to_csv(OUT / "patient_bootstrap.csv", index=False)
    print(df.to_string(index=False))


def run_gains(res: Results):
    """Gain of the proposed condition over real-only data, by architecture (Table VII)."""
    rows = []
    for arch in ARCHS:
        a = res.runs(PROPOSED, arch).set_index("seed")
        b = res.runs(REAL, arch).set_index("seed")
        seeds = sorted(set(a.index) & set(b.index))
        for col in ("f1_mal", "auc"):
            d = a.loc[seeds, col] - b.loc[seeds, col]
            rows.append(dict(arch=NICE[arch], metric=col, real=b.loc[seeds, col].mean(),
                             proposed=a.loc[seeds, col].mean(), gain_pp=100 * d.mean(),
                             gain_sd_pp=100 * d.std(ddof=1), seeds_with_gain=int((d > 0).sum()), n_seeds=len(d)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gain_by_architecture.csv", index=False)
    print(df.to_string(index=False))


def run_errors(res: Results):
    """Test images misclassified by every seed of a condition (persistent errors, Fig. 9)."""
    rows = []
    for (cond, arch), g in res.index[res.index.condition != SWEEP].groupby(["condition", "arch"]):
        wrong = np.stack([res.run(r)[0] != res.y for r in g.run_id])     # (seeds, images)
        frac = wrong.mean(0)
        for i in np.where(frac == 1.0)[0]:
            rows.append(dict(condition=cond, arch=NICE.get(arch, arch), image_id=res.images[i],
                             y_true=int(res.y[i]), error=("false negative" if res.y[i] == 1 else "false positive"),
                             n_seeds=len(g)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "persistent_errors.csv", index=False)
    if len(df):
        print(df.groupby(["condition", "arch", "error"]).size().rename("images").to_string())


# =====================================================================
# Part 2 - image-based generator analyses
# =====================================================================
def load_gray(path, size=IMG_SIZE):
    from PIL import Image
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.BICUBIC),
                      dtype=np.float32) / 255.0


def load_mask(path, size=IMG_SIZE):
    from PIL import Image
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.NEAREST)) > 127


def read_manifest(path):
    m = pd.read_csv(path)
    need = {"path", "mask_path", "label", "split"}
    missing = need - set(m.columns)
    if missing:
        raise SystemExit(f"manifest is missing columns: {sorted(missing)}")
    return m


def run_pixel(manifest):
    """Max SSIM (7x7) and min RMSE of each image to all training images (Fig. 5a)."""
    from skimage.metrics import structural_similarity as ssim
    train = manifest[manifest.split == "train"]
    tr = np.stack([load_gray(p) for p in train.path])
    rows = []
    for split in ("synthetic", "holdout"):
        for r in manifest[manifest.split == split].itertuples():
            x = load_gray(r.path)
            rmse = np.sqrt(((tr - x) ** 2).mean(axis=(1, 2)))
            s = np.array([ssim(x, t, win_size=7, data_range=1.0) for t in tr])
            rows.append(dict(split=split, path=r.path, label=r.label, max_ssim=s.max(),
                             nn_ssim=train.path.iloc[int(s.argmax())], min_rmse=rmse.min(),
                             nn_rmse=train.path.iloc[int(rmse.argmin())]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pixel_memorization.csv", index=False)
    summ = df.groupby("split")[["max_ssim", "min_rmse"]].describe(percentiles=[.01, .5, .99])
    summ.to_csv(OUT / "pixel_memorization_summary.csv")
    hold = df[df.split == "holdout"]
    syn = df[df.split == "synthetic"]
    print(f"synthetic samples with max SSIM above the hold-out maximum: "
          f"{(syn.max_ssim > hold.max_ssim.max()).sum()}; with min RMSE below the hold-out minimum: "
          f"{(syn.min_rmse < hold.min_rmse.min()).sum()}")


def lesion_contrast(img, mask, ring=12):
    """(mu_ring - mu_mask) / sigma_ring with a ring of `ring` pixels around the mask."""
    from scipy.ndimage import binary_dilation
    if mask.sum() == 0:
        return np.nan
    dil = binary_dilation(mask, iterations=ring)
    band = dil & ~mask
    s = img[band].std()
    return (img[band].mean() - img[mask].mean()) / s if s > 0 else np.nan


def run_contrast(manifest):
    """Lesion-omission assessment over the whole synthetic pool (Fig. 5b)."""
    rows = [dict(split=r.split, label=r.label, path=r.path,
                 contrast=lesion_contrast(load_gray(r.path), load_mask(r.mask_path)))
            for r in manifest[manifest.split.isin(["train", "synthetic"])].itertuples()]
    df = pd.DataFrame(rows)
    thr = np.nanpercentile(df[df.split == "train"].contrast, 5)
    df["omission"] = (df.split == "synthetic") & (df.contrast < thr)
    df.to_csv(OUT / "lesion_contrast.csv", index=False)
    syn = df[df.split == "synthetic"]
    print(f"threshold (5th percentile of real training lesions) = {thr:.3f}")
    print(f"omissions: {syn.omission.sum()} of {len(syn)} ({100 * syn.omission.mean():.1f}%)")
    print(syn.groupby("label").omission.mean().rename("omission rate").to_string())


def run_generators(manifest, device="cuda", n_matched=400, repeats=200, per_class_ref=424,
                   per_class_syn=200, seed=0):
    """Generator fidelity table (Table II): FID, KID and precision/recall for each generator,
    full pool and matched N, real-vs-real floor, and per-class metrics.
    Synthetic rows of the manifest need a `generator` column
    (e.g. unconditional | class | class_mask)."""
    from busbra_synth.evaluation.distribution import FrechetInceptionDistance, KernelInceptionDistance
    from busbra_synth.evaluation.features import InceptionFeatureExtractor
    from busbra_synth.evaluation.manifold import ManifoldPrecisionRecall
    ext = InceptionFeatureExtractor(device=device)
    fid, kid, pr = FrechetInceptionDistance(), KernelInceptionDistance(), ManifoldPrecisionRecall(k=5)
    rng = np.random.default_rng(seed)
    tr = manifest[manifest.split == "train"].reset_index(drop=True)
    f_tr = ext.extract(list(tr.path))
    syn = manifest[manifest.split == "synthetic"].copy()
    if "generator" not in syn.columns:
        syn["generator"] = "class_mask"
    rows = []

    def score(name, ref, x, n_used, reps=1):
        fids, kids = [], []
        for _ in range(reps):
            sub = x if len(x) == n_used else x[rng.choice(len(x), n_used, replace=False)]
            fids.append(fid.compute(ref, sub))
            k = kid.compute(ref, sub)
            kids.append(next((v for key, v in k.items() if "mean" in key or key == "kid"), np.nan))
        p = pr.compute(ref, x if len(x) == n_used else x[rng.choice(len(x), n_used, replace=False)])
        rows.append(dict(set=name, n=n_used, fid=np.mean(fids), fid_sd=np.std(fids), kid=np.nanmean(kids),
                         precision=p["precision"], recall=p["recall"]))

    for gen, g in syn.groupby("generator"):
        f_g = ext.extract(list(g.path))
        score(f"{gen} (full pool)", f_tr, f_g, len(f_g))
        if len(f_g) > n_matched:
            score(f"{gen} (matched N)", f_tr, f_g, n_matched, reps=repeats)
        for lab, cname in ((0, "benign"), (1, "malignant")):
            ref_idx = np.where(tr.label == lab)[0]
            ref_idx = rng.choice(ref_idx, min(per_class_ref, len(ref_idx)), replace=False)
            fg = ext.extract(list(g[g.label == lab].path))
            if len(fg):
                score(f"{gen} {cname}", f_tr[ref_idx], fg, min(per_class_syn, len(fg)))
    # real-vs-real floor: n_matched real training images against the remaining ones
    perm = rng.permutation(len(f_tr))
    score("real vs real floor", f_tr[perm[n_matched:]], f_tr[perm[:n_matched]], n_matched)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "generator_table.csv", index=False)
    print(df.to_string(index=False))


def run_fidn(manifest, device="cuda", n_values=(100, 200, 400, 800, 1284), repeats=200, seed=0):
    """FID/KID versus sample size N, matched-N comparison and real-vs-real floor (Fig. 4)."""
    from busbra_synth.evaluation.distribution import FrechetInceptionDistance, KernelInceptionDistance
    from busbra_synth.evaluation.features import InceptionFeatureExtractor
    ext = InceptionFeatureExtractor(device=device)
    tr = manifest[manifest.split == "train"]
    syn = manifest[manifest.split == "synthetic"]
    f_tr = ext.extract(list(tr.path))
    f_syn = ext.extract(list(syn.path))
    fid, kid = FrechetInceptionDistance(), KernelInceptionDistance()
    rng = np.random.default_rng(seed)
    rows = []
    for n in n_values:
        n = min(n, len(f_syn))
        reps = 1 if n == len(f_syn) else repeats
        vals = [fid.compute(f_tr, f_syn[rng.choice(len(f_syn), n, replace=False)]) for _ in range(reps)]
        rows.append(dict(set="synthetic_vs_train", n=n, fid_mean=np.mean(vals), fid_sd=np.std(vals)))
        if n < len(f_tr):  # real-vs-real floor: n real training images against the remaining ones
            fl = []
            for _ in range(min(reps, 50)):
                idx = rng.permutation(len(f_tr))
                fl.append(fid.compute(f_tr[idx[n:]], f_tr[idx[:n]]))
            rows.append(dict(set="real_vs_real_floor", n=n, fid_mean=np.mean(fl), fid_sd=np.std(fl)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fid_vs_n.csv", index=False)
    k = kid.compute(f_tr, f_syn)
    pd.DataFrame([k]).to_csv(OUT / "kid_full_pool.csv", index=False)
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for name, g in df.groupby("set"):
            ax.errorbar(g.n, g.fid_mean, yerr=g.fid_sd, marker="o", capsize=3, label=name)
        ax.set_xlabel("number of samples N")
        ax.set_ylabel("FID")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "fid_vs_n.png", dpi=300)
    except ImportError:
        pass
    print(df.to_string(index=False))


# =====================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis", choices=["stats", "bootstrap", "gains", "errors", "generators", "pixel", "contrast", "fidn", "all"])
    ap.add_argument("--results", default="results", help="folder with index.csv and predictions/")
    ap.add_argument("--manifest", default="data/manifest.csv", help="image manifest (see docstring)")
    ap.add_argument("--device", default="cuda", help="device for the InceptionV3 features (fidn)")
    ap.add_argument("--bootstrap-reps", type=int, default=BOOT_B)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    todo = ["stats", "bootstrap", "gains", "errors", "generators", "pixel", "contrast", "fidn"] if args.analysis == "all" else [args.analysis]
    if {"stats", "bootstrap", "gains", "errors"} & set(todo):
        res = Results(args.results)
        res.check()
        if "gains" in todo:
            run_gains(res)
        if "errors" in todo:
            run_errors(res)
        if "stats" in todo:
            run_stats(res)
        if "bootstrap" in todo:
            run_bootstrap(res, b=args.bootstrap_reps)
    if {"generators", "pixel", "contrast", "fidn"} & set(todo):
        man = read_manifest(args.manifest)
        if "generators" in todo:
            run_generators(man, device=args.device)
        if "pixel" in todo:
            run_pixel(man)
        if "contrast" in todo:
            run_contrast(man)
        if "fidn" in todo:
            run_fidn(man, device=args.device)
    print(f"outputs written to {OUT.resolve()}")


if __name__ == "__main__":
    main()
