"""Distribution-level generator metrics: FID and unbiased KID.

Both are reported because they fail differently at this sample size. FID
estimates a 2048x2048 covariance from roughly a thousand images and is biased
upward when it cannot; KID is a U-statistic with no such bias and comes with a
spread across resamplings, so it is the one to trust when the two disagree.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg


class FrechetInceptionDistance:
    """Frechet distance between two Gaussians fitted to the feature sets.

    The matrix square root can pick up a small imaginary component from
    numerical error; taking the real part is standard and is safe because the
    product of two covariance matrices is positive semi-definite in exact
    arithmetic.
    """

    def compute(self, features_real: np.ndarray, features_synthetic: np.ndarray) -> float:
        mu_real, mu_synth = features_real.mean(0), features_synthetic.mean(0)
        cov_real = np.cov(features_real, rowvar=False)
        cov_synth = np.cov(features_synthetic, rowvar=False)

        cov_mean = linalg.sqrtm(cov_real @ cov_synth)
        if np.iscomplexobj(cov_mean):
            cov_mean = cov_mean.real

        diff = mu_real - mu_synth
        return float(diff @ diff + np.trace(cov_real + cov_synth - 2 * cov_mean))


class KernelInceptionDistance:
    """Unbiased KID (Binkowski et al., 2018), polynomial kernel of degree 3.

    Estimated over repeated equal-sized subsets of both feature sets; the mean
    is the estimate and the standard deviation across subsets reports how stable
    it is. Unlike FID, this stays unbiased at the sample sizes available here.
    """

    KERNEL_DEGREE = 3

    def __init__(self, subset_size: int = 100, n_subsets: int = 100, seed: int = 0):
        self.subset_size = subset_size
        self.n_subsets = n_subsets
        self.seed = seed

    def compute(self, features_real: np.ndarray, features_synthetic: np.ndarray) -> dict:
        rng = np.random.default_rng(self.seed)
        m = min(self.subset_size, len(features_real), len(features_synthetic))
        estimates = []

        for _ in range(self.n_subsets):
            real = features_real[rng.choice(len(features_real), size=m, replace=False)]
            synth = features_synthetic[rng.choice(len(features_synthetic), size=m, replace=False)]

            k_rr = self._kernel(real, real)
            k_ss = self._kernel(synth, synth)
            k_rs = self._kernel(real, synth)
            # Dropping the diagonals is what makes the estimator unbiased: a
            # sample's similarity to itself carries no information about the
            # distributions being compared.
            np.fill_diagonal(k_rr, 0)
            np.fill_diagonal(k_ss, 0)

            mmd_squared = (k_rr.sum() / (m * (m - 1))
                           + k_ss.sum() / (m * (m - 1))
                           - 2 * k_rs.mean())
            estimates.append(mmd_squared)

        estimates = np.array(estimates)
        return {
            "kid_mean": float(estimates.mean()),
            "kid_std": float(estimates.std()),
            "subset_size": m,
            "n_subsets": self.n_subsets,
        }

    def _kernel(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x @ y.T / x.shape[1] + 1.0) ** self.KERNEL_DEGREE

    @classmethod
    def from_config(cls, config) -> "KernelInceptionDistance":
        return cls(subset_size=config.generator_eval.kid_subset_size,
                   n_subsets=config.generator_eval.kid_n_subsets)
