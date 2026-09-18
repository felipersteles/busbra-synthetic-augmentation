"""Automatic consistency checks over what was actually persisted (Section 8).

These do not test the code; they test the *results*. Each one takes a property
the design claims and verifies it against `results/`, then fails loudly rather
than letting the manuscript quote a number the files do not support.

The checks are separate classes because each is an independent claim, and
because each owns its own failure list -- a shared list would let one check's
failures change another's verdict.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

from .data.splits import DatasetSplits
from .persistence import ResultStore

METRIC_TOLERANCE = 1e-3
"""Endpoint and identity comparisons are made to three decimals: the numbers are
reported to that precision, and cuDNN is deterministic but not bit-reproducible
across driver versions."""


class ConsistencyError(Exception):
    """At least one consistency check failed."""


@dataclass
class CheckResult:
    """The outcome of one check: its narrative, and what went wrong."""

    title: str
    lines: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures

    def render(self) -> str:
        body = "\n".join(self.lines)
        return f"### {self.title}\n\n{body}\n"


@dataclass(frozen=True)
class ValidationContext:
    """Everything the checks read: the index, the split, and the store."""

    index: pd.DataFrame
    splits: DatasetSplits
    store: ResultStore


class ConsistencyCheck(ABC):
    """One verifiable claim about the persisted results."""

    title: ClassVar[str]

    def __init__(self, config):
        self.config = config

    @abstractmethod
    def run(self, context: ValidationContext) -> CheckResult:
        ...

    def _result(self) -> CheckResult:
        return CheckResult(title=self.title)


class F1IdentityCheck(ConsistencyCheck):
    """F1 = 2PR/(P+R) must hold within every individual run.

    It holds per run because all three come from one confusion matrix. It does
    *not* hold for seed-averaged values -- the mean of F1 is not the harmonic
    mean of the means -- and that distinction is stated in the report because it
    is an easy way to misread the results table.
    """

    title = "F1 = 2PR/(P+R) within each individual run"

    def run(self, context: ValidationContext) -> CheckResult:
        result = self._result()
        for _, row in context.index.iterrows():
            precision, recall, f1 = row["prec_mal"], row["recall_mal"], row["f1_mal"]
            expected = 2 * precision * recall / max(precision + recall, 1e-9)
            if abs(expected - f1) > METRIC_TOLERANCE:
                result.failures.append(
                    f"Inconsistent F1 in {row['run_id']}: reported={f1:.4f} expected={expected:.4f}"
                )

        result.lines.append(
            "OK: the identity holds in every individual run (one confusion matrix per run)."
            if result.passed else "FAILED: see the inconsistent runs listed above."
        )
        result.lines.append(
            "\n> **Note:** when P, R and F1 are averaged across seeds, the mean F1 is **not** "
            "the harmonic mean of the mean P and mean R. The identity holds per run only."
        )
        return result


class QuantitySweepEndpointsCheck(ConsistencyCheck):
    """The sweep endpoints must reproduce conditions 1 and 5.

    `fraction=0` is built from the same object as `real`, and `fraction=1` from
    the complete pool manifest in stored order, so at a given seed the two
    should agree to reporting precision. A divergence means the sweep is not
    measuring the same thing as the main grid, and the dose-response curve
    cannot be read against it.
    """

    title = "Quantity sweep: 0% == real, 100% == real_sintetico_1.5x"

    def run(self, context: ValidationContext) -> CheckResult:
        result = self._result()
        index = context.index
        sweep = index[index.condition == "quantity_sweep"]
        if sweep.empty:
            result.lines.append("NOTE: no sweep runs persisted yet; nothing to compare.")
            return result

        n_compared = 0
        for (arch, seed), rows in sweep.groupby(["arch", "seed"]):
            n_compared += self._compare_endpoint(
                result, index, rows, arch, seed, 0.0, "real", "0%")
            n_compared += self._compare_endpoint(
                result, index, rows, arch, seed, 1.0, "real_sintetico_1.5x", "100%")

        result.lines.append(
            f"OK: {n_compared} endpoint comparisons match conditions 1 and 5 within tolerance."
            if result.passed else "FAILED: see the divergences above."
        )
        return result

    def _compare_endpoint(self, result: CheckResult, index: pd.DataFrame, sweep_rows: pd.DataFrame,
                          arch: str, seed: int, fraction: float, condition: str, label: str) -> int:
        reference = index[(index.condition == condition) & (index.arch == arch) & (index.seed == seed)]
        endpoint = sweep_rows[np.isclose(sweep_rows.fraction, fraction)]
        if reference.empty or endpoint.empty:
            return 0
        delta = abs(reference.f1_mal.iloc[0] - endpoint.f1_mal.iloc[0])
        if delta >= METRIC_TOLERANCE:
            result.failures.append(
                f"fraction={label} != {condition} (arch={arch}, seed={seed}): delta f1={delta:.4f}"
            )
        return 1


class MatchedSampleSizeCheck(ConsistencyCheck):
    """Conditions 3 and 5 must hold the same number of training images.

    This is the identity the central comparison rests on. Both are sized from
    the same `TrainingTargets`, so a mismatch means the two conditions were
    built from different targets and their difference is not interpretable as
    "same N, different content".
    """

    title = "Matched N: oversample_n_pareado == real_sintetico_1.5x"

    def run(self, context: ValidationContext) -> CheckResult:
        result = self._result()
        index = context.index
        columns = ["arch", "seed", "n_total_train"]
        matched = index[index.condition == "oversample_n_pareado"][columns]
        synthetic = index[index.condition == "real_sintetico_1.5x"][columns]
        merged = matched.merge(synthetic, on=["arch", "seed"], suffixes=("_matched", "_synthetic"))

        for _, row in merged.iterrows():
            if row.n_total_train_matched != row.n_total_train_synthetic:
                result.failures.append(
                    f"N not matched (arch={row.arch}, seed={row.seed}): "
                    f"{row.n_total_train_matched} != {row.n_total_train_synthetic}"
                )

        if merged.empty:
            result.lines.append("NOTE: no comparable pair found yet (runs still pending).")
        else:
            result.lines.append(
                f"OK: identical total N across all {len(merged)} comparable runs."
                if result.passed else "FAILED: see the mismatches above."
            )
        return result


class TestCompositionCheck(ConsistencyCheck):
    """Every run must have been scored on the same fixed test partition.

    Read from the persisted predictions rather than from the split file: the
    claim is about what each run actually evaluated, which is exactly what a
    split file cannot tell you.
    """

    title = "Test composition identical in every run"

    def __init__(self, config):
        super().__init__(config)
        self.expected = config.data.expected_test_composition
        if self.expected:
            self.title = (f"Test composition ({self.expected['n_total']} = "
                          f"{self.expected['n_benign']} benign + "
                          f"{self.expected['n_malignant']} malignant) in every run")

    def run(self, context: ValidationContext) -> CheckResult:
        result = self._result()
        if not self.expected:
            result.lines.append(
                "SKIPPED: config.yaml declares no expected test composition."
            )
            return result

        wanted = (self.expected["n_total"], self.expected["n_benign"],
                  self.expected["n_malignant"])
        n_checked = 0
        for run_id in context.index.run_id:
            try:
                predictions = context.store.load_predictions(run_id)
            except FileNotFoundError:
                continue
            n_checked += 1
            n_total = len(predictions)
            n_malignant = int((predictions.y_true == 1).sum())
            n_benign = n_total - n_malignant
            if (n_total, n_benign, n_malignant) != wanted:
                result.failures.append(
                    f"Wrong test composition in {run_id}: n={n_total} "
                    f"benign={n_benign} malignant={n_malignant}"
                )

        result.lines.append(
            f"OK: {n_checked - len(result.failures)}/{n_checked} runs have the correct "
            f"test composition."
            if result.passed else f"FAILED: {len(result.failures)} runs with wrong composition."
        )
        return result


class PatientLeakageCheck(ConsistencyCheck):
    """No patient may appear in more than one partition.

    Ultrasound datasets carry several images per patient, so an image-level
    split would put the same anatomy on both sides and inflate every number in
    the study.
    """

    title = "No patient shared between train / validation / test"

    def run(self, context: ValidationContext) -> CheckResult:
        result = self._result()
        partitions = {name: set(context.splits[name].patients) for name in ("train", "val", "test")}
        names = list(partitions)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                shared = partitions[names[i]] & partitions[names[j]]
                if shared:
                    result.failures.append(
                        f"Leakage {names[i]} <-> {names[j]}: {sorted(shared)[:5]}"
                    )
        result.lines.append("OK: no shared patients." if result.passed
                            else "FAILED: see the leaks above.")
        return result


class MetricRangeCheck(ConsistencyCheck):
    """Metrics must lie in [0, 1], and NaN must be accounted for.

    NaN is legitimate for AUC when only one class is present in a subgroup, and
    illegitimate everywhere else; the count is reported rather than silently
    dropped so the distinction stays visible.
    """

    title = "Metrics within [0, 1], and no silent NaN"

    METRIC_COLUMNS = ("recall_mal", "prec_mal", "f1_mal", "acc", "specificity")

    def run(self, context: ValidationContext) -> CheckResult:
        result = self._result()
        index = context.index
        for column in self.METRIC_COLUMNS:
            values = index[column].dropna()
            out_of_range = int(((values < 0) | (values > 1)).sum())
            if out_of_range:
                result.failures.append(f"{out_of_range} values of {column} outside [0, 1]")

        n_nan = int(index[list(self.METRIC_COLUMNS)].isna().sum().sum())
        result.lines.append(
            f"OK: no metric outside [0, 1]; {n_nan} NaN found (acceptable only for AUC "
            f"when a single class is present)."
            if result.passed else "FAILED: see the out-of-range values above."
        )
        return result


class ConsistencyReport:
    """Renders the check results as Markdown."""

    TITLE = "# Consistency report"

    def __init__(self, results: list[CheckResult], n_runs: int):
        self.results = results
        self.n_runs = n_runs

    @property
    def failures(self) -> list[str]:
        return [failure for result in self.results for failure in result.failures]

    @property
    def passed(self) -> bool:
        return not self.failures

    def render(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        header = [
            self.TITLE, "",
            f"Runs verified: {self.n_runs}", "",
            f"**Overall status: {status}** ({len(self.failures)} problem(s))", "",
        ]
        if self.failures:
            header += ["## Failures", ""] + [f"- {f}" for f in self.failures] + [""]
        return "\n".join(header) + "\n".join(result.render() for result in self.results)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.render())
        return path


class ConsistencyChecker:
    """Runs every check and fails loudly if any of them did.

    Ordering follows the pipeline's own dependencies -- identities first, then
    cross-condition comparisons, then the data-level guarantees -- so the first
    failure reported is usually the most upstream cause.
    """

    CHECKS: tuple[type[ConsistencyCheck], ...] = (
        F1IdentityCheck,
        QuantitySweepEndpointsCheck,
        MatchedSampleSizeCheck,
        TestCompositionCheck,
        PatientLeakageCheck,
        MetricRangeCheck,
    )

    def __init__(self, config, paths, store: ResultStore):
        self.config = config
        self.paths = paths
        self.store = store

    def run(self, splits: DatasetSplits, raise_on_failure: bool = True) -> ConsistencyReport:
        index = self.store.load_index()
        output_path = self.paths.consistency_report

        if index.empty:
            report = ConsistencyReport([], n_runs=0)
            report.save(output_path)
            print(f"[validate] no runs found in {self.paths.index_csv}; nothing to check.")
            return report

        context = ValidationContext(index=index, splits=splits, store=self.store)
        results = [check(self.config).run(context) for check in self.CHECKS]
        report = ConsistencyReport(results, n_runs=len(index))
        report.save(output_path)

        if report.failures and raise_on_failure:
            raise ConsistencyError(
                f"{len(report.failures)} consistency check(s) failed. See {output_path}.\n"
                + "\n".join(report.failures[:10])
            )
        print(f"[validate] all checks passed. Report: {output_path}")
        return report
