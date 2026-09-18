"""One run, end to end: build the condition, train, evaluate, persist.

`RunExecutor` is the single place where a run is assembled, so the grid, the
sweep and the ablations cannot drift apart: they all call the same method with
different arguments. It also owns the skip decision, which is what lets an
interrupted 310-run study resume exactly where it stopped.
"""
from __future__ import annotations

from tqdm.auto import tqdm

from .data.splits import SplitFrames
from .persistence import ResultStore, RunId
from .training.budget import StepBudget
from .training.conditions import ConditionRegistry
from .training.trainer import ClassifierTrainer


class RunExecutor:
    """Runs one (condition, backbone, seed) combination, or skips it."""

    def __init__(self, config, dataset_paths, registry: ConditionRegistry,
                 trainer: ClassifierTrainer, store: ResultStore):
        self.config = config
        self.dataset_paths = dataset_paths
        self.registry = registry
        self.trainer = trainer
        self.store = store

    def run_condition(self, condition: str, arch: str, seed: int, frames: SplitFrames,
                      pools: dict, budget: StepBudget) -> RunId | None:
        """Returns the run id, or None when the run already existed."""
        run_id = RunId(condition, arch, seed)
        if self.store.exists(run_id):
            tqdm.write(f"[skip] {run_id} (already persisted)")
            return None

        built = self.registry.build(condition, frames.train, seed, pools)
        outcome = self.trainer.train(built.dataset, frames.val, frames.test, arch, seed, budget)
        self.store.save(run_id, outcome, built.metadata)
        self._report(run_id, built.metadata, outcome)
        return run_id

    def run_sweep_point(self, fraction: float, arch: str, seed: int, frames: SplitFrames,
                        pools: dict, budget: StepBudget) -> RunId | None:
        run_id = RunId.sweep(arch, seed, fraction)
        if self.store.exists(run_id):
            tqdm.write(f"[skip] {run_id} (already persisted)")
            return None

        built = self.registry.sweep_builder(fraction).build(frames.train, seed, pools)
        outcome = self.trainer.train(built.dataset, frames.val, frames.test, arch, seed, budget)
        self.store.save(run_id, outcome, built.metadata, extra_fields={"fraction": fraction})
        self._report(run_id, built.metadata, outcome)
        return run_id

    @staticmethod
    def _report(run_id: RunId, metadata: dict, outcome) -> None:
        tqdm.write(
            f"[done] {run_id} | N={metadata['n_total']} | {outcome.test_metrics} | "
            f"{outcome.train_time_s:.0f}s"
        )
