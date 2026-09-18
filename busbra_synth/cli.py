"""Command-line entry point, for running the pipeline outside a notebook.

    python -m busbra_synth --list
    python -m busbra_synth --stage data
    python -m busbra_synth --all --config config.yaml

The notebook and the CLI drive the same `TrainingPipeline`, so a run started in
one can be continued in the other -- useful when a long grid should outlive the
session that began it.
"""
from __future__ import annotations

import argparse
import sys

from .pipeline import TrainingPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="busbra_synth",
        description="Conditional diffusion-based synthetic augmentation for breast ultrasound.",
    )
    parser.add_argument("--config", default=None,
                        help="Path to config.yaml (default: the one at the project root).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Run every stage in order.")
    group.add_argument("--stage", action="append", metavar="NAME",
                       help="Run this stage (repeatable). Prerequisites run automatically.")
    group.add_argument("--list", action="store_true", help="List the stages and exit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pipeline = TrainingPipeline(config_path=args.config)

    if args.list:
        print(pipeline.summary().to_string(index=False))
        return 0

    if args.all:
        pipeline.run_all()
        return 0

    for stage in args.stage:
        if stage not in pipeline.stage_names:
            print(f"Unknown stage {stage!r}. Stages: {', '.join(pipeline.stage_names)}",
                  file=sys.stderr)
            return 2
        pipeline.run(stage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
