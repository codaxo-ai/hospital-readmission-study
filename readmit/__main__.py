"""CLI: python -m readmit {fetch,prepare,train,evaluate,iterate,figures,final,all}."""

from __future__ import annotations

import argparse
import sys

from threadpoolctl import threadpool_limits

from . import evaluate, figures, final, iterate, prepare, train
from .fetch import FetchError, fetch
from .paths import MissingInputError, layout

STEPS = ("fetch", "prepare", "train", "evaluate", "iterate", "figures", "final")


def run_step(step: str, paths, save_weights: bool = False) -> None:
    if step == "fetch":
        fetch(paths.raw)
    elif step == "prepare":
        prepare.run(paths)
    elif step == "train":
        train.run(paths, save_weights=save_weights)
    elif step == "evaluate":
        evaluate.run(paths)
    elif step == "iterate":
        iterate.run(paths)
    elif step == "figures":
        figures.run(paths)
    elif step == "final":
        final.run(paths)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m readmit",
        description="30-day readmission study on the public UCI Diabetes 130-US Hospitals data set.",
    )
    parser.add_argument("command", choices=[*STEPS, "all"], help="step to run; 'all' runs the whole chain")
    parser.add_argument("--out", help="write work files, results/ and figures/ under this folder "
                                      "instead of the default places")
    parser.add_argument("--raw", help="folder that holds the downloaded data (default: data/raw)")
    parser.add_argument("--save-weights", action="store_true",
                        help="also save both fitted models with joblib to data/models/ (off by default)")
    args = parser.parse_args(argv)
    if args.save_weights and args.command not in ("train", "all"):
        parser.error("--save-weights needs `train` or `all`")
    paths = layout(args.out, args.raw)
    steps = STEPS if args.command == "all" else (args.command,)
    try:
        # One thread for the numeric libraries, so every run gives the same bytes.
        with threadpool_limits(limits=1):
            for step in steps:
                print(f"== {step}")
                run_step(step, paths, save_weights=args.save_weights)
    except (FetchError, MissingInputError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
