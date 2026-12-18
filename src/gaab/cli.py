"""Command-line entry points: ``python -m gaab.cli <command>``.

screen      run the gradient reference over a candidate grid and write a
            curated suite containing only the problems that grok
multistart  re-screen a suite from several starting points and keep the
            problems that grok from most of them
run         benchmark one or more optimizers on a suite, writing CSVs
analyze     turn a results directory into tables and figures
suite       describe a curated suite
optimizers  list the registered optimizers
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from gaab.commands import (
    cmd_analyze,
    cmd_multistart,
    cmd_optimizers,
    cmd_run,
    cmd_screen,
    cmd_suite,
)


def _add_suite_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--suite",
        default=None,
        help="Path to a curated suite JSON (default: shipped suite).",
    )
    parser.add_argument(
        "--instances",
        type=int,
        nargs="+",
        default=None,
        help="Override the instance ids to use.",
    )
    parser.add_argument(
        "--problems",
        nargs="+",
        default=None,
        help="Only run problems whose name contains one of these substrings.",
    )
    parser.add_argument(
        "--max-dimension",
        type=int,
        default=None,
        help="Skip problems with more than this many parameters.",
    )


def build_parser() -> argparse.ArgumentParser:
    from gaab.optimizers import DEFAULT_BENCHMARK_OPTIMIZERS

    parser = argparse.ArgumentParser(prog="gaab", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("screen", help="curate a suite of problems that actually grok")
    s.add_argument("--preset", default="default", help="candidate grid: quick | default | full")
    s.add_argument("--instances", type=int, nargs="+", default=[1, 2, 3])
    s.add_argument("--steps", type=int, default=60_000, help="Adam steps per screening run")
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--eval-every", type=int, default=250)
    s.add_argument("--train-threshold", type=float, default=0.99)
    s.add_argument("--test-threshold", type=float, default=0.95)
    s.add_argument(
        "--early-factor",
        type=float,
        default=2.0,
        help="minimum t_gen / t_fit ratio to count as grokking",
    )
    s.add_argument(
        "--min-fraction",
        type=float,
        default=1 / 3,
        help="fraction of instances that must grok to keep a problem",
    )
    s.add_argument(
        "--keep-all-instances",
        action="store_true",
        help="keep every instance of a surviving problem, not just the grokking ones",
    )
    s.add_argument(
        "--max-dimension",
        type=int,
        default=None,
        help="dimension ceiling (default: the preset's own)",
    )
    s.add_argument("--jobs", type=int, default=1)
    s.add_argument("--out", default="suites/grokking_v1.json")
    s.add_argument("--output-dir", default="results")
    s.add_argument("--plots", action="store_true")
    s.set_defaults(func=cmd_screen)

    k = sub.add_parser("multistart", help="keep the problems that grok from most starting points")
    _add_suite_args(k)
    k.add_argument("--starts", type=int, default=10, help="fresh initializations per instance")
    k.add_argument(
        "--min-rate",
        type=float,
        default=0.6,
        help="keep an instance if at least this fraction of its starts grok",
    )
    k.add_argument("--steps", type=int, default=60_000, help="Adam steps per run")
    k.add_argument("--jobs", type=int, default=1)
    k.add_argument("--out", required=True, help="path for the filtered suite JSON")
    k.add_argument(
        "--output-dir",
        default="results/multistart",
        help="where the CSVs go; runs already saved there are reused",
    )
    k.set_defaults(func=cmd_multistart)

    r = sub.add_parser("run", help="benchmark optimizers on a curated suite")
    r.add_argument(
        "--optimizer",
        nargs="+",
        default=list(DEFAULT_BENCHMARK_OPTIMIZERS),
        help="optimizers to run (default: the experiment roster, without de/random_search)",
    )
    r.add_argument("--budget", type=int, default=60_000)
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument(
        "--x0",
        default="init",
        choices=["init", "uniform", "zeros"],
        help="starting point: the network's own init, uniform in box, or zeros",
    )
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument(
        "--ioh-logs",
        action="store_true",
        help="also write IOHprofiler-format logs for IOHanalyzer",
    )
    r.add_argument("--output-dir", default="results/benchmark")
    r.add_argument("--plots", action="store_true")
    _add_suite_args(r)
    r.set_defaults(func=cmd_run)

    a = sub.add_parser("analyze", help="tables and figures from a results directory")
    a.add_argument("--results", default="results/benchmark")
    a.add_argument("--out", default=None, help="figure directory (default: <results>/figures)")
    a.add_argument(
        "--target",
        type=float,
        default=None,
        help="test-accuracy target for the ERT figure (default: hardest one reached)",
    )
    a.add_argument(
        "--suite",
        default=None,
        help="suite JSON for the per-problem landscape figures (default: shipped)",
    )
    a.add_argument(
        "--landscape",
        dest="landscape",
        action="store_true",
        default=True,
        help="render a landscape figure per problem (default: on)",
    )
    a.add_argument(
        "--no-landscape",
        dest="landscape",
        action="store_false",
        help="skip the per-problem landscape figures",
    )
    a.add_argument("--landscape-jobs", type=int, default=4)
    a.set_defaults(func=cmd_analyze)

    d = sub.add_parser("suite", help="describe a curated suite")
    _add_suite_args(d)
    d.set_defaults(func=cmd_suite)

    o = sub.add_parser("optimizers", help="list registered optimizers")
    o.set_defaults(func=cmd_optimizers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
