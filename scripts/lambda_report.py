"""Summarize a lambda-suite campaign: how optimizers rank as lambda changes.

Reads ``<results>/runs/<optimizer>/runs.csv`` (written by
``hpc/lambda_suite.slurm``) and writes into ``<results>``:

    runs.csv           every run, all optimizers together
    by_lambda.csv      per (lambda, optimizer): rates of fitting, generalizing and
                       grokking, final accuracies, and the mean rank by objective
    per_problem.csv    per (problem, instance): which optimizers fit / generalized

Objectives are only ever compared within one problem instance, because lambda is
part of the objective.  The outcomes are read off the incumbent (lowest-f point so
far): ``fits`` = it reached 99% train accuracy, ``generalizes`` = it reached 95%
test accuracy, at any time in the run; ``groks`` = the latter at least twice as late.

    python scripts/lambda_report.py results/lambda_v1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

INSTANCE = ["problem", "instance"]


def load_runs(results: Path) -> pd.DataFrame:
    paths = sorted((results / "runs").glob("*/runs.csv"))
    if not paths:
        raise SystemExit(f"No runs under {results}/runs/*/runs.csv.")
    runs = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    runs["fits"] = runs["t_fit"].notna()
    runs["generalizes"] = runs["t_gen"].notna()
    return runs


def by_lambda(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (lambda, optimizer)."""
    # Rank the per-instance medians: repetitions are not independent problems.
    med = runs.groupby([*INSTANCE, "reg_strength", "optimizer"], as_index=False)[
        "final_objective"
    ].median()
    med["rank_objective"] = med.groupby(INSTANCE)["final_objective"].rank()
    keys = ["reg_strength", "optimizer"]
    table = runs.groupby(keys).agg(
        runs=("fits", "size"),
        fits=("fits", "mean"),
        generalizes=("generalizes", "mean"),
        groks=("grokked", "mean"),
        final_train_accuracy=("final_train_accuracy", "mean"),
        final_test_accuracy=("final_test_accuracy", "mean"),
        aocc_test_accuracy=("aocc_test_accuracy", "mean"),
    )
    table["rank_objective"] = med.groupby(keys)["rank_objective"].mean()
    return table.reset_index()


def per_problem(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per problem instance: share of each optimizer's runs that succeed."""
    keys = [*INSTANCE, "p", "n_variables", "reg_strength"]
    wide = runs.pivot_table(
        index=keys, columns="optimizer", values=["fits", "generalizes"], aggfunc="mean"
    )
    wide.columns = [f"{metric}_{opt}" for metric, opt in wide.columns]
    for metric in ("fits", "generalizes"):
        cols = [c for c in wide if c.startswith(f"{metric}_")]
        wide[f"any_{metric}"] = (wide[cols] > 0).any(axis=1)
    return wide.reset_index()


def missed_by(table: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Per lambda: instances ``reference`` never solves that another optimizer does."""
    rows = []
    for reg, group in table.groupby("reg_strength"):
        row = {"reg_strength": reg, "instances": len(group)}
        for metric in ("fits", "generalizes"):
            missed = group[f"{metric}_{reference}"] == 0
            row[f"{metric}: {reference} never, another does"] = int(
                (missed & group[f"any_{metric}"]).sum()
            )
            row[f"{metric}: nobody"] = int((~group[f"any_{metric}"]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, help="OUT_DIR of hpc/lambda_suite.slurm")
    parser.add_argument("--reference", default="adam", help="whose misses to count")
    args = parser.parse_args()

    runs = load_runs(args.results)
    summary, problems = by_lambda(runs), per_problem(runs)
    runs.to_csv(args.results / "runs.csv", index=False)
    summary.to_csv(args.results / "by_lambda.csv", index=False)
    problems.to_csv(args.results / "per_problem.csv", index=False)

    print("Per lambda and optimizer (rank 1 = lowest objective):")
    print(summary.round(3).to_string(index=False))
    if args.reference in set(runs["optimizer"]):
        print(f"\nProblem instances {args.reference} misses:")
        print(missed_by(problems, args.reference).to_string(index=False))


if __name__ == "__main__":
    main()
