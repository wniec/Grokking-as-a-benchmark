"""Implementations of the ``gaab`` subcommands; the parser lives in :mod:`gaab.cli`."""

from __future__ import annotations

import argparse
import os


def _load_suite(args):
    from gaab.suite import load_suite

    suite = load_suite(args.suite, instances=args.instances)
    specs = suite.specs
    if args.problems:
        specs = [s for s in specs if any(tok in s.name for tok in args.problems)]
    if args.max_dimension:
        specs = [s for s in specs if s.n_variables <= args.max_dimension]
    if not specs:
        raise SystemExit("No problems left after filtering.")
    suite.specs = specs
    return suite


def cmd_screen(args) -> int:
    from gaab.problem import GrokkingSuite
    from gaab.screening import AdamSettings, filter_specs, screen_specs
    from gaab.suite import candidate_specs

    specs = candidate_specs(args.preset, max_variables=args.max_dimension)
    dims = sorted(s.n_variables for s in specs)
    print(
        f"Screening {len(specs)} candidate problems x {len(args.instances)} instances "
        f"with {args.steps} Adam steps each.\n"
        f"Dimensions {dims[0]}-{dims[-1]} (median {dims[len(dims) // 2]}).\n"
    )

    settings = AdamSettings(steps=args.steps, lr=args.lr, eval_every=args.eval_every)
    reports = screen_specs(
        specs,
        instances=args.instances,
        settings=settings,
        train_threshold=args.train_threshold,
        test_threshold=args.test_threshold,
        early_factor=args.early_factor,
        jobs=args.jobs,
    )
    kept, spec_instances, summary = filter_specs(
        specs,
        reports,
        min_fraction=args.min_fraction,
        instance_level=not args.keep_all_instances,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    reports.to_csv(os.path.join(args.output_dir, "screening.csv"), index=False)
    summary.to_csv(os.path.join(args.output_dir, "screening_summary.csv"), index=False)

    print("\nVerdicts (modal, per problem):")
    print(summary["modal_verdict"].value_counts().to_string())

    if not kept:
        print(
            "\nNo candidate problem grokked, so no suite was written. "
            "Try more --steps, a lower --early-factor, or a wider --preset; "
            f"the per-run verdicts are in {args.output_dir}/screening.csv."
        )
        return 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    suite = GrokkingSuite(
        [s.with_id(i + 1) for i, s in enumerate(kept)],
        instances=list(args.instances),
        spec_instances=spec_instances,
    )
    suite.save(args.out)

    print(
        f"\nKept {len(kept)}/{len(specs)} problems ({len(suite)} problem instances) -> {args.out}"
    )

    if args.plots:
        from gaab.plots import plot_screening

        path = plot_screening(summary, os.path.join(args.output_dir, "screening.png"))
        print(f"Wrote {path}")
    return 0


def cmd_multistart(args) -> int:
    from gaab.multistart import filter_suite, rate_table, run_starts
    from gaab.screening import AdamSettings

    suite = _load_suite(args)
    if args.instances:
        suite.spec_instances = {}  # an explicit --instances overrides the curation
    reports = run_starts(
        suite,
        os.path.join(args.output_dir, "multistart.csv"),
        starts=args.starts,
        settings=AdamSettings(steps=args.steps),
        jobs=args.jobs,
    )
    table = rate_table(reports, args.min_rate)
    rates_path = os.path.join(args.output_dir, "multistart_rates.csv")
    table.to_csv(rates_path, index=False)

    print(f"\nOutcome of {len(reports)} runs:")
    print(reports["verdict"].value_counts(normalize=True).round(3).to_string())
    print(f"\nInstances (of {len(table)}) and problems left at each minimum grokking rate:")
    for rate in sorted({0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, args.min_rate}):
        left = table[table["grokking_rate"] >= rate - 1e-12]
        mark = "  <- --min-rate" if rate == args.min_rate else ""
        print(
            f"  {rate:4.2f}: {len(left):>4} instances, "
            f"{left['problem'].nunique():>4} problems{mark}"
        )
    print(f"\nRates -> {rates_path}")

    kept = filter_suite(suite, table)
    if kept is None:
        print("No instance reached --min-rate, so no suite was written.")
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    kept.save(args.out)
    print(
        f"Kept {len(kept.specs)}/{len(suite.specs)} problems ({len(kept)} instances) -> {args.out}"
    )
    return 0


def cmd_run(args) -> int:
    from gaab.runner import RunConfig, run_suite

    suite = _load_suite(args)
    config = RunConfig(
        optimizers=args.optimizer,
        budget=args.budget,
        repetitions=args.reps,
        instances=args.instances,
        seed=args.seed,
        x0_mode=args.x0,
        ioh_logs=args.ioh_logs,
        jobs=args.jobs,
    )
    per_spec = (
        [len(args.instances)] * len(suite.specs)
        if args.instances
        else [len(suite.instances_for(s)) for s in suite.specs]
    )
    n_runs = sum(per_spec) * len(args.optimizer) * args.reps
    print(
        f"Suite: {len(suite.specs)} problems, dimensions "
        f"{min(s.n_variables for s in suite.specs)}-{max(s.n_variables for s in suite.specs)}\n"
        f"Optimizers: {', '.join(args.optimizer)}\n"
        f"{n_runs} runs x {args.budget} evaluations\n"
    )
    runs, curves = run_suite(suite, config, output_dir=args.output_dir)

    from gaab.analysis import summary_table

    print("\n" + summary_table(runs).to_string(index=False))
    if args.plots:
        cmd_analyze(
            argparse.Namespace(results=args.output_dir, out=None, target=None, suite=args.suite)
        )
    return 0


def _landscape_worker(payload):
    spec_dict, instance, out_path = payload
    from gaab.landscape import problem_figure
    from gaab.problem import GrokkingProblem, ProblemSpec

    spec = ProblemSpec.from_dict(spec_dict)
    obj = GrokkingProblem(spec, instance=instance).objective
    title = spec.name.replace("GaaB_add_", "") + f"  (n={spec.n_variables})"
    return problem_figure(obj, title, out_path)


def _render_landscape_figures(runs, out_dir, suite_path, jobs):
    """One per-problem landscape picture for every benchmarked problem."""
    from gaab.parallel import map_unordered
    from gaab.suite import load_suite

    try:
        suite = load_suite(suite_path)
    except FileNotFoundError:
        print("\n(skipping landscape figures: no suite found; pass --suite)")
        return []
    by_name = {s.name: s for s in suite.specs}
    names = [n for n in runs["problem"].unique() if n in by_name]
    if not names:
        return []

    land_dir = os.path.join(out_dir, "landscape")
    os.makedirs(land_dir, exist_ok=True)
    payloads = []
    for name in names:
        spec = by_name[name]
        instance = suite.instances_for(spec)[0]
        payloads.append((spec.to_dict(), instance, os.path.join(land_dir, f"{name}.png")))

    print(f"\nRendering {len(payloads)} per-problem landscape figures -> {land_dir}/ ...")
    paths = list(map_unordered(_landscape_worker, payloads, jobs))
    print(f"  wrote {len(paths)} landscape figures")
    return paths


def cmd_analyze(args) -> int:
    import pandas as pd

    from gaab.analysis import ert_table, summary_table
    from gaab.plots import make_all

    results = args.results
    runs = pd.read_csv(os.path.join(results, "runs.csv"))
    curves = pd.read_csv(os.path.join(results, "curves.csv"))

    ert_path = os.path.join(results, "ert.csv")
    ert_df = pd.read_csv(ert_path) if os.path.exists(ert_path) else ert_table(runs)
    ert_df.to_csv(ert_path, index=False)
    summary = summary_table(runs)
    summary.to_csv(os.path.join(results, "summary.csv"), index=False)

    screening_summary = None
    for candidate in (
        os.path.join(results, "screening_summary.csv"),
        os.path.join(os.path.dirname(results), "screening_summary.csv"),
        "results/screening_summary.csv",
    ):
        if os.path.exists(candidate):
            screening_summary = pd.read_csv(candidate)
            break

    out_dir = args.out or os.path.join(results, "figures")
    paths = make_all(
        runs,
        curves,
        ert_df,
        out_dir,
        screening_summary=screening_summary,
        ert_target=getattr(args, "target", None),
    )

    if getattr(args, "landscape", True):
        paths += _render_landscape_figures(
            runs, out_dir, args.suite, getattr(args, "landscape_jobs", 4)
        )

    print(summary.to_string(index=False))
    print("\nERT to the hardest reached generalization target:")
    finite = ert_df[ert_df["ert"] < float("inf")]
    if len(finite):
        target = finite["target_test_accuracy"].max()
        view = ert_df[ert_df["target_test_accuracy"] == target]
        print(view.sort_values("ert").head(20).to_string(index=False))
    else:
        print("  (no run reached any generalization target)")
    print("\nFigures:")
    for path in paths:
        print(f"  {path}")
    return 0


def cmd_suite(args) -> int:
    import pandas as pd

    suite = _load_suite(args)
    table = suite.table()
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(
            table[
                [
                    "name",
                    "n_variables",
                    "p",
                    "rank",
                    "reg_strength",
                    "train_frac",
                    "instances",
                ]
            ].to_string(index=False)
        )
    print(f"\n{len(suite.specs)} problems, {len(suite)} problem instances.")
    return 0


def cmd_optimizers(args) -> int:
    from gaab.optimizers import GRADIENT_BASED, LARGE_SCALE, OPTIMIZERS

    for name, fn in sorted(OPTIMIZERS.items()):
        tags = []
        if name in GRADIENT_BASED:
            tags.append("gradient-based")
        if name in LARGE_SCALE:
            tags.append("large-scale")
        suffix = f"  [{', '.join(tags)}]" if tags else ""
        doc = (fn.__doc__ or "").strip().splitlines()[0]
        print(f"{name:<22}{doc}{suffix}")
    return 0
