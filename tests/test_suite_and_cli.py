import pandas as pd
import pytest

from gaab import cli
from gaab.problem import GrokkingSuite, ProblemSpec
from gaab.suite import (
    DEFAULT_MAX_VARIABLES,
    LAMBDAS,
    PRESETS,
    candidate_specs,
    candidate_suite,
    load_suite,
)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_suites_are_full_rank_factorials(preset):
    specs = candidate_specs(preset)
    assert len({s.name for s in specs}) == len(specs)
    assert {s.rank for s in specs} == {None}  # no low-rank approximation
    assert {s.reg_strength for s in specs} == set(LAMBDAS)
    assert all(s.n_variables <= DEFAULT_MAX_VARIABLES for s in specs)
    axes = PRESETS[preset]
    assert len(specs) == len(axes["p"]) * len(axes["shape"]) * len(LAMBDAS)  # none dropped


def test_confirmation_suite_shares_no_network_or_split_with_the_exploratory_one():
    explored, confirm = candidate_suite("lambda"), candidate_suite("lambda_confirm")
    assert not {s.name for s in explored.specs} & {s.name for s in confirm.specs}
    assert not set(explored.instances) & set(confirm.instances)


def test_max_variables_filters():
    specs = candidate_specs("lambda", max_variables=120)
    assert specs and all(s.n_variables <= 120 for s in specs)


def test_overrides_narrow_the_grid():
    specs = candidate_specs("lambda", p=(11,), reg_strength=(1.0,))
    assert {s.p for s in specs} == {11}
    assert {s.reg_strength for s in specs} == {1.0}
    with pytest.raises(ValueError):
        candidate_specs("lambda", rank=(4,))


def test_load_suite_defaults_to_the_lambda_suite(tmp_path):
    suite = load_suite()
    problem = next(iter(suite))
    assert problem(list(problem.initial_theta())) > 0
    path = tmp_path / "suite.json"
    suite.save(str(path))
    assert load_suite(str(path)).specs == suite.specs
    with pytest.raises(FileNotFoundError):
        load_suite(str(tmp_path / "nope.json"))


def test_cli_optimizers_lists_the_registry(capsys):
    assert cli.main(["optimizers"]) == 0
    out = capsys.readouterr().out
    assert "cma_es" in out and "gradient-based" in out
    assert "lbfgs" in out


def test_cli_suite_describes_the_default_suite(capsys):
    assert cli.main(["suite"]) == 0
    out = capsys.readouterr().out
    assert "problem instances" in out and "n_variables" in out


def test_cli_run_and_analyze_end_to_end(tmp_path, capsys):
    suite_path = tmp_path / "suite.json"
    spec = ProblemSpec(p=7, embed_dim=4, hidden_dim=8, reg_strength=0.5, activation="quad")
    GrokkingSuite([spec], instances=[1]).save(str(suite_path))

    out_dir = tmp_path / "bench"
    assert (
        cli.main(
            [
                "run",
                "--optimizer",
                "random_search",
                "local_random_search",
                "--budget",
                "150",
                "--reps",
                "1",
                "--suite",
                str(suite_path),
                "--output-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    runs = pd.read_csv(out_dir / "runs.csv")
    assert len(runs) == 2

    assert cli.main(["analyze", "--results", str(out_dir)]) == 0
    figures = out_dir / "figures"
    for name in (
        "convergence.png",
        "generalization.png",
        "grokking_gap.png",
        "aocc.png",
        "ecdf.png",
    ):
        assert (figures / name).exists(), name
    assert (out_dir / "ert.csv").exists()


def test_cli_run_filters_problems(tmp_path):
    specs = [
        ProblemSpec(p=7, embed_dim=4, hidden_dim=8),
        ProblemSpec(p=11, embed_dim=4, hidden_dim=8),
    ]
    suite_path = tmp_path / "suite.json"
    GrokkingSuite(specs, instances=[1]).save(str(suite_path))
    out_dir = tmp_path / "bench"
    cli.main(
        [
            "run",
            "--optimizer",
            "random_search",
            "--budget",
            "100",
            "--reps",
            "1",
            "--suite",
            str(suite_path),
            "--output-dir",
            str(out_dir),
            "--problems",
            "p11",
        ]
    )
    runs = pd.read_csv(out_dir / "runs.csv")
    assert set(runs["p"]) == {11}
