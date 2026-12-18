import pandas as pd
import pytest

from gaab import cli, multistart
from gaab.problem import GrokkingSuite, ProblemSpec
from gaab.screening import AdamSettings, screen_problem

A = ProblemSpec(p=5, embed_dim=2, hidden_dim=6)
B = ProblemSpec(p=7, embed_dim=2, hidden_dim=6)
FAST = AdamSettings(steps=20, eval_every=10)


def _reports(verdicts):
    """``{(spec, instance): [verdict per start]}`` as a reports frame."""
    return pd.DataFrame(
        [
            {
                "problem": s.name,
                "instance": i,
                "n_variables": s.n_variables,
                "p": s.p,
                "rank": s.rank,
                "reg_strength": s.reg_strength,
                "train_frac": s.train_frac,
                "start": k,
                "verdict": v,
            }
            for (s, i), vs in verdicts.items()
            for k, v in enumerate(vs)
        ]
    )


def test_filter_keeps_only_instances_that_grok_often_enough():
    g, n, e = "grokking", "no_generalization", "early_generalization"
    reports = _reports({(A, 1): [g, g, g, n, e], (A, 2): [g, n, n, n, n], (B, 1): [e] * 5})
    table = multistart.rate_table(reports, min_rate=0.6)
    assert list(table["grokking_rate"]) == pytest.approx([0.6, 0.2, 0.0])
    assert list(table["kept"]) == [True, False, False]

    suite = GrokkingSuite([A, B], spec_instances={A.name: [1, 2], B.name: [1]})
    kept = multistart.filter_suite(suite, table)
    assert [s.name for s in kept.specs] == [A.name]
    assert kept.instances_for(kept.specs[0]) == [1]
    assert multistart.filter_suite(suite, table.assign(kept=False)) is None


def test_starts_differ_from_each_other_and_from_screening():
    def final(seed):
        return screen_problem(A, 1, FAST, init_seed=seed).final_objective

    values = {final(None), final(multistart.START_SEED), final(multistart.START_SEED + 1)}
    assert len(values) == 3
    assert final(None) == final(1)  # the suite's own start is seeded by the instance


def test_saved_runs_are_reused_and_settings_must_match(tmp_path, monkeypatch):
    path = str(tmp_path / "m.csv")
    suite = GrokkingSuite([A, B], instances=[1])
    first = multistart.run_starts(suite, path, 2, FAST, verbose=False)
    assert len(first) == 4

    ran = []
    real = multistart._start_worker
    monkeypatch.setattr(multistart, "_start_worker", lambda p: ran.append(p[2]) or real(p))
    assert len(multistart.run_starts(suite, path, 3, FAST, verbose=False)) == 6
    assert ran == [2, 2]  # only the added start
    assert len(multistart.run_starts(suite, path, 1, FAST, verbose=False)) == 2

    with pytest.raises(ValueError, match="steps"):
        multistart.run_starts(suite, path, 2, AdamSettings(steps=30, eval_every=10))


def test_cli_multistart_writes_rates_and_suite(tmp_path):
    suite_path, out = tmp_path / "in.json", tmp_path / "out.json"
    GrokkingSuite([A], instances=[1]).save(str(suite_path))
    args = ["multistart", "--suite", str(suite_path), "--starts", "2", "--steps", "20"]
    args += ["--out", str(out), "--output-dir", str(tmp_path)]
    assert cli.main(args) == 1 and not out.exists()  # 20 steps cannot grok
    assert len(pd.read_csv(tmp_path / "multistart_rates.csv")) == 1
    assert cli.main([*args, "--min-rate", "0"]) == 0
    assert len(GrokkingSuite.load(str(out))) == 1
