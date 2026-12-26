import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "lambda_report.py"
_SPEC = importlib.util.spec_from_file_location("lambda_report", _PATH)
report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)


def _runs():
    # Two instances at lambda 0.1: nobody generalizes on 1; only cma_es does on 2.
    rows = [(1, "adam", 0.2, None), (1, "cma_es", 0.1, None)]
    rows += [(2, "adam", 0.1, None), (2, "cma_es", 0.2, 500.0)]
    frame = pd.DataFrame(rows, columns=["instance", "optimizer", "final_objective", "t_gen"])
    frame = frame.assign(problem="a", p=7, n_variables=93, reg_strength=0.1, t_fit=100.0)
    frame = frame.assign(grokked=frame["t_gen"].notna(), final_train_accuracy=1.0)
    frame = frame.assign(final_test_accuracy=0.5, budget=1000)
    frame["fits"], frame["generalizes"] = frame["t_fit"].notna(), frame["t_gen"].notna()
    return frame


def test_by_lambda_ranks_within_an_instance():
    table = report.by_lambda(_runs()).set_index("optimizer")
    assert table["rank_objective"].to_dict() == {"adam": 1.5, "cma_es": 1.5}
    assert table["generalizes"].to_dict() == {"adam": 0.0, "cma_es": 0.5}


def test_missed_by_separates_solvable_from_unsolved():
    row = report.missed_by(report.per_problem(_runs()), "adam").iloc[0]
    assert row["generalizes: adam never, another does"] == 1
    assert row["generalizes: nobody"] == 1
    assert row["fits: nobody"] == 0


def test_sign_flip_is_exact_and_two_sided():
    assert report.sign_flip_p([0.1, 0.2, 0.3, 0.4]) == pytest.approx(2 / 16)
    assert report.sign_flip_p([0.1, -0.1]) == 1.0


def test_compare_pairs_by_network_across_lambdas():
    rows = [
        (f"GaaB_add_p{p}_reg{lam}_tf0.8", lam, opt, acc)
        for p in (7, 11)
        for lam in (0.5, 1.0, 2.0)
        for opt, acc in (("adam", 0.4), ("cma_es", 0.0 if lam == 2.0 else 0.6))
    ]
    runs = pd.DataFrame(
        rows, columns=["problem", "reg_strength", "optimizer", "final_test_accuracy"]
    )
    row = report.compare(runs, [0.5, 1.0], "cma_es").iloc[0]
    assert row["networks"] == row["networks_better"] == 2  # lambda = 2 is left out
    assert row["mean_difference"] == pytest.approx(0.2)
