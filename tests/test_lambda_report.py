import importlib.util
from pathlib import Path

import pandas as pd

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
    frame = frame.assign(final_test_accuracy=0.5, aocc_test_accuracy=0.5)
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
