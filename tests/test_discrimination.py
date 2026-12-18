import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import discrimination as disc  # noqa: E402


def _runs(effect, n_problems=30, reps=3, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        [
            {
                "problem": f"p{i}",
                "block": f"p{i}",
                "optimizer": o,
                "replicate": r,
                "grokking_strength": rng.normal(0.4 + effect * k, 0.1),
            }
            for i in range(n_problems)
            for k, o in enumerate("abc")
            for r in range(reps)
        ]
    )


def test_seed_noise_alone_is_not_discrimination():
    got = disc.suite_test(disc.to_array(_runs(0.0), "grokking_strength"), n_perm=300)
    assert got["mean_range"] > 0.05  # the raw range looks like a signal ...
    assert abs(got["excess_range"]) < 0.03 and got["p_value"] > 0.01  # ... and is not


def test_a_real_difference_is_detected():
    runs = _runs(0.2)
    got = disc.suite_test(disc.to_array(runs, "grokking_strength"), n_perm=300)
    assert got["excess_range"] > 0.2 and got["p_value"] < 0.01
    pytest.importorskip("scipy")
    assert disc.pair_tests(runs, "grokking_strength")["separated"].all()


def test_a_constant_metric_separates_nothing():
    runs = _runs(0.0).assign(grokking_strength=0.0)
    got = disc.suite_test(disc.to_array(runs, "grokking_strength"), n_perm=50)
    assert got["p_value"] == 1.0 and got["frac_problems_separated"] == 0.0
    pytest.importorskip("scipy")
    assert not disc.pair_tests(runs, "grokking_strength")["separated"].any()


def test_incomplete_problems_are_dropped():
    values = disc.to_array(_runs(0.0, n_problems=4).iloc[1:], "grokking_strength")
    assert values.shape == (3, 3, 3)


def test_holm_matches_a_hand_computed_case():
    np.testing.assert_allclose(disc.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
