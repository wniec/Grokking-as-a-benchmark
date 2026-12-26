"""Does generalization survive when no test pair has its mirror in training?

``a + b`` and ``b + a`` share a label, so an ordinary random split leaks answers.
This reruns the exploratory networks from the same starting points, with
``{(a, b), (b, a)}`` always on one side of the split; the test-set size is unchanged.

    python scripts/mirror_check.py --out results/mirror_check --jobs 6
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gaab.data import ModularArithmeticData, make_dataset
from gaab.objective import GrokkingObjective
from gaab.parallel import map_unordered
from gaab.problem import GrokkingProblem, ProblemSpec
from gaab.runner import RunConfig, run_single
from gaab.suite import candidate_suite


def mirror_free(data: ModularArithmeticData, seed: int) -> ModularArithmeticData:
    """Resplit ``data`` by unordered pair, keeping the size of the test set."""
    a = np.concatenate([data.train_a, data.test_a])
    b = np.concatenate([data.train_b, data.test_b])
    y = np.concatenate([data.train_y, data.test_y])
    group = np.minimum(a, b) * data.p + np.maximum(a, b)
    test = np.zeros(a.size, dtype=bool)
    for g in np.random.default_rng(seed).permutation(np.unique(group)):
        members = group == g
        if test.sum() + members.sum() <= data.n_test:
            test |= members
    return ModularArithmeticData(
        a[~test], b[~test], y[~test], a[test], b[test], y[test], data.p, data.op
    )


def has_mirror_in_train(data: ModularArithmeticData) -> np.ndarray:
    train = set(zip(data.train_a.tolist(), data.train_b.tolist()))
    return np.array([(b, a) in train for a, b in zip(data.test_a.tolist(), data.test_b.tolist())])


class _Objective(GrokkingObjective):
    """Remembers the incumbent: ``metrics`` is called exactly when it moves."""

    def metrics(self, theta):
        self.incumbent = np.array(theta)
        return super().metrics(theta)


def _run(payload) -> dict:
    spec_dict, instance, optimizer, rep, budget, split = payload
    spec = ProblemSpec.from_dict(spec_dict)
    problem = GrokkingProblem(spec, instance)
    data = make_dataset(spec.p, spec.op, spec.train_frac, seed=instance)
    if split == "mirror_free":
        data = mirror_free(data, instance)
        assert not has_mirror_in_train(data).any()
    problem.objective = _Objective(spec.model_config, data, spec.reg_strength)
    row, _ = run_single(
        spec, instance, optimizer, RunConfig([optimizer], budget=budget), rep, problem
    )
    logits = problem.objective.model.logits(problem.objective.incumbent, data.test_a, data.test_b)
    right = logits.argmax(axis=1) == data.test_y
    leaked = has_mirror_in_train(data)
    row |= {
        "split": split,
        "shape": f"{spec.embed_dim}x{spec.hidden_dim}",
        "n_test": data.n_test,
        "n_leaked": int(leaked.sum()),
        "right_leaked": int(right[leaked].sum()),
        "right_clean": int(right[~leaked].sum()),
    }
    return row


def main() -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", default="lambda")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.001, 0.5, 1.0])
    parser.add_argument("--optimizers", nargs="+", default=["lbfgs", "cma_es", "adam"])
    parser.add_argument("--splits", nargs="+", default=["mirror_free"])
    parser.add_argument("--budget", type=int, default=60_000)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/mirror_check"))
    args = parser.parse_args()

    suite = candidate_suite(args.preset, reg_strength=args.lambdas)
    payloads = [
        (spec.to_dict(), instance, optimizer, rep, args.budget, split)
        for optimizer in args.optimizers
        for split in args.splits
        for spec in suite.specs
        for instance in suite.instances
        for rep in range(args.reps)
    ]
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    for done, row in enumerate(map_unordered(_run, payloads, args.jobs), start=1):
        rows.append(row)
        if done % 20 == 0 or done == len(payloads):
            pd.DataFrame(rows).to_csv(args.out / "runs.csv", index=False)
            print(f"{done}/{len(payloads)}", flush=True)


if __name__ == "__main__":
    main()
