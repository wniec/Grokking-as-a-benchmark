# GaaB — Grokking as a Benchmark

A benchmark suite for **continuous black-box optimization** whose problems are
small neural networks learning ***p*-modular addition** — `a + b = c (mod p)`,
the canonical grokking task.

Each problem hands an optimizer a flat vector of network weights and asks it to
minimize a training loss. What makes the suite unusual is a second axis that
the optimizer is never allowed to see: **accuracy on held-out pairs**. On these
landscapes that accuracy arrives *long after* the training loss has been driven
down — the delayed transition known as **grokking**. Nothing is screened for it:
whether an optimizer groks, and at which regularization λ, is what is measured.

That gives a benchmark with two questions instead of one:

| axis | metric | what it asks |
|---|---|---|
| optimization | `aocc_objective`, ERT to loss targets | how fast does the loss fall? |
| generalization | `aocc_test_accuracy`, ERT to accuracy targets | does the optimizer ever *grok*, and when? |

---

## Contents

```
src/gaab/
  data.py        p-modular arithmetic table + train/test split
  model.py       NumPy embedding-MLP over a flat weight vector, with analytic gradients
  objective.py   f(theta) = CE_train(theta) + lambda * mean(theta^2)
  spec.py        ProblemSpec: one point in the benchmark family
  problem.py     GrokkingProblem (an ioh.problem.RealSingleObjective), GrokkingSuite
  suite.py       the suites: every network x every lambda
  optimizers/    Adam, L-BFGS, BFGS, CMA-ES, PSO, DE, random search (+ optional pycma)
  runner.py      run a suite x optimizers, write CSVs
  parallel.py    process-pool helpers (spawned workers, single-threaded BLAS)
  analysis.py    AOCC, ERT, ECDF, aggregation
  landscape/     Hessian/eigen-spectra, saddle & local-optima diagnostics
  ela.py         sample-based ELA features (pflacco) -- the BBOB descriptor space
  projection.py  random-subspace reparameterization (arbitrary search dim)
  plots/         the figures (style.py, curves.py, summary.py)
  cli.py         `python -m gaab.cli run | analyze | suite | optimizers`
scripts/lambda_report.py   optimizer outcomes per lambda, and the main test
hpc/lambda_suite.slurm     CMA-ES vs L-BFGS vs Adam over the lambda sweep (hpc/README.md)
suites/                    older, screened suites; kept so that old results stay readable
```

## Install

```bash
uv pip install -e .          # or: pip install -e .
uv pip install -e ".[cma]"   # optional: the reference `cma` package
```

## Development

```bash
uv sync --extra dev          # pytest + ruff
uv run pytest                # tests
uv run ruff check --fix .    # lint (config in pyproject.toml)
uv run ruff format .         # format
```

## Run the benchmark

The comparison is one Slurm job (see `hpc/README.md`):

```bash
sbatch hpc/lambda_suite.slurm
```

The CLI behind it also runs on a laptop:

```bash
python -m gaab.cli run --optimizer cma_es --problems p7_e2_h6 --jobs 4
python -m gaab.cli analyze --results results/benchmark   # tables + figures from the CSVs
```

With no `--suite` it uses the `lambda` suite, and with no `--optimizer` it runs `adam`,
`lbfgs` and `cma_es`. The budget defaults to 60,000 evaluations (`--budget`).

Output in `results/benchmark/`:

| file | contents |
|---|---|
| `runs.csv` | one row per (optimizer, problem, instance, repetition): AOCC, final loss, final/best test accuracy, `t_fit`, `t_gen`, `grokked`, hitting times for every target |
| `curves.csv` | incumbent loss / train accuracy / test accuracy on a log-spaced budget grid |
| `summary.csv` | per-optimizer aggregate |
| `ert.csv` | ERT and success rate per (optimizer, problem, accuracy target) |
| `figures/` | with `--plots`; `figures/landscape/<problem>.png` is a per-problem landscape picture (Hessian-eigenvector slice, trajectory-PCA slice with the descent path, descent curve, 1D profile), added by `analyze` |
| `ioh/` | with `--ioh-logs`: IOHprofiler-format data, openable in IOHanalyzer |

## IOH compatibility

`GrokkingProblem` **is** an `ioh.problem.RealSingleObjective` — the same kind of
object as a BBOB function — so it drops into any IOHexperimenter workflow:

```python
import ioh
from gaab import GrokkingProblem, IncumbentWatcher, load_suite

suite = load_suite()
logger = ioh.logger.Analyzer(root="results", folder_name="cma", algorithm_name="cma_es")

# `logger.watch` binds to one object for the logger's lifetime -- calling it
# again per problem does NOT rebind it -- so watch a forwarding object once and
# repoint it. (`gaab.runner` does this for you.)
watcher = IncumbentWatcher()
logger.watch(watcher, list(GrokkingProblem.WATCHED))

for problem in suite:  # iterates (spec, instance) pairs
    watcher.problem = problem
    problem.attach_logger(logger)
    my_optimizer(problem, budget=20_000)  # problem(x) -> float
    problem.detach_logger()
    problem.reset()
logger.close()
```

`problem.bounds`, `problem.meta_data`, `problem.state.current_best` and
`problem.reset()` all behave as IOH defines them. The watched properties
(`train_loss`, `train_accuracy`, `test_loss`, `test_accuracy`, `reg_penalty`,
`weight_norm`) record the incumbent's generalization alongside the objective,
so the grokking transition survives into the IOHanalyzer data files.

## The problem definition

For a prime `p`, every pair `(a, b)` in `{0..p-1}^2` is an example with label
`(a + b) mod p`; a fraction `train_frac` is used for training and the rest is
held out. The network is

```
x      = concat(E[a], E[b])          E: (p, embed_dim)
h      = act(x @ W1 + b1)            W1: (2*embed_dim, hidden_dim)
logits = h @ W2 + b2                 W2: (hidden_dim, p)
```

and the objective is

```
f(theta) = cross_entropy_train(theta) + reg_strength * mean(theta^2)
```

These knobs define the family:

* **`p`** — the prime modulus (primality is enforced; `Z_p` must be a field for
  the Fourier-feature solution to exist). `p = 3` is the supported floor, but
  its table has only 9 pairs; the suites start at `p = 7`.
* **`reg_strength`** — regularization as a **direct factor of the loss**, not as
  weight decay in an update rule. That matters: a black-box optimizer has no
  update rule to decay, so the pressure has to live in the landscape. Sweeping
  it moves a problem between "memorizes and never generalizes", "groks", and
  "cannot even fit".
* **`rank` / `rank_targets`** — unused by the suites, which are full-rank. Any weight matrix named in `rank_targets`
  (`E`, `W1`, `W2`) is replaced by a rank-*r* product `U @ V`. This reshapes
  the landscape and *may* shrink the parameter count — a rank above a matrix's
  natural bottleneck makes it grow instead (`(m + n) * r` vs `m * n`), so the
  knob is not simply "fewer parameters". A rank at or above `min(m, n)` is no
  restriction at all, so it silently degenerates back to the dense matrix
  rather than wasting parameters.
* **`embed_dim` / `hidden_dim` / `train_frac`** — width and data budget.
* **`projection_dim`** — optionally reparameterize the search as a random
  low-rank subspace, `theta = theta0 + P z` with `P` a fixed rank-`d`
  projection (Li et al., 2018). The optimizer then works in **any** target
  dimension `d` you set — far below the parameter count (a hard low-rank
  restriction) or above it (over-complete) — while the task is unchanged.
  `d` is itself a difficulty lever: too small and no solution fits the
  subspace, enough and the problem groks. The gradient pulls back exactly
  (`grad_z = P^T grad_theta`), so gradient methods and the landscape tools apply
  through it. Set it on any `ProblemSpec(projection_dim=...)`.

The default activation is **quadratic**. Gromov (2023) showed a two-layer MLP
with a quadratic activation has closed-form Fourier solutions for modular
addition, and it is by far the most reliable way to make a network *small
enough for CMA-ES* grok; `relu`, `tanh` and `gelu` are also available.

The IOH **instance** id selects which pairs are held out — the same role
instances play for BBOB.

## The suites

A suite is every combination of its networks and λ values, all full-rank, with at most
200 parameters and an 80% train split. `gaab.suite.PRESETS` defines two:

| preset | networks | λ | train/test splits | what it is for |
|---|---|---|---|---|
| `lambda` | 9 (`p` = 7, 11, 13 × 3 shapes) | 0, 0.001, 0.1, 0.5, 1, 2 | 1, 2, 3 | exploration |
| `lambda_confirm` | 12 (the same `p` × 4 other shapes) | the same | 4, 5, 6 | confirmation |

## Metrics

**AOCC** (area over the convergence curve), in `[0, 1]`, higher is better:

```
AOCC = 1 - (1/B) * sum_{t=1..B} normalized_log( f_best(t) )
```

Computed exactly, not by quadrature: the best-so-far curve is a step function,
so the integral is a sum over its segments. `aocc_test_accuracy` is the
generalization counterpart — the mean incumbent test accuracy over the budget,
so grokking at the last evaluation scores near zero.

**ERT** (expected running time), the standard restart estimator:

```
ERT(target) = (sum of evaluations of successful runs + B * #failures) / #successes
```

reported both against loss targets and — the metric this benchmark exists for —
against **test-accuracy** targets: the expected running time *to grok*.

## Adding your own optimizer

```python
from gaab.optimizers import OPTIMIZERS


def my_solver(problem, budget, rng, x0=None, **kw):
    ...  # call problem(x) at most `budget` times
    return best_x


OPTIMIZERS["my_solver"] = my_solver
```

then `python -m gaab.cli run --optimizer my_solver`. Solvers see only
`problem(x)`, `problem.bounds` and `problem.meta_data`; the exceptions are `adam`,
`lbfgs` and `bfgs`, which use the analytic gradients on purpose.

GaaB problems are **unconstrained**: the weights are unbounded, as in network
training, and no candidate is clipped (`problem.unconstrained` is `True`).
`problem.bounds` is a nominal ±10 box kept only because IOH and bench-atlas need
one. Where a solver needs a region -- random search draws, PSO velocity scales,
the `uniform` start mode -- it uses the **region of interest**, the network's
initialization distribution `N(0, diag(problem.init_std()**2))`, the way COCO
treats BBOB as unconstrained with [-5, 5] as its region of interest. With
`reg_strength > 0` the objective is coercive and its global minimum is finite. Overflowing evaluations (inf/NaN, possible far out with the
quadratic activation) return a large finite value, `objective.NONFINITE_VALUE`.
Bounded problems (BBOB, used to validate the solvers) keep their box.
`python -m gaab.cli optimizers` lists what is registered.

## References

* Power et al. (2022), *Grokking: Generalization Beyond Overfitting on Small
  Algorithmic Datasets*.
* Liu et al. (2022), *Omnigrok: Grokking Beyond Algorithmic Data*.
* Gromov (2023), *Grokking Modular Arithmetic*.
* Hansen (2016), *The CMA Evolution Strategy: A Tutorial*.
* de Nobel et al. (2024), *IOHexperimenter: Benchmarking Platform for Iterative
  Optimization Heuristics*.
* Li et al. (2018), *Visualizing the Loss Landscape of Neural Nets* (trajectory
  PCA directions, filter normalization).
* Mersmann et al. (2011), *Exploring the Optimization Landscape through ELA*
  (Exploratory Landscape Analysis).
* Kerschke & Trautmann (2019), *Comprehensive Feature-Based Landscape Analysis
  with flacco* (the pflacco / flacco feature sets).
