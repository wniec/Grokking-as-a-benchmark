# HPC: generate the benchmark-characterization data

One Slurm runner produces all the data; one local command runs all the analysis.

```
hpc/generate_data.slurm   ->   download OUT_DIR   ->   uv run python scripts/analyze.py
   (on the cluster)              (to your laptop)        (locally, reads the CSVs)
```

## What it generates

`hpc/generate_data.slurm` runs [`bench-atlas`](https://github.com/helix-agh/bench-atlas)
over **GaaB** (grokking), the other NN-training suites — **MNIST-MLP**, **tabular
MLPs** (classification), **CORNN**, **teacher-student** (regression) — **BBOB**, and
control suites that change one thing at a time (GaaB with ReLU/Tanh, on random
labels, screening rejects; each NN suite with GaaB's `quad` activation), and other
grokking tasks (GaaB on `a - b` / `a * b`, sparse parity). Every suite
is **dimension-matched** to the GaaB sample: one problem per GaaB problem, within 3%
of its dimension (see `src/gaab/comparison.py`). Then it re-scores the GaaB
portfolio by generalization. Into one `OUT_DIR`:

| file | contents |
|---|---|
| `problems.csv` | every problem: suite, dimension, the GaaB dimension it matches, variant |
| `ela.csv` | ELA landscape features per problem / suite |
| `aocc.csv` | normalized objective AOCC per portfolio run |
| `runs.pkl` | raw best-so-far curves |
| `timing.csv` | evaluation cost per problem |
| `generalization.csv` | GaaB per run: objective and generalization AOCC, grokking strength / delay |
| `generalization_runs.pkl` | raw objective, train- and test-accuracy curves of those runs |
| `summary.txt` | headline numbers |

## One-time setup on the cluster (Ares)

`bench-atlas` is a **private** package, so it is not cloned on the cluster — rsync your
local clone to `$SCRATCH/bench-atlas`, build a Python 3.12 venv, and install gaab
editable *into that venv* so both import together:

```bash
# from your machine:
rsync -az --exclude .venv --exclude .git bench-atlas/ ares:$SCRATCH/bench-atlas/
# on the cluster (login node — it needs internet; compute nodes don't):
cd $SCRATCH/bench-atlas && uv sync --python 3.12
uv pip install scikit-learn                      # MNIST + tabular suites (bundled datasets)
uv pip install -e $SCRATCH/Grokking-as-a-benchmark
```

The paths in `generate_data.slurm` (`GAAB`, `ATLAS`) point at those locations — edit
them for your account.

## Run it

```bash
# from the repo root on the cluster:
sbatch --export=ALL,OUT_DIR=results/atlas hpc/generate_data.slurm

# scale knobs (defaults in the header): GAAB_SAMPLE SAMPLE CONTROL_SAMPLE SUITES
#   CONTROLS TASKS BUDGET REPS ELA_POINTS ELA_REPS ELA_JOBS
BUDGET=1000 GAAB_SAMPLE=80 sbatch --export=ALL,OUT_DIR=results/atlas hpc/generate_data.slurm
```

Then download `OUT_DIR` and run the analysis locally — see the repo README.

## Rebuild the suite

`hpc/build_suite.slurm` rebuilds the suite itself, in one job: screen → global-minimum
gate → refine → keep only problems that survived on every screened instance → re-screen
those under `a - b` and `a * b` → install the results into `suites/` as `grokking_v2*.json`
(`NAME` changes the name). Old suites stay; a different suite is never overwritten.
`generate_data.slurm` then uses `grokking_v2_stable.json` by itself (`GAAB_SUITE` overrides).

```bash
mkdir -p hpc/logs
sbatch --export=ALL,OUT_DIR=results/suite_build hpc/build_suite.slurm

# knobs (see the header): PRESET INSTANCES STEPS MIN_FRACTION RESTARTS MEMORIZERS BAND NAME
INSTANCES="1 2 3 4 5" MIN_FRACTION=1.0 NAME=grokking_v2_5inst \
    sbatch --export=ALL,OUT_DIR=results/suite_build_5 hpc/build_suite.slurm
```

Resubmitting with the same `OUT_DIR` skips the finished long steps; use a new one when
you change a setting.

## The λ suite

`hpc/lambda_suite.slurm` builds `suites/lambda_v1.json` (9 full-rank networks × 6 values
of λ from 0 to 2, 3 instances each, nothing screened out), runs Adam, dense BFGS and
full-covariance CMA-ES on it from the network's own initialization, and writes
`by_lambda.csv`, `per_problem.csv` and `runs.csv` to `results/lambda_v1`.

```bash
sbatch hpc/lambda_suite.slurm                                             # pilot: one network per p
PROBLEMS=all OUT_DIR=results/lambda_full sbatch hpc/lambda_suite.slurm    # all 54 problems
```
