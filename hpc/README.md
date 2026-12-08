# HPC: generate the benchmark-characterization data

One Slurm runner produces all the data; one local command runs all the analysis.

```
hpc/generate_data.slurm   ->   download OUT_DIR   ->   uv run python scripts/analyze.py
   (on the cluster)              (to your laptop)        (locally, reads the CSVs)
```

## What it generates

`hpc/generate_data.slurm` runs [`bench-atlas`](https://github.com/helix-agh/bench-atlas)
over all four suites — **GaaB** (grokking), **MNIST-MLP** (non-grokking classification),
**CORNN** (regression), **BBOB** — then re-scores the GaaB portfolio by generalization.
Into one `OUT_DIR`:

| file | contents |
|---|---|
| `ela.csv` | ELA landscape features per problem / suite |
| `aocc.csv` | normalized objective AOCC per portfolio run |
| `runs.pkl` | raw best-so-far curves |
| `timing.csv` | evaluation cost per problem |
| `generalization.csv` | GaaB objective-vs-generalization AOCC |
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
uv pip install scikit-learn                      # for the MNIST suite (load_digits)
uv pip install -e $SCRATCH/Grokking-as-a-benchmark
```

The paths in `generate_data.slurm` (`GAAB`, `ATLAS`) point at those locations — edit
them for your account.

## Run it

```bash
# from the repo root on the cluster:
sbatch --export=ALL,OUT_DIR=results/atlas hpc/generate_data.slurm

# scale knobs (defaults in the header): GAAB_SAMPLE MNIST_SAMPLE CORNN_SAMPLE
#   BUDGET REPS ELA_POINTS ELA_REPS ELA_JOBS
BUDGET=1000 GAAB_SAMPLE=80 sbatch --export=ALL,OUT_DIR=results/atlas hpc/generate_data.slurm
```

Then download `OUT_DIR` and run the analysis locally — see the repo README.
