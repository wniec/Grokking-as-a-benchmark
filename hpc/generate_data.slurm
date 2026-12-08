#!/bin/bash
#SBATCH --job-name=gaab-generate
#SBATCH --account=plgat2026-cpu       # Ares CPU grant; override with `sbatch -A ...`
#SBATCH --partition=plgrid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=120G                    # ELA features are O(n^2) in memory; see ELA_JOBS
#SBATCH --time=3:00:00
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err
#
# THE single HPC data generator for the benchmark-characterization study.
# Produces everything the local analysis (`uv run python scripts/analyze.py`)
# needs, into one output directory you then download:
#
#   <OUT_DIR>/ela.csv            ELA landscape features per problem / suite
#   <OUT_DIR>/aocc.csv           normalized objective AOCC per portfolio run
#   <OUT_DIR>/runs.pkl           raw best-so-far curves
#   <OUT_DIR>/timing.csv         evaluation cost per problem
#   <OUT_DIR>/generalization.csv GaaB objective-vs-generalization AOCC
#   <OUT_DIR>/summary.txt        headline numbers
#
# It runs bench-atlas over all four suites (GaaB grokking, MNIST-MLP, CORNN
# regression, BBOB), then re-scores the GaaB portfolio by test accuracy.
#
# bench-atlas is a private package: it is NOT cloned here -- it lives at $ATLAS
# (rsync'd in) with gaab installed editable INTO its venv, so both import together.
#
# Submit from the repo root on Ares:
#     sbatch --export=ALL,OUT_DIR=results/atlas hpc/generate_data.slurm
# Override scale:  BUDGET=1000 GAAB_SAMPLE=80 sbatch ... hpc/generate_data.slurm

set -euo pipefail

GAAB=/net/afscra/people/plgwniec/Grokking-as-a-benchmark
ATLAS=/net/afscra/people/plgwniec/bench-atlas
PY="$ATLAS/.venv/bin/python"

cd "${SLURM_SUBMIT_DIR:-$GAAB}"
OUT_DIR="${OUT_DIR:-results/atlas}"
mkdir -p hpc/logs "$OUT_DIR"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

JOBS="${SLURM_CPUS_PER_TASK:-48}"

# --- scale knobs (override via environment) ---------------------------------
GAAB_SAMPLE="${GAAB_SAMPLE:-48}"   # stratified GaaB specs (one instance each)
MNIST_SAMPLE="${MNIST_SAMPLE:-24}" # stratified MNIST-MLP specs (non-grokking NN)
CORNN_SAMPLE="${CORNN_SAMPLE:-30}" # stratified CORNN regression specs (the paper's suite)
BUDGET="${BUDGET:-300}"            # portfolio evals/dim (bench-atlas default 1000)
REPS="${REPS:-3}"                  # portfolio replicates per (problem, optimizer)
# ELA at GaaB's d~100-200 is slow (~3 min/problem) and memory-light: a modest
# sample, one replicate, and ~10 workers keep it under ~1 h without OOM.
ELA_POINTS="${ELA_POINTS:-30}"
ELA_REPS="${ELA_REPS:-1}"
ELA_JOBS="${ELA_JOBS:-10}"

echo "host=$(hostname) cpus=${JOBS} out=${OUT_DIR} started=$(date -Is)"

# --- 1) ELA + portfolio + timing over all four suites -----------------------
srun "$PY" scripts/bench_atlas_compare.py \
    --gaab-suite    "$GAAB/suites/grokking_v1_robust.json" \
    --gaab-sample   "$GAAB_SAMPLE" \
    --mnist-sample  "$MNIST_SAMPLE" \
    --cornn-sample  "$CORNN_SAMPLE" \
    --bbob-fids     1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 \
    --bbob-dims     40 160 \
    --bbob-instances 1 2 3 \
    --ela-points    "$ELA_POINTS" \
    --ela-reps      "$ELA_REPS" \
    --budget-per-dim "$BUDGET" \
    --reps          "$REPS" \
    --optimizers    CMAstd LBFGSB RPowell TwoPointsDE RealSpacePSO \
    --jobs          "$JOBS" \
    --ela-jobs      "$ELA_JOBS" \
    --seed          42 \
    --out           "$GAAB/$OUT_DIR"

# --- 2) re-score the GaaB portfolio by generalization (test accuracy) -------
srun "$PY" scripts/bench_atlas_generalization.py \
    --gaab-suite    "$GAAB/suites/grokking_v1_robust.json" \
    --gaab-sample   "$GAAB_SAMPLE" \
    --budget-per-dim "$BUDGET" \
    --reps          "$REPS" \
    --optimizers    CMAstd LBFGSB RPowell TwoPointsDE RealSpacePSO \
    --ela           "$GAAB/$OUT_DIR/ela.csv" \
    --ela-points    "$ELA_POINTS" \
    --seed          42 \
    --jobs          "$JOBS" \
    --out           "$GAAB/$OUT_DIR/generalization.csv"

echo "finished=$(date -Is)   download $OUT_DIR and run: uv run python scripts/analyze.py --results <local-dir>"
