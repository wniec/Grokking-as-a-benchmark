#!/bin/bash
#SBATCH --job-name=gaab-generate
#SBATCH --account=plgat2026-cpu       # Ares CPU grant; override with `sbatch -A ...`
#SBATCH --partition=plgrid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=120G                    # ELA features are O(n^2) in memory; see ELA_JOBS
#SBATCH --time=12:00:00               # 8 h for steps 1-2, ~3 h for step 3 (train/test)
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err
#
# THE single HPC data generator for the benchmark-characterization study.
# Produces everything the local analysis (`uv run python scripts/analyze.py`)
# needs, into one output directory you then download:
#
#   <OUT_DIR>/problems.csv       every problem, its suite and its matched GaaB dimension
#   <OUT_DIR>/ela.csv            ELA landscape features per problem / suite
#   <OUT_DIR>/aocc.csv           normalized objective AOCC per portfolio run
#   <OUT_DIR>/runs.pkl           raw best-so-far curves
#   <OUT_DIR>/timing.csv         evaluation cost per problem
#   <OUT_DIR>/generalization.csv GaaB objective / generalization AOCC, grokking strength
#   <OUT_DIR>/generalization_runs.pkl  raw objective / train / test curves of those runs
#   <OUT_DIR>/summary.txt        headline numbers
#   <OUT_DIR>/train_test/        train-vs-test landscapes, gradient features,
#                                BBOB at 24 fns x BBOB_INSTANCES, init-scale sweep
#
# It runs bench-atlas over GaaB, the other NN suites (MNIST-MLP, CORNN, tabular,
# teacher-student), BBOB and the control suites -- every one dimension-matched to
# the GaaB sample (see gaab/comparison.py) -- then re-scores the GaaB portfolio by
# test accuracy.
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
GAAB_SAMPLE="${GAAB_SAMPLE:-48}"       # stratified GaaB specs (one instance each)
SAMPLE="${SAMPLE:-$GAAB_SAMPLE}"       # problems per main suite, paired to GaaB dims
CONTROL_SAMPLE="${CONTROL_SAMPLE:-16}" # problems per control suite
SUITES="${SUITES:-gaab mnist cornn tabular teacher bbob}"
CONTROLS="${CONTROLS:-gaab-relu gaab-tanh gaab-rand gaab-rejects mnist-quad cornn-quad tabular-quad teacher-quad}"
# The suite under study: grokking_v2 once build_suite.slurm has installed it, else v1.
if [[ -s "$GAAB/suites/grokking_v2_stable.json" ]]; then
    GAAB_SUITE="${GAAB_SUITE:-$GAAB/suites/grokking_v2_stable.json}"
fi
GAAB_SUITE="${GAAB_SUITE:-$GAAB/suites/grokking_v1_robust.json}"
# The screened suite it came from: whatever is not in it counts as a screening reject.
case "$GAAB_SUITE" in
    *_stable.json) REFERENCE_SUITE="${REFERENCE_SUITE:-${GAAB_SUITE%_stable.json}.json}" ;;
    *)             REFERENCE_SUITE="${REFERENCE_SUITE:-$GAAB/suites/grokking_v1.json}" ;;
esac
# Other grokking tasks (sampled like controls); sub / mul only if any of them grokked.
DEFAULT_TASKS="parity"
for op in mul sub; do
    if [[ -s "${GAAB_SUITE%.json}_$op.json" ]]; then DEFAULT_TASKS="gaab-$op $DEFAULT_TASKS"; fi
done
TASKS="${TASKS:-$DEFAULT_TASKS}"
BUDGET="${BUDGET:-300}"            # portfolio evals/dim (bench-atlas default 1000)
REPS="${REPS:-3}"                  # portfolio replicates per (problem, optimizer)
# ELA at GaaB's d~100-200 is slow (~3 min/problem) and memory-light: a modest
# sample, one replicate, and ~10 workers keep it under ~1 h without OOM.
ELA_POINTS="${ELA_POINTS:-30}"
ELA_REPS="${ELA_REPS:-1}"
ELA_JOBS="${ELA_JOBS:-10}"
# Train/test landscapes + box sweep (scripts/landscape_train_test.py).  ELA is
# the cost (~1 min/landscape at d~150, 30 pts/dim); BBOB is measured once.
TT_GAAB_SAMPLE="${TT_GAAB_SAMPLE:-16}"
TT_SUITES="${TT_SUITES:-gaab mnist cornn tabular teacher gaab-rand gaab-rejects bbob}"
BBOB_INSTANCES="${BBOB_INSTANCES:-2}"  # all 24 functions x this many, per GaaB dimension
ROI_SCALES="${ROI_SCALES:-0.5 1 2}"  # NN region = init distribution x alpha (BBOB: [-5,5])

echo "host=$(hostname) cpus=${JOBS} out=${OUT_DIR} started=$(date -Is)"
echo "suite=${GAAB_SUITE} reference=${REFERENCE_SUITE} tasks=${TASKS}"

# --- 1) ELA + portfolio + timing over every suite, dimension-matched ----------
# shellcheck disable=SC2086  # SUITES / CONTROLS / TASKS are deliberately word-split
srun "$PY" scripts/bench_atlas_compare.py \
    --gaab-suite    "$GAAB_SUITE" \
    --reference-suite "$REFERENCE_SUITE" \
    --gaab-sample   "$GAAB_SAMPLE" \
    --suites        $SUITES $CONTROLS $TASKS \
    --parity-suite  "$GAAB/suites/parity_v1.json" \
    --sample        "$SAMPLE" \
    --control-sample "$CONTROL_SAMPLE" \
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
    --gaab-suite    "$GAAB_SUITE" \
    --gaab-sample   "$GAAB_SAMPLE" \
    --budget-per-dim "$BUDGET" \
    --reps          "$REPS" \
    --optimizers    CMAstd LBFGSB RPowell TwoPointsDE RealSpacePSO \
    --ela           "$GAAB/$OUT_DIR/ela.csv" \
    --ela-points    "$ELA_POINTS" \
    --seed          42 \
    --jobs          "$JOBS" \
    --out           "$GAAB/$OUT_DIR/generalization.csv"

# --- 3) train vs test landscapes, gradient features, BBOB panel, init-scale sweep ---
# shellcheck disable=SC2086
srun "$PY" scripts/landscape_train_test.py \
    --gaab-suite    "$GAAB_SUITE" \
    --reference-suite "$REFERENCE_SUITE" \
    --gaab-sample   "$TT_GAAB_SAMPLE" \
    --suites        $TT_SUITES \
    --bbob-instances "$BBOB_INSTANCES" \
    --roi-scales    $ROI_SCALES \
    --points-per-dim "$ELA_POINTS" \
    --seed          42 \
    --jobs          "$ELA_JOBS" \
    --out           "$GAAB/$OUT_DIR/train_test"

echo "finished=$(date -Is)   download $OUT_DIR and run: uv run python scripts/analyze.py --results <local-dir>"
