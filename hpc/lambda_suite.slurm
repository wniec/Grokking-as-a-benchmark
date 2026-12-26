#!/bin/bash
#SBATCH --job-name=gaab-lambda
#SBATCH --account=plgat2026-cpu       # Ares CPU grant; override with `sbatch -A ...`
#SBATCH --partition=plgrid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=08:00:00               # expect 2-3 h; Adam is most of it
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err
#
# CMA-ES vs L-BFGS vs Adam over the lambda sweep, from the repo root:
#
#     sbatch hpc/lambda_suite.slurm
#
#   1) suite    the confirmation suite: 12 networks x 6 lambdas (0 ... 2), 3 train/test
#               splits each; no network or split was used in the exploratory runs
#   2) run      each optimizer from the network's own init, no box, 3 starts per split.
#               CMA-ES and L-BFGS get 300k evaluations, Adam 1M steps
#   3) report   by_lambda.csv, per_problem.csv, main_test.csv and runs.csv in OUT_DIR
#
# The main test, fixed in advance: final test accuracy of CMA-ES vs Adam at
# lambda = 0.5 and 1, paired over the 12 networks (scripts/lambda_report.py).
#
# Resuming: an optimizer whose runs.csv is already in OUT_DIR is skipped, so resubmit
# the same command after a timeout. Use a NEW OUT_DIR whenever you change a setting.

set -euo pipefail

GAAB=/net/afscra/people/plgwniec/Grokking-as-a-benchmark
ATLAS=/net/afscra/people/plgwniec/bench-atlas
PY="${PY:-$ATLAS/.venv/bin/python}"   # the venv gaab is installed in (hpc/README.md)

cd "${SLURM_SUBMIT_DIR:-$GAAB}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

JOBS="${SLURM_CPUS_PER_TASK:-48}"
export SRUN_CPUS_PER_TASK="$JOBS"     # recent Slurm: srun does not inherit --cpus-per-task

# --- knobs (override via environment) ---------------------------------------
PRESET="${PRESET:-lambda_confirm}"    # or "lambda", the exploratory suite
OUT_DIR="${OUT_DIR:-results/$PRESET}"
OPTIMIZERS="${OPTIMIZERS:-lbfgs cma_es adam}"
BUDGET="${BUDGET:-300000}"            # evaluations per run
ADAM_BUDGET="${ADAM_BUDGET:-1000000}" # Adam steps per run
REPS="${REPS:-3}"                     # starting points per split

mkdir -p "$OUT_DIR/runs"
SUITE="$OUT_DIR/suite.json"
echo "host=$(hostname) cpus=${JOBS} out=${OUT_DIR} started=$(date -Is)"
echo "preset=${PRESET} optimizers=${OPTIMIZERS} budget=${BUDGET} adam=${ADAM_BUDGET} reps=${REPS}"

# --- 1) build the suite -----------------------------------------------------
echo "=== 1/3 suite   $(date -Is)"
"$PY" - "$PRESET" "$SUITE" <<'PYEOF'
import sys

from gaab.suite import candidate_suite

suite = candidate_suite(sys.argv[1])
suite.save(sys.argv[2])
print(f"wrote {len(suite.specs)} problems ({len(suite)} instances) -> {sys.argv[2]}")
PYEOF

# --- 2) run the optimizers --------------------------------------------------
echo "=== 2/3 run     $(date -Is)"
for opt in $OPTIMIZERS; do
    if [[ -s "$OUT_DIR/runs/$opt/runs.csv" ]]; then
        echo "found $OUT_DIR/runs/$opt/runs.csv, skipping"
        continue
    fi
    budget="$BUDGET"
    [[ "$opt" == adam ]] && budget="$ADAM_BUDGET"
    echo "--- $opt  budget=$budget  $(date -Is)"
    srun "$PY" -m gaab.cli run \
        --suite "$SUITE" --optimizer "$opt" --budget "$budget" --reps "$REPS" \
        --jobs "$JOBS" --output-dir "$OUT_DIR/runs/$opt"
done

# --- 3) report --------------------------------------------------------------
echo "=== 3/3 report  $(date -Is)"
"$PY" scripts/lambda_report.py "$OUT_DIR"
echo "finished=$(date -Is)   results: $OUT_DIR"
