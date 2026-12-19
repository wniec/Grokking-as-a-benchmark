#!/bin/bash
#SBATCH --job-name=gaab-lambda
#SBATCH --account=plgat2026-cpu       # Ares CPU grant; override with `sbatch -A ...`
#SBATCH --partition=plgrid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=02:00:00               # the pilot should need minutes; generous margin
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err
#
# Build the lambda suite and run the pilot on it, from the repo root:
#
#     sbatch hpc/lambda_suite.slurm
#
#   1) suite    suites/lambda_v1.json: 9 full-rank networks x 6 lambdas (0 ... 2),
#               3 instances each. Nothing is screened out.
#   2) run      each optimizer, from the network's own init, no box
#   3) report   by_lambda.csv, per_problem.csv and runs.csv in OUT_DIR
#
# The pilot uses one network per prime (e2_h8). For the whole suite:
#
#     PROBLEMS=all OUT_DIR=results/lambda_full sbatch hpc/lambda_suite.slurm
#
# Nothing here approximates: full-rank weights, full-covariance CMA-ES, dense BFGS.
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
OUT_DIR="${OUT_DIR:-results/lambda_v1}"
SUITE="${SUITE:-suites/lambda_v1.json}"
PROBLEMS="${PROBLEMS:-_e2_h8_}"       # substrings of problem names, or "all"
OPTIMIZERS="${OPTIMIZERS:-adam bfgs cma_es}"
BUDGET="${BUDGET:-60000}"             # evaluations per run (Adam: steps)
REPS="${REPS:-3}"                     # starting points per instance

[[ "$PROBLEMS" == all ]] && FILTER="" || FILTER="--problems $PROBLEMS"
mkdir -p "$OUT_DIR/runs"
echo "host=$(hostname) cpus=${JOBS} out=${OUT_DIR} started=$(date -Is)"
echo "suite=${SUITE} problems=${PROBLEMS} optimizers=${OPTIMIZERS} budget=${BUDGET} reps=${REPS}"

# --- 1) build the suite -----------------------------------------------------
echo "=== 1/3 suite   $(date -Is)"
if [[ -s "$SUITE" ]]; then
    echo "found $SUITE"
else
    "$PY" - "$SUITE" <<'PYEOF'
import sys

from gaab.suite import candidate_suite

suite = candidate_suite("lambda")
suite.save(sys.argv[1])
print(f"wrote {len(suite.specs)} problems ({len(suite)} instances) -> {sys.argv[1]}")
PYEOF
fi

# --- 2) run the optimizers --------------------------------------------------
echo "=== 2/3 run     $(date -Is)"
for opt in $OPTIMIZERS; do
    if [[ -s "$OUT_DIR/runs/$opt/runs.csv" ]]; then
        echo "found $OUT_DIR/runs/$opt/runs.csv, skipping"
        continue
    fi
    echo "--- $opt  $(date -Is)"
    # shellcheck disable=SC2086  # FILTER is deliberately word-split
    srun "$PY" -m gaab.cli run \
        --suite "$SUITE" $FILTER \
        --optimizer "$opt" --budget "$BUDGET" --reps "$REPS" \
        --jobs "$JOBS" --output-dir "$OUT_DIR/runs/$opt"
done

# --- 3) report --------------------------------------------------------------
echo "=== 3/3 report  $(date -Is)"
"$PY" scripts/lambda_report.py "$OUT_DIR"
echo "finished=$(date -Is)   results: $OUT_DIR"
