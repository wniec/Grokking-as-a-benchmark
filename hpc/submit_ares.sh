#!/bin/bash
# Submit the optimizer-roster comparison on the ROBUST grokking suite, on Ares.
#
#   bash hpc/submit_ares.sh           # full roster on the robust suite (grant plgat2026-cpu)
#   bash hpc/submit_ares.sh --test    # 3-algorithm smoke test, tiny budget
#   GRANT=plgother-cpu bash hpc/submit_ares.sh    # use a different grant
#
# It sizes the Slurm array to the algorithm roster, submits the array job, and
# then queues the aggregation as an afterok-dependent job, so the leaderboard is
# written automatically once every algorithm finishes.
#
# GRANT (your Ares CPU allocation, e.g. plgsomething-cpu) is REQUIRED.
# Override budget/reps/suite via the same environment variables the .slurm uses:
#   GRANT=... BUDGET=60000 REPS=5 SUITE=suites/grokking_v1_robust.json bash hpc/submit_ares.sh

set -euo pipefail
cd "$(dirname "$0")/.."      # repo root

TEST=0
for arg in "$@"; do
    case "$arg" in
        --test) TEST=1 ;;
        *) echo "unknown flag: $arg" >&2; exit 2 ;;
    esac
done

GRANT="${GRANT:-plgat2026-cpu}"
if [[ -z "${GRANT}" ]]; then
    echo "ERROR: set GRANT to your Ares CPU allocation, e.g. GRANT=plgfoo-cpu bash hpc/submit_ares.sh" >&2
    exit 2
fi
export GRANT

EXTRAS="${EXTRAS:---extra bench --extra cma}"
OUT_DIR="${OUT_DIR:-results/hpc_robust}"
export OUT_DIR

# Roster size -> array range (single source of truth: the registry).
N=$(uv run ${EXTRAS} python scripts/run_one_algorithm.py --list | wc -l)
echo "Roster: ${N} algorithms -> array 0-$((N-1))"

if [[ "${TEST}" == 1 ]]; then
    export BUDGET="${BUDGET:-4000}"
    export REPS="${REPS:-2}"
    export OUT_DIR="results/hpc_robust_test"
    # Smoke test: just three representative methods (indices into --list order).
    ARRAY="1,2,10"   # cma_es, de, pso
    echo "SMOKE TEST: budget=${BUDGET} reps=${REPS} out=${OUT_DIR} array=${ARRAY}"
else
    ARRAY="0-$((N-1))"
fi

JOBID=$(sbatch --parsable -A "${GRANT}" --array="${ARRAY}" hpc/run_benchmarks_ares.slurm)
echo "Submitted array job ${JOBID} (grant ${GRANT})."

# Aggregate once every array task succeeds.
AGG=$(sbatch --parsable -A "${GRANT}" \
    --job-name=gaab-agg --partition=plgrid --time=00:30:00 --mem=8G --cpus-per-task=4 \
    --dependency=afterok:"${JOBID}" \
    --output=hpc/logs/aggregate_%j.out --error=hpc/logs/aggregate_%j.err \
    --wrap="cd '${SLURM_SUBMIT_DIR:-$(pwd)}'; uv run ${EXTRAS} python scripts/aggregate_hpc.py --hpc-dir '${OUT_DIR:-results/hpc_robust}'")
echo "Queued aggregation job ${AGG} (runs after ${JOBID} completes)."
echo
echo "Watch:   squeue -u \$USER"
echo "Results: ${OUT_DIR:-results/hpc_robust}/gaab/<algo>/runs.csv  and  ${OUT_DIR:-results/hpc_robust}/comparison.csv"
