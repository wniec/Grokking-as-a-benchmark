#!/bin/bash
#SBATCH --job-name=gaab-bench-robust
#SBATCH --account=plgat2026-cpu      # Ares CPU grant; override at submit with `sbatch -A ...`
#SBATCH --array=0-18                 # one task per algorithm (19; see `--list`); submit_ares.sh sizes this
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24           # cores each algorithm parallelizes its problems over
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --partition=plgrid
#SBATCH --output=hpc/logs/%x_%A_%a.out
#SBATCH --error=hpc/logs/%x_%A_%a.err
#
# Compare the whole optimizer roster on the ROBUST grokking suite, on Ares.
# One array task = one optimizer, run on every surviving (spec, instance) of
# suites/grokking_v1_robust.json.  Pure CPU / NumPy -- Ares `plgrid` partition.
#
# Each task writes only its own file, so tasks never collide:
#     results/hpc_robust/gaab/<algo>/runs.csv
# When the whole array finishes, aggregate + rank:
#     uv run python scripts/aggregate_hpc.py --hpc-dir results/hpc_robust
#
# Submit from the repo root on Ares (sizes the array + sets the grant for you):
#     bash hpc/submit_ares.sh
# or by hand (account comes from the header above; set the array range):
#     sbatch --array=0-$(($(uv run python scripts/run_one_algorithm.py --list | wc -l)-1)) \
#         hpc/run_benchmarks_ares.slurm

set -euo pipefail

# The account/grant is set by the #SBATCH --account header above (or `sbatch -A`
# at submit time); it cannot be changed from inside a running job.
#
# --- knobs (override via environment at submit time) -----------------------
SUITE="${SUITE:-suites/grokking_v1_robust.json}"
OUT_DIR="${OUT_DIR:-results/hpc_robust}"
BUDGET="${BUDGET:-60000}"                              # function evaluations per run
REPS="${REPS:-5}"                                      # independent restarts per problem
SEED="${SEED:-42}"
# Optional extras that unlock the optional optimizers; drop one to skip those.
EXTRAS="${EXTRAS:---extra bench --extra cma}"          # bench=nevergrad(ng_*), cma=pycma_es

# --- environment -----------------------------------------------------------
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p hpc/logs "${OUT_DIR}"

# One BLAS thread per worker; the script fans out over the allocated cores.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

JOBS="${SLURM_CPUS_PER_TASK:-24}"

# --- one algorithm per array index (single source of truth: the registry) --
mapfile -t ALGOS < <(uv run ${EXTRAS} python scripts/run_one_algorithm.py --list)
ALGO="${ALGOS[${SLURM_ARRAY_TASK_ID:-0}]}"

echo "host=$(hostname)  cpus=${JOBS}  account=${SLURM_JOB_ACCOUNT:-?}  started=$(date -Is)"
echo "task=${SLURM_ARRAY_TASK_ID:-0}  algorithm=${ALGO}  suite=${SUITE}"
echo "budget=${BUDGET}  reps=${REPS}  out=${OUT_DIR}"

# gaab only, on the robust suite.  NO --instances: the runner then honors each
# spec's surviving instances (spec_instances) from the suite file.
srun uv run ${EXTRAS} python scripts/run_one_algorithm.py \
    --algorithm   "${ALGO}" \
    --benchmark   gaab \
    --suite       "${SUITE}" \
    --output-dir  "${OUT_DIR}" \
    --budget      "${BUDGET}" \
    --reps        "${REPS}" \
    --seed        "${SEED}" \
    --jobs        "${JOBS}"

echo "task=${SLURM_ARRAY_TASK_ID:-0} (${ALGO}) finished=$(date -Is)"
