#!/bin/bash
#SBATCH --job-name=gaab-build-suite
#SBATCH --account=plgat2026-cpu       # Ares CPU grant; override with `sbatch -A ...`
#SBATCH --partition=plgrid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=24:00:00               # rough estimate 10-15 h at the defaults; the gate dominates
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err
#
# Rebuild the benchmark suite from the candidate grid, keeping only problems that
# grok on EVERY screened instance. Six steps, run one after another:
#
#   1) screen   Adam reference on every candidate      -> grokking_screened.json
#   2) gate     deepest minimum found must generalize  -> grokking_globalmin.json
#   3) refine   margin band + no gated instance lost   -> grokking_robust.json
#   4) stable   all of INSTANCES must have survived    -> grokking_stable.json
#   5) ops      the stable problems under a-b and a*b  -> grokking_stable_{sub,mul}.json
#   6) install  copy the results into suites/ as <NAME>.json (screened),
#               <NAME>_stable.json and <NAME>_stable_{sub,mul}.json
#
# generate_data.slurm picks the installed grokking_v2 suites up by itself. Installing
# never overwrites a different suite: it stops and asks for another NAME instead.
#
# Submit from the repo root (hpc/logs must exist before submitting):
#     mkdir -p hpc/logs
#     sbatch --export=ALL,OUT_DIR=results/suite_build hpc/build_suite.slurm
#
# Resuming: steps 1, 2 and 5 are skipped if their output is already in OUT_DIR, so
# resubmit with the same OUT_DIR after a timeout. A step interrupted midway starts
# over. Use a NEW OUT_DIR whenever you change a setting.

set -euo pipefail

GAAB=/net/afscra/people/plgwniec/Grokking-as-a-benchmark
ATLAS=/net/afscra/people/plgwniec/bench-atlas
PY="${PY:-$ATLAS/.venv/bin/python}"   # the venv gaab is installed in (hpc/README.md)

cd "${SLURM_SUBMIT_DIR:-$GAAB}"
OUT_DIR="${OUT_DIR:-results/suite_build}"
mkdir -p "$OUT_DIR"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

JOBS="${SLURM_CPUS_PER_TASK:-48}"
export SRUN_CPUS_PER_TASK="$JOBS"     # recent Slurm: srun does not inherit --cpus-per-task

# --- knobs (override via environment) ---------------------------------------
PRESET="${PRESET:-default}"           # candidate grid: quick | default | full
INSTANCES="${INSTANCES:-1 2 3}"       # more instances = a stricter stability test
STEPS="${STEPS:-60000}"               # Adam steps per run (screen and gate)
MIN_FRACTION="${MIN_FRACTION:-}"      # screen: share of instances that must grok (empty: 1/3).
                                      # 1.0 gives the same stable suite with a much cheaper
                                      # gate, but a smaller grokking_robust.json
RESTARTS="${RESTARTS:-64}"            # gate: random restarts per instance
MEMORIZERS="${MEMORIZERS:-4}"         # gate: constructed memorizers per instance
NAME="${NAME:-grokking_v2}"            # install: name of the new suite
SUITES_DIR="${SUITES_DIR:-suites}"    # install: where it goes
BAND="${BAND:-0.05}"                  # refine: relative f-margin over the best memorizer

SCREENED="$OUT_DIR/grokking_screened.json"
GATED="$OUT_DIR/grokking_globalmin.json"
ROBUST="$OUT_DIR/grokking_robust.json"
STABLE="$OUT_DIR/grokking_stable.json"

echo "host=$(hostname) cpus=${JOBS} out=${OUT_DIR} started=$(date -Is)"
echo "preset=${PRESET} instances=${INSTANCES} steps=${STEPS} min_fraction=${MIN_FRACTION:-1/3}" \
     "restarts=${RESTARTS} memorizers=${MEMORIZERS} band=${BAND}"

# --- 1) screen the candidate grid -------------------------------------------
echo "=== 1/6 screen  $(date -Is)"
if [[ -s "$SCREENED" ]]; then
    echo "found $SCREENED, skipping"
else
    # shellcheck disable=SC2086  # INSTANCES is deliberately word-split
    srun "$PY" scripts/screen_suite.py \
        --preset     "$PRESET" \
        --instances  $INSTANCES \
        --steps      "$STEPS" \
        ${MIN_FRACTION:+--min-fraction "$MIN_FRACTION"} \
        --jobs       "$JOBS" \
        --out        "$SCREENED" \
        --output-dir "$OUT_DIR"
fi

# --- 2) global-minimum gate -------------------------------------------------
echo "=== 2/6 gate    $(date -Is)"
if [[ -s "$OUT_DIR/globalmin.csv" ]]; then
    echo "found $OUT_DIR/globalmin.csv, skipping"
else
    srun "$PY" scripts/globalmin_gate.py \
        --suite      "$SCREENED" \
        --out        "$GATED" \
        --out-dir    "$OUT_DIR" \
        --restarts   "$RESTARTS" \
        --memorizers "$MEMORIZERS" \
        --steps      "$STEPS" \
        --jobs       "$JOBS"
fi

# --- 3) robustness band + consistency ---------------------------------------
echo "=== 3/6 refine  $(date -Is)"
"$PY" scripts/refine_suite.py \
    --suite   "$SCREENED" \
    --reports "$OUT_DIR/globalmin.csv" \
    --out     "$ROBUST" \
    --out-dir "$OUT_DIR" \
    --band    "$BAND" \
    --min-keep-fraction 1.0

# --- 4) keep only specs that survived on every screened instance ------------
# Step 3 is unanimous over the GATED instances only; those that failed screening
# are not among them, so a spec that grokked on 1 of 3 can still get this far.
echo "=== 4/6 stable  $(date -Is)"
# shellcheck disable=SC2086
"$PY" - "$ROBUST" "$STABLE" $INSTANCES <<'PYEOF'
import sys

from gaab.problem import GrokkingSuite

src, dst = sys.argv[1:3]
wanted = sorted({int(i) for i in sys.argv[3:]})
suite = GrokkingSuite.load(src)
keep = [s for s in suite.specs if set(suite.instances_for(s)) == set(wanted)]
if not keep:
    sys.exit(f"No spec survived on all instances {wanted}; nothing written.")
stable = GrokkingSuite(
    [s.with_id(i + 1) for i, s in enumerate(keep)],
    instances=wanted,
    spec_instances={s.name: wanted for s in keep},
)
stable.save(dst)
print(f"Kept {len(keep)}/{len(suite.specs)} specs ({len(stable)} instances) -> {dst}")
print("by p:", stable.table()["p"].value_counts().sort_index().to_dict())
PYEOF

# --- 5) the same problems under subtraction and multiplication --------------
echo "=== 5/6 ops     $(date -Is)"
for op in sub mul; do
    summary="$OUT_DIR/screen_${op}_summary.csv"   # written whenever the screen completes
    if [[ -s "$summary" ]]; then
        echo "found $summary, skipping"
        continue
    fi
    # The script also exits non-zero when nothing grokked: a result, not a failure.
    srun "$PY" scripts/screen_op_variants.py \
        --suite "$STABLE" --op "$op" --steps "$STEPS" --jobs "$JOBS" \
        --out "$OUT_DIR/grokking_stable_${op}.json" --summary-dir "$OUT_DIR" \
        || [[ -s "$summary" ]] || { echo "screening $op failed" >&2; exit 1; }
done

# --- 6) install into suites/ ------------------------------------------------
echo "=== 6/6 install $(date -Is)"
mkdir -p "$SUITES_DIR"
declare -A INSTALL=(
    ["$NAME.json"]="$SCREENED"
    ["${NAME}_stable.json"]="$STABLE"
    ["${NAME}_stable_sub.json"]="$OUT_DIR/grokking_stable_sub.json"
    ["${NAME}_stable_mul.json"]="$OUT_DIR/grokking_stable_mul.json"
)
for dst in "${!INSTALL[@]}"; do      # check everything before copying anything
    if [[ -e "$SUITES_DIR/$dst" ]] && ! cmp -s "${INSTALL[$dst]}" "$SUITES_DIR/$dst"; then
        echo "$SUITES_DIR/$dst already holds a different suite; nothing installed." >&2
        echo "Resubmit with the same OUT_DIR and another NAME (only minutes of work left)." >&2
        exit 1
    fi
done
for dst in "${!INSTALL[@]}"; do
    if [[ -s "${INSTALL[$dst]}" ]]; then
        cp "${INSTALL[$dst]}" "$SUITES_DIR/$dst"
        echo "installed $SUITES_DIR/$dst"
    else
        echo "nothing grokked for $dst, not installed"
    fi
done

echo "finished=$(date -Is)   stable suite: $SUITES_DIR/${NAME}_stable.json"
