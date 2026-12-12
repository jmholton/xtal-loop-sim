#!/bin/bash
# submit.sh: run a *.slurm job script on Slurm if there is one, otherwise locally.
#
#   bash submit.sh run_gpu.slurm
#   NAME=james_himag_rod60 bash submit.sh jacob_run/oneshot.slurm
#   LOCAL=1 bash submit.sh run_gpu.slurm         # force a local run
#
# Optional settings (environment or settings.local; see settings.template):
#   SLURM_ACCOUNT    -> sbatch --account
#   SLURM_PARTITION  -> sbatch --partition
#   SLURM_EXTRA      -> any further sbatch options, e.g. "--exclude=node1 --time=2:00:00"
# Slurm's own SBATCH_ACCOUNT / SBATCH_PARTITION variables work too.
# The job scripts can also be run directly: "sbatch run_gpu.slurm" or "bash run_gpu.slurm".
set -e
for d in "$(dirname "$0")" "${SLURM_SUBMIT_DIR:-.}"; do
    [ -f "$d/common.sh" ] && . "$d/common.sh" && break
done
[ -n "${REPO_DIR:-}" ] || { echo "submit.sh: cannot find common.sh" >&2; exit 1; }

job=${1:?usage: submit.sh JOB.slurm}
shift
[ -f "$job" ] || { echo "submit.sh: no such job script: $job" >&2; exit 1; }

if [ -z "${LOCAL:-}" ] && command -v sbatch >/dev/null 2>&1; then
    opts=(--export=ALL)
    [ -n "${SLURM_ACCOUNT:-}" ]   && opts+=(--account="$SLURM_ACCOUNT")
    [ -n "${SLURM_PARTITION:-}" ] && opts+=(--partition="$SLURM_PARTITION")
    # shellcheck disable=SC2206
    [ -n "${SLURM_EXTRA:-}" ]     && opts+=($SLURM_EXTRA)
    echo "Slurm found: sbatch ${opts[*]} $job $*" >&2
    exec sbatch "${opts[@]}" "$job" "$@"
else
    echo "no Slurm found (or LOCAL set), running $job locally on $(nproc) cores" >&2
    exec bash "$job" "$@"
fi
