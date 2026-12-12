#!/bin/bash
# cProfile one GPU render.   bash profile_gpu.bash [SCENE]
for d in "$(dirname "$0")" "${SLURM_SUBMIT_DIR:-.}"; do
    [ -f "$d/common.sh" ] && . "$d/common.sh" && break
done
[ -n "${REPO_DIR:-}" ] || { echo "$0: cannot find common.sh" >&2; exit 1; }
cd "$REPO_DIR"
pick_scene "$1"
need_gpu
$PT profile_gpu.py "$SCENE"
