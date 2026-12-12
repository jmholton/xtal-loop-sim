#!/bin/bash
# Time one CPU and one GPU render of the same scene.
#   bash test_gpu.bash [SCENE]      (default scene.yaml, else scene_files/hampton_300um.yaml)
for d in "$(dirname "$0")" "${SLURM_SUBMIT_DIR:-.}"; do
    [ -f "$d/common.sh" ] && . "$d/common.sh" && break
done
[ -n "${REPO_DIR:-}" ] || { echo "$0: cannot find common.sh" >&2; exit 1; }
cd "$REPO_DIR"
pick_scene "$1"

echo "=== CPU render ===" >&2
time $PT render.py "$SCENE" --device cpu  --output scene_cpu.jpg

need_gpu
echo "=== GPU render ===" >&2
time $PT render.py "$SCENE" --device cuda --output scene_gpu.jpg
