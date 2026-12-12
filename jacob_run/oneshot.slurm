#!/bin/bash
#SBATCH --job-name=jhoop_1shot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --output=oneshot_%j.log

# One-shot renders of a jacob_run scene at 0, 80 and 90 deg with Jacob's renderer.
#   bash ../submit.sh oneshot.slurm james_himag_rod60   # Slurm if present, else local
#   sbatch oneshot.slurm james_himag_rod60
#   bash oneshot.slurm james_himag_rod60                # locally
# The scene stem can also come from $SCENE_NAME (not $NAME, which many shells
# set to the host name).
# reads WORK/scene_files/<stem>.yaml, writes WORK/probe/<stem without james_himag_>_raw_rotx*.png
# then blur + camera match + panel:
#   $JPY jacob_run/postprocess.py <stem>
# 80/90 use ty=0: the scene's ty puts the photo pose's vertical offset into depth.
# Settings (JACOB_REPO, JACOB_PYTHON, JACOB_WORK): see settings.template.
# Without a CUDA GPU it renders on the CPU, which is much slower.
for d in "$(dirname "$0")/.." "$(dirname "$0")" "${SLURM_SUBMIT_DIR:-.}/.." "${SLURM_SUBMIT_DIR:-.}"; do
    [ -f "$d/common.sh" ] && . "$d/common.sh" && break
done
[ -n "${REPO_DIR:-}" ] || { echo "$0: cannot find common.sh (submit from the repository or jacob_run/)" >&2; exit 1; }
. "$REPO_DIR/jacob_run/jacob_env.sh"

NAME=${1:-${SCENE_NAME:-}}
[ -n "$NAME" ] || { echo "usage: oneshot.slurm SCENE_STEM  (or SCENE_NAME=... in the environment)" >&2; exit 1; }
SCENE=$W/scene_files/$NAME.yaml
[ -f "$SCENE" ] || { echo "$SCENE not found; build it with make_scene.py / add_ice.py" >&2; exit 1; }
cd "$J"
"$JPY" render.py "$SCENE" --device $DEVICE --n-cond 7 --rotx 0 --output "$W/probe/${NAME#james_himag_}_raw_rotx0.png"
"$JPY" render.py "$SCENE" --device $DEVICE --n-cond 7 --rotx 80 --ty 0 --output "$W/probe/${NAME#james_himag_}_raw_rotx80.png"
"$JPY" render.py "$SCENE" --device $DEVICE --n-cond 7 --rotx 90 --ty 0 --output "$W/probe/${NAME#james_himag_}_raw_rotx90.png"
