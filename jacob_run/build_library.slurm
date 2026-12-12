#!/bin/bash
#SBATCH --job-name=jhoop_lib
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --output=build_%j.log

# Full 360-frame library for James's hi-mag scene (634x480 @ 0.9139 um, served
# on the 704x480 sensor raster).  supersample 1 / pan 0.2 mm: the defaults
# (4 / 0.6) are sized for the 7.4 um/px mid-mag scenes and give ~100 Mpx per
# frame here (~1 h/frame).
#   bash ../submit.sh build_library.slurm <scene stem>   # Slurm if present, else local
#   sbatch build_library.slurm <scene stem>
#   bash build_library.slurm <scene stem>                # locally
# The stem can also come from $SCENE_NAME (default james_himag).
# Settings (JACOB_REPO, JACOB_PYTHON, JACOB_WORK): see settings.template.
# Without a CUDA GPU it builds on the CPU (--allow-cpu): roughly 18 h per library.
for d in "$(dirname "$0")/.." "$(dirname "$0")" "${SLURM_SUBMIT_DIR:-.}/.." "${SLURM_SUBMIT_DIR:-.}"; do
    [ -f "$d/common.sh" ] && . "$d/common.sh" && break
done
[ -n "${REPO_DIR:-}" ] || { echo "$0: cannot find common.sh (submit from the repository or jacob_run/)" >&2; exit 1; }
. "$REPO_DIR/jacob_run/jacob_env.sh"

NAME=${1:-${SCENE_NAME:-james_himag}}
SCENE=$W/scene_files/$NAME.yaml
echo "=== scene $SCENE ==="
[ -f "$SCENE" ] || { echo "$SCENE not found; build it with make_scene.py / add_ice.py" >&2; exit 1; }
LIBDEV=(--device $DEVICE)
[ "$DEVICE" = cpu ] && LIBDEV+=(--allow-cpu)
export PYTHONUNBUFFERED=1
cd "$J"

echo "=== Node: ${SLURMD_NODENAME:-$(hostname)}  GPU: ${CUDA_VISIBLE_DEVICES:-default}  start $(date) ==="
echo "=== check render at photo pose (scene motor), n_cond=7 ==="
"$JPY" render.py "$SCENE" --device $DEVICE --n-cond 7 --output "$W/probe/check_${NAME}.png"

echo "=== full library ==="
time "$JPY" -m loop_sim.library --scene "$SCENE" --root "$W/frame_library" \
    --supersample 1 --pan-mm 0.2 "${LIBDEV[@]}"
echo "=== done $(date) ==="
"$JPY" -m loop_sim.library --scene "$SCENE" --root "$W/frame_library" \
    --supersample 1 --pan-mm 0.2 --status
