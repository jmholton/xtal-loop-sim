#!/bin/bash
# cProfile one CPU render.   bash profile_render.bash [SCENE]
for d in "$(dirname "$0")" "${SLURM_SUBMIT_DIR:-.}"; do
    [ -f "$d/common.sh" ] && . "$d/common.sh" && break
done
[ -n "${REPO_DIR:-}" ] || { echo "$0: cannot find common.sh" >&2; exit 1; }
cd "$REPO_DIR"
pick_scene "$1"

# Install missing deps if needed (into $PT's environment)
$PT -c "import yaml" 2>/dev/null || $PT -m pip install pyyaml --quiet
$PT -c "import PIL"  2>/dev/null || $PT -m pip install pillow --quiet
$PT -c "import scipy" 2>/dev/null || $PT -m pip install scipy --quiet

$PT profile_render.py "$SCENE"
