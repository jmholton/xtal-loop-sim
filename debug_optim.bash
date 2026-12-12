#!/bin/bash
# CPU (reference) vs GPU render at n_cond=7.
#   bash debug_optim.bash [SCENE]
for d in "$(dirname "$0")" "${SLURM_SUBMIT_DIR:-.}"; do
    [ -f "$d/common.sh" ] && . "$d/common.sh" && break
done
[ -n "${REPO_DIR:-}" ] || { echo "$0: cannot find common.sh" >&2; exit 1; }
cd "$REPO_DIR"
pick_scene "$1"
need_gpu

echo "=== CPU render n_cond=7 (reference) ===" >&2
time $PT render.py "$SCENE" --device cpu --n-cond 7 --output scene_ref.jpg

echo "=== GPU render n_cond=7 ===" >&2
time $PT render.py "$SCENE" --device cuda --n-cond 7 --output scene_optim.jpg

echo "=== Compare ===" >&2
$PT - <<'EOF'
from PIL import Image
import numpy as np
ref = np.array(Image.open("scene_ref.jpg")).astype(float)
new = np.array(Image.open("scene_optim.jpg")).astype(float)
diff = np.abs(ref - new)
print(f"CPU vs GPU (n_cond=7): max={diff.max():.1f}  mean={diff.mean():.3f}  pixels_off_by_>10: {(diff.max(axis=2)>10).sum()}")
EOF
