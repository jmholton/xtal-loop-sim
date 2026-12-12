#!/bin/bash
# GPU render, compared with a previous GPU render (scene_gpu.jpg from test_gpu.bash).
#   bash test_optim.bash [SCENE]
for d in "$(dirname "$0")" "${SLURM_SUBMIT_DIR:-.}"; do
    [ -f "$d/common.sh" ] && . "$d/common.sh" && break
done
[ -n "${REPO_DIR:-}" ] || { echo "$0: cannot find common.sh" >&2; exit 1; }
cd "$REPO_DIR"
pick_scene "$1"
need_gpu

echo "=== GPU render (optimized) ===" >&2
time $PT render.py "$SCENE" --device cuda --output scene_optim.jpg

echo "=== Compare with previous GPU output ===" >&2
if [ -f scene_gpu.jpg ]; then
    $PT - <<'EOF'
from PIL import Image
import numpy as np
a = np.array(Image.open("scene_gpu.jpg")).astype(float)
b = np.array(Image.open("scene_optim.jpg")).astype(float)
diff = np.abs(a - b)
print(f"Max pixel diff: {diff.max():.1f}  Mean: {diff.mean():.3f}")
EOF
else
    echo "No previous scene_gpu.jpg to compare against"
fi
