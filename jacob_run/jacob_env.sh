# jacob_env.sh: settings for jacob_run's job scripts.  Source it after common.sh.
# Defines J (Jacob's renderer checkout), JPY (its Python), W (work dir) and DEVICE.
# Same lookup order as _paths.py: environment, settings.local, detection, default.

abs_path() {
    case "$1" in /*) echo "$1" ;; *) echo "$REPO_DIR/$1" ;; esac
}
is_jacob_repo() { [ -f "$1/loop_sim/library/frame_library.py" ]; }

if [ -n "${JACOB_REPO:-}" ]; then
    J=$(abs_path "$JACOB_REPO")
    is_jacob_repo "$J" || { echo "JACOB_REPO=$J is not a checkout of the performance-correctness-optimizations branch" >&2; exit 1; }
elif is_jacob_repo "$PWD"; then
    J=$PWD
else
    echo "needs Jacob's renderer, the performance-correctness-optimizations branch of this repository." >&2
    echo "  git -C $REPO_DIR worktree add ../xtal-loop-sim-perf performance-correctness-optimizations" >&2
    echo "then set JACOB_REPO to it (environment or settings.local)." >&2
    exit 1
fi
J=$(cd "$J" && pwd)

if [ -n "${JACOB_PYTHON:-}" ]; then
    JPY=$JACOB_PYTHON
elif [ -x "$J/.venv/bin/python" ]; then
    JPY=$J/.venv/bin/python
else
    JPY=$PT
fi

W=$(abs_path "${JACOB_WORK:-jacob_run/work}")
mkdir -p "$W/probe" "$W/scene_files"

if "$JPY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    DEVICE=cuda
else
    DEVICE=cpu
fi
echo "jacob_run: renderer $J, python $JPY, device $DEVICE, work dir $W" >&2
