# common.sh: settings for the shell helpers (*.bash, *.slurm, submit.sh).
# Source it, do not run it.  Nothing here is required: with no settings at all the
# helpers run locally with the first Python that has numpy.
#
# Each setting is looked up in this order:
#   1. environment variable (e.g. PT=/opt/torch/bin/python bash test_gpu.bash)
#   2. settings.local in the repository root (gitignored; copy settings.template)
#   3. detection
#   4. built-in default
#
# Defines: REPO_DIR, PT, HAVE_GPU (1/0) and load_settings.
#
# Callers locate this file with the snippet below, which also works under sbatch
# (where the job script runs from a spool copy and $0 points there):
#   for d in "$(dirname "$0")" "$(dirname "$0")/.." "${SLURM_SUBMIT_DIR:-.}" "${SLURM_SUBMIT_DIR:-.}/.."; do
#       [ -f "$d/common.sh" ] && . "$d/common.sh" && break
#   done

# Read KEY=VALUE lines from a settings file, but never override a variable that is
# already set in the environment.  Values are taken literally (no $ expansion);
# one pair of surrounding quotes is removed.
load_settings() {
    [ -f "$1" ] || return 0
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line%$'\r'}
        case "$line" in ''|\#*) continue ;; esac
        key=${line%%=*}
        case "$key" in ''|*[!A-Za-z0-9_]*) continue ;; esac
        [ "$key" = "$line" ] && continue
        val=${line#*=}
        case "$val" in \"*\"|\'*\') val=${val:1:${#val}-2} ;; esac
        eval "isset=\${$key+x}"
        [ -n "$isset" ] || export "$key=$val"
    done < "$1"
}

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
load_settings "$REPO_DIR/settings.local"

# Python: $PT, then python3 if it has numpy, then the /programs PyTorch bundle.
if [ -z "${PT:-}" ]; then
    for p in python3 python /programs/pytorch/envs/pt/bin/python /programs/pytorch/bin/python3; do
        if command -v "$p" >/dev/null 2>&1 && "$p" -c "import numpy" >/dev/null 2>&1; then
            PT=$(command -v "$p")
            break
        fi
    done
fi
if [ -z "${PT:-}" ]; then
    echo "common.sh: no Python with numpy found; install requirements.txt or set PT=/path/to/python" >&2
    exit 1
fi

# GPU: torch with CUDA under $PT.
if "$PT" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    HAVE_GPU=1
else
    HAVE_GPU=0
fi
echo "python: $PT  ($( [ "$HAVE_GPU" = 1 ] && echo 'CUDA GPU found' || echo 'no CUDA GPU found' ))" >&2

# Stop with a clear message when a step needs the GPU and there is none.
need_gpu() {
    if [ "$HAVE_GPU" != 1 ]; then
        echo "$(basename "$0"): needs PyTorch with a CUDA GPU (none found under $PT); set PT to a CUDA-enabled Python" >&2
        exit 2
    fi
}

# Scene for the benchmark helpers: first argument, then $SCENE, then scene.yaml
# (built by the pipeline in README.md), then the shipped Hampton example.
pick_scene() {
    SCENE=${1:-${SCENE:-scene.yaml}}
    if [ ! -f "$SCENE" ]; then
        echo "$SCENE not found; using scene_files/hampton_300um.yaml" >&2
        SCENE=scene_files/hampton_300um.yaml
    fi
}
