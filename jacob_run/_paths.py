"""Where jacob_run's inputs and outputs live.  Nothing here needs configuring.

Each setting is looked up in this order: environment variable, then
settings.local in the repository root (KEY=value lines; see settings.template),
then detection, then a built-in default.

  REPO        this repository (hoop.yaml, add_*.py, real_loop_himag.jpg):
              the parent of this directory, always.
  WORK        JACOB_WORK, else jacob_run/work.  Generated scene files,
              components, probe/ renders and frame libraries go here.
  jacob_repo  JACOB_REPO, else the current directory if it is a checkout of
              the performance-correctness-optimizations branch.  Needed only by
              the steps that use Jacob's renderer (postprocess, beam_scan, serve).

Relative paths in settings are relative to the repository root.
"""
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
REPO = os.path.dirname(HERE)
BRANCH = "performance-correctness-optimizations"


def _read_settings():
    out = {}
    try:
        with open(os.path.join(REPO, "settings.local")) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                    v = v[1:-1]
                out[k.strip()] = v
    except OSError:
        pass
    return out


_SETTINGS = _read_settings()


def setting(key, default=None):
    v = os.environ.get(key)
    if v:
        return v
    return _SETTINGS.get(key) or default


def _abs(p):
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(REPO, p))


def _is_jacob_repo(d):
    return os.path.isfile(os.path.join(d, "loop_sim", "library", "frame_library.py"))


WORK = _abs(setting("JACOB_WORK", os.path.join(HERE, "work")))


def work(*parts, mkdir=True):
    """A path inside WORK; with mkdir, its parent directory is created."""
    p = os.path.join(WORK, *parts)
    if mkdir:
        os.makedirs(os.path.dirname(p) if parts else p, exist_ok=True)
    return p


def jacob_repo():
    """Path to Jacob's renderer, put first on sys.path.  Exits with a one-line
    explanation when it cannot be found."""
    j = setting("JACOB_REPO")
    if j:
        j = _abs(j)
        if not _is_jacob_repo(j):
            sys.exit(f"JACOB_REPO={j} is not a checkout of the {BRANCH} branch "
                     "(no loop_sim/library/frame_library.py)")
    elif _is_jacob_repo(os.getcwd()):
        j = os.getcwd()
    else:
        sys.exit(f"this step needs Jacob's renderer, the {BRANCH} branch of this repository.  "
                 f"Make one with:  git -C {REPO} worktree add ../xtal-loop-sim-perf {BRANCH}  "
                 "then set JACOB_REPO to it (environment or settings.local), or run from inside it.")
    if j not in sys.path:
        sys.path.insert(0, j)
    return j


print(f"jacob_run: work dir {WORK}", file=sys.stderr)
