# jacob_run — James's hi-mag scenes on Jacob's renderer and camera server

Scripts for running James's digitized hi-mag loop (`../hoop.yaml`, from
[`real_loop_himag.jpg`](../real_loop_himag.jpg)) through Jacob Doughty's version of
the renderer, which is this repository's `performance-correctness-optimizations`
branch (frame libraries, a web-UI camera server).  Jacob's code is never
modified: everything here either generates input for it or wraps it at runtime.

![Real hi-mag loop beside the simulated icy loop](docs/icy_loop_real_vs_sim.jpg)

*Left, "real (BL831 hi-mag)": [`real_loop_himag.jpg`](../real_loop_himag.jpg),
the photo the hoop was digitized from.  It shows a clean loop with no ice and
no crystal; the scale bar is 100 µm.  Middle, "simulated with ice: 0°": the
same loop at the same pose and scale (`james_himag_rod60_ice2`).  The red bar
is a 60 × 20 µm crystal, and the specks on the fiber and across the drop are
ice flecks from `add_ice.py`.  Right, "simulated with ice: 80°": the same scene
turned nearly edge-on.  The drop shows as a lens around the fiber, ringed with
ice, and the crystal shows only as red fragments behind the ice.*

## Setup

Two things, both optional until a step needs them (environment variable, or a
line in `../settings.local`; see `../settings.template`):

| setting | used by | default |
|---|---|---|
| `JACOB_WORK` | everything: generated scene files, `components/`, `probe/` renders, `frame_library/` | `jacob_run/work` (git-ignored) |
| `JACOB_REPO` | `oneshot.slurm`, `build_library.slurm`, `postprocess.py`, `beam_scan.py`, `serve.py` | the current directory if it is a checkout of that branch; otherwise these steps stop and say how to make one |
| `JACOB_PYTHON` | the same steps | `$JACOB_REPO/.venv/bin/python` if it exists, else the main `PT`/`python3` |

`make_scene.py` and `add_ice.py` need only this branch (Python with
`requirements.txt` plus matplotlib).  For the rest, check out Jacob's branch beside
this one and build its venv:

```bash
git worktree add ../xtal-loop-sim-perf performance-correctness-optimizations
(cd ../xtal-loop-sim-perf && bash setup_venv.bash --skip-tests)
echo "JACOB_REPO=../xtal-loop-sim-perf" >> settings.local
```

| file | what it does |
|---|---|
| `make_scene.py` | Builds a hi-mag scene with the true BL831 pixel aspect, then runs `add_stem` / `add_droplet` / `add_crystal`.  Options: `--preset/--dim/--c-tilt` (crystal), `--drop-half-thickness` (Young–Laplace drop), `--nylon-mu`, `--base` (optics and materials; default `../scene.yaml`, else `../template.yaml`). |
| `add_ice.py` | Adds frost flecks (convex ice grains) to an existing scene, on the nylon (`--n`) and on the drop faces (`--n-drop`). |
| `oneshot.slurm` | Renders one scene at 0°, 80° and 90° (GPU if there is one).  `bash oneshot.slurm <stem>`, or `bash ../submit.sh oneshot.slurm <stem>` for Slurm |
| `postprocess.py` | Applies a 2.3 µm blur and the camera fit to `real_loop_himag.jpg`, then writes the 2×2 panel (0° \| photo / 80° \| 90°). |
| `beam_scan.py` | Computes the beam-weighted volume of crystal, nylon and drop (∝ scattered photons at equal flux) while Gaussian X-ray beams, optionally collimated (`--aperture W H`), scan horizontally.  Runs with Jacob's venv; writes a CSV and a plot. |
| `camera_fit.npy` | Camera fit to the photo: E, F, vignette amplitude = 0.996, 0.543, 0.288. |
| `build_library.slurm` | Builds the 360-frame library the camera server plays back.  `bash build_library.slurm <stem>`, or `bash ../submit.sh build_library.slurm <stem>` |
| `_paths.py`, `jacob_env.sh` | Resolve the settings above for the Python and shell scripts. |
| `serve.py` | Launches Jacob's camera server with two runtime fixes (see the docstring): the UI page from `static/`, and correct vertical motion for James's scenes. |
| `static/index.html` | Jacob's UI page; the control panel stays to the right of the video at any width. |

## Recipes

Run from the repository root.  `W` below is the work directory (`JACOB_WORK`,
default `jacob_run/work`); `JPY` is Jacob's Python.

```bash
W=jacob_run/work
JPY=../xtal-loop-sim-perf/.venv/bin/python

# 60 x 20 um rod, 52 um drop, absorbing nylon (used for Fig. TOC3-5)
python3 jacob_run/make_scene.py --name james_himag_rod60 --preset needle --dim 0.010 0.030 \
    --c-tilt 15 10 --drop-half-thickness 0.0524 --nylon-mu 20
# plus frost: 120 flecks on the nylon, 60 on the drop
python3 jacob_run/add_ice.py $W/scene_files/james_himag_rod60.yaml james_himag_rod60_ice2 \
    --n 120 --n-drop 60 --size 0.008 0.025

bash jacob_run/oneshot.slurm james_himag_rod60       # ~3 min on a GPU; or via submit.sh
$JPY jacob_run/postprocess.py rod60                  # writes $W/probe/rod60_panel.png
```

### Serving a scene live

1. Build its library: `bash jacob_run/build_library.slurm <stem>` (or through `submit.sh`).
2. Add it to the served list:
   `mkdir -p $W/served_scenes && ln -s ../scene_files/<stem>.yaml $W/served_scenes/`.
   Only link scenes that have a built library.  Every file in `--scene-dir`
   becomes a tab, and too many tabs push the control panel under the video.
3. Start the server detached, so it outlives the shell (don't `pkill -f` a
   pattern that also matches your own shell).  It listens on all interfaces
   with no authentication unless you pass `--host 127.0.0.1`:

```bash
W=$(cd jacob_run/work && pwd)
setsid nohup $JPY jacob_run/serve.py --host 127.0.0.1 \
  --scene $W/served_scenes/james_himag_rod60_ice2.yaml \
  --scene-dir $W/served_scenes \
  --library-root $W/frame_library \
  --preview-root $W/frame_library_preview \
  --port 8081 > $W/server.log 2>&1 < /dev/null &
```

Open http://localhost:8081 (or the host's name, if you bound it more widely).
The photo pose is `POST /motor?tx=0.076732&ty=-0.039846&tz=0&rotx=0`.

## Numbers worth knowing

- BL831 hi-mag pixels are 0.8233 (h) × 0.9139 (v) µm.  Scenes render on a
  square 634×480 grid at 0.9139 µm, which the server resamples to the 704×480
  sensor (field of view 579 × 439 µm).  The hoop's digitized y values are
  scaled by 1.110.
- Library builds: `--supersample 1 --pan-mm 0.2`.  The defaults are sized for
  the 7.4 µm mid-mag scenes and give ~100 Mpx frames here.  A frame takes about
  6 s; 360 frames take about 35 min.
- Ice is slow: each fleck is a separate object.  `rod60_ice2` (180 flecks)
  took 168 s per frame, so its library took 17 h.
- The "stale" badge on James's libraries only means `pan_mm` differs from the
  default; they still serve.
- The live server shows Jacob's default camera response with no blur, so it
  looks darker and sharper than `postprocess.py` output.
