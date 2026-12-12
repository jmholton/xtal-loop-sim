# CLAUDE.md — xtal-loop-sim (loop-sim)

Guidance for Claude Code (or any assistant) working in a clone of this repository.

## What this repository does

It simulates a bright-field microscope image of a protein crystal mounted in a nylon cryo-loop,
as a beamline sample camera would see it. The model is Snell's-law refraction at every interface,
Beer-Lambert absorption, and Koehler condenser illumination (soft NA edges from multiple
condenser rays). A separate grid ray-cast reports how much of each material (crystal, solvent,
nylon) an X-ray beam illuminates. Output is an image file, or a live AXIS-compatible MJPEG HTTP
stream that can stand in for a real network camera. Uses: alignment-algorithm development,
training data, dose and background estimation. `README.md` is the user guide.

## Layout

```
render.py            CLI: load a scene YAML, set goniometer motors, render one image
generate_scene.py    merge component YAMLs + template.yaml into a scene
digitize_fiber.py    interactive: click a loop fiber on a photo -> hoop.yaml
add_stem.py / add_droplet.py / add_crystal.py   build scene components from hoop.yaml
make_beam_image.py   write a PNG X-ray beam profile (pixel size embedded in the PNG)
template.yaml        camera, geometry, beam and material defaults
scene_files/         complete example scenes (Hampton 300 um, MiTeGen 200 um)
loop_sim/
  scene/       scene.py (YAML loader, next_interface), primitives, tube, surface_mesh, csg, materials
  renderer/    microscope.py (optical ray tracer), beam.py (X-ray illuminated volumes)
  motors/      goniometer.py (tx/ty/tz/rotx/roty/rotz/zoom -> pose)
  server/      camera_server.py (AXIS-style HTTP server)
crystal_harvester/   builds whole scenes from catalogue loop/mount parameters
jacob_run/           scripts for a separate fork of the renderer (see below)
*.bash, *.slurm, profile_*.py   ad hoc benchmark and CPU-vs-GPU comparison scripts
```

## Dependencies

- Python 3 with `numpy`, `scipy`, `Pillow`, `PyYAML`, `tifffile` (`requirements.txt`).
- `matplotlib` with a Tk backend for `digitize_fiber.py` (interactive window) and some
  plotting. It is not in `requirements.txt`.
- Optional: PyTorch with CUDA for `--device cuda`. Torch is imported only on the GPU path, and
  the CPU path (float64, numpy) is the reference and needs no torch. Also not in `requirements.txt`.
- There is no `setup.py`/`pyproject.toml`. Run scripts from the repository root so
  `loop_sim` and `crystal_harvester` import from there, or put the root on `PYTHONPATH`.
  `crystal_harvester` runs as `python3 -m crystal_harvester.cli ...` (its docstring's
  `crystal-harvester` command is not installed by anything).

## Running

```sh
python3 render.py scene_files/hampton_300um.yaml --n-cond 7 --output test.png
python3 render.py scene.yaml --roty 45 --tx 0.05 --n-cond 7 --device cuda
```
`--n-cond` defaults to 1, a fast preview with a hard NA edge. 7 (centre + hex ring) gives smooth
edges; more than 7 costs time for little gain. The format follows the `--output` extension, and
the default is `<scene>.jpg`. Motor values on the command line override the scene's `motor:`
block. `scene.yaml`, `loop.yaml` and all images are git-ignored, so build your own with the
pipeline in `README.md` (digitize -> stem -> droplet -> crystal -> generate_scene).

`template.yaml` points `beam.image` at `beam.png`. Create it with `make_beam_image.py`. It is
needed only for X-ray volume reporting, and a scene can instead give inline
`fwhm_x/fwhm_y/profile` (as the `scene_files/` examples do).

The camera server has no command-line entry point on this branch; start it from Python:
```python
from loop_sim.scene.scene import load
from loop_sim.server.camera_server import CameraServer
CameraServer(load("scene.yaml"), host="127.0.0.1", port=8080, n_cond=1).start()
```
**`CameraServer` binds `0.0.0.0` (all interfaces) by default** and has no authentication.
`/motor` changes state. Pass `host="127.0.0.1"` unless you mean to expose it.
Endpoints: `/axis-cgi/mjpg/video.cgi`, `/axis-cgi/jpg/image.cgi`, `/motor?tx=..&roty=..`
(GET or POST, returns JSON), `/beam`. Each motor change triggers a full re-render, so serve with
a small `n_cond` on CPU.

## Settings

The renderer needs no configuration: everything comes from the scene YAML (camera, geometry,
beam, materials, objects) and command-line options. The `.slurm` and `.bash` helpers source
`common.sh`, which picks the Python (`$PT`, then `python3` with numpy, then
`/programs/pytorch/envs/pt/bin/python`) and checks for a CUDA GPU. Optional settings
(`PT`, `SLURM_ACCOUNT`, `SLURM_PARTITION`, `SLURM_EXTRA`, `JACOB_REPO`, `JACOB_PYTHON`,
`JACOB_WORK`) come from the environment, then a git-ignored `settings.local` (copy
`settings.template`). Slurm is never required: `submit.sh JOB.slurm` uses sbatch if it exists
and runs locally otherwise, and every `.slurm` file also runs under plain `bash`.

## Testing

There is no test suite. The working regression check is CPU against GPU. Render the same scene
with `--device cpu` and `--device cuda` to **PNG** (JPEG noise hides real differences) and count
pixels differing by more than 10 (see `run_gpu.slurm`). Nearly all differences are binary flips
at total-internal-reflection or NA-cutoff edges caused by float32 geometry, not noise. At
704x480 the accepted level has been up to roughly 35k pixels at n_cond=1 and 60k at n_cond=7.
A jump well beyond that means something broke. The GPU is typically 20-50x faster.

## Conventions and gotchas

- **Units:** lengths in mm (camera `pixel_size` is mm per pixel at zoom 1), angles in degrees,
  `mu_optical`/`mu_xray` in mm^-1. `color` is a per-channel Beer-Lambert factor, not a paint colour.
- **Object order is priority.** The first object containing a point wins. The crystal must be
  listed before the droplet, or every crystal point is assigned solvent and the crystal
  disappears. `generate_scene.py` keeps component order.
- **The stem is two tubes** (`stem_1`, `stem_2`, from `add_stem.py`). Merging them into one
  helical tube loses the second fiber and the dark crossover shadows that make it look right.
- **Handedness:** `template.yaml` uses `camera_slow: [0,-1,0]` with `beam_axis: [0,0,1]`,
  a left-handed camera frame (`(fast x slow) . beam < 0`). Code that assumes right-handed axes
  mirrors vertical motion once phi is non-zero. Derive directions from the scene geometry,
  not from fixed signs.
- Real cameras can have non-square pixels. The renderer assumes square pixels, so rescale one
  axis of digitized coordinates to match.
- `Scene.next_interface(origins, dirs)` returns `t` (inf = left the scene), outward `normals`,
  and `mat_out_oi`, the object index entered (-1 = background). `microscope._trace_rays`
  keeps the same convention. Its lookup tables put the background at index 0, so object k is
  at k+1. Keep the two in step.
- **float32 on the GPU path:** at ~50 mm ray distances the float32 ULP is ~6 nm. The material
  after an interface is found by probing the already-computed entry/exit intervals at
  `t + 1e-4` mm (100 nm). Do not replace this with secondary probe rays fired from the float32
  hit point: they land on the wrong side about half the time. Tube normals from the CUDA kernel
  are float32 and get recomputed in float64 (`Tube.recompute_normals_f64`). Mesh normals are
  looked up per face and are already float64.
- Condenser rays start 50 mm upstream and are shifted laterally so they converge on the pixel
  centre. Without the shift, off-axis rays miss the sample entirely.
- `jacob_run/` drives the renderer on this repository's `performance-correctness-optimizations`
  branch (Jacob Doughty's fork, with frame libraries and a web UI camera server). Its
  generators (`make_scene.py`, `add_ice.py`) run against this branch; the render, library,
  postprocess, beam-scan and serve steps need a checkout of that branch named by `JACOB_REPO`
  (see `jacob_run/README.md`). Paths resolve through `jacob_run/_paths.py`. It is not part of
  the core package.
