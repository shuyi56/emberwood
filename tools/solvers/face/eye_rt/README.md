# eye_rt: the solved eye, ray traced (Rust)

A ray tracer built for the eye: the build's skin and lashes are triangles in a BVH, and the eye itself is analytic
optics, so the cornea refracts exactly and the iris is lit the way a real one is. Findings, the benchmark against
Cycles and the sources are in `docs/face/eye-ray-tracer.md`.

| Piece | What it does |
| --- | --- |
| `scene.py` | the scene stage: the skin round one eye (its albedo and wetness), lashes grown on the lash row, the cornea fit to the build, the iris texture for the pupil's size, the lights and cameras. One folder both renderers read. |
| `src/` | the tracer (`main.rs`: optics, light maps, path tracer, stages; `bvh.rs`; `vec.rs`) |
| `bench.py` | eye_rt against Cycles: the same scene, timed, with per-effect gauges and a sheet |
| `pupil.py` | the pupil's response to light, as a sheet |
| `blender/face/eye_rt_cycles.py` | the same scene built in Cycles, for the benchmark |

## Run

    cargo build --release                                  # in this folder; Rust 1.80+
    python3 tools/solvers/face/eye_rt/scene.py BUNDLE GEO SCENE      # BUNDLE: eye_truth_export.py's npz; GEO: the build's geo.json(.gz)
    tools/solvers/face/eye_rt/target/release/eye_rt SCENE OUT --quick
    python3 tools/solvers/face/eye_rt/bench.py BUNDLE GEO OUT [--quick] --cycles-python PY     # PY: a Python with pip's bpy (5.3)
    python3 tools/solvers/face/eye_rt/pupil.py BUNDLE GEO OUT

For the Warden's T1 eye: BUNDLE `/mnt/project-files/eye-catchlight/truth/T1.npz`, GEO
`/mnt/project-files/eye-catchlight/final-eye/geo.json.gz`.

`eye_rt` flags: `--quick` (views eye and iris, 600 px, 16 samples, 1 M photons per light), `--views eye,corner,iris,q34,side,iris-temple`
(a `-temple` suffix renders that camera under the temple test light alone), `--size`, `--spp`, `--photons`, `--seed`,
`--cache DIR`, `--threads`, `--diffuse-depth` (3), `--spec-depth` (4).

Outputs in OUT: `<view>.f32` (linear RGB, rows top down), `<view>.kind` (the surface each pixel's first ray met: 0
background, 1 white, 2 iris, 3 pupil, 4 the limbus's inner wall, 5 skin, 6 lash, 7 wet skin), `<view>.spec` (the tear
film's mirror share), `map-<light>.f32` and `rim-<light>.f32` (each light's irradiance on the iris plane and on the
limbus's wall, RGB planes, 256 x 256 over +-6.4 mm), `eye_rt.json` (seconds and cache use per stage, the light maps'
gains).

## Stages and caches

Every stage is cached on disk keyed on its own inputs (the scene's key, the stage's settings, the program's source):

| Stage | Key | Typical time (4 cores) |
| --- | --- | --- |
| scene (Python) | the bundle and geo by value, the parameters, scene.py | 1 s; the iris texture under it 28 s, cached apart (`iris-cache-*.npz`) |
| BVH | scene, code | under 0.1 s built, read from the cache otherwise |
| light map per light | scene, code, light, photons | 0.4 to 4 s (the ambient map traces a path at every photon that meets the face) |
| view | scene, code, camera, size, samples, seed | quick: 5 to 6 s per view at 600 px, 16 samples |

A change to a view's size or samples rebuilds only that view; a change to the photons rebuilds the maps and the views.
