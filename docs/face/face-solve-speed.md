# Face solve: speed (Rust)

John (2026-12-18): "Deformations are not free they force ridge changes. It requires a full face resolve. How do we speed
up the solver can rust help". A lid change re-runs the whole chain: eye_mould, face_outline, face_planes, perioral_fat,
face_solve, face_carve, nose_patch.

## Where the time went (before)

The Warden, dumped from the page (`dump-geo.cjs`), the chain run once to fill the caches, then a lid change (mrd1 4.0 to
4.5), each stage timed, then each profiled (cProfile). 4 cores, no GPU.

| stage | s | what took it |
|---|---|---|
| eye_mould | 36.7 | 840 SuperLU factorizations in the lid sheet's contact loop (lid_shell.relax_soft): 18 s; ray casts 3 s; its gauge and clay pictures 9.8 s |
| face_planes | 19.2 | ray casts for the depth maps (R-tree, about 9 s); the per-point quadratic fits and spreads in Python loops (7 s) |
| face_solve | 18.1 | 8 SuperLU factorizations in the ligament loop: 11.4 s; ray casts 3.6 s |
| face_carve | 10.6 | ray casts 7.5 s; JSON writes |
| nose_patch | 6.3 | remesh, ray casts |
| perioral_fat | 5.2 | ray casts, JSON |
| face_outline | 1.6 | |
| total | 98 | |

Three things recur: a sparse factorization redone from scratch when only the diagonal changes (29 s), trimesh's ray
casts through an R-tree for depth maps whose rays are all parallel (about 20 s), and `json.dump`, which runs Python's
pure-Python encoder (about 1.3 s per 14 MB head; `json.dumps` uses the C one).

## What changed

- `face_rs` (tools/solvers/face/face_rs, Rust, native and WASM) and `fast.py`, which uses it when installed:
  - `fast.spd`: faer's supernodal Cholesky, the pattern analysed once (the lid sheet keeps its pattern for all 60
    iterations and both eyes; face_solve's tie loop for all 8). Per factorization 7 to 10 times faster than SuperLU (lid sheet 21 ms to 3 ms, face solve 1.4 s to 0.15 s).
  - `fast.rays`: parallel rays by projecting the mesh onto the plane across them and binning its triangles on a grid
    (kept per mesh and direction). The front depth map of a head: 3.6 s in trimesh, 0.07 s.
  - face_planes' fits (`mls_quadric`, Householder QR on the weighted rows, and `gauss_mean`).
- `fast.dump`: `json.dumps` written in one go, the same bytes as `json.dump`.

The Python path is unchanged and stays the reference (`FACE_BACKEND=python`): run that way, every stage's output is
the same as before to the last bit.

## Check

| | Rust vs Python | Python vs itself, input moved 1e-12 |
|---|---|---|
| eye_mould output (max / p99, mm) | 4.2e-3 / 4.0e-4 | 2.1e-3 / 3.5e-4 |
| face_solve output | 4.2e-3 / 4.0e-4 | |
| face_carve output (cut6) | 3.8e-3 / 4.4e-4 | |
| nose_patch output | 3.8e-3 / 4.1e-4 | |

Every stage given the same input agrees with Python to rounding: the solves to 1e-14 relative, the ray hits to 1e-13 mm
(same hits per ray), face_planes to 6e-14 mm, nose_patch exactly. The 4 micrometre end-to-end difference comes from
the lid sheet's contact loop, which stops when no point moves more than 4 micrometres (relax_soft's tol 0.004 mm):
rounding in the 15th digit changes which iteration stops it. Python itself moves as much under a 1e-12 change of its
input. The WASM build agrees with the native one (solve 6e-15 relative, ray hits identical).

## Timings (the same lid change)

| stage | Python s | Rust s |
|---|---|---|
| eye_mould | 36.7 | 18.4 (of which the gauge and clay pictures 10.0) |
| face_planes | 19.2 | 6.7 |
| face_solve | 18.1 | 3.5 |
| face_carve | 10.6 | 2.3 |
| nose_patch | 6.3 | 5.9 |
| perioral_fat | 5.2 | 1.3 |
| face_outline | 1.6 | 1.2 |
| total | 98 | 39 |

## Caching the factorization, and a region-only re-solve

- face_solve's matrix cannot be factored once for all eye shapes: the eye build cuts the lids into the head with new
  vertices, and their number changes with the shape (71,677 at mrd1 4.0, 71,323 at 4.5), so the mesh, the matrix and
  its pattern change. Within one run the pattern is kept (fast.spd); across runs the factorization now costs 1.2 s in
  all, so a cache would save at most that.
- A lid change is local outside the eye: of the 52,896 vertices of the page's head, 3.7 per cent move more than 1
  micrometre in the solved face and none more than 0.01 mm; the carve moves 0.3 per cent more than 0.1 mm (up to
  0.77 mm). A re-solve limited to the eyes and a band round them is possible, but the solves are now about 5 s of the
  39; the rest is fixed cost. Measured estimate: running the chain in one process instead of seven (each loads the
  14 MB head, imports scipy and trimesh, and writes the head again) saves about 7 s, and skipping the mould's gauge and
  clay pictures when only the face is wanted saves 10 s, which would bring a lid change to about 20 s before any
  region-only solve.
