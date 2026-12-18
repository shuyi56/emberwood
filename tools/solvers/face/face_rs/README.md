# face_rs: the face solve's hot stages in Rust

Python module (native, all cores) and WASM (one thread) for the parts of the face chain (eye_mould, face_outline,
face_planes, perioral_fat, face_solve, face_carve, nose_patch) that took most of a lid change's time. The scripts reach
it through `tools/solvers/face/fast.py`, which falls back to scipy and trimesh when the module is not installed;
`FACE_BACKEND=python|rust|auto` (default auto) picks.

- `Spd(n, indptr, indices)`, `.factor(data)`, `.solve(b)`: sparse Cholesky (faer, supernodal, fill-reducing ordering),
  the pattern analysed once per pattern; replaces `splu` in lid_shell.relax / relax_soft and face_solve.
- `Caster(V, F, direction).cast(origins, first)` and `rays_parallel(...)`: parallel ray casts, for trimesh's
  `ray.intersects_location` when every ray has the same direction (the front depth maps, the eye build's rim depths,
  nose_patch's profiles).
- `mls_quadric(...)`, `gauss_mean(...)`: face_planes' per-point quadratic fits and Gaussian spreads.

Build and install (Rust 1.80+, maturin):

    cd tools/solvers/face/face_rs && maturin build --release && pip install target/wheels/face_rs-*.whl
    cargo build --release --target wasm32-unknown-unknown      # target/wasm32-unknown-unknown/release/face_rs.wasm, js/face_rs.mjs

Checks: `python3 tools/solvers/tests/test_face_rs.py` (each piece against scipy, trimesh and numpy) and
`python3 check.py wasm GEO.json` (WASM against native). Numbers in `docs/face/face-solve-speed.md`.
