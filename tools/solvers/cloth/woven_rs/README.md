# woven_rs: the woven local fabric solver in Rust

The constraint loop of `tools/solvers/cloth/woven.py` (woven triangles with warp, weft, shear and a shear lock; signed
hinges; ties; seams sewn by share of length; layer floors; the body with Coulomb friction; mirror points), compiled for
Python with pyo3. `woven_ref.py` next door is the numpy reference: the same constraints in the same order, checked step
for step by `tools/solvers/tests/test_woven.py` (worst difference over 40 steps: 1e-16 m).

    pip install maturin
    maturin build --release && pip install --force-reinstall target/wheels/woven_rs-*.whl
    python3 ../../tests/test_woven.py

No WASM build yet: the game twin (`src/world/fabric-core.js`) gets these constraints only once John says the
full-fidelity garments are done (the planned game-ready solver).
