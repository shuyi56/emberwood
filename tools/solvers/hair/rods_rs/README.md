# hair_rods: the rod solvers in Rust

`hang_rods.solve`, `clamped_rods.solve` and `tail_lock_rods.solve` loops (and pony_joint's walk), compiled. Docs, checks and numbers:
`docs/hair/rust-solvers.md`.

    pip install maturin
    maturin build --release && pip install --force-reinstall target/wheels/hair_rods-*.whl     # Python (abi3)
    cargo build --release --target wasm32-unknown-unknown                                       # WASM (js/hair_rods.mjs)
    python3 ../../tests/test_rods_rust.py                                                       # pass-for-pass check

`HAIR_RODS_BACKEND=python|rust|auto` (default auto: Rust when installed). The Python loops stay the reference.
