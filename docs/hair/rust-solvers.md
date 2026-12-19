# Hair solvers in Rust

John, 2026-12-18: "do the hair speed ups". The coordinator's estimate was that Rust, compiled to native code and to
WASM, would speed up the loop-heavy hair stages. Plan: profile first, port the top stage, keep the Python as the
reference, check Rust against Python on the same inputs, and name the stages not worth porting. The groom's look must
not change.

## Profile (low ponytail, flow pull, 120 mirrored tail guides; this container, 4 cores)

The cached stage timings (`stage_cache`, `hang.json`) and cProfile, on the chain in `docs/hair/low-ponytail.md`. The
stages after Blender ran on 90,826 children (11.6 M points) made by a numpy stand-in for Interpolate Curves. Blender is
not in the cloud container and John's PC was offline, so the Blender stages themselves were not timed here.

| Stage | Before | Bound by | After | What changed |
| --- | --- | --- | --- | --- |
| Tail rod hang (`pony_hang.py --merge --guides`, two `clamped_rods` solves of 4,000 passes) | 141 s | Python loops over segments (tension solve 27 %), body sampling (23 %), the einsum bending step (20 %) | **21 s** (7.0 + 7.4 s solves, 5 s body field) | Ported to Rust (`hair_rods.solve`), strands on all cores |
| Root lift (`root_lift.py`, 11.6 M points) | 260 s | single-threaded k-d queries (scipy's C++) | **91 s** | `workers=-1` on the queries: the same neighbours, so the output is identical to the bit |
| Band joint (`pony_joint.py`) | 47 s | a per-point Python loop (6.6 M `norm` calls) | **24 s** | the walk in Rust (`hair_rods.relength`), the rank lookup vectorised per slice (identical); what is left is npz loading and saving |
| Blender child interpolation (`pony_blender_interp.py`, 91 k children) | about 2.4 min (coordinator's figure) | Blender's C++ Interpolate Curves; the readback walks 91 k curves in Python | not timed here | measure on John's PC first. Interpolate is already native, so porting it would mean rebuilding Blender's node; a cheaper first step is reading the point counts with `foreach_get` instead of a Python loop |
| Tail fill (`tail_spectral.py fill`) | 15 s | dense eigen-solve (LAPACK) | unchanged | not worth porting |
| Pull lines (`low_pony.py --pull flow`) | 23 s cold, cached after | sparse solves (SciPy, SuperLU) and a vectorised trace | unchanged | not worth porting |
| Envelope, tie, wisps | 1.6, 1.6, 8 s | numpy | unchanged (the wisps' hang now uses Rust) | not worth porting |
| Render (`render.py`, Cycles) | about 12 min | Blender | unchanged | out of scope |

## The Rust crate: `tools/solvers/hair/rods_rs`

`hair_rods` is one crate with three builds:

- **Python** (`pyo3`, abi3, so one wheel serves Python 3.9 and later, Blender's included). Build it with
  `cd tools/solvers/hair/rods_rs && maturin build --release && pip install target/wheels/hair_rods-*.whl` (or
  `pip install maturin` first). On Windows, the same commands need the Rust toolchain from rustup.
- **WASM** (`cargo build --release --target wasm32-unknown-unknown`, 60 KB). Plain C-ABI exports; `js/hair_rods.mjs`
  loads it in node or a browser. Single-threaded.
- **Rust library** (`rlib`), for anything else.

The Python solvers pick the backend:
`hang_rods.solve(..., backend=)` and `clamped_rods.solve(..., backend=)` take `'python'`, `'rust'` or `None`. `None`
reads `HAIR_RODS_BACKEND` (`auto` by default: Rust when `hair_rods` is installed, otherwise Python). Every caller,
`pony_hang`, `pony_wisps`, `root_solve` and the rest, gets Rust without being changed. `pony_hang` keys its cache on
the backend, so a cached Python hang is never handed out as a Rust one. Set `HAIR_RODS_BACKEND=python` to run the
reference.

| Entry point | Replaces | Covers |
| --- | --- | --- |
| `hair_rods.solve` | `clamped_rods.solve`'s loop | fill and `under`, `rest` (kappa K R), `styled`, body contact with friction, tension solve, implicit rod bending |
| `hair_rods.solve_chain` | `hang_rods.solve`'s loop | everything above with hang_rods' chain bending, plus `comb` (with its plane), `hold`, `floor`, `cohere`. `final_lengths` and the report stay in Python (they run once) |
| `hair_rods.relength` | `pony_joint.remap`'s walk | segment lengths restored from the first moved point |
| `hair_rods.lock_solve` | `tail_lock_rods.solve`'s iteration | gravity ramp, lock-on-lock contact (a cell grid in place of cKDTree's pairs), the moments, the constitutive step, the frames rebuilt; `head` and the new `force` hook are Python functions called once per iteration. The setup (curl, radii, step sizes) and the gauges stay in Python |

`tail_lock_rods.solve` gains `force=f(X (n, M+1, 3) mm, iteration) -> N`, an extra force added each iteration after
the head's push, in both backends (for a fill field over the locks). The rest of the hair code calls these solvers or
is not loop-bound.

## How it was checked, and the tolerance

The Rust loop does the numpy operations in numpy's order wherever the result depends on that order:
- float32 body sampling, rounded as scipy returns it;
- the fill summed in `np.add.at`'s order;
- scipy's symmetric-kernel blur sums;
- numpy's `gradient`;
- every node of a row in the tension solve, dead nodes included.

The blur and the body sampling are bit-equal to scipy (`hair_rods._gaussian_filter`, `hair_rods._sample`). The only
real difference is the bending step: Python multiplies by a dense inverse, and Rust solves the same pentadiagonal
system with a banded Cholesky factor.

1. **Pass for pass** (`tools/solvers/tests/test_rods_rust.py`, every option switched on): `hang_rods` agrees to the
   last bit (0.0 mm after 40 passes). `clamped_rods` agrees to 5e-10 mm. Test tolerance is 1e-7 mm.
2. **Cantilever** (`clamped_rods.cantilever`): same passes (1,286), same angles at every station.
3. **The real tail, 4,000 passes** (`rods_rs/check.py capture` then `compare`). The yardstick is Python against
   itself: the same solve with the start moved by +-1e-12 head heights (0.2 nm). The hang stops at its pass cap while
   still moving (1.0 to 1.4 mm in the last pass), so rounding grows into visible differences whichever code runs it.
   A result is as good as the reference when it lies within the reference's own spread under rounding-level input
   changes (the backward-error view, Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., ch. 1).
   **Tolerance**: node p95 and max within 1.5 times Python's own spread, and the tail cuts within 1 mm.

| Node distance, mm (mean / p95 / max) | first hang | merge hang |
| --- | --- | --- |
| Rust vs Python | 1.00 / 3.14 / 5.14 | 0.39 / 1.46 / 3.50 |
| Python (+1e-12) vs Python | 0.61 / 2.19 / 4.67 | 0.72 / 2.19 / 4.14 |
| Python (-1e-12) vs Python | 0.94 / 2.91 / 6.70 | 0.31 / 1.19 / 2.69 |

   Tail cuts (width / depth at 25, 55, 100, 150 mm): Rust within 1.0 mm of Python everywhere. The perturbed Python
   moved by up to 1.9 mm. No nodes are inside the body in any run, and the worst stretch is under 1 % in all.
   End to end (`pony_hang.py --merge --guides`, Rust chain vs Python chain), the cuts are within 0.8 mm. See
   `hair-rebuild/rust-solvers/before-after-tail-sections.png` and `before-after-hang.png`.
4. **WASM against native** (`check.py wasm`, 120 strands, 400 passes): identical to the last bit. WASM took 3.5 s on
   one thread, native 1.3 s on four, and Python 7.1 s.

The same checks as commands:

    python3 tools/solvers/tests/test_rods_rust.py
    python3 tools/solvers/hair/rods_rs/check.py capture OUT -- LINES HEADMESH BODY HANGOUT --merge --guides G.npy
    python3 tools/solvers/hair/rods_rs/check.py compare OUT [--every 4]      # --every: quick mode
    python3 tools/solvers/hair/rods_rs/check.py wasm OUT --passes 400

5. **tail_lock_rods.** Pass for pass, 1e-13 mm after one iteration and 2e-11 after five. The iteration is sensitive
   from about the 10th on: numpy against itself with the roots moved by 1e-12 mm differs by 4e-8 mm at 10 iterations,
   9 mm at 40. So the full run is held to the reference's own spread. Test case: 128 locks of 180 to 260 mm, radius
   2.5 mm, at a 15 mm tie over a sphere head, 4,000 iterations.

| Node distance, mm (mean / p95 / max) | 128 locks |
| --- | --- |
| Rust vs Python | 2.34 / 7.69 / 17.8 |
| Python (+1e-12) vs Python | 2.02 / 7.09 / 13.5 |
| Python (-1e-12) vs Python | 2.69 / 7.62 / 21.2 |

   Widths at 0, 33, 66 and 100 % down the tail: Rust 28.1, 65.1, 73.7, 82.5 mm. Python 28.1, 65.4, 72.4, 82.7. The
   perturbed runs give 62.9 to 65.1, 68.0 to 72.0 and 83.3 to 85.4. Times: 128 locks 40 s to 6.9 s; 1,061 locks
   (radius 1.2 mm) 379 s to 64 s, with the Python head function still called every iteration.

6. **The head as a body field** (`tail_lock_rods.solve(head=dict(sdf=..., mm_per_unit=219.0, clear_mm=0))`). The
   curly-roots thread ran a Python head function that sampled the body field at all 80 k nodes every iteration, with
   three jobs on the machine. There the Rust run took 809 s against numpy's 317 s: the call into Python each
   iteration, and Rust's worker threads competing with the other jobs. A field given as a dict is sampled inside Rust.
   On 128 locks, 4,000 iterations: numpy 53 s, Rust with a Python head function 15 s, Rust with the field 7.6 s.
   Pass for pass it agrees to 6e-10 mm after five iterations. When several solves share a machine, set
   `RAYON_NUM_THREADS` to the cores each one may use.

## Found on the way

- **The tail hang does not settle in 4,000 passes.** The last pass still moves a node by 1.0 to 1.4 mm (the tolerance
  is 0.05 mm), and a 0.2 nm change in the start moves the strands 0.3 to 0.9 mm on average. The tail's shape (its
  cuts) is stable to about 2 mm, but single strand places are not, as the spectral tail's notes already found (13 mm
  between the full and the guide hang). With Rust, 4x the passes costs about 30 s. That is a change to the groom's
  output, so it is left for John.
- The two hangs, `pony_hang`'s first hang and its merge hang, run in sequence. A Rust chain and a Python chain
  therefore differ by the compounded rounding of both: within 0.8 mm at the cuts.


## Telemetry and the hashed contact grid (thick-waves thread, 2026-12-19)

`HAIR_RODS_LOG_EVERY=N` makes `lock_solve` print, every N iterations, the time so far, an ETA, the residual and
imbalance, and the time spent in contact, head, extra (the Python callback), step and build.

The first run on 1,061 locks of 550 mm (147,479 nodes) found the contact grid at 98% of the time, 3.7 s an iteration
(3 h for 3,000). The dense grid's cells are twice the lock radius (1.5 mm), so a fall half a metre wide and a metre tall
was 350 million cells, cleared and counted every iteration. When the dense grid has more than 4 cells per node, the grid
is now hashed into the next power of two of 4 x nodes (1,048,576 buckets). Every candidate is still tested by distance,
and a bucket that two neighbouring cells share is visited once. Result against the dense grid after 40 iterations:
0.0 mm. Small problems keep the dense grid, so `test_rods_rust.py` still passes pass for pass. Passing the body as a
field (`head=dict(sdf=...)`) instead of a Python function saved a further 55 ms an iteration. The full 3,000-iteration
solve went from about 3 h (projected) to 175 s.

## Warm start (`w0`) and the staged settle (thick-waves thread, 2026-12-19)

`tail_lock_rods.solve(..., w0=W)` starts from the joint bends of an earlier settle of the same locks (`out['w']`),
in both backends (Python and Rust agree to 2e-12 mm, `test_rods_rust.py`). With `CONTACT_K = 0`, Rust now skips the
contact pass, so a settle without contact costs 16 s on 1,061 locks of 550 mm instead of 160 s.

The reason: a cold start of many locks starts each lock as a straight rod out of its root. As gravity ramps up, the
locks fall onto each other and jam in the order they land. Long hair on 1,061 locks stood 36 mm off the head (90th
percentile 69 mm). Switching contact off gave 12 mm, and halving the lock radius changed nothing, so the locks were
jammed rather than stacked. Settling without contact first (the combed order), then switching contact on at full load
from there (`barrel_set.py` STAGED, 1,500 iterations), gives 12 mm (90th percentile 18). The top band sits 6.5 mm off
the head, the standard profile's natural stack of 6.6 mm.
