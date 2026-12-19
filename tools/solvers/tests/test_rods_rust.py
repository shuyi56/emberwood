"""The Rust rod solvers (tools/solvers/hair/rods_rs) against the Python ones, pass for pass. Numpy + scipy, no Blender;
skipped (exit 0, with a note) when the `hair_rods` module is not installed:
    python3 tools/solvers/tests/test_rods_rust.py

A body (a sphere for the head, a box for the back) and 24 strands, every option of both solvers switched on (fill with a
fixed fill under it, rest shape, styled, comb with its plane, hold, floor, cohere for hang_rods; rest and styled for
clamped_rods). After 1, 5 and 40 passes the two must agree to 1e-7 mm (hang_rods agrees to the last bit; clamped_rods to about 5e-10 mm, its bending
solve and a few sums run in another order). Over thousands of passes rounding grows in a hang that has not settled, so
the long-run check is rods_rs/check.py against Python's own spread, not this test.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'hair'))
import hang_rods as HR  # noqa: E402
import clamped_rods as CR  # noqa: E402
import tail_lock_rods as TL  # noqa: E402

MM = 1.0 / 219.0
TOL_MM = 1e-7


def body():
    vox = 1.5 * MM
    lo = np.array([-0.4, -0.4, -0.6]); hi = np.array([0.4, 0.5, 0.5])

    def inside(G):
        head = np.linalg.norm(G - [0, 0, 0.2], axis=1) < 0.25
        back = (np.abs(G[:, 0]) < 0.3) & (G[:, 1] < 0.12) & (G[:, 1] > -0.1) & (G[:, 2] < 0.0)
        return head | back
    return HR.body_field(inside, lo, hi, vox)


def strands(S=24, N=40, seg=2.5 * MM, seed=3):
    rng = np.random.default_rng(seed)
    X = np.zeros((S, N, 3))
    for i in range(S):
        a = rng.uniform(-0.8, 0.8); root = np.array([0.25 * np.sin(a), 0.25 * np.cos(a) * 0.3 + 0.18, 0.2 + 0.2 * np.cos(a)])
        d = np.array([np.sin(a) * 0.3, 0.9, -0.3]); d /= np.linalg.norm(d)
        X[i] = root + np.outer(np.arange(N), d) * seg
    n = rng.integers(N - 12, N + 1, S)
    return X, n, seg


def run(solver, kw, passes):
    out = {}
    for b in ('python', 'rust'):
        X, rep = solver(backend=b, passes=passes, **kw)
        out[b] = X
    live = np.arange(out['python'].shape[1])[None] < kw['n'][:, None]
    return float(np.abs(out['python'] - out['rust'])[live].max() / MM)


def main():
    try:
        import hair_rods  # noqa: F401
    except ImportError:
        print('hair_rods not installed (tools/solvers/hair/rods_rs: maturin build): skipped')
        return 0
    sdf = body(); X0, n, seg = strands()
    S, N, _ = X0.shape
    rng = np.random.default_rng(7)
    rest = X0 + rng.normal(0, 0.3 * MM, X0.shape)
    under = (X0[:, :6].reshape(-1, 3) + [0, 0.004, 0], np.full(S * 6, 30.0))
    styled = (X0 + [0, 0, -0.01], np.clip(1 - np.arange(N) / 18.0, 0, 1)[None].repeat(S, 0))
    comb = (np.tile([0.0, 0.3, -1.0], (S, 1)) / np.linalg.norm([0, 0.3, -1.0]), 0.2, 10, 0.4, (np.array([0, 0, 1.0]), 0.05))
    hold = (np.full(S, 8), X0[:, 8] + [0, 0.01, -0.02], 6)
    floor = (np.full((S, N), 2 * MM), 0.3)
    cohere = (np.arange(S) % 4, np.full((S, N), 0.2))
    worst = 0.0
    for passes in (1, 5, 40):
        e1 = run(lambda **k: HR.solve(**k), dict(X0=X0, n=n, sdf=sdf, seg=seg, hairs=np.full(S, 40.0), rest=rest,
                                                under=under, fill_rest=0.03, fill_voxel=4 * MM, mm=MM, styled=styled,
                                                comb=comb, hold=hold, floor=floor, cohere=cohere, clear=1.5 * MM), passes)
        e2 = run(lambda **k: CR.solve(**k), dict(X0=X0, n=n, sdf=sdf, seg=seg, hairs=np.full(S, 40.0), rest=rest,
                                                under=under, fill_rest=0.03, fill_voxel=4 * MM, mm=MM, styled=styled,
                                                clear=1.5 * MM), passes)
        print('passes %3d: hang_rods %.2e mm, clamped_rods %.2e mm' % (passes, e1, e2))
        worst = max(worst, e1, e2)
    # tail_lock_rods: 40 locks at a tie, a sphere for the head, a force hook; 1 and 5 iterations (its contact makes the
    # iteration sensitive from about 10 on: numpy against itself moved by 1e-12 mm differs by 4e-8 mm at 10, mm at 40)
    rng = np.random.default_rng(0); nl = 40
    a = rng.uniform(0, 2 * np.pi, nl); r = 15 * np.sqrt(rng.uniform(0, 1, nl))
    roots = np.c_[r * np.cos(a), r * np.sin(a) + 100, np.zeros(nl)]
    t = np.array([0, 0.25, -1.0]); t /= np.linalg.norm(t); d1 = np.cross(t, [1.0, 0, 0]); d1 /= np.linalg.norm(d1)
    frames = np.repeat(np.stack([d1, np.cross(t, d1), t], 1)[None], nl, 0)
    lengths = rng.uniform(180, 260, nl); nh = np.full(nl, 700.0); rad = np.full(nl, 2.5)

    def head(P, rr):
        v = P - [0, 0, 60.0]; d = np.linalg.norm(v, axis=1)
        return 100 + rr - d, v / np.maximum(d, 1e-9)[:, None]
    force = lambda X, it: np.broadcast_to([1e-6, 0, 0], X.shape)
    keep = TL.ITERS
    try:
        for iters in (1, 5):
            TL.ITERS = iters
            xs = [TL.solve(roots, frames, lengths, nh, rad, head=head, force=force, backend=b)['x'] for b in ('python', 'rust')]
            e3 = float(np.abs(xs[0] - xs[1]).max())                     # (tail_lock_rods works in mm)
            print('iterations %d: tail_lock_rods %.2e mm' % (iters, e3))
            worst = max(worst, e3)
        # warm start (w0): 3 iterations from a 5-iteration settle, both backends from the same bends
        TL.ITERS = 5
        w0 = TL.solve(roots, frames, lengths, nh, rad, head=head, force=force, backend='python')['w']
        TL.ITERS = 3
        xs = [TL.solve(roots, frames, lengths, nh, rad, head=head, force=force, backend=b, w0=w0)['x'] for b in ('python', 'rust')]
        e4 = float(np.abs(xs[0] - xs[1]).max())
        print('warm start, 3 iterations: tail_lock_rods %.2e mm' % e4)
        worst = max(worst, e4)
    finally:
        TL.ITERS = keep
    ok = worst < TOL_MM
    print('PASS' if ok else 'FAIL', 'worst %.2e mm (tolerance %.0e)' % (worst, TOL_MM))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
