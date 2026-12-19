"""woven.py's Rust core against its numpy reference, and the constraints' gradients against finite differences.

    python3 tools/solvers/tests/test_woven.py      (needs woven_rs built: see tools/solvers/cloth/woven_rs/README.md)
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'cloth'))
import woven as WV  # noqa: E402
import woven_ref  # noqa: E402


def strip(nx=9, ny=6, h=0.005):
    """A flat grid of wool, warp along x, in the plane z = 0 (consistently oriented triangles)."""
    xs, ys = np.meshgrid(np.arange(nx) * h, np.arange(ny) * h)
    U = np.column_stack([xs.ravel(), ys.ravel()])
    idx = np.arange(nx * ny).reshape(ny, nx)
    T = np.concatenate([np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:]], 2).reshape(-1, 3),
                        np.stack([idx[:-1, :-1], idx[1:, 1:], idx[1:, :-1]], 2).reshape(-1, 3)])
    return U, T, idx


def build(backend, U, T, idx, mat, X0):
    w = 1.0 / WV.masses(U, T, mat, len(U))
    w[idx[:, 0]] = 0.0
    S = WV.make_sheet(X0, w, backend)
    Di, A, al, lk = WV.tri_constraints(U, T, mat)
    S.add_tris(T, Di, al, lk)
    H = WV.hinges(T)
    rest, ah = WV.hinge_constraints(U, T, H, mat)
    rest = np.where(H[:, 0] % 7 == 0, 0.3, rest)          # a few signed rests
    S.add_hinges(H, rest, ah)
    S.add_ties(np.array([idx[-1, -1]]), np.array([idx[0, -1]]), np.array([0.02]), np.array([1e-6]), np.array([1]))
    S.add_sews(np.array([idx[2, -1]]), np.array([idx[4, -2]]), np.array([idx[4, -1]]), np.array([0.4]))
    S.set_mirror(np.array([idx[-1, 3]]))
    P = np.column_stack([np.random.default_rng(0).uniform(-0.01, 0.06, (300, 2)), np.full(300, -0.004)])
    S.set_body(P, np.tile([0.0, 0.0, 1.0], (300, 1)), 0.0005, 0.5, 0.02)
    S.set((0.0, 0.0, -9.81), 0.02, 3, 1e-3, 0.0, 0.3, 0.0)
    return S


def test_rust_matches_reference():
    U, T, idx = strip()
    mat = WV.material('wool')
    rng = np.random.default_rng(1)
    X0 = np.column_stack([U, rng.normal(0, 3e-4, len(U))])
    R = build('rust', U, T, idx, mat, X0)
    P = build('python', U, T, idx, mat, X0)
    worst = 0.0
    for k in range(40):
        R.step(1 / 240, k % 3 == 0)
        P.step(1 / 240, k % 3 == 0)
        worst = max(worst, float(np.abs(R.pos - P.pos).max()))
    print('rust against reference, 40 steps: worst difference %.2e m' % worst)
    assert worst < 1e-9, worst
    return worst


def test_gradients():
    U, T, idx = strip(4, 3)
    mat = WV.material('wool')
    rng = np.random.default_rng(2)
    X = np.column_stack([U, rng.normal(0, 2e-3, len(U))])
    S = woven_ref.Sheet(X, np.ones(len(U)))
    H = WV.hinges(T)
    S.add_hinges(H, np.zeros(len(H)), np.ones(len(H)))
    worst = 0.0
    eps = 1e-7
    for k in range(len(H)):
        g = S.hinge_grad(k)
        for a in range(4):
            for c in range(3):
                S.x[H[k, a], c] += eps
                tp = S.hinge_angle(H[k])[0]
                S.x[H[k, a], c] -= 2 * eps
                tm = S.hinge_angle(H[k])[0]
                S.x[H[k, a], c] += eps
                fd = (tp - tm) / (2 * eps)
                worst = max(worst, abs(fd - g[a, c]) / max(1.0, abs(fd)))
    print('hinge angle gradient against finite differences: worst relative error %.2e' % worst)
    assert worst < 1e-4, worst
    # numpy dihedral agrees with the core's
    th = np.array([S.hinge_angle(h)[0] for h in H])
    assert np.allclose(th, WV.dihedral(S.x, H))
    return worst


def test_shear_lock():
    """A square sheared past the lock: with the lock on, its shear ends near the lock; with the lock off, further."""
    U = np.array([[0, 0], [0.01, 0], [0, 0.01]], float)
    T = np.array([[0, 1, 2]])
    out = []
    for lock in (20.0, 89.0):
        mat = WV.material('wool', lock=lock, G=1e-3)
        g = math.radians(35)
        X = np.array([[0, 0, 0], [0.01, 0, 0], [0.01 * math.sin(g), 0.01 * math.cos(g), 0]], float)
        S = woven_ref.Sheet(X, np.array([0.0, 0.0, 1.0 / WV.masses(U, T, mat, 3)[2]]))
        Di, A, al, lk = WV.tri_constraints(U, T, mat)
        S.add_tris(T, Di, al, lk)
        S.set((0.0, 0.0, 0.0), 1.0, 8, 0, 0, 1, 0)
        for _ in range(20):
            S.step(1 / 240)
        out.append(math.degrees(S.tri_measures()[0, 2]))
    print('shear after 20 steps from 35 deg: lock 20 -> %.1f deg, no lock -> %.1f deg' % tuple(out))
    assert abs(out[0] - 20.0) < 2.0 and out[1] > 30.0     # (the normalised shear overshoots a little, Mueller et al. 2014)
    return out


if __name__ == '__main__':
    test_gradients()
    test_shear_lock()
    test_rust_matches_reference()
    print('ok')
