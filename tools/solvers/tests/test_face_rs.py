"""face_rs (tools/solvers/face/face_rs) against the Python reference it replaces. Numpy, scipy, trimesh; skipped (exit
0, with a note) when the `face_rs` module is not installed:
    python3 tools/solvers/tests/test_face_rs.py

- Spd: a lid-sheet system (least bending on a ring grid, contact springs on the diagonal) refactored three times on one
  analysed pattern, against scipy's splu: relative error under 1e-10.
- rays: a bumpy closed mesh cast from the front (all hits) and from below (first hit), against trimesh's
  ray.intersects_location: the same hits per ray, locations within 1e-9.
- mls_quadric and gauss_mean against face_planes' own numpy fits (np.linalg.lstsq) on that mesh: within 1e-9.
- fast.dump writes the same bytes as json.dump.
"""
import json
import os
import sys
import tempfile

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'face'))
sys.path.insert(0, os.path.join(HERE, '..', 'face', 'face_rs'))


def mesh():
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=5, radius=60.0); V = m.vertices.copy()
    V *= (1 + 0.05 * np.sin(V[:, 0] / 7.0) * np.cos(V[:, 1] / 9.0))[:, None]
    return V, np.asarray(m.faces)


def main():
    try:
        import face_rs
    except ImportError:
        print('face_rs is not installed (tools/solvers/face/face_rs/README.md): skipped'); return 0
    import trimesh
    from scipy.sparse.linalg import splu
    from scipy.spatial import cKDTree
    import check, fast
    bad = []
    # Spd
    A, b = check.sheet(); S = face_rs.Spd(A.shape[0], A.indptr.astype(np.int64), A.indices.astype(np.int64)); rng = np.random.default_rng(3)
    for k in range(3):
        A2 = (A + sp.diags(rng.uniform(0, 0.3, A.shape[0]))).tocsc(); A2.sort_indices()
        S.factor(A2.data); x = S.solve(np.c_[b, 2 * b]); x0 = splu(A2).solve(np.c_[b, 2 * b]); e = np.abs(x - x0).max() / np.abs(x0).max()
        print('Spd refactor %d: relative error %.1e' % (k, e)); bad += ['spd'] if e > 1e-10 else []
    # rays
    V, F = mesh(); m = trimesh.Trimesh(V, F, process=False)
    X, Y = np.meshgrid(np.linspace(-70, 70, 141), np.linspace(-70, 70, 141)); O = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 200.0)]
    for O_, d, first in [(O, [0, 0, -1.0], False), (np.c_[X.ravel(), np.full(X.size, -200.0), Y.ravel()], [0, 1.0, 0], True)]:
        l0, r0, _ = m.ray.intersects_location(O_, np.repeat([d], len(O_), 0), multiple_hits=not first)
        l1, r1, _ = face_rs.rays_parallel(V, F.astype(np.int64), O_, np.array(d), first)
        c0, c1 = np.bincount(r0, minlength=len(O_)), np.bincount(r1, minlength=len(O_))
        f = lambda l, r: (np.fmax.at(z := np.full(len(O_), np.nan), r, l @ np.array(d) * -1), z)[1]
        e = np.nanmax(np.abs(f(l0, r0) - f(l1, r1))) if len(r0) else 0.0
        print('rays along %s (%s): hits %d / %d, rays with another hit count %d, depth error %.1e' % (d, 'first' if first else 'all', len(r1), len(r0), int((c0 != c1).sum()), e))
        bad += ['rays'] if (c0 != c1).any() or e > 1e-9 else []
    # face_planes' fits
    import face_planes as FP
    N = m.vertex_normals.copy(); S_ = np.nonzero(V[:, 2] > -10)[0]; I = np.nonzero(V[:, 2] > 20)[0][::7]; reach = 12.0
    nb = cKDTree(V[S_]).query_ball_point(V[I], 2.6 * reach); ptr, idx = fast.csr(nb, S_)
    c = face_rs.mls_quadric(V, N, I.astype(np.int64), ptr, idx, reach, FP.FACING); ref = np.zeros(len(I))
    for q, (i, js) in enumerate(zip(I, nb)):
        js = S_[js]; n = N[i]; w = np.exp(-0.5 * (np.linalg.norm(V[js] - V[i], axis=1) / reach) ** 2) * np.clip((N[js] @ n - FP.FACING) / (1 - FP.FACING), 0, 1)
        k = w > 1e-4; js, w = js[k], w[k]
        if len(js) < 12: continue
        a = np.cross(n, [0.0, 1.0, 0.0]); a /= np.linalg.norm(a) + 1e-12; bb = np.cross(n, a); D = V[js] - V[i]; u, v, h = D @ a, D @ bb, D @ n
        B = np.c_[np.ones(len(u)), u, v, u * u, u * v, v * v] * w[:, None] ** 0.5; ref[q] = np.linalg.lstsq(B, h * w ** 0.5, rcond=None)[0][0]
    e = np.nanmax(np.abs(c - ref)); print('mls_quadric: %d fits, max error %.1e mm, rank-deficient %d' % (len(I), e, int(np.isnan(c).sum()))); bad += ['mls'] if e > 1e-9 else []
    val = np.sin(V[:, 0] / 5.0); g = face_rs.gauss_mean(V, val, I.astype(np.int64), ptr, idx, reach)
    ref = np.array([(lambda w: w @ val[S_[js]] / w.sum())(np.exp(-0.5 * (np.linalg.norm(V[S_[js]] - V[i], axis=1) / reach) ** 2)) for i, js in zip(I, nb)])
    e = np.abs(g - ref).max(); print('gauss_mean: max error %.1e' % e); bad += ['gauss'] if e > 1e-9 else []
    # JSON
    d = dict(nt=dict(v=(V.ravel() / 25.0).tolist(), f=F.ravel().tolist()), info=dict(a=1.5, b=[float('nan'), 2]))
    with tempfile.TemporaryDirectory() as t:
        json.dump(d, open(os.path.join(t, 'a.json'), 'w')); fast.dump(d, os.path.join(t, 'b.json'))
        same = open(os.path.join(t, 'a.json'), 'rb').read() == open(os.path.join(t, 'b.json'), 'rb').read()
    print('fast.dump: %s' % ('same bytes as json.dump' if same else 'DIFFERENT')); bad += [] if same else ['json']
    print('FAIL: ' + ', '.join(bad) if bad else 'PASS'); return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
