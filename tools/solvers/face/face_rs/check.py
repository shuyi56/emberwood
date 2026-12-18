#!/usr/bin/env python3
"""Checks for face_rs (docs/face/face-solve-speed.md).

    python3 check.py wasm GEO.json [face_rs.wasm]     the WASM build against the native module on one face: a lid-sheet
                                                      system solved, and the front depth map's rays cast
The chain itself is checked by running it twice (FACE_BACKEND=python and rust) and comparing the stage outputs;
tools/solvers/tests/test_face_rs.py checks the pieces against scipy and trimesh.
"""
import json, os, subprocess, sys, tempfile, time
import numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'gauges', 'face'))


def sheet(nR=40, nT=180, seed=1):
    """a lid-sheet-shaped system: least bending on a ring grid, two pinned rows, some contact springs"""
    n = nR * nT; I = np.arange(n).reshape(nR, nT); r, c, v = [], [], []
    for i in range(1, nR - 1):
        for j in range(nT):
            k = i * nT + j; r += [k] * 5; c += [I[i, j], I[i - 1, j], I[i + 1, j], I[i, (j + 1) % nT], I[i, (j - 1) % nT]]; v += [4, -1, -1, -1, -1]
    L = sp.csr_matrix((v, (r, c)), shape=(n, n)); Lf = L[:, np.arange(nT, n - nT)]; rng = np.random.default_rng(seed)
    K = rng.uniform(0, 0.5, Lf.shape[1]) * (rng.uniform(size=Lf.shape[1]) < 0.3)
    A = (Lf.T @ Lf + sp.diags(K)).tocsc(); A.sort_indices(); return A, rng.normal(size=A.shape[0])


def wasm(geo, wasmf):
    import face_rs, face_flows as FF
    A, b = sheet(); S = face_rs.Spd(A.shape[0], A.indptr.astype(np.int64), A.indices.astype(np.int64)); S.factor(A.data); x = S.solve(b)
    V, F, used, cs = FF.load(geo); ey = cs[:, 1].mean(); X, Y = np.meshgrid(np.arange(-85.0, 85.01, 1.0), np.arange(ey - 125.0, ey + 70.0, 1.0))
    O = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 400.0)]; d = np.array([0, 0, -1.0])
    loc, ri, ti = face_rs.rays_parallel(np.ascontiguousarray(V, float), np.ascontiguousarray(F, np.int64), O, d, False)
    C = dict(n=A.shape[0], indptr=A.indptr.tolist(), indices=A.indices.tolist(), data=A.data.tolist(), b=b.tolist(), x=x.tolist(),
             V=V.ravel().tolist(), F=np.asarray(F).ravel().tolist(), O=O.ravel().tolist(), dir=d.tolist(), hits=np.c_[ri, ti, loc].tolist())
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f: json.dump(C, f)
    t = time.time(); out = subprocess.run(['node', os.path.join(HERE, 'js', 'check_wasm.mjs'), wasmf, f.name], capture_output=True, text=True); os.unlink(f.name)
    print(out.stdout.strip() or out.stderr)


if __name__ == '__main__':
    if sys.argv[1] == 'wasm':
        wasm(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, 'target', 'wasm32-unknown-unknown', 'release', 'face_rs.wasm'))
