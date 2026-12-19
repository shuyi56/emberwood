#!/usr/bin/env python3
"""The face solve's hot stages, in Rust when face_rs is installed (tools/solvers/face/face_rs), else in scipy/trimesh.

    import fast
    lu = fast.spd(A)            # A symmetric positive definite (scipy sparse): an object with .solve(b), like splu's
    loc, ri, ti = fast.rays(V, F, origins, dirs, multiple_hits=True)      # like trimesh's ray.intersects_location

FACE_BACKEND=python|rust|auto (default auto: Rust if face_rs imports). The Python path is the reference.

spd: faer's supernodal Cholesky with a fill-reducing ordering. The pattern's analysis is kept per pattern (the lid
sheet's contact loop and face_solve's tie loop change only values between factorizations, and the two eyes' sheets
share one grid), so a new set of values only refactors. SuperLU (splu) redid the whole LU, ordering included, each time.

rays: parallel rays only (every row of dirs the same); any other bundle goes to trimesh. Hits are every triangle the
ray's foot lies in (edges included to a relative 1e-9; a hit on a shared edge or corner counted once, as trimesh does), in front of the origin, located on the ray.
docs/face/face-solve-speed.md has the checks and the timings.
"""
import hashlib
import json as _json
import os

import numpy as np

BACKEND = os.environ.get('FACE_BACKEND', 'auto')
_FR = None
if BACKEND != 'python':
    try:
        import face_rs as _FR
        if not hasattr(_FR, 'Spd'):      # (run from tools/solvers/face, the crate's source folder face_rs/ imports as an empty namespace package when the wheel is not installed)
            _FR = None; raise ImportError('face_rs is not installed (only its source folder was found): see face_rs/README.md')
    except ImportError:
        if BACKEND == 'rust':
            raise
_OWNER, _GEN, _CAST = {}, [0], {}
_SYM = {}      # pattern hash -> face_rs.Spd (its symbolic analysis); the last few kept


def backend():
    return 'rust' if _FR is not None else 'python'


class _Spd:
    def __init__(self, A):
        A = A.tocsc(); A.sort_indices(); n = A.shape[0]
        ip, ix = A.indptr.astype(np.int64), A.indices.astype(np.int64)
        k = hashlib.sha1(ip.tobytes() + ix.tobytes() + b'%d' % n).hexdigest()
        S = _SYM.get(k)
        if S is None:
            S = _FR.Spd(n, ip, ix); _SYM[k] = S
            while len(_SYM) > 8: _SYM.pop(next(iter(_SYM)))
        S.factor(np.ascontiguousarray(A.data, np.float64)); self.S = S; self.k = k
        _GEN[0] += 1; self.gen = _GEN[0]; _OWNER[k] = self.gen      # (a later factor on the same pattern replaces the values: solve checks it is still ours)

    def solve(self, b):
        if _OWNER.get(self.k) != self.gen:
            raise RuntimeError('this factor was replaced by a newer one on the same pattern')
        b = np.asarray(b, np.float64)
        return self.S.solve(np.ascontiguousarray(b))


def spd(A):
    """a factor of the symmetric positive definite A with .solve(b), b (n,) or (n, k)"""
    if _FR is None:
        from scipy.sparse.linalg import splu
        return splu(A.tocsc())
    return _Spd(A)


def rays(V, F, origins, dirs, multiple_hits=True, mesh=None):
    """(locations, ray index, triangle index) of the rays' hits; mesh: a trimesh.Trimesh of V, F to reuse for the
    Python path"""
    o = np.asarray(origins, np.float64); d = np.asarray(dirs, np.float64)
    if d.ndim == 1: d = np.repeat(d[None], len(o), 0)
    par = len(d) > 0 and np.allclose(d, d[0], rtol=0, atol=1e-12)
    if _FR is not None and par:
        V = np.ascontiguousarray(V, np.float64); F = np.ascontiguousarray(F, np.int64); dd = np.ascontiguousarray(d[0])
        k = hashlib.sha1(V.tobytes() + F.tobytes() + dd.tobytes()).hexdigest()      # (the binned mesh kept per mesh and direction: the eye build casts a few rays at a time, 246 times)
        C = _CAST.pop(k, None) or _FR.Caster(V, F, dd); _CAST[k] = C
        while len(_CAST) > 6: _CAST.pop(next(iter(_CAST)))
        return C.cast(np.ascontiguousarray(o), not multiple_hits)
    import trimesh
    m = mesh if mesh is not None else trimesh.Trimesh(V, F, process=False)
    return m.ray.intersects_location(o, d, multiple_hits=multiple_hits)


def FR():
    """the face_rs module (fast.backend() == 'rust')"""
    return _FR


def csr(nb, S):
    """cKDTree.query_ball_point's lists (indices into S) as CSR over the full point set: (ptr, idx), int64"""
    import itertools
    ln = np.fromiter(map(len, nb), np.int64, len(nb)); ptr = np.zeros(len(nb) + 1, np.int64); np.cumsum(ln, out=ptr[1:])
    idx = np.asarray(S, np.int64)[np.fromiter(itertools.chain.from_iterable(nb), np.int64, int(ptr[-1]))] if ptr[-1] else np.zeros(0, np.int64)
    return ptr, idx



def dump(obj, path):
    """json.dump(obj, open(path, 'w')), the same bytes, about ten times faster: json.dump streams through the
    pure-Python encoder (it checks every number's type, about 1 s for a head), json.dumps uses the C one"""
    with open(path, 'w') as f: f.write(_json.dumps(obj))
