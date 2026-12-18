#!/usr/bin/env python3
"""Fair the seam where the solved Warden's upper lip meets the lower (John 2026-12-18: "Fix what's wrong with the upper
lips"). EXPERIMENTAL until John accepts it. Writes a new page; the page it reads is not changed.

Diagnosis (section cuts, docs/faces/makeup-value-tone-fields.md section 8): the solved head's lips are one closed
surface. The upper lip comes down to a knife edge at the stomion, and the triangle row along that edge is folded: in
front view it shows as torn notches along the upper lip's lower contour, in every view. Along the band the spread of
the normals round a vertex reaches 112 degrees (p95); the rest of the lip is near 9.

Fix: Taubin's lambda/mu smoothing (Taubin 1995, SIGGRAPH, "A signal processing approach to fair surface design":
lambda 0.5, mu -0.53, a low-pass filter that does not shrink the surface) on the solved head's rest positions (SOLVED.v0),
weighted to a band round the stomion (|x| < 0.74 fading to 0.86, y 1.88 to 2.0 fading over 0.04 to 0.06, z > 3.2, in the
page's units: the mouth is 1.7 units wide), 30 iterations. Measured: p95 normal spread 112 to 50 degrees; median move in
the band 0.03 mm, at most 1.2 mm (mouth width taken as 50 mm, Farkas). The band's limits are set for the Warden's
solved head; another head needs its own.

    python3 fair-lip-seam.py PAGE.html OUT.html [ITERATIONS]
"""
import sys, json, base64
import numpy as np
from scipy.sparse import coo_matrix, diags
page, out = sys.argv[1], sys.argv[2]; iters = int(sys.argv[3]) if len(sys.argv) > 3 else 30
s = open(page).read(); i = s.find('var SOLVED = '); j = s.find(';', i); S = json.loads(s[i + 13:j])
V = np.frombuffer(base64.b64decode(S['v0']), np.float32).reshape(-1, 3).astype(float); T = np.frombuffer(base64.b64decode(S['index']), np.uint32).reshape(-1, 3).astype(np.int64)
n = len(V); E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); E = np.concatenate([E, E[:, ::-1]])
A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr(); A.data[:] = 1; deg = np.asarray(A.sum(1)).ravel()
Lap = diags(1 / np.maximum(deg, 1)) @ A
def folds(V):
    C = V[T].mean(1); nn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
    band = (np.abs(C[:, 0]) < 0.84) & (C[:, 1] > 1.86) & (C[:, 1] < 2.02) & (C[:, 2] > 3.2)
    # dihedral roughness: angle between neighbouring triangle normals in the band
    return band, nn
def rough(V):
    band, nn = folds(V); tb = np.where(band)[0]
    # per band vertex: spread of the normals of the triangles round it
    vt = {}
    for t in tb:
        for v in T[t]: vt.setdefault(v, []).append(nn[t])
    sp = [np.degrees(np.arccos(np.clip(np.linalg.norm(np.mean(x, 0)), -1, 1))) * 2 for x in vt.values() if len(x) >= 3]
    return np.percentile(sp, 50), np.percentile(sp, 95), len(tb)
x, y, z = V[:, 0], V[:, 1], V[:, 2]
def sm(e0, e1, t): t = np.clip((t - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)
w = (1 - sm(0.74, 0.86, np.abs(x))) * sm(1.84, 1.88, y) * (1 - sm(2.0, 2.06, y)) * sm(3.15, 3.25, z)
print('band vertices', int((w > 0.01).sum()), 'normal spread before (median, p95 deg):', [round(v, 1) for v in rough(V)[:2]])
U = V.copy()
for it in range(iters):
    for lam in (0.5, -0.53):
        D = Lap @ U - U; U = U + lam * w[:, None] * D
mv = np.linalg.norm(U - V, axis=1); print('moved: max', round(mv.max(), 4), 'units, median of band', round(np.median(mv[w > 0.01]), 4))
print('normal spread after:', [round(v, 1) for v in rough(U)[:2]])
S['v0'] = base64.b64encode(U.astype(np.float32).tobytes()).decode()
s2 = s[:i + 13] + json.dumps(S, separators=(',', ':')) + s[j:]
open(out, 'w').write(s2)
