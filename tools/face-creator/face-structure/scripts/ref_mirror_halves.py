# Make the face's two halves identical: every point on the left (x < 0) takes the mirror of its partner on the right
# (John 2026-12-10, "one eye is fixed but the other is not": the shape matched to 0.01 mm on the lids but the per-side
# fills left up to 0.66 mm between the brows and the lid-cheek junctions). Each left point moves onto the mirror of the
# right half's surface (its closest point there), not onto a right vertex: the two halves' triangles run their diagonals
# differently, and snapping to vertices piled neighbours onto one point (813 spikes). A point farther than MAXD keeps its
# place and is counted.
#   python3 ref_mirror_halves.py IN.npz OUT.npz
import numpy as np, sys, json
from scipy.spatial import cKDTree
IN, OUT = sys.argv[1:3]; MAXD = 1.0
d = dict(np.load(IN)); V = d['V'].astype(float)
R = np.nonzero(V[:, 0] > 1e-6)[0]; L = np.nonzero(V[:, 0] < -1e-6)[0]
F = d['F']; FR = F[(V[F][:, :, 0] > -0.5).all(1)]
def closest_on_tris(p, a, b, c):
    """closest points on triangles abc to points p (Ericson, Real-Time Collision Detection 5.1.5), vectorised"""
    ab = b - a; ac = c - a; ap = p - a
    d1 = (ab * ap).sum(-1); d2 = (ac * ap).sum(-1)
    bp = p - b; d3 = (ab * bp).sum(-1); d4 = (ac * bp).sum(-1)
    cp_ = p - c; d5 = (ab * cp_).sum(-1); d6 = (ac * cp_).sum(-1)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) < 1e-18, 1e-18, va + vb + vc); v = vb / den; w = vc / den
    out = a + ab * v[..., None] + ac * w[..., None]
    def seg(x, y, t): return x + (y - x) * np.clip(t, 0, 1)[..., None]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); t = d1 / np.where(d1 - d3 == 0, 1e-18, d1 - d3); out = np.where(m[..., None], seg(a, b, t), out)
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0); t = d2 / np.where(d2 - d6 == 0, 1e-18, d2 - d6); out = np.where(m[..., None], seg(a, c, t), out)
    m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0); t = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1e-18, (d4 - d3) + (d5 - d6)); out = np.where(m[..., None], seg(b, c, t), out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[..., None], a, out); out = np.where(((d3 >= 0) & (d4 <= d3))[..., None], b, out); out = np.where(((d6 >= 0) & (d5 <= d6))[..., None], c, out)
    return out
# candidate triangles: those round the 6 nearest right vertices
vf = [[] for _ in range(len(V))]
for fi, f in enumerate(FR):
    for v_ in f: vf[v_].append(fi)
K = 12; mx = 10
q = V[L] * [-1, 1, 1]; _, nv = cKDTree(V[R]).query(q, k=6); nv = R[nv]
cand = np.full((len(q), 6 * mx), -1)
for i in range(len(q)):
    fl = list(dict.fromkeys(sum((vf[v_] for v_ in nv[i]), [])))[:6 * mx]; cand[i, :len(fl)] = fl
cm = cand >= 0; cf = np.where(cm, cand, 0); T = V[FR[cf]]
P_ = closest_on_tris(q[:, None, :], T[:, :, 0], T[:, :, 1], T[:, :, 2])
dist = np.where(cm, np.linalg.norm(P_ - q[:, None, :], axis=-1), 1e9); j = dist.argmin(1)
cp = P_[np.arange(len(q)), j]; dd = dist[np.arange(len(q)), j]
ok = dd < MAXD; V2 = V.copy(); V2[L[ok]] = cp[ok] * [-1, 1, 1]
mid = np.abs(V[:, 0]) <= 1e-6; d['V'] = V2; np.savez_compressed(OUT, **d)
print(json.dumps(dict(left=int(len(L)), matched=int(ok.sum()), unmatched=int((~ok).sum()), moved_max=float(np.linalg.norm(V2 - V, axis=1).max()), match_p95=float(np.percentile(dd[ok], 95)))))
