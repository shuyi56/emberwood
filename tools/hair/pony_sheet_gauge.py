"""Is the interpolated hair a flat sheet? Section cuts of the tail and the head layer, guides vs children."""
import sys, json, numpy as np
from scipy.spatial import ConvexHull
def crossings(P, n, z):
    o = np.r_[0, np.cumsum(n)]; out = []
    a = P[:-1]; b = P[1:]; ok = np.ones(len(P) - 1, bool); ok[o[1:-1] - 1] = False
    s = ((a[:, 2] - z) * (b[:, 2] - z) <= 0) & ok & (a[:, 2] != b[:, 2])
    t = (z - a[s, 2]) / (b[s, 2] - a[s, 2]); return a[s] + (b[s] - a[s]) * t[:, None]
def tail_stats(Q):
    Q = Q[(Q[:, 1] > 0.1)]                         # behind the neck: the tail
    if len(Q) < 30: return None
    xy = Q[:, :2]; c = xy.mean(0); ev = np.linalg.eigvalsh(np.cov((xy - c).T))
    h = ConvexHull(xy); cell = 2 / 219
    occ = len(set(map(tuple, np.floor(xy / cell).astype(int)))) * cell * cell / h.volume
    return dict(n=len(Q), thick_ratio=round(float(np.sqrt(ev[0] / ev[1])), 3), width_mm=round(float(4 * np.sqrt(ev[1]) * 219), 1),
                depth_mm=round(float(4 * np.sqrt(ev[0]) * 219), 1), fill=round(float(occ), 3))
def head_layer(Q, cz):
    Q = Q[Q[:, 1] > 0.0]; r = np.linalg.norm(Q[:, :2] - cz, axis=1)
    return dict(layer_mm=round(float((np.percentile(r, 95) - np.percentile(r, 5)) * 219), 1)) if len(Q) > 30 else None
rep = {}
for f in sys.argv[1:]:
    d = np.load(f); P = d['P'] if 'P' in d.files else d['X']; n = d['n']
    r = {}
    for z in (-0.15, -0.3, -0.45, -0.6):
        r['tail z%.2f' % z] = tail_stats(crossings(P, n, z))
    r['head z0.40'] = head_layer(crossings(P, n, 0.40), np.array([0, 0.0]))
    rep[f.split('/')[-1]] = r
print(json.dumps(rep, indent=1))
