"""Fill the empty band at the side of the neck between the front and back sheets.

Section cuts of v46m (diag-v46n-neck-sections.png) show the front sheet (bang hair from the part) and the back
sheet (roots above the ear) separate at the side of the neck, with an 11-17 mm empty band between them from ear
level to the shoulder. In the side view that band reads as a crease, so the front lock looks like a lone clump.
Real hair from the temple and the front of the ear falls downward and forward (scalp growth maps, e.g. Wolfram
1999 / Robbins "Chemical and Physical Behavior of Human Hair" ch.1) into one sheet over the side of the neck,
and splits only where the shoulder pushes it front or back.

Each back-sheet guide that borders the band gets copies whose path below the ear is moved forward across the
band by a fraction of its local width (ramped in over the first 40 mm below the ear, held to the shoulder,
then eased back to zero over the shoulder so the split at the shoulder stays). Roots are shared, as the depth
layers already do. Copies that come within CLEAR_MM of the body are pushed back out along the body normal.

usage: neck_fill.py IN.npz OUT.npz [--fracs 0.33,0.67] [--per-side N]
"""
import numpy as np, sys, argparse
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out')
ap.add_argument('--fracs', default='0.33,0.67')
ap.add_argument('--zs', default='-20,-140')        # band measured over this height range, mm
ap.add_argument('--ramp-mm', type=float, default=40.0)
ap.add_argument('--shoulder-z', type=float, default=-110.0)   # ease back to the split below here, mm
ap.add_argument('--clear-mm', type=float, default=3.0)
ap.add_argument('--ease-mm', type=float, default=30.0)
ap.add_argument('--smooth', type=int, default=0)   # Laplacian passes on the copies after the body push
a = ap.parse_args()
fr = [float(x) for x in a.fracs.split(',')]
d = dict(np.load(a.inp, allow_pickle=True))
G = d['guides'] * 1e3
Z = np.arange(float(a.zs.split(',')[0]), float(a.zs.split(',')[1]) - 1, -10.0)


def cross(q, z):
    s = np.where((q[:-1, 2] - z) * (q[1:, 2] - z) <= 0)[0]
    if not len(s): return None
    k = s[0]; t = (z - q[k, 2]) / (q[k + 1, 2] - q[k, 2] + 1e-9)
    return q[k] + t * (q[k + 1] - q[k])


Q = [g[np.isfinite(g[:, 0])] for g in G]
# band edges per side and height: the widest gap in y among crossings at |x| 85-130 mm
edge = {}
for sgn in (1, -1):
    yf, yb = [], []
    for z in Z:
        ys = []
        for q in Q:
            p = cross(q, z) if len(q) > 1 else None
            if p is not None and 85 < sgn * p[0] < 130: ys.append(p[1])
        ys = np.sort(ys); g = np.diff(ys); k = int(np.argmax(g))
        yf.append(ys[k]); yb.append(ys[k + 1])
    edge[sgn] = (np.array(yf), np.array(yb))
    print('side', sgn, 'band mm', np.round(np.array(yb) - np.array(yf), 1).tolist())

# the back-sheet guides that border the band: crossing at z=-60 within 8 mm behind the band's back edge
z0 = -60.0; i0 = int(np.argmin(abs(Z - z0)))
new = []
for sgn in (1, -1):
    yf, yb = edge[sgn]
    for i, q in enumerate(Q):
        if len(q) < 8: continue
        p = cross(q, z0)
        if p is None or not (85 < sgn * p[0] < 130): continue
        if not (yb[i0] - 0.5 <= p[1] <= yb[i0] + 8): continue
        for f in fr:
            zq = q[:, 2]
            w = np.clip((-zq) / a.ramp_mm, 0, 1); w = w * w * (3 - 2 * w)            # ramp in below the ear
            sh = np.clip((a.shoulder_z - zq) / a.ease_mm, 0, 1); sh = sh * sh * (3 - 2 * sh)
            w = w * (1 - sh)                                                         # back to the split
            zz = np.clip(zq, Z[-1], Z[0])
            width = np.interp(-zz, -Z, yb - yf)
            r = q.copy(); r[:, 1] -= f * width * w
            new.append((i, r))
print('new guides', len(new))

# keep the copies off the body: push along the nearest body vertex normal
V = d['body_v'] * 1e3; F = d['body_f']
N = np.zeros_like(V)
for tri in (F[:, [0, 1, 2]], F[:, [0, 2, 3]]):
    n = np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]])
    for c in range(3): np.add.at(N, tri[:, c], n)
N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
tree = cKDTree(V); pushed = 0
for _, r in new:
    dd, j = tree.query(r)
    sd = ((r - V[j]) * N[j]).sum(1)
    m = sd < a.clear_mm
    if m.any():
        pushed += int(m.sum()); r[m] += (a.clear_mm - sd[m])[:, None] * N[j[m]]
for it in range(a.smooth):
    for _, r in new:
        m = r[1:-1, 2] < -20
        r[1:-1][m] = 0.5 * r[1:-1][m] + 0.25 * (r[:-2][m] + r[2:][m])
        dd, j = tree.query(r); sd = ((r - V[j]) * N[j]).sum(1); mm = sd < a.clear_mm
        r[mm] += (a.clear_mm - sd[mm])[:, None] * N[j[mm]]
print('points pushed off the body', pushed)

n0 = len(G); L = G.shape[1]
add = np.full((len(new), L, 3), np.nan)
for k, (i, r) in enumerate(new): add[k, :len(r)] = r
d['guides'] = np.concatenate([d['guides'], add / 1e3])
idx = np.array([i for i, _ in new], dtype=int)
for key in ('part', 'side', 'roots', 'section', 'src', 'depth_layer'):
    d[key] = np.concatenate([d[key], d[key][idx]])
d['neck_fill'] = np.r_[np.zeros(n0, int), np.ones(len(new), int)]
np.savez_compressed(a.out, **d)
print('wrote', a.out, n0, '->', len(d['guides']))
