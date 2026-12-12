"""Brow guide curves only (John 2026-12-12: "Don't do full hair sim only figure out the proper curve of guidelines").
Method from the bangs groom: boundary first (top = solved brow line, bottom = measured thickness, white part line inside
the herringbone), then each lock's guides traced in that lock's own field from their root edge until they reach the lock's
boundary, never blended across it, then smoothed with a fitted spline. Field and EXPERIMENTAL angles as in locks.py."""
import json, numpy as np, math
from scipy.interpolate import UnivariateSpline
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__),'brow_locks.py')).read().split('# local frame on the grid')[0])
S_ = S; hh = h
def to3d(s, v):
    i = np.interp(s, S_, np.arange(len(S_))); i0 = int(min(len(S_) - 2, i)); a = i - i0
    j = np.clip(v, 0, 1) * (NV - 1); j0 = int(min(NV - 2, j)); b = j - j0
    q = (G[i0, j0] * (1 - b) + G[i0, j0 + 1] * b) * (1 - a) + (G[i0 + 1, j0] * (1 - b) + G[i0 + 1, j0 + 1] * b) * a
    return project(q)[0]
def trace(s, v, row, vstop, step=0.15, smax=1e9):
    P = [(s, v)]
    for _ in range(400):
        fi = s / Ltot; a = math.radians(angle(fi, row)); H = np.interp(s, S_, hh)
        s2, v2 = s + math.cos(a) * step, v - math.sin(a) * step / H
        if s2 >= min(Ltot, smax) or s2 <= 0: break
        if vstop(v2): break
        s, v = s2, v2; P.append((s, v))
    return np.array(P)
def smooth3d(P2):
    X = np.array([to3d(s, v) for s, v in P2])
    if len(X) < 6: return X
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    sp = [UnivariateSpline(u, X[:, k], k=3, s=len(X) * 0.02 ** 2) for k in range(3)]
    uu = np.linspace(0, u[-1], 24); return np.array([project(np.array([c(x) for c in sp]))[0] for x in uu])
def bend_min(X):
    t = np.diff(X, axis=0); l = np.linalg.norm(t, axis=1); t = t / l[:, None]
    k = np.linalg.norm(np.diff(t, axis=0), axis=1) / (0.5 * (l[:-1] + l[1:]))
    return 1 / max(k.max(), 1e-9)
sL = fL * Ltot; guides = []; spacing = 2.5
for s0 in np.arange(1.0, sL + 0.01, spacing * 0.7):               # head and body: from the bottom edge up to the top edge
    guides.append(('head' if s0 / Ltot < 0.12 else 'body', trace(s0, 0.98, 1, lambda v: v < 0.0, smax=sL + 1.5)))
for s0 in np.arange(sL, 0.95 * Ltot, spacing):                   # upper rows: from the top edge down and out to the part
    guides.append(('upper', trace(s0, 0.02, 0, lambda v: v > PART)))
    guides.append(('lower', trace(s0, 0.98, 1, lambda v: v < PART)))  # lower rows: from the bottom edge up and out to the part
out = dict(top=[], bottom=[], head=[], tail=[], part=[], guides=[])
lift = lambda p: ((p + 0.4 * project(p)[1]) * MM).tolist()
for s in np.linspace(0, Ltot, 80): out['top'].append(lift(to3d(s, 0))); out['bottom'].append(lift(to3d(s, 1)))
for v in np.linspace(0, 1, 9): out['head'].append(lift(to3d(0, v))); out['tail'].append(lift(to3d(Ltot, v)))
for s in np.linspace(sL, Ltot, 60): out['part'].append(lift(to3d(s, PART)))
rows = []
for lk, P2 in guides:
    X = smooth3d(P2); L = float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum())
    if L < 0.8: continue
    rows.append((lk, P2[0, 0] / Ltot, L, bend_min(X), P2[-1, 1])); out['guides'].append(dict(p=[lift(q) for q in X], lock=lk))
json.dump(out, open('guides.json', 'w'))
print('brow %.1f mm; medial limbus at f %.2f; %d guides' % (Ltot, fL, len(rows)))
for lk in ('head', 'body', 'upper', 'lower'):
    R_ = [r for r in rows if r[0] == lk]
    if R_: print('  %-5s n %2d  length %.1f-%.1f mm  tightest bend radius %.1f mm  end v %.2f-%.2f' % (lk, len(R_), min(r[2] for r in R_), max(r[2] for r in R_), min(r[3] for r in R_), min(r[4] for r in R_), max(r[4] for r in R_)))
