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
sL = fL * Ltot; guides = []; spacing = 1.6
# v49 (John: yes to the fix). Head: the face's vertical carried onto the skin (PMC5561712: the head's first 5-7 mm point
# straight up), not 90 deg against the brow line. Body: up and out, easing from 45 to 25 deg against the line over the
# body (PMC5561712 gives the body 2.5 cm, turning gradually); tail: out (0 deg) from f 0.78 to 0.95. Head blends into the
# body over s 5-10 mm (smoothstep). EXPERIMENTAL: 45/25 deg and the 5-10 mm blend.
UP = np.array([0.0, 1.0, 0.0])
def body_angle(s):
    a = 45.0 + (25.0 - 45.0) * ss(6.0, 22.0, s); return a + (0.0 - a) * ss(0.78 * Ltot, 0.95 * Ltot, s)
def trace2(s, v, step=0.15):
    P = [(s, v)]
    for _ in range(400):
        p = to3d(s, v); es = to3d(min(s + 0.2, Ltot), v) - to3d(max(s - 0.2, 0), v); es /= np.linalg.norm(es)
        ev = to3d(s, min(v + 0.05, 1)) - to3d(s, max(v - 0.05, 0)); ev -= (ev @ es) * es; ev /= np.linalg.norm(ev)   # ev points down
        n = project(p)[1]; up = np.cross(n, np.array([1.0, 0, 0])); up = up if up[1] > 0 else -up; up /= np.linalg.norm(up)   # on the skin and square to x: vertical from the front
        a = math.radians(body_angle(s)); dl = math.cos(a) * es - math.sin(a) * ev
        w = 1 - ss(5.0, 10.0, s); d = w * up + (1 - w) * dl; d /= np.linalg.norm(d)
        H = np.interp(s, S_, hh); s2 = s + (d @ es) * step; v2 = v + (d @ ev) * step / H
        if s2 >= Ltot or s2 <= 0 or v2 < 0.0: break
        s, v = s2, max(min(v2, 1.0), 0.0); P.append((s, v))
    return np.array(P)
for s0 in np.arange(2.0, 0.97 * Ltot, spacing):
    guides.append(('red', trace2(s0, 0.99)))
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
out['top']=out['bottom']=out['head']=out['tail']=out['part']=[]
json.dump(out, open('guides_v49.json', 'w'))
print('brow %.1f mm; medial limbus at f %.2f; %d guides' % (Ltot, fL, len(rows)))
for lk in ('red',):
    R_ = [r for r in rows if r[0] == lk]
    if R_: print('  %-5s n %2d  length %.1f-%.1f mm  tightest bend radius %.1f mm  end v %.2f-%.2f' % (lk, len(R_), min(r[2] for r in R_), max(r[2] for r in R_), min(r[3] for r in R_), min(r[4] for r in R_), max(r[4] for r in R_)))
