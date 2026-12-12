"""Brow field built the way the bangs groom builds its flow (thread "Continue curtain bangs layer groom"):
boundary curves first, then locks inside them, and every hair takes its direction only from its own lock (blending across
locks smeared the bangs' ends into one sheet; a harmonic solve across the brow does the same to the herringbone ridge).
Locks (PMC5561712): HEAD (first ~12 %, straight up), BODY (to the medial limbus, up and toward the temple),
UPPER and LOWER herringbone rows (down-out / up-out, meeting at a part line, never blended across it), TAIL (out).
Along the brow each row's angle moves from one lock to the next with a smoothstep (C1 join, as bangs_flow.py blends two
fields). EXPERIMENTAL values: body 45 deg, herringbone -25/+25 deg, tail 0 deg, part line at 0.5 of the thickness,
visible hair length 4 mm at the head, 7 mm in the body, 5 mm at the tail (PMC5561712 asks only 'as flat as possible')."""
import json, numpy as np, math
G = np.load('field_grid.npy'); exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__),'brow_field.py')).read().split('# the medial limbus')[0].split('NV = 9')[0])
NV = G.shape[1]
fL = f[np.argmin(np.abs(T[:, 0] - (e[0] + R)))]
ss = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
PART = 0.5
def angle(fi, row):            # row 0 = upper herringbone lock, 1 = lower; degrees against the along direction
    herr = -25.0 if row == 0 else 25.0
    a = 90.0 + (45.0 - 90.0) * ss(0.06, fL, fi)              # head -> body
    a = a + (herr - a) * ss(fL - 0.04, fL + 0.10, fi)          # body -> this row's herringbone
    a = a + (0.0 - a) * ss(0.78, 0.95, fi)                     # -> tail
    return a
def lock_of(fi, v):
    if fi < 0.12: return 'head'
    if fi < fL: return 'body'
    if fi > 0.85: return 'tail'
    return 'upper' if v < PART else 'lower'
# local frame on the grid: along (tt) and up (-dd) at every node, reused from field.py's walk
FR = np.zeros((len(T), NV, 2, 3))
for i in range(len(T)):
    for j in range(NV):
        q = G[i, j]; n = project(q)[1]; t = tg[i] - (tg[i] @ n) * n; t /= np.linalg.norm(t); dd = down_dir(q, t)
        FR[i, j, 0] = t; FR[i, j, 1] = -dd
from scipy.spatial import cKDTree
flat = G.reshape(-1, 3); gt = cKDTree(flat); IJ = np.array([(i, j) for i in range(len(T)) for j in range(NV)])
def where(p):
    d, k = gt.query(p, 4); w = 1 / (d + 1e-6); ij = IJ[k]
    return (f[ij[:, 0]] * w).sum() / w.sum(), (ij[:, 1] / (NV - 1) * w).sum() / w.sum(), FR[ij[:, 0], ij[:, 1]].T @ w / w.sum(), d.min()
rng = np.random.default_rng(7); hairs = []; bends = []; leave = 0
for i in range(1, len(T) - 1):
    for k in range(3):
        v = rng.uniform(0.03, 0.97); fi0 = f[i] + rng.uniform(-0.5, 0.5) * (f[1] - f[0])
        j = v * (NV - 1); j0 = int(min(NV - 2, j)); a = j - j0
        p = project(G[i, j0] * (1 - a) + G[i, j0 + 1] * a)[0]
        row = 0 if v < PART else 1; lk = lock_of(fi0, v)
        Lh = float(np.interp(fi0, [0, 0.12, 0.3, 0.8, 1], [4, 4.5, 7, 6, 4.5]))
        pts = [p]; n_st = 10
        for s in range(n_st):
            fi, vv, fr, dm = where(pts[-1]); ang = math.radians(angle(fi, row))   # the root's row: no blend across the part
            d = math.cos(ang) * fr[:, 0] + math.sin(ang) * fr[:, 1]; d /= np.linalg.norm(d)
            pts.append(project(pts[-1] + d * Lh / n_st)[0])
        pts = np.array(pts); fi, vv, _, dm = where(pts[-1])
        if vv < -0.15 or vv > 1.15 or fi < -0.02 or fi > 1.02: leave += 1
        tvec = np.diff(pts, axis=0); c = np.linalg.norm(np.cross(tvec[:-1], tvec[1:]), axis=1) / (np.linalg.norm(tvec[:-1], axis=1) ** 2)
        bends.append(1 / max(c.max() * (n_st / Lh) * Lh / n_st + 1e-9, 1e-9) * (Lh / n_st))
        hairs.append(dict(p=[(q + 0.25 * project(q)[1]) * MM for q in pts], lock=lk))
# gauges: angle each side of the part in the herringbone; tightest bend; hairs that leave the brow
mid = [h for h in hairs if h['lock'] in ('upper', 'lower')]
print('hairs %d (%s)' % (len(hairs), ', '.join('%s %d' % (k, sum(h['lock'] == k for h in hairs)) for k in ('head', 'body', 'upper', 'lower', 'tail'))))
print('medial limbus at f %.2f; tightest bend radius %.1f mm; tips leaving the brow by >15%% of its height: %d' % (fL, min(bends), leave))
for fi in (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95): print('  f %.2f  upper %+5.1f  lower %+5.1f deg' % (fi, angle(fi, 0), angle(fi, 1)))
part = []
for i in range(len(T)):
    j = PART * (NV - 1); j0 = int(j); a = j - j0; q = G[i, j0] * (1 - a) + G[i, j0 + 1] * a; part.append(q)
lift = lambda p: ((p + 0.4 * project(p)[1]) * MM).tolist()
out = dict(top=[lift(p) for p in G[:, 0]], bottom=[lift(p) for p in G[:, -1]], head=[lift(p) for p in G[0]], tail=[lift(p) for p in G[-1]],
           part=[lift(p) for p, fi in zip(part, f) if fL <= fi <= 0.85], hairs=[dict(p=[q.tolist() for q in h['p']], lock=h['lock']) for h in hairs])
json.dump(out, open('locks.json', 'w'))
