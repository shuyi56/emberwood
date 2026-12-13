"""Growth gauge: do the grown strands follow the flow lines they were grown from?

    python3 tools/gauges/hair/growth_follow.py HEAD.json.gz CACHE [layers,noise]

Grows 20,000 strands with photo_render.strands (the stages named, none by default) and, at 2, 10, 25, 50, 75 and 95% of
each strand's length, reads its distance from the nearest flow line (mm) and the angle between its course and that
line's (degrees), as median/95th percentile per fall. A strand that follows the flow is under 1 mm and a few degrees
off everywhere; a root angle of tens of degrees means the strand leaves the scalp across the flow (round 52: the
fringe, 57 degrees at 10%, because each strand was its guide's whole line carried to the root). Uses the field's
caches in CACHE, so it runs in under a minute."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import sys, json, gzip, hashlib, numpy as np
import os
_T = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(_T, 'hair')); sys.path.insert(0, os.path.join(_T, 'solvers', 'hair'))
import scalp_field as SF, photo_waves as PW, wavy_flow as WF, photo_render as PR, render as RD
from scipy.spatial import cKDTree
head, cache = sys.argv[1:3]; stages = tuple(sys.argv[3].split(',')) if len(sys.argv) > 3 else ()
md5 = lambda p: hashlib.md5(open(p,'rb').read()).hexdigest()[:12]; hk = md5(head)
surf, F = PW._cached(cache,'head',(hk, md5(SF.__file__)), lambda: None)
coll, depth = WF.colliders(surf, MQ.body_table())
q = lambda *a: None
Fd = PW.field2(F, surf, depth, 16000, cache=cache, head_key=hk, log=q)
Fd, _ = PW.lock_fall(Fd, log=q)
paths, hairs, nb = PR.strands(Fd, F, 20000, 1.0, stages=stages, surf=surf)
L = Fd['line']; B = np.asarray(Fd['basin'])
pts = []; tan = []; bb = []
for i, l in enumerate(L):
    if len(l) < 4 or B[i] < 0: continue
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
    t = np.arange(0, s[-1], 2.0 * PW.MM)
    p = np.c_[[np.interp(t, s, l[:, k]) for k in range(3)]].T
    if len(p) < 3: continue
    pts.append(p); tan.append(np.gradient(p, axis=0)); bb.append(np.full(len(p), B[i]))
pts = np.vstack(pts); tan = np.vstack(tan); tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)
T = cKDTree(pts)
names = {0: 'fringe', 1: 'face frame', 2: 'front fall', 3: 'back fall'}
for b in (0, 1, 2, 3):
    m = np.where(nb == b)[0]
    if not len(m): continue
    row = []
    for f in (0.02, 0.1, 0.25, 0.5, 0.75, 0.95):
        D = []; A = []
        for i in m:
            ok = np.where(~np.isnan(paths[i, :, 0]))[0]
            if len(ok) < 6: continue
            k = ok[int(f * (len(ok) - 1))]
            d, j = T.query(paths[i, k])
            tv = paths[i, min(k + 1, ok[-1])] - paths[i, max(k - 1, 0)]; tv /= max(np.linalg.norm(tv), 1e-12)
            D.append(d / PW.MM); A.append(np.degrees(np.arccos(np.clip(abs(tv @ tan[j]), 0, 1))))
        row.append('%d%%: %.1f/%.1f mm, %.0f/%.0f deg' % (f * 100, np.median(D), np.percentile(D, 95), np.median(A), np.percentile(A, 95)))
    print(names[b], len(m), '|', ' | '.join(row))
# inside the head or body?
ok = ~np.isnan(paths[..., 0]); P = paths[ok]
u = P - np.array(SF.CENTRE); r = np.linalg.norm(u, axis=1); rs = surf.radius(u / r[:, None])
print('nodes inside the head by >2 mm: %.2f%%' % (100 * np.mean((rs - r) > 2 * PW.MM)))
