import numpy as np, pickle, glob, os, json
f = sorted(glob.glob('/mnt/project-files/hair-rebuild/curtain-bangs/cache/walks-*.pkl'), key=os.path.getmtime)[-1]
W = pickle.load(open(f, 'rb'))
d = np.load('/tmp/w/smooth29/guides.npz', allow_pickle=True); n = len(d['guides']) // 3; sec = d['section'][:n]
G = d['guides'][:n] * 1000; R = d['roots'][:n] * 1000
def resamp(g, st=2.0):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]; t = np.arange(0, s[-1], st)
    return np.array([np.interp(t, s, g[:, k]) for k in range(3)]).T
def rev_side(p, ztop=None):
    p = resamp(p); v = np.diff(p, axis=0); v /= np.linalg.norm(v, axis=1)[:, None] + 1e-12
    cr = v[:-1, 1] * v[1:, 2] - v[:-1, 2] * v[1:, 1]; z = p[1:-1, 2]
    keep = np.abs(cr) > np.sin(np.radians(1.0)); sg = np.sign(cr[keep]); zz = z[keep]
    flips = np.where(np.diff(sg) != 0)[0]
    return len(flips), [round(float(zz[i]), 0) for i in flips]
walks = [(np.asarray(w[0]) * 219.0, w[1]) for w in W.values()]
starts = np.array([w[0][0] for w in walks])
from scipy.spatial import cKDTree
t = cKDTree(starts)
res = []
for i in np.where((sec == 0) & (R[:, 0] > 0))[0]:
    g = G[i][~np.isnan(G[i][:, 0])]
    dd, j = t.query(g[0])
    wp, kl = walks[j]
    rw, zw = rev_side(wp); rg, zg = rev_side(g)
    res.append((rw, rg, zw, zg, kl, len(wp), dd))
rw = np.array([r[0] for r in res]); rg = np.array([r[1] for r in res])
print('walks file', os.path.basename(f), 'matched', len(res), 'match dist max %.1f mm' % max(r[6] for r in res))
print('side-view bend reversals: walk (on the scalp, before the lift) p50 %.0f p90 %.0f | lifted guide p50 %.0f p90 %.0f' % (np.median(rw), np.percentile(rw, 90), np.median(rg), np.percentile(rg, 90)))
zs = np.concatenate([r[3] for r in res]); print('where the lifted guides reverse (z mm) p10/p50/p90', np.percentile(zs, [10, 50, 90]).round(0) if len(zs) else None)
zs = np.concatenate([r[2] for r in res]) if any(len(r[2]) for r in res) else np.array([]); print('where the walks reverse (z mm) p10/p50/p90', np.percentile(zs, [10, 50, 90]).round(0) if len(zs) else None)
lz = []; rz = []
for i in np.where((sec == 0) & (R[:, 0] > 0))[0]:
    g = G[i][~np.isnan(G[i][:, 0])]; dd, j = t.query(g[0]); wp, kl = walks[j]
    lz.append(wp[min(kl, len(wp) - 1), 2] if kl is not None else np.nan); rz.append(wp[0, 2])
lz = np.array(lz); rz = np.array(rz)
print('bang roots z p10/p50/p90', np.percentile(rz, [10, 50, 90]).round(0), '| where the walk leaves the head, z p10/p50/p90', np.nanpercentile(lz, [10, 50, 90]).round(0), '| run on the skin below the root (mm of height) p50', np.nanmedian(rz - lz).round(0))
# hairline height at the front: lowest root z among all roots with |x| < 40 and y < -60
RR = d['roots'][:n] * 1000; m = (np.abs(RR[:, 0]) < 40) & (RR[:, 1] < -60); print('front hairline z (lowest root, |x|<40) %.0f' % RR[m, 2].min())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, a = plt.subplots(figsize=(8, 9)); hv = d['head_v'] * 1000; m = np.abs(hv[:, 0] - 20) < 1.5; a.scatter(hv[m, 1], hv[m, 2], s=1, c='0.6', label='head at x 20')
for k, i in enumerate(np.where((sec == 0) & (R[:, 0] > 10) & (R[:, 0] < 30))[0]):
    g = G[i][~np.isnan(G[i][:, 0])]; dd, j = t.query(g[0]); wp, kl = walks[j]
    a.plot(wp[:, 1], wp[:, 2], c='tab:blue', lw=0.6, label='walk on the skin' if k == 0 else None); a.plot(g[:, 1], g[:, 2], c='tab:red', lw=0.6, label='lifted guide' if k == 0 else None)
    if kl is not None: a.plot(wp[kl, 1], wp[kl, 2], 'ko', ms=3, label='leaves the head' if k == 0 else None)
a.axhline(184, c='g', ls='--', lw=1); a.text(-150, 186, 'front hairline (lowest root, z 184)', color='g', fontsize=9)
a.set_aspect('equal'); a.set_xlim(-160, 0); a.set_ylim(60, 260); a.legend(loc='lower left', fontsize=9)
a.set_title('Bang guides rooted at x 10-30 mm, side view: the walk runs 60 mm down\nthe forehead skin and copies its profile into the bang (S bends at z 150-220)', fontsize=10)
plt.tight_layout(); plt.savefig('/mnt/project-files/hair-rebuild/curtain-bangs/foundations-v/diag-v29-bang-forehead.png', dpi=90)
