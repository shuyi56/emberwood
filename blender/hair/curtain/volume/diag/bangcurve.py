import numpy as np, json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
vers = [('v33', '/tmp/w/v33r.npz'), ('v34', '/tmp/w/v34cr.npz'), ('v35', '/tmp/w/v35br.npz')]
def clean(g): return g[~np.isnan(g[:, 0])]
def resamp(g, st=2.0):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]; t = np.arange(0, s[-1], st)
    return np.array([np.interp(t, s, g[:, k]) for k in range(3)]).T
out = {}; fig, ax = plt.subplots(2, 3, figsize=(21, 14))
for c, (nm, f) in enumerate(vers):
    d = np.load(f, allow_pickle=True); G = d['guides'] * 1000; n = len(G) // 3; sec = d['section'][:n]; R = d['roots'] * 1000
    idx = np.where((sec == 0) & (R[:n, 0] > 0))[0]
    corner, rev, maxk, tot = [], [], [], []
    for i in idx:
        p = resamp(clean(G[i]))
        if len(p) < 10: continue
        v = np.diff(p, axis=0); v /= np.linalg.norm(v, axis=1)[:, None] + 1e-12
        a = np.degrees(np.arccos(np.clip((v[:-1] * v[1:]).sum(1), -1, 1)))      # turn per 2 mm
        maxk.append(a.max()); tot.append(a.sum())
        # side view (y-z) signed curvature: reversals = S bends
        cr = v[:-1, 1] * v[1:, 2] - v[:-1, 2] * v[1:, 1]
        sgn = np.sign(cr[np.abs(cr) > np.sin(np.radians(1.0))])
        rev.append(int((np.diff(sgn) != 0).sum()))
    out[nm] = dict(n=len(maxk), sharpest_turn_per_2mm_deg_p50_p90=np.percentile(maxk, [50, 90]).round(1).tolist(),
                   total_turn_deg_p50=float(np.median(tot)).__round__(0), side_view_bend_reversals_p50_p90=np.percentile(rev, [50, 90]).tolist())
    for r, (ix, iy, ttl) in enumerate(((1, 2, 'side'), (0, 2, 'front'))):
        a = ax[r, c]
        hv = d['head_v'][::6] * 1000; a.scatter(hv[:, ix], hv[:, iy], s=0.1, c='0.85')
        for i in idx[::2]:
            g = clean(G[i]); a.plot(g[:, ix], g[:, iy], lw=0.5, c=plt.cm.viridis(np.clip((R[i, 0]) / 60, 0, 1)))
        a.set_aspect('equal'); a.set_xlim(-140 if ix == 1 else -40, 60 if ix == 1 else 170); a.set_ylim(-60, 260); a.set_title('%s bang guides (her left), %s' % (nm, ttl))
print(json.dumps(out, indent=1)); plt.tight_layout(); plt.savefig('/tmp/w/diag26/bangcurve.png', dpi=70)
