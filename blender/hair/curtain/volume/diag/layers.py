import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, json
d = np.load('/tmp/w/v24f.npz', allow_pickle=True)
G = d['guides'] * 1000; lay = d['depth_layer']; R = d['roots'] * 1000; sec = d['section']
def cross(g, z):
    g = g[~np.isnan(g[:, 0])]; s = np.where((g[:-1, 2] >= z) & (g[1:, 2] < z))[0]
    if not len(s): return None
    i = s[0]; t = (g[i, 2] - z) / (g[i, 2] - g[i+1, 2]); return g[i] + t * (g[i+1] - g[i])
regs = [('A front chest, her left', -110, (30, 140), (-200, 0)), ('B far cheek frame, her right', 40, (-120, -50), (-200, 10)),
        ('C side shoulder, her left', -60, (60, 200), (-60, 80))]
fig, ax = plt.subplots(2, 3, figsize=(21, 13)); out = {}
cols = ['tab:red', 'tab:green', 'tab:blue']
for k, (nm, z, xr, yr) in enumerate(regs):
    rows = []
    for i, g in enumerate(G):
        c = cross(g, z)
        if c is not None and xr[0] < c[0] < xr[1] and yr[0] < c[1] < yr[1]: rows.append((i, c))
    I = np.array([r[0] for r in rows]); C = np.array([r[1] for r in rows])
    a = ax[0, k]
    for l in range(3):
        m = lay[I] == l; a.scatter(C[m, 0], C[m, 1], s=10, c=cols[l], label='depth layer %d (%d)' % (l, m.sum()))
    a.set_aspect('equal'); a.legend(fontsize=8); a.set_title('%s: guide crossings at z %d by depth layer' % (nm, z), fontsize=10)
    # where do those guides root? plotted on the scalp (x, y) with the crossing spread
    b = ax[1, k]; b.scatter(R[:, 0], R[:, 1], s=1, c='0.8')
    b.scatter(R[I, 0], R[I, 1], s=6, c=[cols[l] for l in lay[I]]); b.set_aspect('equal'); b.invert_yaxis()
    b.set_title('their roots on the scalp (top view, face up)', fontsize=10)
    # spread: root spread vs crossing spread (principal axis lengths, 5-95%)
    def span(X):
        X = X[:, :2] - X[:, :2].mean(0); u = np.linalg.svd(X, full_matrices=False)[2]; p = X @ u.T
        return [round(float(np.percentile(p[:, j], 95) - np.percentile(p[:, j], 5)), 1) for j in range(2)]
    l0 = lay[I] == 0
    out[nm] = dict(n=len(I), root_span_mm=span(R[I][l0]), cross_span_mm=span(C[l0]), sections=np.bincount(sec[I], minlength=6).tolist())
    # depth-layer separation: median distance from each under-layer crossing to the nearest outer-layer crossing
    from scipy.spatial import cKDTree
    t = cKDTree(C[l0][:, :2])
    for l in (1, 2):
        if (lay[I] == l).any(): out[nm]['layer%d_to_outer_mm' % l] = round(float(np.median(t.query(C[lay[I] == l][:, :2])[0])), 1)
plt.tight_layout(); plt.savefig('/tmp/w/diag26/layers.png', dpi=80); print(json.dumps(out, indent=1)); json.dump(out, open('/tmp/w/diag26/layers.json', 'w'), indent=1)
