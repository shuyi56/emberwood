import numpy as np, sys, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
d = np.load(sys.argv[1], allow_pickle=True); out = sys.argv[2]
G = d['guides'] * 1000; n = len(G) // 3; lay = d['depth_layer'] if 'depth_layer' in d else np.repeat([0, 1, 2], n)
B = np.load('/mnt/project-files/hair-rebuild/curtain-bangs/body.npz'); bv = [B[k] for k in B.files if B[k].ndim == 2 and B[k].shape[1] == 3][0]
bv = bv * (1000 if np.abs(bv).max() < 5 else 1)
J = {}
def cross(g, z):
    g = g[~np.isnan(g[:, 0])]; s = np.where((g[:-1, 2] >= z) & (g[1:, 2] < z))[0]
    if not len(s): return None
    i = s[0]; t = (g[i, 2] - z) / (g[i, 2] - g[i+1, 2]); return g[i] + t * (g[i+1] - g[i])
def span(X):
    X = X[:, :2] - X[:, :2].mean(0); u = np.linalg.svd(X, full_matrices=False)[2]; p = X @ u.T
    return [round(float(np.percentile(p[:, j], 95) - np.percentile(p[:, j], 5)), 1) for j in range(2)]
for nm, z, xr, yr in (('A_chest', -110, (30, 140), (-200, 0)), ('B_cheek', 40, (-120, -50), (-200, 10)), ('C_shoulder', -60, (60, 200), (-60, 80))):
    I, C = [], []
    for i, g in enumerate(G):
        c = cross(g, z)
        if c is not None and xr[0] < c[0] < xr[1] and yr[0] < c[1] < yr[1]: I.append(i); C.append(c)
    I = np.array(I); C = np.array(C); l0 = lay[I] == 0; r = dict(n=len(I), cross_span_mm=span(C[l0]) if l0.sum() > 3 else None)
    if l0.sum() > 3:
        t = cKDTree(C[l0][:, :2])
        for l in (1, 2):
            m = lay[I] == l
            if m.any(): q = t.query(C[m][:, :2])[0]; r['layer%d_to_outer_mm' % l] = [round(float(np.percentile(q, p)), 1) for p in (10, 50, 90)]
    J[nm] = r
Gp = np.concatenate([g[~np.isnan(g[:, 0])] for g in G[lay == 0]])
prof = []
for z in range(190, -230, -20):
    m = (np.abs(Gp[:, 2] - z) < 3) & (np.abs(Gp[:, 0]) < 30)
    prof.append((z, round(float(np.percentile(Gp[m, 1], 99.5)), 1) if m.sum() > 10 else None))
J['back_y_by_z'] = prof
# front view half width by z
J['half_width_by_z'] = [(z, round(float(np.percentile(np.abs(Gp[np.abs(Gp[:, 2] - z) < 3, 0]), 99.5)), 1)) for z in range(190, -230, -40)]
json.dump(J, open(out + '.json', 'w'), indent=1); print(json.dumps(J))
fig, ax = plt.subplots(1, 4, figsize=(26, 9))
A = [g[~np.isnan(g[:, 0])] for g in G]
for a, (ix, iy, ttl, sel) in zip(ax, ((0, 2, 'front', lambda g: True), (1, 2, 'side, her left', lambda g: g[0, 0] > 0), (1, 2, 'side, front-directed guides only (her left)', None), (0, 1, 'top', lambda g: True))):
    a.scatter(bv[::3, ix], bv[::3, iy], s=0.2, c='0.8'); hv = d['head_v'][::5] * 1000; a.scatter(hv[:, ix], hv[:, iy], s=0.2, c='0.8')
    for k, g in enumerate(A):
        if lay[k] != 0: continue
        if sel is None:
            if not (g[0, 0] > 0 and g[0, 1] < 33): continue
        elif not sel(g): continue
        a.plot(g[:, ix], g[:, iy], lw=0.3, c=plt.cm.turbo(np.clip((g[0, 1] + 100) / 200, 0, 1)))
    a.set_aspect('equal'); a.set_title(ttl + ' (colour = root front-to-back)')
    if iy == 1: a.invert_yaxis()
plt.tight_layout(); plt.savefig(out + '.png', dpi=70)
