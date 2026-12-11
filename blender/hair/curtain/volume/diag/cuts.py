import numpy as np, sys, json
from scipy.spatial import cKDTree
d = np.load('/tmp/w/v24f.npz', allow_pickle=True)
P = np.load('/tmp/w/v25_pts.npy').astype(float) * 1000   # mm
G = d['guides'] * 1000; lay = d['depth_layer']; R = d['roots'] * 1000; side = d['side']
out = {}
L0 = lay == 0
nn = cKDTree(R[L0]).query(R[L0], 2)[0][:, 1]
out['guide_root_nn_mm'] = [float(np.median(nn)), float(np.percentile(nn, 90))]
out['n_guides_per_layer'] = int(L0.sum()); out['n_points'] = len(P)
def cross(g, z):
    g = g[~np.isnan(g[:, 0])]
    s = np.where((g[:-1, 2] >= z) & (g[1:, 2] < z))[0]
    if not len(s): return None
    i = s[0]; t = (g[i, 2] - z) / (g[i, 2] - g[i+1, 2]); return g[i] + t * (g[i+1] - g[i])
regions = {   # mm, head frame (y<0 face side)
  'A_front_chest_herleft': dict(z=-110, x=(30, 140), y=(-200, 0)),
  'B_far_cheek_frame_herright': dict(z=40, x=(-120, -50), y=(-200, 10)),
  'C_side_shoulder_herleft': dict(z=-60, x=(60, 200), y=(-60, 80)),
}
for nm, r in regions.items():
    res = {}
    for l in range(3):
        C = [cross(g, r['z']) for g in G[lay == l]]
        C = np.array([c for c in C if c is not None and r['x'][0] < c[0] < r['x'][1] and r['y'][0] < c[1] < r['y'][1]])
        if len(C) > 2:
            res['layer%d_guides' % l] = len(C)
            res['layer%d_guide_nn_mm' % l] = float(np.median(cKDTree(C[:, :2]).query(C[:, :2], 2)[0][:, 1]))
    C0 = np.array([c for c in (cross(g, r['z']) for g in G) if c is not None and r['x'][0] < c[0] < r['x'][1] and r['y'][0] < c[1] < r['y'][1]])
    S = P[(np.abs(P[:, 2] - r['z']) < 1.5) & (P[:, 0] > r['x'][0]) & (P[:, 0] < r['x'][1]) & (P[:, 1] > r['y'][0]) & (P[:, 1] < r['y'][1])]
    dg = cKDTree(C0[:, :2]).query(S[:, :2])[0]
    # same points scattered uniformly through the same occupied area (cells of 1 mm that have hair) as a null
    cells = np.unique(np.floor(S[:, :2]).astype(int), axis=0)
    rng = np.random.default_rng(1); U = cells[rng.integers(0, len(cells), len(S))] + rng.random((len(S), 2))
    du = cKDTree(C0[:, :2]).query(U)[0]
    # density CV over 2 mm cells inside the occupied area
    h = {}
    for p in np.floor(S[:, :2] / 2).astype(int): h[tuple(p)] = h.get(tuple(p), 0) + 1
    v = np.array(list(h.values()))
    res.update(points=len(S), dist_to_guide_med_mm=float(np.median(dg)), uniform_null_med_mm=float(np.median(du)),
               hug_ratio=float(np.median(dg) / np.median(du)), cell2mm_cv=float(v.std() / v.mean()))
    np.save('/tmp/w/diag26/%s_pts.npy' % nm, S); np.save('/tmp/w/diag26/%s_guides.npy' % nm, C0)
    out[nm] = res
print(json.dumps(out, indent=1)); json.dump(out, open('/tmp/w/diag26/cuts.json', 'w'), indent=1)
