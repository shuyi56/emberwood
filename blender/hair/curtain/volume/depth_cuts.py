import numpy as np, sys
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = np.load('/tmp/w/smooth10/guides.npz'); V = d['head_v'] * 1000; t = cKDTree(V)
sets = [(nm, np.load(f) * 1000) for nm, f in zip(sys.argv[1:-1:2], sys.argv[2:-1:2])]
fig, ax = plt.subplots(len(sets), 3, figsize=(18, 6 * len(sets)))
res = {}
for r, (nm, P) in enumerate(sets):
    h = t.query(P)[0]
    # coronal at the vertex
    a = ax[r, 0]; m = np.abs(P[:, 1] - 0) < 2; sk = V[np.abs(V[:, 1]) < 2]
    a.scatter(P[m, 0], P[m, 2], s=0.05, c='k', alpha=0.3); a.scatter(sk[:, 0], sk[:, 2], s=0.3, c='r')
    a.set_xlim(-120, 120); a.set_ylim(130, 275); a.set_aspect('equal'); a.set_title(f'{nm}: coronal cut at y 0 (rendered hair)')
    # horizontal at back z 200
    a = ax[r, 1]; m = np.abs(P[:, 2] - 200) < 2; sk = V[np.abs(V[:, 2] - 200) < 2]
    a.scatter(P[m, 0], P[m, 1], s=0.05, c='k', alpha=0.3); a.scatter(sk[:, 0], sk[:, 1], s=0.3, c='r')
    a.set_aspect('equal'); a.set_title(f'{nm}: horizontal cut z 200')
    # hair count by height over the scalp on the head (z>180)
    a = ax[r, 2]; m = (P[:, 2] > 180) & (h < 45)
    a.hist(h[m], bins=45, range=(0, 45)); a.set_xlabel('height over scalp, mm'); a.set_title(f'{nm}: hair points by depth, top of head')
    res[nm] = {'p10_p50_p90_mm': np.round(np.percentile(h[m], [10, 50, 90]), 1).tolist()}
plt.tight_layout(); plt.savefig(sys.argv[-1], dpi=70); print(res)
