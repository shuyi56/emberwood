"""Diagnosis only (repeat-correction rule, John on g11: "still falls too quickly at the top, not a bell").
Front view: each guide's distance from the part against its drop below its top, with the photo's traced bell.
Side: height off the skin along each guide from the root, against a round-brush bell (on-base, wrapped over R).
    python3 diag_fall.py GUIDES.npz FRONTS.json TRACED.json OUT.png OUT.json"""
import json, sys, numpy as np
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
G = np.load(sys.argv[1]); F = json.load(open(sys.argv[2])); TL = json.load(open(sys.argv[3]))
A = G['guides'] / 0.219; T = cKDTree(G['head_v'] / 0.219); sd = G['side']
H = 461.0; k = 0.8506 / ((657 - 333) / H); MMpx = 219 * k / H
fig, ax = plt.subplots(1, 3, figsize=(18, 5.5)); res = {}
def drop(xz):
    i = np.argmax(xz[:, 1]); return np.abs(xz[i:, 0]), xz[i, 1] - xz[i:, 1]
for nm, c in (('left', 'k'), ('right', 'grey')):
    P = np.array(TL[nm]); x, d = drop(np.c_[(P[:, 0] - 362) * MMpx, -P[:, 1] * MMpx]); ax[0].plot(x, d, c, lw=3, label='photo bell, traced ' + nm)
cols = plt.cm.viridis(np.linspace(0, 0.9, 7))
for g in range(A.shape[0]):
    C = A[g]; C = C[~np.isnan(C[:, 0])]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))] * 219
    h, _ = T.query(C); h *= 219
    i = int(np.argmax(h[:len(h) // 2])); j = i + int(np.argmax(h[i:] < 0.7 * h[i]))
    x, d = drop(np.c_[C[:, 0] * 219, C[:, 2] * 219])
    o = lambda dd: float(np.interp(dd, d, x)) if d.max() > dd else None
    res[int(g)] = dict(side=int(sd[g]), i=int(g % 7), peak_mm=round(float(h[i]), 1), peak_at_mm=round(float(s[i]), 1), falls_to_70pct_in_mm=round(float(s[j] - s[i]), 1),
                       out_from_part_at_drop_mm={dd: (round(o(dd), 1) if o(dd) is not None else None) for dd in (5, 10, 20)})
    if sd[g] < 0:
        ax[0].plot(x, d, color=cols[g % 7], lw=1.2, label='guide %d (3D, front view)' % (g % 7))
        ax[1].plot(s, h, color=cols[g % 7], label='guide %d' % (g % 7))
    else:
        ax[2].plot(s, h, color=cols[g % 7], label='guide %d' % (g % 7))
ax[0].invert_yaxis(); ax[0].set_xlim(0, 45); ax[0].set_ylim(45, 0); ax[0].set_xlabel('mm out from the part'); ax[0].set_ylabel('mm below the guide\'s top')
ax[0].set_title('front view, her right: the bell\'s shoulder (photo) vs the guides'); ax[0].legend(fontsize=7)
for a, t in ((ax[1], 'side: height off skin, her right'), (ax[2], 'side: height off skin, her left')):
    for R, c in ((25, 'k'), (38, 'grey')):
        ss = np.linspace(0, 130, 300); q = np.pi * R / 2
        hh = np.where(ss < q, R * np.sin(ss / R), R - 0.25 * (ss - q))      # on-base: straight up (slope 1), rounded over the brush to R at a quarter turn
        a.plot(ss, np.where(ss < q, hh, np.maximum(hh, 6)), '--', color=c, label='round-brush bell R %d mm (%s in brush)' % (R, '2' if R == 25 else '3'))
    a.set_xlim(0, 130); a.set_ylim(0, 45); a.set_xlabel('mm along the guide from its root'); a.set_ylabel('mm off the skin'); a.set_title(t); a.legend(fontsize=7); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(sys.argv[4], dpi=85); json.dump(res, open(sys.argv[5], 'w'), indent=1)
for g, v in res.items(): print(g, v)
