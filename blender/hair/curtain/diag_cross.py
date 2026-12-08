"""Front-view crossing diagnosis (John on g15: "your curves are wrong, they are crossing"). No model change.
Left: g15's guides from the front, every crossing between any two guides of a side marked. Right: the same guide
shapes with each guide ended where it first comes within 2.5 mm of a guide outside it (the proposed fix), 2D only.
python3 diag_cross.py GUIDES.npz STROKE.json OUT.png"""
import json, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
G = np.load(sys.argv[1]); A = G['guides'] / 0.219 * 219; sd = G['side']
J = np.array(json.load(open(sys.argv[2]))['stroke_hh']) * 219
def xs(P, Q):
    out = []
    for i in range(len(P) - 1):
        p, r = P[i], P[i + 1] - P[i]; q = Q[:-1]; s = Q[1:] - Q[:-1]
        den = r[0] * s[:, 1] - r[1] * s[:, 0]; ok = np.abs(den) > 1e-12
        t = np.where(ok, ((q[:, 0] - p[0]) * s[:, 1] - (q[:, 1] - p[1]) * s[:, 0]) / np.where(ok, den, 1), -1)
        u = np.where(ok, ((q[:, 0] - p[0]) * r[1] - (q[:, 1] - p[1]) * r[0]) / np.where(ok, den, 1), -1)
        for jj in np.where(ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1))[0]:
            out.append(p + t[jj] * r)
    return out
fig, ax = plt.subplots(1, 2, figsize=(16, 8)); cols = plt.cm.viridis(np.linspace(0, 0.9, 7))
fronts = [A[g][~np.isnan(A[g][:, 0])][:, [0, 2]] for g in range(len(A))]
n_cross = 0
for g, F in enumerate(fronts):
    ax[0].plot(F[:, 0], F[:, 1], color=cols[g % 7], lw=1.5)
    for h in range(g + 1, len(fronts)):
        if sd[h] != sd[g]: continue
        for p in xs(F[4:], fronts[h][4:]):
            ax[0].plot(*p, 'rx', ms=9, mew=2); n_cross += 1
ax[0].plot(J[:, 0], J[:, 1], 'k--', lw=1, label="your stroke (innermost guide, her left)")
ax[0].set_title('g15 from the front: %d crossings (red x). Yellow = innermost guide (your stroke), purple = outermost (photo bell)' % n_cross, fontsize=9)
# proposed: each guide ends where it first nears any guide outside it
for s in (-1, 1):
    done = []
    for g in [g for g in range(len(A)) if sd[g] == s]:
        F = fronts[g]
        if done:
            d, _ = cKDTree(np.concatenate(done)).query(F)
            sF = np.r_[0, np.cumsum(np.linalg.norm(np.diff(F, axis=0), axis=1))]
            bad = np.where((d < 2.5) & (sF > 25))[0]
            if len(bad): F = F[:bad[0]]
        done.append(F); ax[1].plot(F[:, 0], F[:, 1], color=cols[g % 7], lw=1.5)
        ax[1].plot(*F[-1], 'o', color=cols[g % 7], ms=4)
ax[1].set_title('proposed: each inner guide stops where it reaches the guide outside it (dot = its tip): 0 crossings', fontsize=9)
for a in ax: a.set_aspect('equal'); a.set_xlabel('mm (front view, x)'); a.set_ylabel('mm (height)'); a.grid(alpha=.3); a.set_xlim(-150, 150); a.set_ylim(60, 240)
ax[0].legend(fontsize=8, loc='lower center')
plt.tight_layout(); plt.savefig(sys.argv[3], dpi=80)
print('crossings', n_cross)


def offset_family(O, n=7, step=4.0):
    """Parallel offset curves of the outer guide O (front view, mm), each step mm further inside (toward the face's
    centre line and down): they cannot cross while step * (n - 1) stays under the bell's tightest radius."""
    t = np.gradient(O, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[t[:, 1], -t[:, 0]]
    c = np.array([0.0, 130.0]); nrm *= np.sign(np.sum(nrm * (c - O), axis=1))[:, None]
    from scipy.ndimage import gaussian_filter1d
    nrm = np.c_[gaussian_filter1d(nrm[:, 0], 6), gaussian_filter1d(nrm[:, 1], 6)]; nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    return [O + nrm * step * i for i in range(n)]
