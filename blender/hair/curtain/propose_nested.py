"""2D proposal only (no model change), John on g15: "your curves are wrong, they are crossing".
Every guide is a parallel copy of the outer guide (the photo bell) STEP_MM further inside, kept on its own side of the
part, and ending before the outer guide's flick turns, so no two can cross (a parallel offset cannot cross its curve
while the offset is smaller than the curve's radius of curvature).
python3 propose_nested.py GUIDES.npz OUT.png"""
import sys, numpy as np
from scipy.ndimage import gaussian_filter1d
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
STEP_MM, N = 4.0, 7
def xs(P, Q):
    out = 0
    for i in range(len(P) - 1):
        p, r = P[i], P[i + 1] - P[i]; q = Q[:-1]; s = Q[1:] - Q[:-1]
        den = r[0] * s[:, 1] - r[1] * s[:, 0]; ok = np.abs(den) > 1e-12
        t = np.where(ok, ((q[:, 0] - p[0]) * s[:, 1] - (q[:, 1] - p[1]) * s[:, 0]) / np.where(ok, den, 1), -1)
        u = np.where(ok, ((q[:, 0] - p[0]) * r[1] - (q[:, 1] - p[1]) * r[0]) / np.where(ok, den, 1), -1)
        out += int((ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)).sum())
    return out
G = np.load(sys.argv[1]); A = G['guides'] / 0.219 * 219; sd = G['side']
fig, ax = plt.subplots(1, 1, figsize=(8, 7)); cols = plt.cm.viridis(np.linspace(0, 0.9, N)); total = 0
for s in (-1, 1):
    g0 = [g for g in range(len(A)) if sd[g] == s][0]
    O = A[g0][~np.isnan(A[g0][:, 0])][:, [0, 2]]; O = O[np.argmax(np.abs(O[:, 0]) > 3):]
    t = np.gradient(O, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[t[:, 1], -t[:, 0]]; nrm *= np.sign(np.sum(nrm * (np.array([0.0, 130.0]) - O), axis=1))[:, None]
    nrm = np.c_[gaussian_filter1d(nrm[:, 0], 10), gaussian_filter1d(nrm[:, 1], 10)]; nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    zc = O[np.argmax(np.abs(O[:, 0]) > 70), 1]                 # the flick's turn on the outer guide
    F = []
    for i in range(N):
        P = O + nrm * STEP_MM * i
        P = P[s * P[:, 0] > 1.5]                                # its own side of the part
        if i: P = P[P[:, 1] > zc + 4 * i]                       # ends above the outer guide's flick, shorter each layer
        F.append(P); ax.plot(P[:, 0], P[:, 1], color=cols[i], lw=1.6)
    total += sum(xs(F[i][1:], F[j][1:]) for i in range(N) for j in range(i + 1, N))
ax.set_aspect('equal'); ax.grid(alpha=.3); ax.set_xlim(-150, 150); ax.set_ylim(60, 240); ax.set_xlabel('mm'); ax.set_ylabel('mm')
ax.set_title('proposal: each guide a parallel copy of the outer bell, %g mm further in: %d crossings' % (STEP_MM, total), fontsize=9)
plt.savefig(sys.argv[2], dpi=80); print('crossings', total)
