"""v59 brow band from two lines (John: 'show me the lines'). Top: the solved brow line. Lower: for each station, a walk
from the top line across the skin, square to it toward the eye, by the measured thickness, stopping before skin that
faces away from the front (normal z < 0.6, the underside of the ridge); the walked points are then faired with a cubic
smoothing spline and pulled to meet the top line at both tips. EXPERIMENTAL: the z 0.6 limit."""
import numpy as np, json
from scipy.interpolate import UnivariateSpline
exec(open('field.py').read().split('NV = 9')[0])
R = 5.85
low = []; stop = []; walked_ = []
for i, p in enumerate(T):
    q = p.copy(); t = tg[i]; walked = 0.0; st = 0.1; hit = False
    while walked < h[i]:
        n = project(q)[1]; tt = t - (t @ n) * n; tt /= np.linalg.norm(tt); dd = down_dir(q, tt)
        q2 = project(q + dd * st)[0]
        if project(q2)[1][2] < 0.6: hit = True; break
        q = q2; walked += st
    low.append(q); stop.append(hit); walked_.append(walked)
low = np.array(low)
# v60 (John: "fix the triangular look"): where the walk down meets the ridge's underside (stations 2 to 23, normals
# facing down, n_y -0.71 to -0.76), the head lost up to 4 mm of its width and the brow ran to a spike. The head is
# the broadest part (PMC7982014 Table 1), so the shortfall is taken upward: the top line is walked up the skin by it,
# then faired. The lower line stays on the ridge's edge.
short = np.clip(h - np.array(walked_), 0, None); short = np.convolve(np.r_[[short[0]] * 4, short, [short[-1]] * 4], np.ones(9) / 9, 'valid')
short[S > Ltot - 9] = 0      # (the tail keeps its taper)
top = []
for i, p in enumerate(T):
    q = p.copy(); t = tg[i]; wk = 0.0; st = 0.1
    while wk < short[i]:
        n = project(q)[1]; tt = t - (t @ n) * n; tt /= np.linalg.norm(tt); q = project(q - down_dir(q, tt) * st)[0]; wk += st
    top.append(q)
top = np.array(top); spt = [UnivariateSpline(S, top[:, k], k=3, s=len(S) * 0.15 ** 2) for k in range(3)]
top = np.array([project(np.array([c(x) for c in spt]))[0] for x in S]); top[0] = T[0]; top[-1] = T[-1]
print('top line raised by up to %.1f mm at s %.1f' % (short.max(), S[np.argmax(short)]))
T0 = T; T = top
w = np.clip((Ltot - S) / 9.0, 0, 1); w = w * w * (3 - 2 * w)      # v60: the inner end's round cap comes from the profile h, so no extra pull there; a 9 mm taper at the tail      # pull the lower line onto the top line: 3 mm at the inner tip, a 9 mm taper at the tail
low = T + (low - T) * w[:, None]
u = S; sp = [UnivariateSpline(u, low[:, k], k=3, s=len(u) * 0.15 ** 2) for k in range(3)]
low = np.array([project(np.array([c(x) for c in sp]))[0] for x in u]); low[0] = T[0]; low[-1] = T[-1]
wid = np.linalg.norm(low - T, axis=1)
nz = np.array([project(q)[1][2] for q in low])
tl = np.diff(low, axis=0); tl /= np.linalg.norm(tl, axis=1)[:, None]; kl = np.linalg.norm(np.diff(tl, axis=0), axis=1) / np.diff(S)[1:]
print('stations stopped by the front-facing limit: %d of %d' % (sum(stop), len(stop)))
for s0 in (0, 4, 8, 12, 16, 24, 32, 40, Ltot):
    i = np.argmin(abs(S - s0)); print('  s %4.1f  width %.1f mm (measured %.1f)  lower-edge normal z %.2f' % (S[i], wid[i], h[i], nz[i]))
print('lower line tightest bend radius %.1f mm' % (1 / kl.max()))
lift = lambda p: ((p + 0.4 * project(p)[1]) * MM).tolist()
rungs = [dict(p=[lift(T[i] + (low[i] - T[i]) * a) for a in np.linspace(0, 1, 8)], lock='upper') for i in range(0, len(T), 6)]
json.dump(dict(top=[lift(p) for p in T], bottom=[lift(p) for p in low], head=[], tail=[], part=[], guides=rungs), open('band.json', 'w'))
np.save('band_low.npy', low)
# the hair field's grid rebuilt between the two lines (replaces field.py's walk square to the line)
NVb = 9; Gb = np.zeros((len(T), NVb, 3))
for i in range(len(T)):
    for j in range(NVb): Gb[i, j] = project(T[i] + (low[i] - T[i]) * j / (NVb - 1))[0]
np.save('field_grid.npy', Gb); print('grid between the lines saved', Gb.shape)
