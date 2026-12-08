"""The base's own lid line on the sculpt, measured on the built head (John 2026-12-08: every face's eyes are the
Warden preset's eyes, blend-shaped). Writes face-structure/warden-eye-opening.json, which apply-sculpt-study.py reads.

    python3 eye_opening.py GEO.json SPEC.json OUT.json

GEO.json: the Warden's head from the Face Creator page ({pos: [x, up, forward ...], idx: [...]}, model units, 8.6 a head).
SPEC.json: her globe from the page ({cx, cz, cy, r}: centre across and up, apex depth and radius, model units).
The opening is where the globe shows in the front view: the skin's frontmost depth, rasterised at 0.004 units (0.1 mm),
lies more than 0.2 mm behind the globe's front. Corners: the opening's first and last columns; top and bot: the lids'
heights over and under the line through the corners, at 21 places from the inner corner to the outer.
Measured 2026-12-08: 18.2 mm wide, 7.1 mm inside the pupil to 11.2 mm outside it, 5.0 mm over and 5.2 mm under the
corner line (the creator's own frame for the same face is 29.1 mm wide)."""
import json, sys, numpy as np

geo, spec, out = sys.argv[1:4]
S = json.load(open(spec)); d = json.load(open(geo))
P = np.array(d['pos']).reshape(-1, 3); T = np.array(d['idx']).reshape(-1, 3)
mm = 219 / 8.6; h = 0.004
x0, x1 = S['cx'] - 0.95, S['cx'] + 0.85; z0, z1 = S['cz'] - 0.6, S['cz'] + 0.6
W = int((x1 - x0) / h) + 1; H = int((z1 - z0) / h) + 1; dep = np.full((H, W), -1e9)
A = P[T]
m = (A[:, :, 0].max(1) >= x0) & (A[:, :, 0].min(1) <= x1) & (A[:, :, 1].max(1) >= z0) & (A[:, :, 1].min(1) <= z1) & (A[:, :, 2].min(1) > 0)
for a, b, c in A[m]:
    i0 = max(0, int(np.ceil((min(a[0], b[0], c[0]) - x0) / h))); i1 = min(W - 1, int(np.floor((max(a[0], b[0], c[0]) - x0) / h)))
    j0 = max(0, int(np.ceil((min(a[1], b[1], c[1]) - z0) / h))); j1 = min(H - 1, int(np.floor((max(a[1], b[1], c[1]) - z0) / h)))
    if i1 < i0 or j1 < j0: continue
    den = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
    if abs(den) < 1e-14: continue
    X, Z = np.meshgrid(x0 + np.arange(i0, i1 + 1) * h, z0 + np.arange(j0, j1 + 1) * h)
    w1 = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Z - a[1])) / den; w2 = ((b[0] - a[0]) * (Z - a[1]) - (X - a[0]) * (b[1] - a[1])) / den; w0 = 1 - w1 - w2
    ok = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6); y = w0 * a[2] + w1 * b[2] + w2 * c[2]
    sub = dep[j0:j1 + 1, i0:i1 + 1]; sub[ok & (y > sub)] = y[ok & (y > sub)]
xs = x0 + np.arange(W) * h; zs = z0 + np.arange(H) * h; X, Z = np.meshgrid(xs, zs)
q = S['r'] ** 2 - (X - S['cx']) ** 2 - (Z - S['cz']) ** 2
ball = np.where(q > 0, -S['cy'] + np.sqrt(np.maximum(q, 0)), -1e9)
opn = (ball > dep + 0.2 / mm) & (q > 0)
cols = np.where(opn.any(0))[0]; i0, i1 = cols[0], cols[-1]
zc = lambda i: zs[np.where(opn[:, i])[0]].mean()
xm = xs[i0] - S['cx']; xl = xs[i1] - S['cx']
zm = np.mean([zc(i) for i in range(i0, i0 + 3)]) - S['cz']; zl = np.mean([zc(i) for i in range(i1 - 2, i1 + 1)]) - S['cz']
top = []; bot = []
for u in np.linspace(-1, 1, 21):
    i = int(round((xm + (u + 1) / 2 * (xl - xm) + S['cx'] - xs[0]) / h)); i = min(max(i, i0), i1)
    c = np.where(opn[:, i])[0]; line = zm + (zl - zm) * (u + 1) / 2
    top.append(max(0, zs[c[-1]] - S['cz'] - line)); bot.append(max(0, line - (zs[c[0]] - S['cz'])))
top[0] = top[-1] = bot[0] = bot[-1] = 0
# the outline itself, for the eye warp (apply-sculpt-study.py step 14): each lid from the inner corner to the outer,
# smoothed over 0.6 mm and laid as 25 points evenly along it
from scipy.ndimage import gaussian_filter1d
xo = xs[cols] - S['cx']; to = np.array([zs[np.where(opn[:, i])[0][-1]] for i in cols]) - S['cz']; bo = np.array([zs[np.where(opn[:, i])[0][0]] for i in cols]) - S['cz']
def resample(Q, n):
    sl = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]); t = np.linspace(0, sl[-1], n)
    return np.stack([np.interp(t, sl, Q[:, 0]), np.interp(t, sl, Q[:, 1])], 1)
ci = np.array([xo[0], 0.5 * (to[0] + bo[0])]); co = np.array([xo[-1], 0.5 * (to[-1] + bo[-1])])
def lid(v):
    Q = resample(np.concatenate([[ci], np.stack([xo, v], 1), [co]]), 400)
    Q[1:-1, 0] = gaussian_filter1d(Q[:, 0], 6)[1:-1]; Q[1:-1, 1] = gaussian_filter1d(Q[:, 1], 6)[1:-1]
    return resample(Q, 25)
up = lid(to); lo = lid(bo)
json.dump(dict(xm=round(xm, 5), xl=round(xl, 5), zm=round(zm, 5), zl=round(zl, 5), top=[round(v, 5) for v in top], bot=[round(v, 5) for v in bot], up=np.round(up, 5).tolist(), lo=np.round(lo, 5).tolist(),
               note="The Warden's own lid line on the sculpt, measured on the built head (eye_opening.py): where the globe shows in the front view. Model units (8.6 a head, 219 mm); xm, xl the inner and outer corner from the globe's centre, zm, zl their heights from it; top and bot the lids' heights over and under the corner line at 21 places from the inner corner to the outer. up, lo: the outline itself, each lid as 25 points evenly spaced along it from the inner corner to the outer, [x toward the temple, z up] from the globe's centre."), open(out, 'w'))
print('width %.1f mm, inner %.1f, outer %.1f mm from the globe centre, top %.2f, bottom %.2f mm' % ((xl - xm) * mm, xm * mm, xl * mm, max(top) * mm, max(bot) * mm))
