# The Reference eye's visible opening as a lid table for the creator (apply-reference-opening.py): heights of the upper and
# lower lid over the corner line, per half-width, 401 samples from the inner corner (u -1) to the outer (u 1).
#   python3 reference_opening_table.py REFERENCE_EYE_JOINED.npz OUT.json
import numpy as np, sys, json
from scipy import ndimage
from skimage import measure
REF, OUT = sys.argv[1:3]; RS = 0.05; LIM = 20; N = 401; SMOOTH = 4.0
R = np.load(REF); V = (R['skinV'].astype(float) - R['centre']); F = R['skinF']
n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
if np.median(n[:, 2]) < 0: n = -n
W = int(2 * LIM / RS); cov = np.zeros((W, W), bool); T = V[F[n[:, 2] > 0.35]]
for i in range(13):
    for j in range(13 - i):
        u, v = i / 12, j / 12; p = T[:, 0] * (1 - u - v) + T[:, 1] * u + T[:, 2] * v
        ix = np.floor((p[:, 0] + LIM) / RS).astype(int); iy = np.floor((p[:, 1] + LIM) / RS).astype(int); m = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < W); cov[iy[m], ix[m]] = True
cov = ndimage.binary_closing(cov, iterations=3); lab, _ = ndimage.label(~cov); hole = lab == lab[W // 2, W // 2]
cc = max(measure.find_contours(hole.astype(float), 0.5), key=len); L = np.c_[-LIM + (cc[:, 1] + .5) * RS, -LIM + (cc[:, 0] + .5) * RS]
im, il = L[:, 0].argmin(), L[:, 0].argmax(); med, lat = L[im], L[il]; a = (lat[0] - med[0]) / 2; sl = (lat[1] - med[1]) / (lat[0] - med[0])
x = np.linspace(med[0], lat[0], N); line = med[1] + sl * (x - med[0])
up = np.full(N, -1e9); lo = np.full(N, 1e9); k = np.clip(np.round((L[:, 0] - med[0]) / (lat[0] - med[0]) * (N - 1)).astype(int), 0, N - 1)
np.maximum.at(up, k, L[:, 1]); np.minimum.at(lo, k, L[:, 1])
def fill(y):
    ok = np.abs(y) < 1e8; return np.interp(np.arange(N), np.nonzero(ok)[0], y[ok])
top = np.maximum(fill(up) - line, 0) / a; bot = np.maximum(line - fill(lo), 0) / a; top[[0, -1]] = 0; bot[[0, -1]] = 0
def sm(t):      # (the 0.05 mm raster's steps smoothed over SMOOTH samples, about 0.25 mm; the ends held at 0 so each corner keeps its angle)
    e = np.r_[-t[SMOOTH_N:0:-1], t, -t[-2:-SMOOTH_N - 2:-1]]; g = ndimage.gaussian_filter1d(e, SMOOTH)[SMOOTH_N:SMOOTH_N + N]; g[[0, -1]] = 0; return np.maximum(g, 0)
SMOOTH_N = 40; top, bot = sm(top), sm(bot)
json.dump(dict(top=top.tolist(), bot=bot.tolist(), half_width_mm=float(a), slope=float(sl), lift_per_half_width=float(-(med[1] + sl * (0 - med[0])) / a), ball_r=float(R['radius'])), open(OUT, 'w'))
print(json.dumps(dict(half_width_mm=round(float(a), 2), slope=round(float(sl), 3), lift_per_half_width=round(float(-(med[1] + sl * (0 - med[0])) / a), 3), top_max=round(float(top.max()), 3), bot_max=round(float(bot.max()), 3))))
