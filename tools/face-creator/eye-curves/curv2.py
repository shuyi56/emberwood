# curv2.py OUT.png DUMP [DUMP2 ...]  : curvature of both corners, one row per dump, plus crease numbers
import json, sys, numpy as np
sys.path.insert(0, '.')
from cuts import load, raster
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = sys.argv[1]; files = sys.argv[2:]
def gf(A, sg):
    r = int(3 * sg) + 1; k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sg * sg)); k /= k.sum()
    A = np.apply_along_axis(lambda v: np.convolve(v, k, 'same'), 0, A); return np.apply_along_axis(lambda v: np.convolve(v, k, 'same'), 1, A)
fig, axs = plt.subplots(len(files), 2, figsize=(14, 7 * len(files)), squeeze=False)
for r, f in enumerate(files):
    d, V, T = load(f); S = d['S']; mm = S['mm']
    xs, zs, Y = raster(d, V, T, 0.006)
    Ym = np.where(np.isfinite(Y), (S['cy'] - Y) / mm, np.nan); h = 0.006 / mm
    Ys = gf(np.nan_to_num(Ym, nan=np.nanmin(Ym)), 1.2)
    gy, gx = np.gradient(Ys, h); gyy, _ = np.gradient(gy, h); _, gxx = np.gradient(gx, h); H = gxx + gyy
    X, Z = np.meshgrid((xs - S['cx']) / mm, (zs - S['cz']) / mm)
    R = np.array(d['rings']); nS = d['info']['nSkin']
    Xr = (R[:, :, 0] - S['cx']) / mm; Zr = (R[:, :, 2] - S['cz']) / mm
    # distance from the plate's outer ring (loop ring KP=9 -> index nS-1-9)
    kp = nS - 1 - 9; px, pz = Xr[kp], Zr[kp]
    from matplotlib.path import Path
    inside = Path(np.c_[px, pz]).contains_points(np.c_[X.ravel(), Z.ravel()]).reshape(X.shape)
    D = np.full(X.shape, 1e9)
    for i in range(0, len(px), 2): D = np.minimum(D, np.hypot(X - px[i], Z - pz[i]))
    xm, xl = px.min(), px.max(); zmed = pz[np.argmin(px)]; zlat = pz[np.argmax(px)]
    for c, (nm, x0, z0, sg) in enumerate([('inner', xm, zmed, -1), ('outer', xl, zlat, 1)]):
        ax = axs[r][c]; ax.set_xlim(x0 - 9, x0 + 9); ax.set_ylim(z0 - 9, z0 + 9); ax.set_aspect('equal')
        ax.pcolormesh(X, Z, np.where(np.isfinite(Ym), H, np.nan), cmap='RdBu_r', vmin=-1.0, vmax=1.0)
        for k in (9, 13, 21): ax.plot(Xr[nS - 1 - k], Zr[nS - 1 - k], 'k-', lw=0.4)
        m = (~inside) & (D > 0.8) & (D < 8) & (sg * (X - x0) > -4) & np.isfinite(Ym)
        hv = H[m]
        txt = '%s %s: hollow p99 %.2f max %.2f | ridge p1 %.2f min %.2f | rms %.3f' % (f.split('/')[-1], nm, np.percentile(hv, 99), hv.max(), np.percentile(hv, 1), hv.min(), np.sqrt((hv ** 2).mean()))
        ax.set_title(txt, fontsize=9); print(txt)
plt.tight_layout(); plt.savefig(out, dpi=70)
