# Fair the face's front outline (John 2026-12-10, drawing both sides from the temple to the chin: "figure out how to get
# smooth curve for the outside edge lines ... read sculpting guide"). Measured from the front (the widest point each
# side, per 0.5 mm of height), the outline's slope wavered between 0.0 and 0.3 from the eye down to the jaw corner and
# its curvature changed sign six times between the jaw corner and the temple: a temple notch at the eye's level, a bump
# and a notch at 18 and 22 mm under it, a flat at the cheek. Anatomy for Sculptors ('Forming the head: simple to
# complex'): "blend planar breaks into more organic curves: temples, neck, jawline". The target is a cubic smoothing
# spline of the measured half-width over height (scipy make_smoothing_spline, LAM; the ends below the jaw's edge and over
# the cranium pinned), which keeps two changes of curvature (the cranium's turn and the jaw's) and moves the outline at
# most 0.7 mm. Only the sides move: a point at height y shifts across by the outline's change there, times a weight that
# rises from 0.75 to 1 of the half-width and falls off 25 mm in depth from the outline's own depth.
#   python3 ref_outline_fair.py IN.npz OUT.npz [SHEET.png]      (a composed head V, F, o)
import numpy as np, sys, json
from scipy.interpolate import make_smoothing_spline
P = dict(LAM=3000.0, Y=(-87, 35), PIN=(-80, 28), PIN_W=50.0, IN=(0.75, 1.0), ZFALL=25.0, BIN=0.5)      # (mm; LAM and the weights' reach EXPERIMENTAL, chosen for two inflections)
def outline(V, F, o):
    a = V[F]; ts = np.linspace(0, 1, 6)
    Q = np.vstack([a[:, i] + (a[:, j] - a[:, i]) * t for i, j in ((0, 1), (1, 2), (2, 0)) for t in ts])
    x = np.abs(Q[:, 0] - o[0] + 29.7); y = Q[:, 1] - o[1]; z = Q[:, 2] - o[2]
    ys = np.arange(-130, 60, P['BIN']); b = np.round((y - ys[0]) / P['BIN']).astype(int); ok = (b >= 0) & (b < len(ys))
    w = np.full(len(ys), -1e9); np.maximum.at(w, b[ok], x[ok])
    zs = np.full(len(ys), np.nan); k = np.nonzero(ok)[0]; best = w[b[k]] == x[k]; zs[b[k][best]] = z[k][best]
    g = w > 0; return ys[g], w[g], zs[g]
def sm(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
if __name__ == '__main__':
    d = dict(np.load(sys.argv[1])); V = d['V'].astype(float); F = d['F']; o = d['o'].astype(float)
    y, w, zs = outline(V, F, o); s = (y > P['Y'][0]) & (y < P['Y'][1]); yy, ww, zz = y[s], w[s], zs[s]
    wt = np.ones_like(yy); wt[(yy < P['PIN'][0]) | (yy > P['PIN'][1])] = P['PIN_W']
    sp = make_smoothing_spline(yy, ww, w=wt, lam=P['LAM']); dl = sp(yy) - ww
    dl *= sm(P['Y'][0], P['Y'][0] + 4, yy) * (1 - sm(P['Y'][1] - 4, P['Y'][1], yy))      # (none at the range's ends)
    X = V[:, 0] - o[0] + 29.7; Yv = V[:, 1] - o[1]; Zv = V[:, 2] - o[2]
    from scipy.ndimage import gaussian_filter1d      # (the weights' outline and depth smoothed over 3 mm of height: the widest point jumps between surfaces at a notch, and a weight that jumps with it printed a line)
    wws = gaussian_filter1d(ww, 3 / P['BIN'], mode='nearest'); zzs = gaussian_filter1d(zz, 3 / P['BIN'], mode='nearest')
    Dv = np.interp(Yv, yy, dl, left=0, right=0); Wv = np.interp(Yv, yy, wws, left=1e9, right=1e9); Zs = np.interp(Yv, yy, zzs)
    t = sm(*P['IN'], np.abs(X) / Wv) * np.exp(-((Zv - Zs) / P['ZFALL']) ** 2)
    V2 = V.copy(); V2[:, 0] += np.sign(X) * Dv * t
    d['V'] = V2; np.savez_compressed(sys.argv[2], **d)
    y2, w2, _ = outline(V2, F, o); s2 = (y2 > -80) & (y2 < 15)
    def flips(yv, wv):
        k = make_smoothing_spline(yv, wv, lam=10).derivative(2)(yv); return int(np.sum(np.diff(np.sign(k)) != 0))
    print(json.dumps(dict(moved_max=float(np.abs(V2 - V).max()), outline_change=[float(dl.min()), float(dl.max())],
                          curvature_sign_changes_before=flips(y[(y > -80) & (y < 15)], w[(y > -80) & (y < 15)]), after=flips(y2[s2], w2[s2]))))
    if len(sys.argv) > 3:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        from scipy.ndimage import gaussian_filter1d
        fig, ax = plt.subplots(1, 3, figsize=(15, 7))
        for (yv, wv, st, lb) in ((y, w, 'r--', 'before'), (y2, w2, 'k-', 'after')):
            m = (yv > -95) & (yv < 40); g = np.gradient(wv[m], yv[m])
            ax[0].plot(wv[m], yv[m], st, lw=0.9, label=lb); ax[1].plot(g, yv[m], st, lw=0.9); ax[2].plot(gaussian_filter1d(np.gradient(g, yv[m]), 2), yv[m], st, lw=0.9)
        ax[0].set_aspect('equal'); ax[0].legend(); ax[0].set_title('front half-width, mm (height from the eye)'); ax[1].set_title('slope'); ax[2].set_title('curvature'); ax[2].set_xlim(-0.15, 0.15)
        for a in ax: a.grid(alpha=0.3)
        plt.savefig(sys.argv[3], dpi=100)
