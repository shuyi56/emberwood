import numpy as np, sys
d = np.load(sys.argv[1], allow_pickle=True); G = d['guides'] * 1000; n = len(G) // 3; R = d['roots'] * 1000
def clean(g): return g[~np.isnan(g[:, 0])]
def turn_by_z(g, bins):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]; t = np.arange(0, s[-1], 5.0)
    if len(t) < 4: return None
    p = np.array([np.interp(t, s, g[:, k]) for k in range(3)]).T; v = np.diff(p, axis=0); v /= np.linalg.norm(v, axis=1)[:, None] + 1e-12
    a = np.degrees(np.arccos(np.clip((v[:-1] * v[1:]).sum(1), -1, 1))); z = p[1:-1, 2]
    return np.array([a[(z < hi) & (z >= lo)].sum() for lo, hi in bins]), a.max()
bins = [(60, 130), (0, 60), (-60, 0), (-100, -60), (-130, -100), (-160, -130), (-230, -160)]
over = sum(1 for g in G[:n] if len(clean(g)) and np.abs(clean(g)[:, 0]).max() > 150)
print('outer guides reaching |x| > 150 mm (over the arm):', over)
for lo, hi in ((-67, -30), (-30, 0), (0, 33)):
    m = (np.abs(R[:n, 0]) > 15) & (R[:n, 1] >= lo) & (R[:n, 1] < hi)
    T = [turn_by_z(clean(g), bins) for g, k in zip(G[:n], m) if k]; T = [t for t in T if t is not None]
    A = np.array([t[0] for t in T]); mx = np.array([t[1] for t in T]); ends = np.array([clean(g)[-1] for g, k in zip(G[:n], m) if k])
    print('roots y %d..%d n %d' % (lo, hi, len(A)), {'%d..%d' % b: round(float(np.median(A[:, i])), 1) for i, b in enumerate(bins)}, '| sharpest 5 mm step p90 %.1f deg | tip |x| p10/p50/p90' % np.percentile(mx, 90), np.percentile(np.abs(ends[:, 0]), [10, 50, 90]).round(0), 'tip z p50 %.0f' % np.median(ends[:, 2]))
