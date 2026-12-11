import numpy as np, json
d = np.load('/tmp/w/v26f.npz', allow_pickle=True); G = d['guides'] * 1000; n = len(G) // 3; R = d['roots'] * 1000
S = np.load('/tmp/w/v26_strands.npz')['strands'].astype(float) * 1000
def clean(g): return g[~np.isnan(g[:, 0])]
def turn_by_z(g, bins):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]; t = np.arange(0, s[-1], 5.0)
    if len(t) < 4: return None
    p = np.array([np.interp(t, s, g[:, k]) for k in range(3)]).T; v = np.diff(p, axis=0); v /= np.linalg.norm(v, axis=1)[:, None] + 1e-12
    a = np.degrees(np.arccos(np.clip((v[:-1] * v[1:]).sum(1), -1, 1))); z = p[1:-1, 2]
    # only the free part (below the head's widest side, z < 130)
    return np.array([a[(z < hi) & (z >= lo)].sum() for lo, hi in bins])
bins = [(60, 130), (0, 60), (-60, 0), (-100, -60), (-130, -100), (-160, -130), (-230, -160)]
out = {}
for nm, src, roots in (('guides', [clean(g) for g in G[:n]], R[:n]), ('hairs', [clean(s) for s in S], np.array([clean(s)[0] for s in S]))):
    for lo, hi in ((-67, -30), (-30, 0), (0, 33)):
        m = (roots[:, 0] > 15) & (roots[:, 1] >= lo) & (roots[:, 1] < hi)
        T = [turn_by_z(g, bins) for g, k in zip(src, m) if k]; T = np.array([t for t in T if t is not None])
        # where the strand ends
        ends = np.array([g[-1, 2] for g, k in zip(src, m) if k])
        out['%s_roots_y_%d_%d' % (nm, lo, hi)] = dict(n=len(T), turn_deg_by_z={'%d..%d' % b: round(float(np.median(T[:, i])), 1) for i, b in enumerate(bins)}, tip_z_p10_p50_p90=[round(float(np.percentile(ends, q)), 0) for q in (10, 50, 90)])
print(json.dumps(out, indent=1)); json.dump(out, open('/tmp/w/diag26/curv.json', 'w'), indent=1)
