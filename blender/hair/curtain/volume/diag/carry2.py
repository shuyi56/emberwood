import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
d = np.load('/tmp/w/v26f.npz', allow_pickle=True); G = d['guides'] * 1000; n = len(G) // 3; lay = d['depth_layer']; R = d['roots'] * 1000
S = np.load('/tmp/w/v26_strands.npz')['strands'].astype(float) * 1000
def clean(g): return g[~np.isnan(g[:, 0])]
def arc(g): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
def turn(g, step=10.0):
    s = arc(g); t = np.arange(0, s[-1], step)
    if len(t) < 3: return 0.0
    p = np.array([np.interp(t, s, g[:, k]) for k in range(3)]).T; v = np.diff(p, axis=0); v /= np.linalg.norm(v, axis=1)[:, None] + 1e-12
    return float(np.degrees(np.arccos(np.clip((v[:-1] * v[1:]).sum(1), -1, 1))).sum())
def at_z(g, z):
    k = np.where((g[:-1, 2] >= z) & (g[1:, 2] < z))[0]
    if not len(k): return None
    i = k[0]; t = (g[i, 2] - z) / (g[i, 2] - g[i + 1, 2]); return g[i] + t * (g[i + 1] - g[i])
GL = [clean(g) for g in G[:n]]; t0 = cKDTree(R[:n])
rows = []
for s in S:
    s = clean(s)
    if len(s) < 5: continue
    r = s[0]
    if not (-67 < r[1] < 33) or abs(r[0]) < 15: continue          # the forward-curve roots
    dd, ii = t0.query(r, 4); g = GL[ii[0]]
    a, b = at_z(s, -60), at_z(g, -60)
    # blend of the four nearest guides at that height (what an inverse-distance interpolation would give)
    bb = [at_z(GL[j], -60) for j in ii]; w = 1 / np.maximum(dd, 1e-3)
    if a is None or b is None or any(x is None for x in bb): continue
    bl = (np.array(bb) * w[:, None]).sum(0) / w.sum()
    spread = max(np.linalg.norm(x - bl) for x in bb)
    rows.append((r[1], a[1] - r[1], b[1] - r[1], bl[1] - r[1], turn(s), turn(g), arc(s)[-1], arc(g)[-1], np.linalg.norm(a[:2] - bl[:2]), spread, abs(a[0]) - abs(bl[0])))
T = np.array(rows); print('hairs compared', len(T))
out = {}
out['forward_travel_mm_hair_p50'] = float(np.median(T[:, 1])); out['forward_travel_mm_nearest_guide_p50'] = float(np.median(T[:, 2])); out['forward_travel_mm_4guide_blend_p50'] = float(np.median(T[:, 3]))
out['total_turn_deg_hair_p50'] = float(np.median(T[:, 4])); out['total_turn_deg_guide_p50'] = float(np.median(T[:, 5]))
out['length_hair_p50'] = float(np.median(T[:, 6])); out['length_guide_p50'] = float(np.median(T[:, 7]))
out['hair_vs_blend_xy_mm_p50_p90'] = [float(np.percentile(T[:, 8], q)) for q in (50, 90)]
out['guide_spread_about_blend_mm_p50_p90'] = [float(np.percentile(T[:, 9], q)) for q in (50, 90)]
out['hair_minus_blend_abs_x_mm_p50'] = float(np.median(T[:, 10]))
for lo, hi in ((-67, -30), (-30, 0), (0, 33)):
    m = (T[:, 0] >= lo) & (T[:, 0] < hi)
    out['roots_y_%d_%d' % (lo, hi)] = dict(n=int(m.sum()), hair_fwd=float(np.median(T[m, 1])), guide_fwd=float(np.median(T[m, 2])), blend_fwd=float(np.median(T[m, 3])), hair_turn=float(np.median(T[m, 4])), guide_turn=float(np.median(T[m, 5])))
print(json.dumps(out, indent=1)); json.dump(out, open('/tmp/w/diag26/carry.json', 'w'), indent=1)
# picture: side view, her left: guides (layer 0) against rendered strands, forward-curve roots only
fig, ax = plt.subplots(1, 3, figsize=(20, 9))
for a, (ttl, src) in zip(ax, (('guides (outer layer)', [g for g, r in zip(GL, R[:n]) if r[0] > 15 and -67 < r[1] < 33]), ('rendered hairs (1 in 25)', [clean(s) for s in S if s[0, 0] > 15 and -67 < s[0, 1] < 33]), ('overlay', None))):
    if src is None:
        for g in [g for g, r in zip(GL, R[:n]) if r[0] > 15 and -67 < r[1] < 33][::3]: a.plot(g[:, 1], g[:, 2], lw=0.4, c='tab:red')
        for s in [clean(s) for s in S if s[0, 0] > 15 and -67 < s[0, 1] < 33][::3]: a.plot(s[:, 1], s[:, 2], lw=0.3, c='tab:blue')
    else:
        for g in src: a.plot(g[:, 1], g[:, 2], lw=0.3, c=plt.cm.turbo(np.clip((g[0, 1] + 67) / 100, 0, 1)))
    a.set_aspect('equal'); a.set_title(ttl + ', side view, her left, forward-curve roots'); a.set_xlim(-130, 140); a.set_ylim(-240, 270)
plt.tight_layout(); plt.savefig('/tmp/w/diag26/carry.png', dpi=75)
