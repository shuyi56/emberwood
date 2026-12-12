"""The layer under the bangs, before and after a change: front, front34L and side views of the changed guides, John's
traced lines (smooth_sketch UNDER_TRACE_*, |x| x UNDER_X_SCALE) as a check, and the numbers: front swing per lock,
tightest bend (5 mm baseline), width by height against the lines, guide points inside the body, movement above z 120.
    python3 curl_layer.py BEFORE.npz AFTER.npz OUT.png OUT.json"""
import sys, json, pickle, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/home/user/emberwood/blender/hair/curtain'); sys.path.insert(0, '/home/user/emberwood/blender/hair/curtain/volume')
import guides as GD, smooth_sketch as SS
A = np.load(sys.argv[1], allow_pickle=True); B = np.load(sys.argv[2], allow_pickle=True)
GA, GB = A['guides'] * 1000, B['guides'] * 1000
def same(a, b):
    a, b = a[~np.isnan(a[:, 0])], b[~np.isnan(b[:, 0])]
    return len(a) == len(b) and np.allclose(a, b, atol=0.05)
diff = np.array([not same(a, b) for a, b in zip(GA, GB)])
clean = lambda g: g[~np.isnan(g[:, 0])]
tr = {'L': (np.array(SS.UNDER_TRACE_L, float), -1), 'RO': (np.array(SS.UNDER_TRACE_RO, float), 1), 'RI': (np.array(SS.UNDER_TRACE_RI, float), 1)}
def view(az):
    a = np.radians(az); c, s = np.cos(a), np.sin(a); return lambda X: X[:, 0] * c + X[:, 1] * s
def bend_min(g):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]; t = np.arange(0, s[-1], 5.0)
    if len(t) < 4: return np.inf
    p = np.array([np.interp(t, s, g[:, k]) for k in range(3)]).T; v = np.diff(p, axis=0); v /= np.linalg.norm(v, axis=1)[:, None] + 1e-12
    a = np.arccos(np.clip((v[:-1] * v[1:]).sum(1), -1, 1)); z = p[1:-1, 2]; a = a[z < 125]
    return 5.0 / max(a.max(), 1e-9) if len(a) else np.inf
def swing(g):
    m = (g[:, 2] < 60) & (g[:, 2] > -60)
    if m.sum() < 5: return np.nan
    p = np.polyfit(g[m, 2], g[m, 0], 1); return np.ptp(g[m, 0] - np.polyval(p, g[m, 2])) / 2
col = pickle.load(open(sorted(glob.glob('/mnt/project-files/hair-rebuild/curtain-bangs/cache/collider*'))[-1], 'rb'))
def inside(Gs):
    P = np.concatenate([clean(g) for g in Gs]) / (GD.M_PER_HH * 1000); sel = P[:, 2] * 219 < 60
    mv = np.linalg.norm(col.push(P[sel], 0.0) - P[sel], axis=1) * 219; return int((mv > 3.0).sum())
rep = {}
fig, ax = plt.subplots(1, 4, figsize=(28, 10.5))
HV = B['head_v'][::6] * 1000; BV = B['body_v'][::2] * 1000; BV = BV[BV[:, 2] > -200]
for a, (nm, G, az) in zip(ax, (('before: front', GA, 0), ('after: front', GB, 0), ('after: front34L', GB, 35), ('after: side L', GB, 90))):
    f = view(az)
    for X in (HV, BV): a.scatter(f(X), X[:, 2], s=0.1, c='0.85', zorder=0)
    for g in G[~diff][::7]:
        g = clean(g); a.plot(f(g), g[:, 2], c='0.78', lw=0.3, zorder=1)
    for g in G[diff]:
        g = clean(g); a.plot(f(g), g[:, 2], c='deepskyblue', lw=0.9, zorder=2)
    if az == 0:
        for k, (t, sx) in tr.items():
            a.plot(sx * t[:, 1] * SS.UNDER_X_SCALE, t[:, 0], 'r--', lw=1.6, zorder=3)
    a.set_title(nm + ('  (red: your lines, reference)' if az == 0 else ''), fontsize=13); a.set_aspect('equal'); a.set_xlim(-180, 180); a.set_ylim(-200, 270); a.grid(alpha=0.25)
for nm, G in (('before', GA), ('after', GB)):
    L = [clean(g) for g in G[diff]]
    sw = np.array([swing(g) for g in L]); bm = np.array([bend_min(g) for g in L])
    wid = {}
    for side, sx in (('L', -1), ('R', 1)):
        for z in (100, 60, 20, -20, -60, -90):
            xs = [abs(g[np.where(g[:, 2] < z)[0][0], 0]) for g in L if np.sign(g[0, 0]) == sx and (g[:, 2] < z).any()]
            if xs: wid['%s z%d' % (side, z)] = [round(float(v)) for v in np.percentile(xs, [10, 50, 90])]
    up = [np.abs(g[(g[:, 2] > 100) & (g[:, 2] < 150), 0]) for g in L]
    rep[nm] = dict(strands=len(L), front_swing_mm_p10_50_90=[round(float(v), 1) for v in np.nanpercentile(sw, [10, 50, 90])],
                   min_bend_radius_mm_p0_p10_p50=[round(float(v), 1) for v in np.percentile(bm[np.isfinite(bm)], [0, 10, 50])],
                   width_abs_x_p10_50_90=wid, inside_body_points=inside(L),
                   temple_inward_run_mm_z100_150_p50=round(float(np.median([np.ptp(u) for u in up if len(u)])), 1))
for k, (t, sx) in tr.items():
    rep['line_' + k] = {'z%d' % z: round(float(np.interp(z, t[::-1, 0], t[::-1, 1] * SS.UNDER_X_SCALE)), 0) for z in (100, 60, 20, -20, -60, -90) if t[-1, 0] <= z <= t[0, 0]}
plt.tight_layout(); plt.savefig(sys.argv[3], dpi=80)
json.dump(rep, open(sys.argv[4], 'w'), indent=1); print(json.dumps(rep, indent=1))
