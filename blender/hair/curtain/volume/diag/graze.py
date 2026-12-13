import numpy as np, sys, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/home/user/emberwood/blender/hair/curtain'); import guides as GD, pickle, glob
col = pickle.load(open(sorted(glob.glob('/mnt/project-files/hair-rebuild/curtain-bangs/cache/collider*'))[-1], 'rb'))
d = np.load(sys.argv[1], allow_pickle=True); G = d['guides'] * 1000; n = len(G) // 3; R = d['roots'] * 1000; B = d['body_v'] * 1000
def clean(g): return g[~np.isnan(g[:, 0])]
def clear(P):        # mm from the head/body surface, outward (positive = outside): push to a big clearance and back
    Q = col.push(P / 219.0, 0.0) * 219.0; inside = np.linalg.norm(Q - P, axis=1)
    Q2 = col.push(P / 219.0, 60 / 219.0) * 219.0; out = 60 - np.linalg.norm(Q2 - P, axis=1)
    return np.where(inside > 0.01, -inside, out)
sel = [i for i in range(n) if R[i, 0] > 15 and -67 <= R[i, 1] < 33 and clean(G[i])[-1, 2] < -100]
rows = []
for i in sel:
    g = clean(G[i]); c = clear(g)
    low = g[:, 2] < -40                                      # from the shoulder line down
    if not low.any(): continue
    k = np.where(low)[0]; cm = c[k]
    # contact: within 4 mm of the body; the gap where it bridges over
    t = k[np.argmin(cm)]
    # direction below the contact, front view lean (deg, + = in toward the midline)
    seg = g[min(t + 30, len(g) - 1)] - g[t]
    lean_in = np.degrees(np.arctan2(-np.sign(g[t, 0]) * seg[0], -seg[2])) if seg[2] < 0 else np.nan
    rows.append((R[i, 1], float(cm.min()), float(np.median(cm)), float((cm < 4).mean()), lean_in, g[t, 0], g[t, 2]))
A = np.array(rows)
out = dict(n=len(A), min_gap_to_body_mm_p10_p50_p90=np.percentile(A[:, 1], [10, 50, 90]).round(1).tolist(),
           median_gap_below_shoulder_mm_p50=float(np.median(A[:, 2])), share_of_points_touching_p50=float(np.median(A[:, 3])),
           lean_in_below_contact_deg_p10_p50_p90=np.nanpercentile(A[:, 4], [10, 50, 90]).round(0).tolist())
print(json.dumps(out)); json.dump(out, open(sys.argv[2] + '.json', 'w'))
# section: a vertical cut through the shoulder at x = 95 (her left), y-z plane, hair points within 4 mm
fig, ax = plt.subplots(1, 2, figsize=(15, 8))
for a, xc in zip(ax, (80, 105)):
    m = np.abs(B[:, 0] - xc) < 3; a.scatter(B[m, 1], B[m, 2], s=1, c='0.6')
    for i in sel:
        g = clean(G[i]); mm = np.abs(g[:, 0] - xc) < 4
        if mm.any(): a.plot(g[mm, 1], g[mm, 2], '.', ms=1.5, c=plt.cm.turbo(np.clip((R[i, 1] + 67) / 100, 0, 1)))
    a.set_aspect('equal'); a.set_xlim(-140, 120); a.set_ylim(-240, 40); a.set_title('cut at x = %d mm (her left): body grey, forward-set guide points by root' % xc, fontsize=10)
plt.tight_layout(); plt.savefig(sys.argv[2] + '.png', dpi=80)
