import numpy as np, json
P = np.load('/tmp/w/v25_pts.npy').astype(float) * 1000
d = np.load('/tmp/w/v24f.npz', allow_pickle=True)
H = d['head_v'] * 1000; B = d['body_v'] * 1000
G = d['guides'] * 1000; L0 = d['depth_layer'] == 0
Gp = np.concatenate([g[~np.isnan(g[:, 0])] for g in G[L0]])
rows = []
for z in range(200, -230, -10):
    def mx(X, w=2.0):
        m = (np.abs(X[:, 2] - z) < w) & (np.abs(X[:, 0]) < 30)
        return float(np.percentile(X[m, 1], 99.5)) if m.sum() > 20 else None
    rows.append((z, mx(P), mx(Gp), mx(H, 1.0), mx(B, 3.0)))
prev = None; out = []
for z, p, g, h, b in rows:
    ang = None
    if prev is not None and p is not None and prev[1] is not None:
        ang = round(float(np.degrees(np.arctan2(p - prev[1], 10))), 1)   # + = going back as it goes down
    out.append(dict(z=z, hair_back_y=None if p is None else round(p, 1), guide_back_y=None if g is None else round(g, 1),
                    skull_back_y=None if h is None else round(h, 1), body_back_y=None if b is None else round(b, 1), slope_deg=ang))
    prev = (z, p)
for r in out: print(r)
json.dump(out, open('/tmp/w/diag26/back.json', 'w'), indent=1)
