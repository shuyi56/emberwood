"""Where neighbouring guides of a side cross (twist), seen from the front and the 3/4 views, and in 3D (their order
along the part flips). python3 crossings.py GUIDES.npz [OUT.json]"""
import json, sys, numpy as np
G = np.load(sys.argv[1]); A = G['guides'] / 0.219; sd = G['side']
def seg_x(P, Q):
    hits = []
    for i in range(len(P) - 1):
        p, r = P[i], P[i + 1] - P[i]
        q = Q[:-1]; s = Q[1:] - Q[:-1]
        den = r[0] * s[:, 1] - r[1] * s[:, 0]
        ok = np.abs(den) > 1e-12
        t = np.where(ok, ((q[:, 0] - p[0]) * s[:, 1] - (q[:, 1] - p[1]) * s[:, 0]) / np.where(ok, den, 1), -1)
        u = np.where(ok, ((q[:, 0] - p[0]) * r[1] - (q[:, 1] - p[1]) * r[0]) / np.where(ok, den, 1), -1)
        j = np.where(ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1))[0]
        hits += [(i, int(jj)) for jj in j]
    return hits
out = {}
HC = np.array([0, 0, 0.62])
def sph(C):
    D = C - HC; return np.c_[np.degrees(np.arctan2(D[:, 0], -D[:, 1])), np.degrees(np.arctan2(D[:, 2], np.hypot(D[:, 0], D[:, 1])))]
res = []
for g in range(len(A) - 1):
    if sd[g] != sd[g + 1]: continue
    P = sph(A[g][~np.isnan(A[g][:, 0])]); Q = sph(A[g + 1][~np.isnan(A[g + 1][:, 0])])
    h = [x for x in seg_x(P, Q) if x[0] > 3 and x[1] > 3]
    if h: res.append(dict(pair=[g % 7, g % 7 + 1], side=int(sd[g]), n=len(h), at_mm=[round(x[0] * 2.0) for x in h[:6]]))
out['on_the_head'] = res
for view, yaw in (('front', 0), ('34L', -45), ('34R', 45)):
    a = np.radians(yaw); Rm = np.array([[np.cos(a), np.sin(a), 0], [0, 0, 1]])
    res = []
    for g in range(len(A) - 1):
        if sd[g] != sd[g + 1]: continue
        P = A[g][~np.isnan(A[g][:, 0])] @ Rm.T; Q = A[g + 1][~np.isnan(A[g + 1][:, 0])] @ Rm.T
        h = [x for x in seg_x(P, Q) if x[0] > 3 and x[1] > 3]
        if h: res.append(dict(pair=[g % 7, g % 7 + 1], side=int(sd[g]), n=len(h), at_mm=[round(x[0] * 2.0) for x in h[:6]]))
    out[view] = res
print(json.dumps(out, indent=0))
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], 'w'), indent=1)
