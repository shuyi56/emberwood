"""The brow's field (John 2026-12-12: "Use that as the boundary of the field and solve for a field with the proper
thickness below"). Top boundary: the solved line (brow_line.py). Ends: the head on the nostril-wing vertical, the tail on
the nostril-wing to outer-corner diagonal. Thickness below the line, measured from John's photo with the iris as the
ruler (iris radius 34 px = 5.85 mm): head 6.5 mm, quarter 6.0, peak 5.7, three-quarters 5.2, tail 3.4, closing to a
rounded point. Source check: the widest brow is 13 mm in women (PMC5561712), so the photo's brow is a slim one.
Hair direction (PMC5561712, eyebrow transplantation): the head's 5-7 mm point straight up; the body's medial part up and
toward the temple; from the medial limbus a herringbone, the upper rows pointing down and out, the lower rows up and out,
meeting in a ridge; the tail points out with little crossing. Angles not given there; EXPERIMENTAL: body 45 deg, herringbone
upper -25 deg and lower +25 deg, tail 0 deg, against the line's direction toward the temple. The field between is the
harmonic (Laplace) solution of the direction's components on the brow's own grid, with those values held on its edges."""
import json, numpy as np, math
from scipy.spatial import cKDTree
MM = 0.0392694
V = np.array(json.load(open('/tmp/wf/brow/v2.json'))['V']); P = V[:, :3] / MM; N = V[:, 3:]; tree = cKDTree(P)
def project(p, k=12):
    d, i = tree.query(p, k); w = np.exp(-(d / 1.0) ** 2) + 1e-9; v = (P[i] * w[:, None]).sum(0) / w.sum(); n = (N[i] * w[:, None]).sum(0); n /= np.linalg.norm(n)
    return p - ((p - v) @ n) * n, n
L = json.load(open('line.json')); T = np.array(L['line_skin']) / MM
e = np.load('aux.npy')[:3]; R = 5.85
S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(T, axis=0), axis=1))]; Ltot = S[-1]; f = S / Ltot
# thickness profile (photo), and the rounded ends
fk = np.array([0.0, 0.03, 0.25, 0.55, 0.75, 0.94, 1.0]); hk = np.array([4.5, 6.5, 6.0, 5.7, 5.2, 3.4, 0.8])
_Hst = np.array(L['stations']['head']) / MM; s_ext = S[np.argmin(np.linalg.norm(T - _Hst, axis=1))]
# v57: the inner extension down beside the nose (John's drawn line) grows from a 1 mm point to the old head's 6.5 mm;
# the measured profile runs over the rest of the brow as before. EXPERIMENTAL: 1 mm point, smoothstep growth.
_fr = np.clip((S - s_ext) / max(Ltot - s_ext, 1e-6), 0, 1)
_g = np.clip(S / max(s_ext, 1e-6), 0, 1); _g = _g * _g * (3 - 2 * _g)
# v60 (John: "fix the triangular look"): the head is the brow's broadest part and the taper starts at the arch
# (PMC7982014 Table 1: head "the broadest, most medial part"; arch "where the brow starts to taper toward the tail").
# The extension grew from a 1 mm point, so the brow ran to a spike at the inner end: it now holds the head's full
# 6.5 mm and ends in a round cap (a half circle of the head's half width).
CAP = 6.5 / 2; _c = np.clip(S / CAP, 0, 1)
h = np.where(S < s_ext, 6.5 * np.sqrt(np.clip(1 - (1 - _c) ** 2, 0, 1)), np.interp(_fr, fk, hk))
# frames along the top line: t toward the tail, d down the skin square to t
tg = np.gradient(T, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]
def down_dir(p, t):
    n = project(p)[1]; d = np.cross(n, t); d /= np.linalg.norm(d)
    return d if d[1] < 0 else -d
NV = 9
G = np.zeros((len(T), NV, 3)); FR = np.zeros((len(T), NV, 2, 3))      # (grid points; frames: along, up)
for i, p in enumerate(T):
    q = p.copy(); t = tg[i]; steps = 30
    for j in range(NV):
        G[i, j] = q; n = project(q)[1]; tt = t - (t @ n) * n; tt /= np.linalg.norm(tt); dd = down_dir(q, tt)
        FR[i, j, 0] = tt; FR[i, j, 1] = -dd
        if j < NV - 1:
            for _ in range(steps): q = project(q + dd * h[i] / (NV - 1) / steps)[0]
# the medial limbus along the brow (this eye's medial side is +x)
fL = f[np.argmin(np.abs(T[:, 0] - (e[0] + R)))]
def edge_angle(fi, top):      # degrees against the along direction, + = up
    if fi < 0.12: return 90.0
    if fi < fL: w = (fi - 0.12) / max(fL - 0.12, 1e-6); return 90 + (45 - 90) * w if True else 0
    if fi > 0.8: w = min(1, (fi - 0.8) / 0.15); return (-25.0 if top else 25.0) * (1 - w)
    return -25.0 if top else 25.0
A = np.zeros((len(T), NV, 2)); fixed = np.zeros((len(T), NV), bool)
for i in range(len(T)):
    for j in (0, NV - 1):
        a = math.radians(edge_angle(f[i], j == 0)); A[i, j] = [math.cos(a), math.sin(a)]; fixed[i, j] = True
for j in range(NV):
    for i in (0, len(T) - 1):
        a = math.radians(90.0 if i == 0 else 0.0); A[i, j] = [math.cos(a), math.sin(a)]; fixed[i, j] = True
# the head's first 12 % held vertical through its whole height (PMC5561712: the head points straight up)
for i in range(len(T)):
    if f[i] < 0.12: A[i, :] = [0, 1]; fixed[i, :] = True
# Laplace (Jacobi) on the brow's grid, spacings weighted by their true lengths along and across
ds = np.gradient(S)[:, None] * np.ones((1, NV)); dv = (h / (NV - 1))[:, None] * np.ones((1, NV))
wa, wc = 1 / ds ** 2, 1 / dv ** 2
for it in range(4000):
    An = A.copy()
    An[1:-1, 1:-1] = (wa[1:-1, 1:-1, None] * (A[2:, 1:-1] + A[:-2, 1:-1]) + wc[1:-1, 1:-1, None] * (A[1:-1, 2:] + A[1:-1, :-2])) / (2 * (wa[1:-1, 1:-1] + wc[1:-1, 1:-1]))[:, :, None]
    A = np.where(fixed[:, :, None], A, An)
A /= np.linalg.norm(A, axis=2)[:, :, None]
ang = np.degrees(np.arctan2(A[:, :, 1], A[:, :, 0]))
D3 = A[:, :, 0:1] * FR[:, :, 0] + A[:, :, 1:2] * FR[:, :, 1]
print('length %.1f mm; medial limbus at f %.2f' % (Ltot, fL))
for fi in (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95):
    i = np.argmin(np.abs(f - fi)); print('  f %.2f  thickness %.1f mm  angle top..bottom %s' % (f[i], h[i], ' '.join('%+4.0f' % a for a in ang[i])))
# output: outline and short field strokes (2.4 mm), lifted 0.4 mm
out = dict(top=[], bottom=[], strokes=[])
lift = lambda p: (p + 0.4 * project(p)[1]) * MM
out['top'] = [lift(p).tolist() for p in G[:, 0]]; out['bottom'] = [lift(p).tolist() for p in G[:, -1]]
out['head'] = [lift(p).tolist() for p in G[0]]; out['tail'] = [lift(p).tolist() for p in G[-1]]
for i in range(1, len(T) - 1, 2):
    for j in range(1, NV - 1, 2):
        p0 = G[i, j]; d = D3[i, j]; pts = [p0]
        for k in range(4): pts.append(project(pts[-1] + d * 0.6)[0])
        out['strokes'].append(dict(p=[lift(q).tolist() for q in pts], a=float(ang[i, j])))
json.dump(out, open('field.json', 'w'))
np.save('field_grid.npy', G); np.save('field_dir.npy', D3)
