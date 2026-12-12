"""Brow hairs grown along the v49 field (render of the guides). EXPERIMENTAL counts and lengths: 450 hairs per brow
(about 190/cm2 over the 2.4 cm2 brow), visible length 5 mm at the head, 8 mm in the body, 6.5 mm at the tail, roots
denser low in the brow; exit flat (PMC5561712: 'as flat as possible'), lifted 0.06-0.3 mm off the skin."""
import json, numpy as np, math
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__),'brow_field_red.py')).read().split("for s0 in np.arange(2.0")[0])
from scipy.spatial import cKDTree as _KD
_SV = np.array([(a_, b_) for a_ in np.linspace(0, Ltot, 240) for b_ in np.linspace(0, 1, 25)])
_XYZ = np.array([to3d(a_, b_) for a_, b_ in _SV]); _kd = _KD(_XYZ)
def field_dir(p):
    s, v = _SV[_kd.query(p)[1]]; v = float(np.clip(v, 0.04, 0.96)); s = float(np.clip(s, 0.3, Ltot - 0.3))
    es = to3d(s + 0.2, v) - to3d(s - 0.2, v); es /= np.linalg.norm(es)
    ev = to3d(s, v + 0.04) - to3d(s, v - 0.04); ev -= (ev @ es) * es; ev /= np.linalg.norm(ev)
    nn = project(p)[1]; up = np.cross(nn, np.array([1.0, 0, 0])); up = up if up[1] > 0 else -up; up /= np.linalg.norm(up)
    a = math.radians(body_angle(s - s_ext + 6.0)); dl = math.cos(a) * es - math.sin(a) * ev
    # v58: on the inner extension the hairs lie along it, rising into the brow (no switch to 'straight up' mid-way, which
    # made the crease); straight up only over the 5 mm past the old head, then the body's up-and-out as before.
    wa = 1 - ss(s_ext - 3.0, s_ext + 1.0, s); wu = (1 - wa) * (1 - ss(s_ext + 5.0, s_ext + 10.0, s))
    d = wa * es + wu * up + (1 - wa - wu) * dl
    # v50 edge pull (John: 'close end should feel more attraction to its sides'): near the top and bottom edges the hair turns
    # to run along that edge, strongest at the head and easing out by the peak. EXPERIMENTAL: pull band 30 % of the height.
    vr = _SV[_kd.query(p)[1]][1]; de = min(vr, 1 - vr); g = (1 - ss(0.0, 0.30, de)) * (0.85 - 0.45 * ss(6.0, 20.0, s))
    edge = es if vr < 0.5 else es; d = d / np.linalg.norm(d); d = (1 - g) * d + g * edge
    d -= (d @ nn) * nn; return d / np.linalg.norm(d)
def trace_len(p, Lh, n=12):
    out = [p]
    for _ in range(n): out.append(project(out[-1] + field_dir(out[-1]) * Lh / n)[0])
    return out
rng = np.random.default_rng(3); hairs = []
while len(hairs) < 600:
    s0 = rng.uniform(0.3, Ltot * 0.93); v0 = rng.uniform(0.02, 0.98)
    if rng.uniform() > 0.55 + 0.45 * v0: continue          # denser low in the brow
    # v51 rounded, feathered head (John: 'ends read as flat on front'): over the first 7 mm the rooted height closes to a
    # rounded end (half-width ~ sqrt of distance) and the density fades in. EXPERIMENTAL 7 mm.
    if s0 < 7.0 and (abs(v0 - 0.6) > 0.45 * math.sqrt(s0 / 7.0) or rng.uniform() > 0.35 + 0.65 * ss(0.0, 7.0, s0)): continue
    fz = s0 / Ltot   # pointed tail: rooted height closes toward the brow's middle line over the last 25 %
    if fz > 0.75 and abs(v0 - 0.5) > 0.5 * (1 - ss(0.75, 1.0, fz)) + 0.06: continue
    if s0 / Ltot > 0.8 and rng.uniform() > 1 - 0.6 * ss(0.8, 1.0, s0 / Ltot): continue   # tail thins out to a combed point
    Lh = float(np.interp(s0 / Ltot, [0, 0.12, 0.35, 0.8, 1], [5, 5.5, 8, 6.5, 4.0])) * rng.uniform(0.85, 1.1) * (0.45 + 0.55 * ss(0.0, 7.0, s0))
    P3 = trace_len(to3d(s0, v0), Lh); pts = []
    for k, q0 in enumerate(P3):
        t = k / (len(P3) - 1); q, nn = project(q0)
        lift = 0.05 + 0.18 * math.sin(math.pi * t ** 0.7) * (1 - 0.3 * t); pts.append(((q + lift * nn) * MM).tolist())
    hairs.append(pts)
json.dump(hairs, open('hairs_v51.json', 'w')); print(len(hairs), 'hairs')
