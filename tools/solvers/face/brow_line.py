"""The brow's centre line solved on the head in 3D (John 2026-12-12: "Solve the curve in 3d and show me the line").
Stations from the orbital rim crest measured on the head (tools/gauges/face/brow_rim_gauge.py) and the sources:
  head: over the alar base (PMC5587258 Fig. 2, Gunter and Antrobus 1997) / medial canthus (StatPearls NBK560762),
        0.5-1 mm above the rim (Codner 2010 via PMC5587258): 1.0 mm
  peak: at the junction of the middle and lateral thirds, between lateral limbus and lateral canthus, about 3 mm above
        the rim (McGuire and Gladstone 2009 via PMC5587258)
  tail: on the line from the alar base through the lateral canthus, level with the head or 1-2 mm higher (Sundaram and
        Kiripolsky 2013 via PMC5587258): 1.5 mm
Between them the curve is the smoothest one lying on the skin: its bending (second difference in 3D) is minimised while
every point is held on the surface, so it turns with the ridge's planes instead of following a front-view drawing."""
import json, numpy as np, math
from scipy.spatial import cKDTree
MM = 0.0392694
V = np.array(json.load(open('/tmp/wf/brow/v2.json'))['V']); P = V[:, :3] / MM; N = V[:, 3:]
D = json.load(open('/tmp/wf/brow/d.json'))
e = np.array([c for c in D['e'] if c[0] < 0][0]) / MM
tree = cKDTree(P)
R_IRIS = 5.85      # limbus radius, mm (blender/face/iris_tex.py P['limbus'])
sx = -1.0          # this eye's lateral side is -x
def project(p, k=12):
    d, i = tree.query(p, k); w = np.exp(-(d / 1.0) ** 2) + 1e-9; v = (P[i] * w[:, None]).sum(0) / w.sum(); n = (N[i] * w[:, None]).sum(0); n /= np.linalg.norm(n)
    return p - ((p - v) @ n) * n, n
def drop(x, y):    # the frontmost skin at a front-view point
    m = (np.abs(P[:, 0] - x) < 1.2) & (np.abs(P[:, 1] - y) < 1.2)
    j = np.argmax(P[m, 2]); return project(P[m][j])[0]
# --- the rim crest in 3D, round the eye (as the gauge) ---
d = P - e; ph = np.degrees(np.arctan2(d[:, 1], -d[:, 0])); rho = np.hypot(d[:, 0], d[:, 1])
crest = []; crest_ang = []
for a in range(15, 141, 5):      # (past 140 deg the turn found is the nose's side wall, not the rim)
    rh = np.array([-math.cos(math.radians(a)), math.sin(math.radians(a)), 0])
    m = (np.abs(ph - a) < 2.5) & (rho > 4) & (rho < 42) & (P[:, 2] > e[2] - 14)
    r = rho[m]; ang = np.degrees(np.arctan2(N[m] @ rh, N[m, 2])); bins = np.arange(6, 40, 1.0)
    ma = np.array([np.median(ang[(r >= b - 1) & (r < b + 2)]) if ((r >= b - 1) & (r < b + 2)).sum() > 1 else np.nan for b in bins])
    rc = np.nan
    for i in range(len(bins) - 1):
        if 8 <= bins[i] <= 34 and ma[i] < 0 <= ma[i + 1]: rc = bins[i] + 0.5 + ma[i] / (ma[i] - ma[i + 1])
    if np.isnan(rc): continue
    q = e + rh * rc; crest.append(drop(q[0], q[1])); crest_ang.append(a)
crest = np.array(crest)
cf = crest[np.argsort(crest[:, 0])]
def crest_y(x): return np.interp(x, cf[:, 0], cf[:, 1])
# --- landmarks: iris centre (gaze forward) and canthi from the photo's ratios in iris radii, ala from the depth map ---
LC = np.array([e[0] + sx * 2.4 * R_IRIS, e[1] + 0.6 * R_IRIS]); MC = np.array([e[0] - sx * 2.2 * R_IRIS, e[1] - 0.7 * R_IRIS])
# the alar base's lateral point: the alar-facial groove, where the cheek's gentle slope turns sharply up onto the nose
# wing (the largest second difference of the front-view depth going in, 2 mm steps); the row where it is sharpest
best = None
for y in np.arange(e[1] - 50, e[1] - 28, 1.0):
    xs = np.arange(-30, -4, 1.0); zs = []
    for x in xs:
        m = (np.abs(P[:, 0] - x) < 0.8) & (np.abs(P[:, 1] - y) < 0.8); zs.append(P[m, 2].max() if m.any() else np.nan)
    zs = np.array(zs)
    for j in range(2, len(xs) - 2):
        if np.isnan(zs[j - 2:j + 3]).any() or not (-24 <= xs[j] <= -10): continue
        k2 = zs[j + 2] - 2 * zs[j] + zs[j - 2]
        if best is None or k2 > best[2]: best = (xs[j], y, k2)
ALA = np.array([best[0], best[1]])
# --- stations ---
# v53 (John: 'begin at the bone', the brow frames nearly the whole lid): ends from his photo measured with the iris as the
# ruler: head 2.9R medial of the iris centre (0.7R inside the inner corner), tail 3.3R lateral (3.1R and 4.0R on his two eyes,
# the turned one longer). These override the alar-base rules (PMC5587258), which put the head on the inner corner on this head.
xH = e[0] - sx * 2.0 * R_IRIS      # v55 John ('wrong side'): the inner end finishes just before the inner corner (2.2R)
xP = xH + (e[0] + sx * 3.3 * R_IRIS - xH) * 2 / 3      # v54: the peak at the junction of the middle and lateral thirds (PMC5587258), on the shorter span
dl = LC - ALA
# --- the crest smoothed as a 3D curve over its angle round the eye (cubic smoothing splines, about 0.5 mm) ---
from scipy.interpolate import UnivariateSpline
ang_c = np.array(crest_ang)
SP = [UnivariateSpline(ang_c, crest[:, k], k=3, s=len(ang_c) * 0.25) for k in range(3)]
def crest_a(a): return np.array([f(a) for f in SP])
def crest_t(a): t = np.array([f.derivative()(a) for f in SP]); return t / np.linalg.norm(t)
def off_pt(a, dist):      # the crest point pushed out (away from the eye) on the skin by dist mm, square to the crest
    c0 = crest_a(a); n = project(c0)[1]; u = np.cross(n, crest_t(a)); u /= np.linalg.norm(u)
    if (c0 - e)[:2] @ u[:2] < 0: u = -u
    q = c0
    for _ in range(max(1, int(round(abs(dist) / 0.25)))): q = project(q + u * dist / max(1, int(round(abs(dist) / 0.25))))[0]
    return q
def ang_at_x(x):
    aa = np.linspace(ang_c.min(), ang_c.max(), 600); xs = np.array([crest_a(t)[0] for t in aa]); return aa[np.argmin(np.abs(xs - x))]
aH, aP = ang_at_x(xH), ang_at_x(xP)
n1, n2 = 24, 30
def offs(t): return 1.0 + 2.0 * (3 * t * t - 2 * t ** 3)
tg1 = np.array([off_pt(aH + (aP - aH) * i / n1, offs(i / n1)) for i in range(n1)])
H, Pk = tg1[0], off_pt(aP, 3.0)
yT = H[1] + 1.5; xT = e[0] + sx * 3.3 * R_IRIS; T = drop(xT, yT)      # v55: tail back to the photo's 3.3R, past the outer corner
# v57 (John: 'revert shape, extend, ignore the reference', with a line drawn on the front view): v55's shape, and the
# inner end carried on down beside the nose along his line, from the old head to 3.4R medial and 0.7R above the iris
# centre (read off his drawing with the iris as the ruler). The extension is laid straight on the skin; the bending solve
# below rounds the join. Positions follow John's drawing, not the photo or the literature.
# v58 (John: 'shorten the overall brow to 20% before the inner end of the lid'): the tip stops on his line where it is
# 20 % of the lid's width (inner to outer corner, 4.6R) past the inner corner: 2.2R + 0.92R = 3.1R in, 1.06R up.
xE, yE = e[0] - sx * 3.12 * R_IRIS, e[1] + 1.06 * R_IRIS
EXT = drop(xE, yE); n0 = 12
ext = np.array([project(EXT + (H - EXT) * i / n0)[0] for i in range(n0)])
c = np.vstack([ext, tg1, np.linspace(Pk, T, n2)]); c = np.array([project(p)[0] for p in c]); fix = {0, len(c) - 1}
tgt_soft = {n0 + i: tg1[i] for i in range(n1)}; tgt_soft[n0 + n1] = Pk
for i in range(n0): tgt_soft[i] = ext[i]
n1 = n1 + n0
for it in range(300):
    c2 = c.copy()
    for i in range(1, len(c) - 1):
        if i in fix: continue
        if 2 <= i <= len(c) - 3: sm = (-c[i - 2] + 4 * c[i - 1] + 4 * c[i + 1] - c[i + 2]) / 6
        else: sm = 0.5 * (c[i - 1] + c[i + 1])
        mv = 0.5 * (sm - c[i]) + (0.35 * (tgt_soft[i] - c[i]) if i in tgt_soft else 0)
        c2[i] = project(c[i] + mv)[0]
    s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c2, axis=0), axis=1))]
    for a_, b_ in ((n1, len(c) - 1),):
        t = np.linspace(s_[a_], s_[b_], b_ - a_ + 1)
        for k in range(3): c2[a_:b_ + 1, k] = np.interp(t, s_[a_:b_ + 1], c2[a_:b_ + 1, k])
    c = np.array([project(p)[0] for p in c2])
# a last fairing pass: cubic smoothing splines over arc length (within about 0.4 mm of the solved points), back on the skin
L0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
FS = [UnivariateSpline(L0, c[:, k], k=4, s=len(c) * 0.15) for k in range(3)]
c = np.array([project(np.array([f(t) for f in FS]))[0] for t in np.linspace(0, L0[-1], len(c))])
# the rim offset along the line, measured on the skin: distance from each point to the crest curve
crest_fine = np.array([crest_a(t) for t in np.linspace(ang_c.min(), ang_c.max(), 600)])
def rim_off(p):
    j = np.argmin(np.linalg.norm(crest_fine - p, axis=1)); dd = np.linalg.norm(crest_fine[j] - p)
    return dd if p[1] >= crest_fine[j][1] else -dd
# --- report ---
L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
nrm = np.array([project(p)[1] for p in c])
az = np.degrees(np.arctan2(-nrm[:, 0], nrm[:, 2])); el = np.degrees(np.arcsin(nrm[:, 1]))
curv = np.linalg.norm(c[:-2] - 2 * c[1:-1] + c[2:], axis=1) / np.diff(L)[:-1] ** 2
print('head angle %.0f, peak angle %.0f' % (aH, aP)); print('stations (mm, eye centre origin): head', (H - e).round(1), ' peak', (Pk - e).round(1), ' tail', (T - e).round(1))
print('ala', (ALA - e[:2]).round(1), ' lateral canthus', (LC - e[:2]).round(1))
print('length %.1f mm; head->peak %.1f, peak->tail %.1f' % (L[-1], L[n1], L[-1] - L[n1]))
print('skin normal along the line (az toward temple, el up), every 6th point:')
for i in range(0, len(c), 6): print('  s %5.1f  from rim crest %+5.1f mm  normal az %+4.0f el %+4.0f' % (L[i], rim_off(c[i]), az[i], el[i]))
print('max curvature 1/mm %.3f (radius %.1f mm) at s %.1f; at the peak station %.3f' % (curv.max(), 1 / curv.max(), L[1 + np.argmax(curv)], curv[n1 - 1]))
lift = np.array([p + 0.4 * project(p)[1] for p in c]); liftc = np.array([p + 0.4 * project(p)[1] for p in crest_fine])
json.dump(dict(line=(lift * MM).tolist(), crest_draw=(liftc * MM).tolist(), line_skin=(c * MM).tolist(), crest=(crest_fine * MM).tolist(), stations=dict(head=(H * MM).tolist(), peak=(Pk * MM).tolist(), tail=(T * MM).tolist()),
               ala=(ALA * MM).tolist(), lc=(LC * MM).tolist()), open('line.json', 'w'))
np.save('line_mm.npy', c); np.save('crest_mm.npy', crest); np.save('aux.npy', np.array([*e, *ALA, *LC, *MC]))
