#!/usr/bin/env python3
"""The brow placed on the orbital bone (docs/faces/brow-study.md; John 2026-12-14: "Get the proper locations and anchors
correct I want the beautiful plane breaks as brows trace the eye ridge", "Model the orbital bone and how does that deform
the brow").

    python3 tools/solvers/face/brow_place.py BONE_JSON BROW_GEO_JSON PAGE_HTML OUT_JSON

BONE_JSON from tools/gauges/face/brow_bone.py (the orbital margin traced on our measured skull, the page head set on it,
the brow's lower edge per section); BROW_GEO_JSON from tools/gauges/face/brow_shots.cjs (the brow's own frame carried onto
the skin: per eye a grid over paintBrows' (ub, dz) with the skin point under each node). Writes the creator's brow table
(BROWT.zc, the brow's middle line per ub; apply-brow-bone.py puts it in the page).

Why a new table: the page's BROWT was solved for the earlier sculpt head (retopo.py brow_table, "0.75 mm over the rim at
the head, 3 mm at the apex"). The head under every face is now the Blender head on the measured skull, and on it the same
table leaves the brow's lower edge 5 to 8 mm over the margin, wholly on the forehead's up-facing plane above the ridge's
crest, so no plane break runs through it (brow_bone.py, the before sheet).

Targets for the brow's lower edge (Kashkouli et al. 2017, J Curr Ophthalmol 29(3):154-168, PMC5587258, women):
  - the brow 0.5 to 1 mm above the orbital rim at its head (0.75 here), rising to about 3 mm above it at the apex;
  - the apex between the lateral limbus and the lateral canthus: at 2/3 of the way (42 mm out on this head), which is
    also where the brow's middle and lateral thirds meet and just short of the bone's turn to the temple (46 to 48 mm);
  - the tail's end 1 to 2 mm above the head's lowest point (1.5 here), reached on a quarter cosine from the apex.
The rim used is the superior margin from the supraorbital notch to its lateral corner (x 20 to 40 mm on the skull); past
either end it is held level: medially the traced margin turns down the nose's side and laterally down the orbit's lateral
wall, and the brow follows neither (Kashkouli: both ends at about one level).
Each table node moves by the change its lower edge needs, carried from skull mm into paintBrows' dz through the grid's
local scale. The brow's thickness, hair count and flow are untouched here."""
import json, re, sys
import numpy as np

bone_j, geo_j, page, out = sys.argv[1:5]
B = json.load(open(bone_j)); G = json.load(open(geo_j))
S = B['similarity']; s, R, t = S['s'], np.array(S['R']), np.array(S['t'])
T = lambda X: (s * (R @ np.asarray(X, float).T)).T + t
src = open(page).read(); m = re.search(r'var BROWT = \{ ub0: ([-\d.]+), ub1: ([-\d.]+), zc: \[([^\]]+)\]', src)
ub0, ub1, zc = float(m.group(1)), float(m.group(2)), np.array([float(v) for v in m.group(3).split(',')])
ubt = np.linspace(ub0, ub1, len(zc))

f = next(f for f in G['frames'] if f['s'] > 0)      # (the face's left eye: +x on the skull)
ubs, dzs = np.array(f['ubs']), np.array(f['dzs']); Q = np.array(f['q'], float).reshape(len(ubs), len(dzs), 3); X = T(Q.reshape(-1, 3)).reshape(Q.shape)
cen = np.array([c[0] for c in f['centre']])

rim = np.array(B['rim']); o = np.argsort(rim[:, 0]); rx, ry = rim[o, 0], rim[o, 1]
rim_ref = lambda x: np.interp(np.clip(x, 20.0, 40.0), rx, ry)
secs = [d for d in B['sections'] if d['brow_lo'] is not None]; sx = np.array([d['x'] for d in secs]); slo = np.array([d['brow_lo'] for d in secs])
x_head, x_tail, X_APEX = sx.min(), sx.max(), 42.0
off = lambda x: 0.75 + (3.0 - 0.75) * np.clip((x - x_head) / (X_APEX - x_head), 0, 1)
# from the head to the apex the lower edge rises on a quarter sine (steepest at the head, level at the apex), so the
# apex is the brow's highest point. This rim falls 1.5 mm from mid-pupil to the apex, so rim + 3 at the apex would
# leave the peak at mid-pupil (the first pass measured it at 30.5 mm, outside the limbus-to-canthus band): the apex is
# held 0.5 mm over the highest point of rim + offset medial to it instead, and the gap to Kashkouli's "about 3 mm" is
# reported (brow_bone.py measures it).
lo_head_new = rim_ref(x_head) + off(x_head)
xm_ = np.linspace(x_head, X_APEX, 60); lo_apex = max(rim_ref(X_APEX) + 3.0, float(np.max(rim_ref(xm_) + off(xm_))) + 0.5)
def target(x):
    if x <= X_APEX: return lo_head_new + (lo_apex - lo_head_new) * np.sin(0.5 * np.pi * (x - x_head) / (X_APEX - x_head))
    # past the apex it falls on a quarter cosine (level at the apex) to the tail's end, 1.5 mm over the head
    return lo_head_new + 1.5 + (lo_apex - lo_head_new - 1.5) * np.cos(0.5 * np.pi * min(1.0, (x - X_APEX) / (x_tail - X_APEX)))

new = zc.copy(); rows = []
for k, ub in enumerate(ubt):
    i = int(np.argmin(np.abs(ubs - ub)))
    c = np.interp(ub, ubs, cen); y_of = X[i, :, 1]; x_of = X[i, :, 0]
    x = float(np.interp(c, dzs, x_of)); dydz = float(np.gradient(y_of, dzs)[np.argmin(np.abs(dzs - c))])
    xc = float(np.clip(x, x_head, x_tail)); dy = float(target(xc) - np.interp(xc, sx, slo))
    new[k] = zc[k] + dy / dydz
    rows.append(dict(ub=round(float(ub), 3), x=round(x, 2), lo_now=round(float(np.interp(xc, sx, slo)), 2), lo_target=round(float(target(xc)), 2), dy_mm=round(dy, 2), dz=round(dy / dydz, 5)))
# the change faired along the brow (a Gaussian over 1.5 nodes, about 2.3 mm): the clamp at the notch (x 20) and the rim
# trace's own wobble would otherwise put kinks in the brow's line that no bone has
from scipy.ndimage import gaussian_filter1d
new = zc + gaussian_filter1d(new - zc, 1.5, mode='nearest')
rep = dict(source='Kashkouli 2017 (PMC5587258): head 0.75 mm over the rim, apex 3 mm at x %.0f, tail end 1.5 mm over the head' % X_APEX,
           lo_head=round(float(lo_head_new), 2), lo_apex=round(float(lo_apex), 2), apex_over_rim=round(float(lo_apex - rim_ref(X_APEX)), 2), rim_ref_mm=dict(x20=round(float(rim_ref(20)), 2), x30=round(float(rim_ref(30)), 2), x40=round(float(rim_ref(40)), 2)),
           ub0=ub0, ub1=ub1, zc_old=zc.round(5).tolist(), zc=new.round(5).tolist(), nodes=rows)
json.dump(rep, open(out, 'w'), indent=1)
for r in rows[::3]: print(r)
