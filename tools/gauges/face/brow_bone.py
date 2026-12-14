#!/usr/bin/env python3
"""The brow against the bone under it: the creator head set on our measured skull, cut in sections along the brow, with
the brow's anchors measured against the face's landmarks (docs/faces/brow-study.md).

    python3 tools/gauges/face/brow_bone.py SHOTS_DIR VARIANT SKULL_DIR GUIDE_DIR FLOW_JSON OUT_PREFIX

SHOTS_DIR/VARIANT-dump.json and -brow_geo.json come from brow_shots.cjs; SKULL_DIR from blender/face/skull_sdf.py;
GUIDE_DIR from blender/face/guide_face.py (the guide head warped onto that skull, vertex for vertex the creator's skin);
FLOW_JSON from face_flow.py model (the nose wings). Frame of everything below: the skull's, mm, x across (the face's left
is +x), y up, z forward, the Frankfurt plane level.

1. The page's head is set on the skull by the similarity that best carries its 84,619 skin points onto the guide's
   (Umeyama 1991); the brow hairs and eyes ride the same transform. The residual is the warp guide_face applied.
2. Sections: planes at x = 15 .. 55 mm across the left orbit, each cutting the cranium, the skin and the brow hairs.
   Per section: the supraorbital margin (the bone's front contour's lowest point before it falls back into the orbit),
   the soft tissue over it (skin z minus bone z at the rim's height), and the brow: its lowest and highest roots, and
   the hairs' height above the skin.
3. The plane breaks along the ridge: per x, the bone's and the skin's facing at the rim's height (the angle of the
   surface normal out to the side, atan2(n_x, n_z)), and where it turns fastest: the front plane's corner where the
   ridge wraps back to the temple (the zygomatic process of the frontal bone, frontomalare).
4. The anchors (Kashkouli et al. 2017, J Curr Ophthalmol 29(3), women): the head on the vertical through the nose wing,
   the peak between the outer iris edge (limbus; iris 11.7 mm across, Ruefer et al. 2005) and the outer eye corner,
   the tail on the line from the wing through the outer eye corner, the brow 0.5 to 1 mm above the orbital rim and its
   peak about 3 mm above, the tail 1 to 2 mm above the head's lowest point.
Writes OUT_PREFIX.json and OUT_PREFIX.png (sections, the facing curve with its breaks, the front with the anchors).
"""
import base64, json, sys
import numpy as np
from scipy.spatial import cKDTree

shots, var, skull_dir, guide_dir, flow_json, outp = sys.argv[1:7]
D = json.load(open(f'{shots}/{var}-dump.json')); G = json.load(open(f'{shots}/{var}-brow_geo.json'))
dec = lambda s, t, k: np.frombuffer(base64.b64decode(s), t).reshape(-1, k)
head = next(m for m in D['meshes'] if m['role'] == 'head'); Vp = dec(head['P'], np.float32, 3).astype(float); Fp = dec(head['I'], np.uint32, 3)
eyes = [dec(m['P'], np.float32, 3).astype(float) for m in D['meshes'] if m['role'] == 'eye']
gd = np.load(f'{guide_dir}/guide_face.npz'); Vg = gd['V']; sk = np.load(f'{skull_dir}/skull_sdf.npz'); Vb = sk['V']

# 1. the similarity page -> skull (Umeyama)
def umeyama(A, B):
    ma, mb = A.mean(0), B.mean(0); A0, B0 = A - ma, B - mb; U, S, Vt = np.linalg.svd(B0.T @ A0 / len(A)); d = np.sign(np.linalg.det(U @ Vt))
    Dm = np.diag([1, 1, d]); R = U @ Dm @ Vt; s = np.trace(np.diag(S) @ Dm) / A0.var(0).sum(); return s, R, mb - s * R @ ma
s, R, t = umeyama(Vp, Vg); T = lambda X: (s * (R @ np.asarray(X, float).T)).T + t
Vs = T(Vp); res = np.linalg.norm(Vs - Vg, axis=1)
hairs = [T(h['pts']) for h in G['hairs']]
E = [T(e) for e in eyes]; pup = sorted([e[np.argmax(e[:, 2])] for e in E], key=lambda p: p[0]); pupL = pup[1]      # (the face's left: +x)
can = [T([c['p']])[0] for pair in G['canthi'] for c in pair if c]; canL = sorted([c for c in can if c[0] > 0], key=lambda c: c[0]); en, ex = canL[0], canL[-1]
fl = json.load(open(flow_json)); ipd = abs(pup[1][0] - pup[0][0]); al = np.array([pup[0][0] + (0.5 + fl['landmarks']['al_r'][0]) * ipd, 0, 0])      # (the wing's x; face_flow's unit frame is mid-pupil, one IPD)
al[1] = 0.5 * (pup[0][1] + pup[1][1]) - fl['landmarks']['al_r'][1] * ipd
limbus = pupL[0] + 11.7 / 2

# the skin and the bone as front z-buffers (face_flow.zbuffer: a real triangle rasteriser), rows flipped to go up
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from face_flow import zbuffer
from scipy import ndimage
lo, hi, rs = (-5.0, -10.0), (75.0, 70.0), 0.2
Q = sk['Q']; Fb = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
Zs = zbuffer(Vs, Fp.astype(np.int64), lo, hi, rs)[::-1]; Zb = zbuffer(Vb, Fb.astype(np.int64), lo, hi, rs)[::-1]
def fill(Z):
    m = np.isfinite(Z); idx = ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True); return Z[tuple(idx)], m
Zs, ms = fill(Zs); Zb, mb = fill(Zb)
Zs = ndimage.gaussian_filter(Zs, 0.4 / rs); Zb = ndimage.gaussian_filter(Zb, 0.4 / rs)
col = lambda x: int(round((x - lo[0]) / rs)); row = lambda y: int(round((y - lo[1]) / rs)); yof = lambda r: lo[1] + r * rs
xs = np.arange(12.0, 64.1, 1.0); secs = []
roots = np.array([h[0] for h in hairs])
# the rim, traced radially: rays from the pupil out across the orbit (from medial-up, 150 deg, round to lateral, 5 deg).
# Along each ray the bone climbs the orbit's wall (dz/dr large) and turns over its edge onto the front of the skull: the
# margin is the sharpest convex turn (most negative d2z/dr2) within 6 mm past the steepest climb. A ray meets the edge
# square-on in every direction, so the lateral rim, where the margin wraps down to frontomalare, is found as well as the
# top (a column scan cannot see it there: the edge runs almost vertical).
def bz(px, py):
    return ndimage.map_coordinates(Zb, [(np.asarray(py) - lo[1]) / rs, (np.asarray(px) - lo[0]) / rs], order=1)
rim = []
for th in np.radians(np.arange(150, 4, -2.5)):
    r = np.arange(6, 34, 0.1); px, py = pupL[0] + r * np.cos(th), pupL[1] + r * np.sin(th); z = ndimage.gaussian_filter1d(bz(px, py), 4)
    d1 = np.gradient(z, 0.1); d2 = np.gradient(d1, 0.1); k = int(np.argmax(d1)); w = slice(k, min(len(r), k + 60)); j = k + int(np.argmin(d2[w]))
    rim.append((px[j], py[j], z[j]))
rim = np.array(rim); rim[:, 1] = ndimage.gaussian_filter1d(rim[:, 1], 1); rim[:, 0] = ndimage.gaussian_filter1d(rim[:, 0], 1)
o = np.argsort(rim[:, 0]); rimx, rimy = rim[o, 0], rim[o, 1]
for x in xs:
    c = col(x); zb = Zb[:, c]; zsk = Zs[:, c]
    rim_y = float(np.interp(x, rimx, rimy)); rim_r = row(rim_y); tissue = float(zsk[rim_r] - zb[rim_r])
    near = roots[np.abs(roots[:, 0] - x) < 0.75]
    hh = [np.max(np.r_[0, [h[i, 2] - Zs[row(h[i, 1]), col(h[i, 0])] for i in range(len(h))]]) for h in hairs if abs(h[0, 0] - x) < 0.75]
    # the skin's crest over the ridge (its most forward point above the rim) and how far the brow's band turns: the skin's
    # up-down facing (deg, + faces up) at the brow's lowest and highest roots
    rr = np.arange(max(0, rim_r - int(2 / rs)), min(len(zsk), rim_r + int(15 / rs))); crest_y = yof(rr[np.argmax(zsk[rr])])
    gy = np.gradient(zsk, rs); tilt = lambda y: float(np.degrees(np.arctan(gy[row(y)]))) * -1      # (dz/dy < 0 above the crest: the surface faces up)
    band = (round(tilt(near[:, 1].min()), 1), round(tilt(near[:, 1].max()), 1)) if len(near) else None
    extra = dict(crest_y=round(crest_y, 2), crest_in_brow=bool(len(near) and near[:, 1].min() <= crest_y <= near[:, 1].max()), facing_lo_hi=band)
    secs.append(dict(x=float(x), rim_y=round(rim_y, 2), rim_z=round(float(zb[rim_r]), 2), tissue_mm=round(tissue, 2),
                     brow_lo=round(float(near[:, 1].min()), 2) if len(near) else None, brow_hi=round(float(near[:, 1].max()), 2) if len(near) else None,
                     brow_lo_above_rim=round(float(near[:, 1].min() - rim_y), 2) if len(near) else None, **extra))
# 3. the facing along the ridge (at the rim's height, 3 mm above it: the brow's band), skin and bone
def facing(Z, xs, ys):
    gx = np.gradient(Z, rs, axis=1); out = []
    for x, y in zip(xs, ys): out.append(float(np.degrees(np.arctan(-gx[row(y), col(x)]))))      # (0 faces forward, 90 faces out to the side)
    return np.array(out)
ry = np.array([d['rim_y'] for d in secs]); ry_s = ry
fb = facing(Zb, xs, ry_s + 3); fsk = facing(Zs, xs, ry_s + 3)
turn_b = np.gradient(ndimage.gaussian_filter1d(fb, 1.5)); turn_s = np.gradient(ndimage.gaussian_filter1d(fsk, 1.5))
brk_b, brk_s = float(xs[np.argmax(turn_b)]), float(xs[np.argmax(turn_s)])
# 4. the brow's anchors
bx = roots[:, 0]; bins = np.arange(np.floor(bx.min()), np.ceil(bx.max()) + 1, 1.0)
cen = np.array([[b + 0.5, np.mean(roots[(bx >= b) & (bx < b + 1), 1])] for b in bins[:-1] if ((bx >= b) & (bx < b + 1)).sum() > 3])
lo_ = np.array([[b + 0.5, np.min(roots[(bx >= b) & (bx < b + 1), 1])] for b in bins[:-1] if ((bx >= b) & (bx < b + 1)).sum() > 3])
pk = cen[np.argmax(ndimage.gaussian_filter1d(cen[:, 1], 2))]
hi_ = np.array([[b + 0.5, np.max(roots[(bx >= b) & (bx < b + 1), 1])] for b in bins[:-1] if ((bx >= b) & (bx < b + 1)).sum() > 3]); pk_top = hi_[np.argmax(ndimage.gaussian_filter1d(hi_[:, 1], 2))]
head_x, tail = float(bx.min()), roots[np.argmax(bx)]
# the wing-to-outer-corner line at the tail's x
ln = al[1] + (ex[1] - al[1]) * (tail[0] - al[0]) / (ex[0] - al[0])
rep = dict(rim=rim.round(2).tolist(), similarity=dict(s=float(s), R=R.tolist(), t=t.tolist()), fit=dict(scale_mm_per_unit=round(float(s), 3), residual_mm_median=round(float(np.median(res)), 2), residual_mm_p95=round(float(np.percentile(res, 95)), 2)),
           landmarks=dict(pupil=pupL.round(2).tolist(), endocanthion=np.round(en, 2).tolist(), exocanthion=np.round(ex, 2).tolist(), lateral_limbus_x=round(limbus, 2), alare=al.round(2).tolist()),
           anchors={'head x (target: the wing, %.1f)' % al[0]: round(head_x, 2),
                    'peak x (target: %.1f to %.1f, limbus to outer corner)' % (limbus, ex[0]): round(float(pk[0]), 2),
                    'peak of the upper edge x (target: %.1f to %.1f)' % (limbus, ex[0]): round(float(pk_top[0]), 2),
                    'tail height against the wing-to-corner line (target 0)': round(float(tail[1] - ln), 2),
                    'tail above the head\'s lowest point (target 1 to 2)': round(float(tail[1] - roots[bx < head_x + 3, 1].min()), 2),
                    'brow lower edge above the rim, median (target 0.5 to 1)': round(float(np.median([d['brow_lo_above_rim'] for d in secs if d['brow_lo_above_rim'] is not None])), 2),
                    'peak centre above the rim (target about 3)': round(float(pk[1] - np.interp(pk[0], xs, ry_s)), 2)},
           breaks=dict(bone_x=brk_b, skin_x=brk_s, frontomalare_x=47.4, note='the x where the ridge turns from the front plane to the side fastest'),
           sections=secs)
json.dump(rep, open(outp + '.json', 'w'), indent=1); print(json.dumps({k: v for k, v in rep.items() if k != 'sections'}, indent=1))
for d in secs[::4]: print(d)

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig = plt.figure(figsize=(16, 10))
ax = fig.add_axes([0.04, 0.38, 0.46, 0.58])      # the front: bone and skin contours, brow, anchors
ext = [lo[0], lo[0] + Zs.shape[1] * rs, lo[1], lo[1] + Zs.shape[0] * rs]
ax.imshow(np.where(ms, Zs, np.nan), origin='lower', extent=ext, cmap='Greys_r', alpha=0.9)
ax.contour(np.linspace(ext[0], ext[1], Zb.shape[1]), np.linspace(ext[2], ext[3], Zb.shape[0]), np.where(mb, Zb, np.nan), levels=12, colors='tab:orange', linewidths=0.5)
for h in hairs[::2]: ax.plot(h[:, 0], h[:, 1], color='k', lw=0.4)
ax.plot(rim[:, 0], rim[:, 1], color='tab:red', lw=2, label='orbital margin (bone, traced radially)')
ax.axvline(al[0], color='tab:blue', ls='--', lw=1, label='head anchor: the nose wing'); ax.axvspan(limbus, ex[0], color='tab:green', alpha=0.15, label='peak anchor: limbus to outer corner')
xx = np.array([al[0], tail[0] + 5]); ax.plot(xx, al[1] + (ex[1] - al[1]) * (xx - al[0]) / (ex[0] - al[0]), color='tab:purple', ls='--', lw=1, label='tail anchor: wing to outer corner')
ax.axvline(brk_b, color='tab:orange', lw=2, label='bone ridge turns to the side (%.0f mm)' % brk_b)
ax.plot(*pupL[:2], 'o', color='tab:blue'); ax.plot(*en[:2], 'x', color='k'); ax.plot(*ex[:2], 'x', color='k'); ax.plot(pk[0], pk[1], '*', ms=14, color='gold', label='brow peak now')
ax.set_xlim(-2, 66); ax.set_ylim(pupL[1] - 25, pupL[1] + 40); ax.set_aspect('equal'); ax.legend(fontsize=7, loc='lower left'); ax.set_title('front, skull frame (mm): skin (grey), bone contours (orange), brow hairs', fontsize=10)
ax = fig.add_axes([0.55, 0.38, 0.42, 0.58])      # sections
for i, x in enumerate([18, 26, 34, 42, 50]):
    c = col(x); yy = yof(np.arange(Zs.shape[0])); sel = (yy > pupL[1] - 12) & (yy < pupL[1] + 32); off = i * 22
    ax.plot(Zb[sel, c] + off, yy[sel], color='tab:orange', lw=1.5); ax.plot(Zs[sel, c] + off, yy[sel], color='0.3', lw=1.5)
    for h in hairs:
        if abs(h[0, 0] - x) < 0.5: ax.plot(h[:, 2] + off, h[:, 1], color='k', lw=0.6)
    d = min(secs, key=lambda d: abs(d['x'] - x)); ax.plot(d['rim_z'] + off, d['rim_y'], 'o', color='tab:red', ms=4); ax.text(off + 60, pupL[1] + 30, 'x %d' % x, fontsize=8)
ax.set_aspect('equal'); ax.set_xlabel('z, forward (sections offset 22 mm apart)'); ax.set_title('sections: bone (orange), skin (grey), brow hairs (black), rim (red)', fontsize=10)
ax = fig.add_axes([0.06, 0.06, 0.4, 0.26])
ax.plot(xs, fb, color='tab:orange', label='bone'); ax.plot(xs, fsk, color='0.3', label='skin'); ax.axvline(brk_b, color='tab:orange', ls='--'); ax.axvline(brk_s, color='0.3', ls='--'); ax.axvline(pk[0], color='gold', lw=2, label='brow peak now')
ax.set_xlabel('x across the brow, mm'); ax.set_ylabel('facing out to the side, deg'); ax.legend(fontsize=8); ax.set_title('the ridge turning from the front plane to the side, 3 mm above the rim', fontsize=10)
ax = fig.add_axes([0.52, 0.02, 0.46, 0.3]); ax.axis('off')
rows = [('anchor', 'now', 'target')] + [(k.split(' (')[0], str(v), k.split('(')[1].rstrip(')') if '(' in k else '') for k, v in rep['anchors'].items()] + \
       [('soft tissue over the rim, median', '%.1f mm' % np.median([d['tissue_mm'] for d in secs]), '5.4 +- 1.0 (supraorbital, De Greef 2006)'), ('ridge turn (bone / skin)', '%.0f / %.0f mm' % (brk_b, brk_s), 'the peak sits over it')]
tb = ax.table(cellText=rows, loc='center', cellLoc='left', colWidths=[0.42, 0.14, 0.44]); tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.8)
fig.savefig(outp + '.png', dpi=100)
