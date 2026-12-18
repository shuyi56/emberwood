#!/usr/bin/env python3
"""Moulding gauge: does the skin round the eye read as one moulded surface, with creases only where they belong?

    python3 tools/gauges/face/mould_gauge.py GEO.json OUTDIR [--compare OLD.json]

GEO.json: a head written by eye_region.py or eye_mould.py (the "nt" mesh in page units, and info.c / info.r of the
last eye built; both eyes are found from the eyeballs). Writes OUTDIR/gauge.json and gauge.png (the section cuts with
every flag marked). With --compare, the old head's cuts are drawn grey under the new.

Per eye, the skin is cut along 24 meridians from the eyeball's axis (every 15 degrees, from straight in front) from the
opening's edge out to 34 mm, and along 5 horizontal lines across the socket. Along each cut:
  crease    the first sharp inward turn above the opening (upper meridians only). It belongs there.
  cliff     any other inward turn tighter than BEND_MIN: skin, fat and muscle over the orbit are 2.7 to 4.6 mm thick
            (ultrasound, 52 adults, PMC11748098) and cannot fold tighter than their own thickness without creasing.
  wall      a rise steeper than WALL_DEG from the eye's front plane outside the opening, over more than 0.6 mm.
  ring      cliffs at about the same distance from the axis (within 3 mm) on RING_SHARE or more of the meridians:
            the line round the socket that reads as carved ("the socket should feel like a continuous cavity rather
            than a line carved around the eye", Novedge, ZBrush orbital construction).
Landmarks against their sources:
  brow_ahead   the brow's skin ahead of the cornea's apex: 10 mm (Yaremchuk, 0.41 of the globe)
  crease_up    the crease above the lid's margin at the pupil: 8 to 11 mm in women of European descent (6 to 8 East
               Asian) (PMC5330792, from the blepharoplasty literature)
  corner_ahead the inner corner's skin against the outer's, along the eye's axis: positive, the inner forward (Proko)
Pass: no cliff, no wall, no ring; landmarks inside their ranges.
"""
import json
import os
import sys

import numpy as np
import trimesh
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'solvers', 'face'))
import fast as _fast  # noqa: E402      (rays in Rust when face_rs is installed: face_rs/README.md)

K = 219 / 8.6
BEND_MIN = 2.7       # mm, the thinnest skin + subcutaneous + orbicularis over the rim (PMC11748098, point 5)
WALL_DEG = 70.0      # degrees (E): steeper than this from the front plane reads as a wall in a front light
LOWER_CREASE = 6.0   # mm below the margin within which the first inward turn is the lower lid's crease: its tarsal plate is 4 to 5 mm tall (E, from the textbook range)
RING_SHARE = 0.4     # of the meridians (E)


def profile(m, c, e, rho):
    o = c + rho[:, None] * e + np.array([0, 0, 200.0]); loc, ri, _ = _fast.rays(m.vertices, m.faces, o, np.repeat([[0, 0, -1.0]], len(o), 0), multiple_hits=True, mesh=m)
    z = np.full(len(o), np.nan); np.fmax.at(z, ri, loc[:, 2] - c[2]); return z


def curvature(s, z):
    """signed curvature of the profile (s, z) (positive bulging out); a 0.6 mm window"""
    ok = ~np.isnan(z); ds = s[1] - s[0]; w = max(int(round(0.6 / ds)), 1); zs = z.copy()
    zs[ok] = np.convolve(np.pad(z[ok], w, mode='edge'), np.ones(2 * w + 1) / (2 * w + 1), mode='same')[w:-w]
    d1 = np.gradient(zs, ds); d2 = np.gradient(d1, ds); return -d2 / (1 + d1 ** 2) ** 1.5, d1


def eye(m, c, r, side):
    rho = np.arange(0.0, 34.0, 0.1); cuts = []; cliffs = []
    for th in range(0, 360, 15):
        t = np.radians(th); e = np.array([side * np.cos(t), np.sin(t), 0.0]); z = profile(m, c, e, rho)
        hit = ~np.isnan(z) & (z > -30); st = np.argmax(hit) if hit.any() else len(z)
        # the opening's edge: the first skin hit; skip the margin's own roll (1.5 mm)
        k, d1 = curvature(rho, z); a0 = st + 15; cv = np.where(np.arange(len(z)) >= a0, k, np.nan)
        conc = np.nan_to_num(-cv, nan=0.0); thr = 1.0 / BEND_MIN; flags = []
        i = a0
        while i < len(z):
            if conc[i] > thr:
                j = i
                while j < len(z) and conc[j] > thr: j += 1
                p = i + int(np.argmax(conc[i:j])); flags.append(dict(rho=float(rho[p]), radius=float(1 / conc[p]))); i = j
            else: i += 1
        flags = [f for f in flags if f['rho'] < rho[-1] - 1.0]      # (the cut's own end)
        crease = None
        if 30 <= th <= 150 and flags: crease = flags.pop(0)
        elif 210 <= th <= 330 and flags and flags[0]['rho'] - rho[st] < LOWER_CREASE: crease = dict(flags.pop(0), lower=True)      # (the lower lid's crease, at the tarsal plate's lower border)
        steep = np.degrees(np.arctan(np.abs(d1))); wall = []
        sw = np.where(np.arange(len(z)) >= a0, steep > WALL_DEG, False); i = 0
        while i < len(z):
            if sw[i]:
                j = i
                while j < len(z) and sw[j]: j += 1
                if rho[min(j, len(z) - 1)] - rho[i] > 0.6: wall.append(dict(rho=float(rho[i]), length=float(rho[min(j, len(z) - 1)] - rho[i])))
                i = j
            else: i += 1
        cuts.append(dict(theta=th, rho=rho, z=z, start=float(rho[st]) if st < len(z) else None, crease=crease, cliffs=flags, walls=wall))
        cliffs += [(th, f['rho']) for f in flags]
    # a ring: cliffs at about one distance on many meridians
    ring = None
    if cliffs:
        rr = np.array([q[1] for q in cliffs])
        for r0 in np.arange(8, 34, 0.5):
            ths = {q[0] for q in cliffs if abs(q[1] - r0) < 3}
            if len(ths) / 24 >= RING_SHARE and (ring is None or len(ths) > ring['meridians']): ring = dict(rho=float(r0), meridians=len(ths))
    # landmarks
    up = cuts[6]; apex = r + 1.1      # (90 degrees; the cornea's apex about 1.1 mm over the sphere)
    brow_ahead = float(np.nanmax(up['z'][up['rho'] > 14]) - apex) if np.any(~np.isnan(up['z'][up['rho'] > 14])) else None
    crease_up = float(up['crease']['rho'] - up['start']) if up['crease'] and up['start'] is not None else None
    zi = cuts[12]; zo = cuts[0]
    ci = float(zi['z'][np.searchsorted(zi['rho'], zi['start'] + 2.0)]) if zi['start'] is not None else np.nan
    co = float(zo['z'][np.searchsorted(zo['rho'], zo['start'] + 2.0)]) if zo['start'] is not None else np.nan
    return cuts, dict(cliffs=len(cliffs), cliff_list=[dict(theta=t, rho=round(q, 1)) for t, q in cliffs], walls=sum(len(q['walls']) for q in cuts), ring=ring,
                      creases=sum(q['crease'] is not None for q in cuts), cliff_radii=[round(f['radius'], 2) for q in cuts for f in q['cliffs']], brow_ahead=brow_ahead, crease_up=crease_up, corner_ahead=float(ci - co),
                      worst_radius=float(min([f['radius'] for q in cuts for f in q['cliffs']], default=np.inf)))


def load(p):
    d = json.load(open(p)); V = np.array(d['nt']['v'], float).reshape(-1, 3) * K; F = np.array(d['nt']['f']).reshape(-1, 3)
    eyes = []
    for e in d['eyes']:
        E = np.array(e['v'], float).reshape(-1, 3) * K; cc = E.mean(0); rr = float(np.median(np.linalg.norm(E - cc, axis=1))); eyes.append((cc, rr, int(np.sign(cc[0]))))
    return trimesh.Trimesh(V, F, process=False), eyes


def main(a):
    geo, out = a[0], a[1]; os.makedirs(out, exist_ok=True); old = a[a.index('--compare') + 1] if '--compare' in a else None
    m, eyes = load(geo); res = {}; allcuts = {}
    for c, r, side in eyes: cuts, s = eye(m, c, r, side); nm = 'left' if side > 0 else 'right'; res[nm] = s; allcuts[nm] = (cuts, c, r, side)
    for nm, s in res.items():
        s['pass'] = bool(s['cliffs'] == 0 and s['walls'] == 0 and s['ring'] is None and s['brow_ahead'] is not None and 7 <= s['brow_ahead'] <= 13
                         and s['crease_up'] is not None and 6 <= s['crease_up'] <= 11 and s['corner_ahead'] > 0)
    json.dump(res, open(os.path.join(out, 'gauge.json'), 'w'), indent=1)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    cuts, c, r, side = allcuts['left']; oc = None
    if old:
        mo, eo = load(old); co = [q for q in eo if q[2] == side][0]; oc = eye(mo, co[0], co[1], side)[0]
    fig, ax = plt.subplots(4, 6, figsize=(30, 18))
    for k, (a_, q) in enumerate(zip(ax.ravel(), cuts)):
        if oc: a_.plot(oc[k]['rho'], oc[k]['z'], color='#aaa', lw=1.2)
        a_.plot(q['rho'], q['z'], color='#c22', lw=1.5); t = np.linspace(0, np.pi / 2, 50); a_.plot(r * np.sin(t), r * np.cos(t), 'k:', lw=0.7)
        if q['crease']: a_.axvline(q['crease']['rho'], color='#2a2', lw=1, ls='--')
        for f in q['cliffs']: a_.axvline(f['rho'], color='#d0f', lw=2)
        for w in q['walls']: a_.axvspan(w['rho'], w['rho'] + w['length'], color='#fa0', alpha=0.4)
        a_.set_title('%d deg%s' % (q['theta'], '' if not (q['cliffs'] or q['walls']) else '  FLAG'), color='#c00' if (q['cliffs'] or q['walls']) else 'k')
        a_.set_xlim(0, 34); a_.set_ylim(-14, 22); a_.set_aspect('equal'); a_.grid(alpha=0.3)
    s = res['left']; fig.suptitle('moulding gauge, her left eye: cliffs %d (magenta), walls %d (orange), ring %s, creases %d (green); brow %.1f mm ahead of cornea, crease %s mm above margin, inner corner %+.1f mm vs outer. grey: %s' % (
        s['cliffs'], s['walls'], s['ring'], s['creases'], s['brow_ahead'] or np.nan, '%.1f' % s['crease_up'] if s['crease_up'] else 'none', s['corner_ahead'], 'before' if old else '-'), fontsize=15)
    plt.tight_layout(); plt.savefig(os.path.join(out, 'gauge.png'), dpi=55)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'cliff_list'} for k, v in res.items()}))


if __name__ == '__main__':
    main(sys.argv[1:])
