#!/usr/bin/env python3
"""Face carve: the whole face reshaped in a carver's order, one cut a stage, each cut cached.

    python3 tools/solvers/face/face_carve.py GEO.json OUTDIR [--cache DIR] [--upto N]

GEO.json is a solved head (`nt` {v, f} in page units, `eyes`). A carver works from the big planes to the small forms and
never adds a feature: the saddle between the eyes and the sockets first, the face's front-to-side edge, then the face
cut away from the nose, the mouth's barrel, and the wing and nostrils last (Enlow, Carving a Nose, Woodcarving
Illustrated; Geisler-Moroder, Carving the Head in the Classic European Tradition). Each cut here is a smooth move of the
skin in one region, sized from a measured gap in `tools/gauges/face/face_flows.py`, and written to OUTDIR/cutN.json so
the gauge and sections can be run after each. The eyeballs never move.

Cuts, in the order they are made (CUTS below; every size is flagged with its source). The order is the carvers' own
(Irish, Wood Spirit Carving, lsirish.com; Enlow, Carving a Nose; Anatomy for Sculptors, Forming the Head: Simple to
Complex): the head's side planes, then the brow line and the saddle under it, then the face cut away from the nose up into
the sockets and the sockets deepened, then the mouth and chin, and the nose's wing and nostrils last.
  1 edge       the foundation: the front-to-side edge. Only the jowl is cut (John): the skin under the lower lip is cut back
               to the edge line's own arc where it stands outside it (a long C, Proko, Planes and Forms of the Head).
  2 saddle     the brow line and the forehead-to-nose angle. On a digital face the blank is too small to cut the saddle
               deeper (the root is already close to the corneal plane), so the brow line is brought forward instead: the
               whole plateau across both brow heads, not a bell on the midline.
  3 cheek      the face cut away from the nose: the cheek plane beside it lowered, the cut carried up toward the socket and
               down into the smile line (nose_patch.carve, sized there).
  4 corner     the socket deepened at its inner corner, from the inner eye corner up to the brow's head: the wall between
               the nose's (and the glabella's) front edge and the socket cut down to its own lower hull, row by row, so it
               runs as one hollow with no outward bend. The brow's head is left standing over the cut: it is not added.
  5 bridge     the bridge faired (OFF: see CUTS).
  6 fold       the fold between the lower lip and the chin deepened, for the lip-to-chin angle.
  then         the wing and the nostrils, by nose_patch.py run on this solver's output with NOSE_NO_CARVE=1.
"""
import os, sys, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', '..', 'hair'), os.path.join(HERE, '..', '..', 'gauges', 'face'), HERE]
import stage_cache as sc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast  # noqa: E402      (face_rs when installed; fast.dump writes JSON with the C encoder)

MM = 25.07      # mm per page unit

CUTS = dict(
    corner=dict(
        # The glabella is a keystone: a wedge whose side planes face out and down into the sockets, and the socket is deepest
        # at its upper inner corner, under the brow's head (Bridgman, Constructive Anatomy; Proko, Planes and Forms of the
        # Head). The muscle there (corrugator, depressor supercilii: PMC5172484) lies on the rim, over the hollow. Measured
        # on the carved face: a shelf (outward bend, 0.2 to 0.3 per mm) 12 to 15 mm off the midline from 7 mm under the root
        # to 1 mm over it, and the wall over the root facing down (normal 0.1 to 0.26 sideways), not out and down.
        rows=[-8.0, 7.0],      # mm under and over the root: where the shelf and the downward-facing wall were measured
        row_fade=2.0,          # PROVISIONAL: mm over which the cut dies away at each end
        start=1.5,             # PROVISIONAL: mm outside the front plane's edge (the 45 degree turn) where the hull starts, so the edge stays
        end=[17.5, 18.0],      # mm off the midline where the hull ends: just inside the eye's opening, which starts 18.5 to 19 mm
                               # out on this face (round 1 ended at 15, on top of the shelf, and cut 0.5 mm: the shelf stayed)
        keep=[12.5, 14.5],     # mm from the eye's centre (seen from the front) inside which nothing moves: the opening, the caruncle
                               # and the lids' margins (the eye's radius is 11.9; the inner corner is 12 from the centre)
        deepest=float(os.environ.get('CORNER_MM', 1.5)),      # PROVISIONAL: mm, no point is cut deeper
        soft=1.0,              # PROVISIONAL: mm, the cut's field is smoothed by this before it is applied
    ),
    bridge=dict(
        half=15.0, edge=5.0,      # PROVISIONAL: mm off the midline faired in full, and the width over which the fairing dies away
        rounds=int(os.environ.get('BRIDGE_N', 0)),      # OFF: 25 and 80 pairs both left the gauge's 4 kinks. They are not on the bridge: they are the
                         # jog where the brow's line joins the nose's, over the root, by the socket's inner corner (the accepted eye)
    ),
    fold=dict(
        depth=float(os.environ.get('FOLD_MM', 0.6)),      # mm the fold is set back: the lip-to-chin angle is 141.7 against 110 to 140 (Powell and Humphreys as
                         # quoted in face_flows.py); the depth is the least that brings it under 140 (see carve.json)
        sy=3.5, sx=13.0,      # PROVISIONAL: mm, the cut's half-height and half-width (the fold is a short trough over the chin's pad)
    ),
    cheek=dict(sizes='nose_patch.PATCH carve_*', v=5),      # (the depths and the line are flagged and sourced there)
    edge=dict(
        band_in=4.0, band_out=4.0,      # mm inside the 45 degree line and outside the 60 degree line that slide in full
        fall=12.0,       # PROVISIONAL: mm over which the slide dies away to each side of that band
        ends=8.0,        # PROVISIONAL: mm at the line's top (8 mm under the eyes, so the lids stay) and bottom over which it fades
        deepest=1.5,     # PROVISIONAL: mm, no point is cut deeper than this (the line is 1.1 mm proud at most)
        rounds=0,        # OFF (John 2026-12-18, "Kink here", beside the chin under the mouth's corner). One round cut a dent 1.5 mm deep
                         # from 30 to 42 mm over the chin's underside, 34 to 46 mm out: flat on its floor (every point at the
                         # `deepest` cap) and ending in 3 mm at its top (0.5 mm to 0 between 42 and 45, under the mouth's
                         # corner) and at its bottom (1.0 to 0 between 30 and 27). It left a ridge and a crease there that the
                         # accepted face does not have. The cut was sized from the gauge's fitted arc, not from anatomy
                         # (two rounds were for the two-way move, rejected: it filled the lower cheek and dropped the cheek's apex)
    ),
    saddle=dict(
        lift=3.2,        # (2.5, the sum below, measured 136.7; 3.0 measured 135.1; 3.2 clears the norm) mm the glabella comes forward. From the profile: root (y 122, z 92.3), glabella 10 mm above and 0.6 mm
                         # ahead, tip 37 mm below and 19.6 ahead give 148 deg; 3.1 mm ahead gives 132 (norm 115 to 135, Powell
                         # and Humphreys as quoted in face_flows.py). The root stays: it is 8.8 mm ahead of the corneal apex and
                         # the commonly quoted floor is 9 (Byrd and Hobar 1993, not re-read)
        flat=18.0,       # mm off the midline lifted in full: the brow heads' own plateau on the accepted face (their mound peaks 12 mm
                         # out, 1.1 mm ahead of the midline, and holds within 0.3 mm of that from 9 to 18). The first lift was a
                         # bell on the midline (half-width 20): it moved the peak in to 9 mm, cut its lead to 0.6 and turned
                         # the plateau into a slope, so the brow heads sank into the glabella. A carver sets the brow line
                         # first, as the high line across both brows, and cuts the saddle under it
        sx=9.0,          # PROVISIONAL: mm, the fall outside the plateau (1.3 mm of lift left over the eye's centre, as before)
        up=24.0, down=4.0,     # PROVISIONAL: mm, its reach up the forehead and down toward the root (0.1 mm left at the root).
                         # Round 1 (14 wide, 9 up) read as a knob between the brows: the lift is carried up and out so the
                         # forehead's plane comes forward with it
    ),
)


def load(geo):
    d = json.load(open(geo)); V = np.array(d['nt']['v'], float).reshape(-1, 3) * MM
    return d, V


def midline(V, y0, y1, step=0.5):
    ys = np.arange(y0, y1, step); z = np.full(len(ys), np.nan)
    for i, y in enumerate(ys):
        s = (np.abs(V[:, 0]) < 1.5) & (np.abs(V[:, 1] - y) < 0.8) & (V[:, 2] > 40)
        if s.any(): z[i] = V[s, 2].max()
    return ys, z


def landmarks(V, eye_y):
    """tip, root (deepest point over the tip) and glabella (most forward in the 30 mm over the root), as face_flows reads them"""
    ys, z = midline(V, eye_y - 60, eye_y + 50); it = int(np.nanargmax(np.where(ys < eye_y - 15, z, np.nan)))
    ir = it + int(np.nanargmin(z[it:it + 120])); ig = ir + int(np.nanargmax(z[ir:ir + 60]))
    return dict(tip=[float(ys[it]), float(z[it])], root=[float(ys[ir]), float(z[ir])], glabella=[float(ys[ig]), float(z[ig])])


def saddle(V, lm, C):
    gy = lm['glabella'][0]; dy = V[:, 1] - gy
    w = np.exp(-0.5 * (np.maximum(np.abs(V[:, 0]) - C['flat'], 0) / C['sx']) ** 2) * np.exp(-0.5 * (dy / np.where(dy > 0, C['up'], C['down'])) ** 2)
    front = V[:, 2] > lm['root'][1] - 40
    s = np.where(front, C['lift'] * w, 0.0); V2 = V.copy(); V2[:, 2] += s
    return dict(V=V2, moved=int((s > 0.05).sum()), max=float(s.max()))


def edge(V, F, eyes, C):
    """the edge where the front of the face turns into its side, as face_flows reads it (the outermost place the skin has
    turned 45 degrees from the front): where it bows in from one arc the cheek's front is slid out to the arc, where it
    stands out it is cut back. Only depth changes, full between the 45 and the 60 degree lines."""
    import face_flows as FF
    sm = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
    K = FF.K; V2 = V.copy(); log = []
    for _ in range(C['rounds']):
        Vk = V2 / MM * K; cs = np.array([(lambda E: (E.min(0) + E.max(0)) / 2)(e * K) for e in eyes]); ys, zs, L = FF.landmarks(Vk, F, cs)
        r, (draw, xs_, ys_, Zs_) = FF.plane_break(Vk, F, L, cs)
        Y, t45, fit45 = draw[45]; Y6, t60, _f = draw[60]
        # the jowl only (John): the skin is cut back to the line's own arc where it stands outside it, never filled, and
        # only under the lower lip (the line stands 1.0 to 1.1 mm proud of its arc from 29 to 41 mm over the chin's
        # underside, beside the chin). An arc laid wholly under the line was tried first: it asked for a 5 mm cut and
        # gouged the chin's side (step 2.75 to 6.25 mm)
        ym = L['llip'][0]; d = np.minimum(FF.smooth(fit45 - t45, 13), 0.0)
        d = d * sm(Y, Y[0], Y[0] + 4.0) * (1 - sm(Y, ym - 4.0, ym + 2.0))
        y = Vk[:, 1]; dv = np.interp(y, Y, d, left=0.0, right=0.0); a = np.interp(y, Y, t45) - C['band_in']; b = np.interp(y, Y6, t60, left=np.nan, right=np.nan)
        b = np.where(np.isnan(b), a + C['band_in'] + 8.0, b) + C['band_out']; ax = np.abs(Vk[:, 0])
        w = sm(ax, a - C['fall'], a) * (1 - sm(ax, b, b + C['fall'])); front = Vk[:, 2] > cs[:, 2].mean() - 45
        # depth only: a point takes the height the skin has dv * w nearer the midline, so the edge moves out by that much
        # and no point moves sideways (round 1 slid the skin in x: the second bends went, and so did the egg outline)
        from scipy.interpolate import RegularGridInterpolator
        from scipy.ndimage import distance_transform_edt
        Zf = Zs_.copy(); nanm = np.isnan(Zf); ii = distance_transform_edt(nanm, return_distances=False, return_indices=True); Zf = Zf[tuple(ii)]
        H = RegularGridInterpolator((ys_, xs_), Zf, bounds_error=False, fill_value=None)
        z0 = H(np.c_[Vk[:, 1], Vk[:, 0]]); z1 = H(np.c_[Vk[:, 1], Vk[:, 0] - np.sign(Vk[:, 0]) * dv * w]); skin = np.abs(Vk[:, 2] - z0) < 1.5
        mv = np.clip(np.where(front & skin, (z1 - z0) * (w > 0), 0.0), -C['deepest'], 0.0) * MM / K; V2[:, 2] += mv
        log.append(dict(mouth_y=float(ym), cut_rows=[float(Y[d < -0.05].min()), float(Y[d < -0.05].max())] if (d < -0.05).any() else None, before={k: (v if k == 'pass' else {q: v[q] for q in ('biggest_step', 'second_bends', 'off_one_arc')}) for k, v in r.items()}, slide_max=float(np.abs(mv).max())))
    return dict(V=V2, rounds=log, moved=int((np.abs(V2 - V).max(1) > 0.05).sum()))


def bridge(V, F, lm, C):
    """the nose's bridge from above the tip to the root relaxed (Taubin's pair of steps, so it keeps its volume), full
    inside `half` and dying away over `edge`: the dorsal lines down its sides carried kinks from the mesh's own steps"""
    from scipy.sparse import coo_matrix
    sm = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
    y0, y1 = lm['tip'][0] + 5.0, lm['root'][0] + 2.0
    w = (1 - sm(np.abs(V[:, 0]), C['half'], C['half'] + C['edge'])) * sm(V[:, 1], y0, y0 + 5) * (1 - sm(V[:, 1], y1, y1 + 5)) * (V[:, 2] > lm['root'][1] - 22)
    used = np.zeros(len(V), bool); used[F.ravel()] = True; w = w * used      # (points no triangle uses have no neighbours: left where they are)
    free = np.where(w > 0)[0]; E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1), axis=0)
    A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(V), len(V))).tocsr()[free]
    dg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]; V2 = V.copy()
    for _ in range(C['rounds']):
        for lam in (0.5, -0.53): V2[free] += lam * w[free, None] * (A @ V2 / dg - V2[free])
    mv = np.linalg.norm(V2 - V, axis=1)
    return dict(V=V2, moved=int((mv > 0.05).sum()), max=float(mv.max()), p95=float(np.percentile(mv[free], 95)))


def fold(V, F, eyes, C):
    import face_flows as FF
    K = FF.K; Vk = V / MM * K; cs = np.array([(lambda E: (E.min(0) + E.max(0)) / 2)(e * K) for e in eyes]); ys, zs, L = FF.landmarks(Vk, F, cs)
    fy = L['fold'][0] * MM / K; fz = L['fold'][1] * MM / K
    s = C['depth'] * np.exp(-0.5 * ((V[:, 1] - fy) / C['sy']) ** 2) * np.exp(-0.5 * (V[:, 0] / C['sx']) ** 2) * (V[:, 2] > fz - 25)
    V2 = V.copy(); V2[:, 2] -= s
    return dict(V=V2, fold_y=float(fy), moved=int((s > 0.05).sum()), max=float(s.max()))


def lower_hull(x, z):
    """the greatest curve under z(x) that never bends outward (the lower convex hull), read back at x"""
    h = []
    for p in zip(x, z):
        while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0: h.pop()
        h.append(p)
    h = np.array(h); return np.interp(x, h[:, 0], h[:, 1])


def corner_field(xs, ys, Z, yr, cs, C):
    """the cut's depth on the front depth map (gauge mm) and what was measured in the band: the 45 degree edge per row and
    the wall's sharpest outward bend"""
    from scipy.ndimage import gaussian_filter
    sm = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
    st = float(xs[1] - xs[0]); Zf = np.nan_to_num(Z, nan=60.0); Zs = gaussian_filter(Zf, 1.5); gy, gx = np.gradient(Zs, st); nz = 1 / np.sqrt(gx ** 2 + gy ** 2 + 1)
    cut = np.zeros_like(Zf); edge = {}; bend = 0.0
    for j in np.nonzero((ys > yr + C['rows'][0] - C['row_fade']) & (ys < yr + C['rows'][1] + C['row_fade']))[0]:
        t = float(np.clip((ys[j] - yr) / 6.0, 0, 1)); xb = C['end'][0] + t * (C['end'][1] - C['end'][0])
        for side in (-1, 1):
            c = np.nonzero((xs * side > 0.5) & (xs * side < xb))[0]; c = c if side > 0 else c[::-1]; ax = np.abs(xs[c])
            hit = np.nonzero(nz[j, c] < np.cos(np.radians(45)))[0]
            if not len(hit): continue
            xa = min(ax[hit[0]] + C['start'], 10.0); m = ax >= xa
            if m.sum() < 4: continue
            z = Zs[j, c][m]; hz = lower_hull(ax[m], z); cut[j, c[m]] = z - hz
            if side > 0: edge[round(float(ys[j] - yr), 1)] = float(ax[hit[0]])
            zxx = np.gradient(np.gradient(z, st), st); bend = min(bend, float(zxx[(ax[m] > xa + 1) & (ax[m] < xb - 1)].min(initial=0.0)))
    X, Y = np.meshgrid(xs, ys); wy = sm(Y, yr + C['rows'][0] - C['row_fade'], yr + C['rows'][0]) * (1 - sm(Y, yr + C['rows'][1], yr + C['rows'][1] + C['row_fade']))
    de = np.min([np.hypot(X - c_[0], Y - c_[1]) for c_ in cs], axis=0); cut = gaussian_filter(cut * wy, C['soft'] / st) * sm(de, C['keep'][0], C['keep'][1])
    return np.clip(cut, 0, C['deepest']), edge, bend


def corner(V, F, eyes, C):
    import face_flows as FF
    from scipy.interpolate import RegularGridInterpolator
    K = FF.K; Vk = V / MM * K; cs = np.array([(lambda E: (E.min(0) + E.max(0)) / 2)(e * K) for e in eyes]); ys_, zs_, L = FF.landmarks(Vk, F, cs)
    xs, ys, Z = FF.heightmap(Vk, F, cs); yr = L['root'][0]; cut, edge, bend = corner_field(xs, ys, Z, yr, cs, C)
    H = RegularGridInterpolator((ys, xs), np.nan_to_num(Z, nan=-1e3), bounds_error=False, fill_value=-1e3); Cf = RegularGridInterpolator((ys, xs), cut, bounds_error=False, fill_value=0.0)
    q = np.c_[Vk[:, 1], Vk[:, 0]]; skin = np.abs(Vk[:, 2] - H(q)) < 1.5; mv = np.where(skin, Cf(q), 0.0) * MM / K; V2 = V.copy(); V2[:, 2] -= mv
    Vk2 = V2 / MM * K; _c, edge2, bend2 = corner_field(*FF.heightmap(Vk2, F, cs), yr, cs, C)
    return dict(V=V2, root_y=float(yr * MM / K), moved=int((mv > 0.05).sum()), max=float(mv.max()), edge_before=edge, edge_after=edge2, sharpest_outward_bend=[bend, bend2], left_to_cut=float(_c.max()))


def cheek(V, F, eye_y, C):
    import nose_patch as NP
    sn = NP.profile(V, F, eye_y)['sn2']; R = NP.carve(V, sn, NP.PATCH)
    return dict(V=R['V'], sn=sn, moved=R['moved'], max=R['max'], top_y=R['top_y'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('geo'); ap.add_argument('out'); ap.add_argument('--cache', default=None); ap.add_argument('--upto', type=int, default=99)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'cache')
    d, V = load(a.geo); F = np.array(d['nt']['f']).reshape(-1, 3); eyes = [np.array(e['v'], float).reshape(-1, 3) for e in d['eyes']]; eye_y = float(np.mean([np.array(e['v'], float).reshape(-1, 3)[:, 1].mean() * MM for e in d['eyes']]))
    key = [str(V.shape), float(V.sum())]; rep = {}
    lm = sc.cached(cache, 'landmarks', [key, sc.fn_key(landmarks), sc.fn_key(midline)], lambda: landmarks(V, eye_y)); rep['landmarks'] = lm
    stages = [('edge', lambda V, lm, C: edge(V, F, eyes, C)), ('saddle', lambda V, lm, C: saddle(V, lm, C)), ('cheek', lambda V, lm, C: cheek(V, F, eye_y, C)), ('corner', lambda V, lm, C: corner(V, F, eyes, C)), ('bridge', lambda V, lm, C: bridge(V, F, lm, C)), ('fold', lambda V, lm, C: fold(V, F, eyes, C))]; fns = dict(saddle=saddle, edge=edge, cheek=cheek, bridge=bridge, fold=fold, corner=corner)
    for n, (name, fn) in enumerate(stages, 1):
        if n > a.upto: break
        R = sc.cached(cache, name, [key, sc.fn_key(fns[name]), sc.fn_key(corner_field) if name == 'corner' else 0, lm, CUTS[name]], lambda: fn(V, lm, CUTS[name]))
        V = R['V']; key = [key, name, CUTS[name]]; rep[name] = {k: v for k, v in R.items() if k != 'V'}
        d['nt']['v'] = (V / MM).ravel().round(7).tolist(); fast.dump(d, os.path.join(a.out, 'cut%d.json' % n))
    rep['seconds'] = sc.report(); json.dump(rep, open(os.path.join(a.out, 'carve.json'), 'w'), indent=1, default=float); print(json.dumps(rep, indent=1, default=float))


if __name__ == '__main__':
    main()
