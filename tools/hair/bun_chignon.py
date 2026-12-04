"""The low chignon: the one-tie gather's whole tail wound round its elastic in laps that stand on edge, spiralling out from
the post until the bun's dome is full (John, 2026-12-04: "Figure out why the low bun isn't getting a smooth shape like
this", then chose "Low chignon, this photo"; diagnosis in research.md 7.22 and tools/gauges/hair/bun_smooth.py).

Why this and not bun_wind's loops: w32's four sections each looped in their own quarter of the bun (each spans 0.35 to
0.41 of it), so the bun was four humps with 8 mm creases, 0.23 outline scallop and 20% voids. In the chignon photo every
lap runs right round the bun. The sources describe the same move: "Twist your ponytail around the elastic to form your
bun" (hair.com); "twist the ponytail and wrap it around the base" (AOL, Scandizzo); the classic chignon is one twist
coiled round the elastic, pins at the outer edge, ends tucked under (herhairdo; research.md 7.17, family a).

Construction, in the coil frame of bun_wind (x across, y up the head, z out along the skin's normal at the base, mm):
  - the dome: the bun's envelope over the head hair under it, h(rho) = D (1 - rho^2)^DOME_P of the rim radius R(theta).
    R is MEASURED on reference-chignon4 (refmeasure, unit head top to earlobe = 156 mm on the Warden): the coil's eye to
    the bun's top 0.435 units (68 mm), to its bottom 0.270 (42 mm), to its side 0.487 (76 mm, foreshortened by the 3/4
    view, so the sides take the top's 72 mm, DRAFT). The depth D is SOLVED so the hair just fills the dome (the photo's
    view shows no depth); it is checked against bun_block k3's 75 mm.
  - the laps: the tail leaves the tie along its own heading (the lead) and turns into a lap round the post; each lap
    stands on edge from the head hair to the dome, its radial thickness the hair still in it at PACKING over the dome's
    height there, and the next lap lies against it (the spiral's step per turn is the lap's thickness). The top surface
    is the dome by construction; between laps the rounded edges leave a groove LAP_GROOVE of a lap's thickness deep.
  - each hair keeps its place in the lap's section (height by its rank at the tie, in and out by its rank in its band)
    among the hairs still in the lap, so as hairs end the others close up and no hole opens; every hair is one path
    from its root, through the tie, to its own end.

    python3 tools/hair/bun_chignon.py HEAD GATHER.npz OUT --field-cache DIR --cache DIR [--quick] [--color]
      GATHER.npz   bun_pony --save-gather (the one-tie gather with the crown's volume)
      OUT/chignon-coded.png  laps coloured by turn (design pass), clay form
      OUT/chignon-clay.png, chignon-color.png
      OUT/chignon-section.png  bun_wind's section cuts
      OUT/chignon.json, chignon-paths.npz, chignon-smooth.json/png (bun_smooth gauge)
Stages cached (stage_cache): the field, body distance field, coil frame, the head hair under the bun ('undergrid'),
the wrap ('chignon', keyed on the gather and this file's wrap code and constants).
"""
import gzip
import inspect
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import ponytail_flow as PF  # noqa: E402
import part_lift as PL  # noqa: E402
import bun_gather as BG  # noqa: E402
import bun_wind as BW  # noqa: E402

MM = SF.MM
HAIR_AREA_MM2 = BW.HAIR_AREA_MM2
PACKING = 0.17                  # MEASURED on the bun photos (bun_block k3: the whole bun's packing); loose hair is 0.165
UNIT_MM = (1 + BG.HAIR_OVER_CROWN - SF.EAR_BOTTOM) / MM     # head top (hair) to earlobe on the Warden: the photo's unit
RIM_UNITS = dict(top=0.435, bottom=0.270, side=0.435)       # MEASURED (reference-chignon4.measure.json); side: see above
DOME_P = 0.6                    # DRAFT: the dome's fullness (0.5 an ellipsoid, a sheer wall at the rim; higher is rounder at the
#                                 crown and softer into the head)
H_MIN_MM = 8.0                  # the lowest a lap stands at the rim (a lap lying flat is still a lap's thickness)
STEM_PACKING = BW.STEM_PACKING  # the post: the tail just past its elastic, packed as in the tie
EYE_DIP, EYE_DIP_RHO = 0.12, 0.18   # DRAFT: the eye sits this share lower, over this share of the radius
RISE_MM = 70.0                  # DRAFT: the first lap rises from the tail's height to the dome over this (a quarter turn);
START_RISE = 1.0                # its share of the dome's height where it starts (0.35 with a 0.35 eye dip sank the first turn
#                                 into a pit 70 mm deep round the eye: c4, rejected by self)
EYE_MM = 4.0                    # DRAFT: the coil's eye, the first lap's inner edge from the axis. The photo's eye is a small swirl
#                                 (reference-chignon4 at 272, 268 px: concentric laps closing to a point); round the post's own
#                                 13.6 mm the first lap stood 100 mm round an empty well, a 28 mm dent (c1, rejected by self)
START_DEG = -90.0               # bun_wind.START_DEG: the twisted tail hangs below the base before the hand lifts it round
SPIN = 1.0                      # bun_wind.SPIN (the photo does not show the hand)
LEAD_MM = 30.0                  # bun_wind.LEAD_MM: the tail's rise off the elastic before it turns into the first lap
LAP_GROOVE = 0.25               # DRAFT: a lap's rounded top edge sits this share of its thickness below the dome at its sides
GROOVE_MAX_MM = 5.0
GAP_MM = 1.0                    # bun_wind.GAP_MM: the bun's lowest hair over the head hair under it
STEP_MM = 2.0
BANDS = 12                      # height bands a hair's in/out rank is taken within
RHO_END = 0.97                  # the depth is solved so the longest hair ends this far out (its lap's middle at the rim)
COL_TURNS = ((0xe0, 0xa3, 0x2c), (0x2c, 0xa0, 0x6e), (0x9b, 0x4f, 0xd0), (0x2f, 0xc4, 0xd6), (0xd8, 0x3a, 0x6a))


def rim(theta):
    """R(theta), mm: the bun's rim from the coil's eye (the post), an egg (top and bottom half-ellipses on a shared width)."""
    s = np.sin(theta); c = np.cos(theta)
    b = np.where(s >= 0, RIM_UNITS['top'], RIM_UNITS['bottom']) * UNIT_MM
    a = RIM_UNITS['side'] * UNIT_MM
    return 1.0 / np.sqrt((c / a) ** 2 + (s / b) ** 2)


def dome_h(rho, D):
    """The dome's height over the head hair, with the eye's dip: the first lap round the elastic sits lower than the
    second, as a coiled rope's middle does (the photo's eye is a recessed swirl)."""
    return np.maximum(D * np.clip(1 - rho ** 2, 0, 1) ** DOME_P * (1 - EYE_DIP * np.exp(-(rho / EYE_DIP_RHO) ** 2)), H_MIN_MM)


def spiral(D, alive_of, total_s, stem, dphi=0.004):
    """The lap's middle line by phi: rho (0 at the post's surface, 1 at the rim: r = stem + rho (R - stem)), the lap's
    thickness in rho, in mm (round the turn's mean), the dome's height there, and arc length s, stepped in phi until the
    hair runs out. A turn keeps one thickness in rho, so it is thinner in mm where the rim is near the post (the bottom,
    where it is pinned flat) and looser where it is far (the top), as in the photo. alive_of(s): hairs still in the lap."""
    th = np.linspace(0, 2 * np.pi, 361)[:-1]
    Rm = float(np.mean(rim(th) - stem))
    phi = np.radians(START_DEG); rho = 0.0; s = 0.0
    out = []
    while s < total_s and len(out) < 400000:
        R = float(rim(phi))
        A = alive_of(s) * HAIR_AREA_MM2 / PACKING
        h = float(dome_h(rho, D))
        dr = A / h / Rm
        # the lap's middle starts on the axis: its inner half fills the eye as the post's top turning over into the first
        # lap (started with its inner edge on the eye, the first turn left a crescent 15 mm across empty: c3)
        out.append((phi, rho, dr, dr * (R - stem), h, s))
        drho = dr / (2 * np.pi) * dphi
        r = stem + rho * (R - stem)
        ds = np.hypot(r, (R - stem) * dr / (2 * np.pi)) * dphi
        phi += SPIN * dphi; rho += drho; s += ds
    return np.array(out)


def wrap(M, C, ring, head_dir, rem, wh, under_v):
    """Every tied hair past its tie [n, K, 3] (world, HH), the lap each point is on, and the report."""
    c0 = BW.to_coil(M, C[None])[0]
    rc = BW.to_coil(M, ring) - c0
    n = len(wh)
    # each hair's place in the lap: height v by its rank across the tie (bottom of the tie to the head, top out), in/out u
    # by its rank inside its height band (bun_wind.even_section evens the tie's clumped section first)
    a0, b0 = BW.even_section(rc[:, 0], rc[:, 1], wh)
    o = np.argsort(b0, kind='stable'); cv = (np.cumsum(wh[o]) - 0.5 * wh[o]) / wh.sum()
    vr = np.empty(n); vr[o] = cv
    band = np.minimum((vr * BANDS).astype(int), BANDS - 1)
    ur = np.empty(n)
    for q in range(BANDS):
        m = np.where(band == q)[0]
        oo = m[np.argsort(a0[m], kind='stable')]
        ur[oo] = (np.cumsum(wh[oo]) - 0.5 * wh[oo]) / wh[oo].sum()

    def lay(ls):
        """The laps for lap lengths ls: the centre line (depth solved), each hair's points [n, J, 3] in coil mm."""
        srt = np.sort(ls); cw = np.cumsum(wh[np.argsort(ls)][::-1])[::-1]
        alive_of = lambda s: float(np.interp(s, srt, cw, right=0.0)) if s <= srt[-1] else 0.0
        total = float(ls.max())
        lo_, hi_ = 20.0, 200.0
        for _ in range(30):                                             # the depth: the longest hair's lap ends at RHO_END
            D = 0.5 * (lo_ + hi_)
            if spiral(D, alive_of, total, EYE_MM, dphi=0.01)[-1, 1] > RHO_END:
                lo_ = D
            else:
                hi_ = D
        D = 0.5 * (lo_ + hi_)
        sp = spiral(D, alive_of, total, EYE_MM)
        S_ = sp[:, 5]
        sg = np.arange(0, total + STEP_MM, STEP_MM)
        phi = np.interp(sg, S_, sp[:, 0]); rho = np.interp(sg, S_, sp[:, 1]); drho = np.interp(sg, S_, sp[:, 2])
        tmm = np.interp(sg, S_, sp[:, 3])
        J = len(sg)
        U = np.full((n, J), np.nan); V = np.full((n, J), np.nan)
        for j in range(J):                                              # ranks among the hairs still in the lap
            al = ls > sg[j]
            if not al.any():
                break
            idx = np.where(al)[0]
            oo = idx[np.argsort(vr[idx], kind='stable')]
            V[oo, j] = (np.cumsum(wh[oo]) - 0.5 * wh[oo]) / wh[oo].sum()
            for q in range(BANDS):
                m = idx[band[idx] == q]
                if len(m):
                    o2 = m[np.argsort(ur[m], kind='stable')]
                    U[o2, j] = (np.cumsum(wh[o2]) - 0.5 * wh[o2]) / wh[o2].sum() - 0.5
        # a hair past its end keeps its last place, so its full path can be measured and cut at its own length
        U = _ffill(U); V = _ffill(V)
        rh = np.abs(rho[None] + U * drho[None])
        R = rim(phi)[None]
        rr = EYE_MM + rh * (R - EYE_MM)
        x = c0[0] + rr * np.cos(phi)[None]
        y = c0[1] + rr * np.sin(phi)[None]
        z0 = under_v(x, y) + GAP_MM
        groove = np.minimum(LAP_GROOVE * tmm[None], GROOVE_MAX_MM) * (2 * U) ** 2
        rise = START_RISE + (1 - START_RISE) * BW.sm(0.0, RISE_MM, sg)[None]  # the tail rises into its first lap
        z = z0 + V * np.maximum(dome_h(rh, D) - groove, 1.0) * rise
        return dict(L=np.stack([x, y, z], -1), phi=phi, sg=sg, tmm=tmm, D=D, total=total)

    # the lead: from the tie out along the skin's normal (the post: "the pony leaves the elastic along the skin's normal"),
    # turning into the hair's place on the first lap, a cubic; its length comes off the hair's length
    def leads(L0, phi0):
        P0 = rc + c0
        tan1 = np.array([-np.sin(phi0), np.cos(phi0), 0.0]) * SPIN
        nz = np.array([0, 0, 1.0])
        chord = np.linalg.norm(L0 - P0, axis=1, keepdims=True)
        tt = np.linspace(0, 1, 25)[:, None, None]
        h00, h10, h01, h11 = 2 * tt ** 3 - 3 * tt ** 2 + 1, tt ** 3 - 2 * tt ** 2 + tt, -2 * tt ** 3 + 3 * tt ** 2, tt ** 3 - tt ** 2
        Ld = (h00 * P0[None] + h10 * (nz[None] * chord)[None] + h01 * L0[None] + h11 * (tan1[None] * chord)[None]).transpose(1, 0, 2)
        return Ld, np.linalg.norm(np.diff(Ld, axis=1), axis=2).sum(1)

    # each hair's own length: its lead and its own path in the lap (an outer hair goes further round than an inner one)
    ls = np.maximum(rem - LEAD_MM, 1.0)
    for it in range(4):
        Y = lay(ls)
        Ld, lead_len = leads(Y['L'][:, 0], Y['phi'][0])
        seg = np.linalg.norm(np.diff(Y['L'], axis=1), axis=2)
        own = np.c_[np.zeros(n), np.cumsum(seg, axis=1)]                # each hair's own arc length at each step
        want = np.maximum(rem - lead_len, 1.0)
        got = np.array([np.interp(ls[k], Y['sg'], own[k]) for k in range(n)])
        err = float(np.percentile(np.abs(got / want - 1), 95))
        ls = ls * want / np.maximum(got, 1e-6)
        if err < 0.01:
            break
    Y = lay(ls)
    Ld, lead_len = leads(Y['L'][:, 0], Y['phi'][0])
    seg = np.linalg.norm(np.diff(Y['L'], axis=1), axis=2)
    own = np.c_[np.zeros(n), np.cumsum(seg, axis=1)]
    want = np.maximum(rem - lead_len, 1.0)
    L = Y['L'].copy()
    for k in range(n):                                                  # cut each hair at its own length (the last point on it)
        j = int(np.searchsorted(own[k], want[k]))
        if j < L.shape[1]:
            f = (want[k] - own[k, j - 1]) / max(own[k, j] - own[k, j - 1], 1e-9) if j > 0 else 0.0
            if j > 0:
                L[k, j] = L[k, j - 1] + f * (L[k, j] - L[k, j - 1])
            L[k, j + 1:] = np.nan
    allc = np.concatenate([Ld[:, :-1], L], axis=1)
    X = BW.to3d(M, allc[..., 0], allc[..., 1], allc[..., 2])
    turns = (Y['phi'] - Y['phi'][0]) * SPIN / (2 * np.pi)
    lap_of = np.r_[np.zeros(Ld.shape[1] - 1), np.floor(turns)].astype(int)
    tot = Y['total']; jt = np.searchsorted(Y['sg'], tot) - 1
    rep = dict(depth_D_mm=round(Y['D'], 1), depth_k3_mm=75.3, turns=round(float(turns[jt]), 2),
               rim_mm=dict(top=round(float(rim(np.pi / 2)), 1), bottom=round(float(rim(-np.pi / 2)), 1), side=round(float(rim(0.0)), 1)),
               lap_thickness_mm_p10_p50_p90=[round(float(v), 1) for v in np.percentile(Y['tmm'][:jt], [10, 50, 90])],
               lead_mm_p5_p50_p95=[round(float(v), 1) for v in np.percentile(lead_len, [5, 50, 95])],
               length_fit_iters=it + 1, length_err_p95=round(err, 4))
    return X.astype(np.float32), lap_of, rep


def _ffill(A):
    """Carry each row's last value on over its NaN tail."""
    A = A.copy()
    for j in range(1, A.shape[1]):
        m = np.isnan(A[:, j])
        A[m, j] = A[m, j - 1]
    return A


def main():
    a = sys.argv[1:]
    head, gather, out = a[0], a[1], a[2]
    os.makedirs(out, exist_ok=True)
    PF.HEAD = head
    PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import front_locks as FL
    import loose_hang as LH
    import root_solve as RS
    import stage_cache as SC
    FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
    tm = {}; t0 = time.time()
    B = PF.build(head)
    HR = RS.HR
    body = json.load(gzip.open(head))['bodies']['mannequin']
    sdf = LH.body_sdf(B['surf'], body, cache, SC.arr_key(B['surf'].u, B['surf'].r))
    G = np.load(gather, allow_pickle=True)
    C, nrm = G['base'].astype(float), G['normal'].astype(float)
    T = C - nrm * BG.BASE_OFF_MM * MM
    ex = np.array([1.0, 0, 0]); up = PF.unit(np.array([0, 0, 1.0]) - nrm[2] * nrm)
    M = SC.cached(cache, 'coilframe', (SC.arr_key(T, nrm), BW.GRID_MM, BW.GRID_HALF_MM, SC.fn_key(BW.coil_map)),
                  lambda: BW.coil_map(T, ex, up, nrm, sdf, HR), keep=2)
    tm['field_s'] = round(time.time() - t0, 1)
    hp = G['head_paths'].astype(float); lab = G['lab']; tied = G['tied']; pieces = list(G['pieces'])
    wh = G['hairs'][tied].astype(float)
    way = np.linalg.norm(np.diff(hp, axis=1), axis=2).sum(1) / MM
    hair_mm = float(round(BW.BUN_HAIR_CM3 * 1000 / (wh.sum() * HAIR_AREA_MM2) + (way * wh).sum() / wh.sum()))
    rem = np.maximum(hair_mm - way, 5.0)
    ring = hp[:, -1]
    head_dir = PF.unit(hp[:, -1] - hp[:, -3])

    def under_grid():                                                   # bun_wind's: the head hair's height under the bun
        arc = np.c_[np.zeros(len(hp)), np.cumsum(np.linalg.norm(np.diff(hp, axis=1), axis=2), axis=1)] / MM
        keep = ~(arc[:, -1:] - arc < 15.0)
        cc = BW.to_coil(M, hp[keep])
        Hm = M['zskin'].copy()
        ok = (np.abs(cc[:, 0]) < BW.GRID_HALF_MM) & (np.abs(cc[:, 1]) < BW.GRID_HALF_MM) & (cc[:, 2] < 40) & (cc[:, 2] > -100)
        i = np.round((cc[ok, 0] - M['g1'][0]) / BW.GRID_MM).astype(int); j = np.round((cc[ok, 1] - M['g1'][0]) / BW.GRID_MM).astype(int)
        np.maximum.at(Hm, (i, j), cc[ok, 2])
        from scipy.ndimage import maximum_filter, gaussian_filter
        return gaussian_filter(maximum_filter(Hm, size=5), 1.5)
    Hm = SC.cached(cache, 'undergrid', (SC.arr_key(hp), SC.arr_key(M['zskin']), SC.src_key(inspect.getsource(under_grid))), under_grid, keep=2)
    from scipy.ndimage import gaussian_filter
    Hs = gaussian_filter(Hm, 6.0)                                       # the bun sits on the head hair's smoothed surface (no step under a lap)

    def under_v(x, y):
        g1 = M['g1']; nn = len(g1)
        i = np.clip(np.round((np.asarray(x) - g1[0]) / BW.GRID_MM), 0, nn - 1).astype(int)
        j = np.clip(np.round((np.asarray(y) - g1[0]) / BW.GRID_MM), 0, nn - 1).astype(int)
        return Hs[i, j]
    t1 = time.time()
    g = {k: v for k, v in globals().items() if k.isupper()}
    wkey = (SC.arr_key(hp, wh, rem), SC.arr_key(Hm), SC.src_key(inspect.getsource(wrap)), SC.src_key(inspect.getsource(spiral)),
            SC.src_key(inspect.getsource(rim)), SC.src_key(inspect.getsource(dome_h)), repr(sorted((k, repr(v)) for k, v in g.items())))
    X, lap_of, wrep = SC.cached(cache, 'chignon', wkey, lambda: wrap(M, C, ring, head_dir, rem, wh, under_v), keep=4)
    tm['wrap_s'] = round(time.time() - t1, 1)
    print('wrap', wrep, file=sys.stderr)
    paths = []
    for k in range(len(hp)):
        b = X[k]; b = b[~np.isnan(b[:, 0])]
        paths.append(np.vstack([hp[k], b[1:]]).astype(float))
    group = np.array(['side_r_front'] * len(hp)).astype('U12')
    last_lap = np.array([lap_of[:X.shape[1]][~np.isnan(X[k, :len(lap_of), 0])].max() for k in range(len(hp))])
    kept = np.where(G['groups'] == 'kept')[0]
    paths += [p.astype(float) for p in G['paths'][kept]]
    group = np.r_[group, np.array(['kept'] * len(kept))]
    hairs = np.r_[wh, G['hairs'][kept]]
    # gauges: lengths, continuity at the tie, nothing in the skin, the smoothness gauge
    rep = dict(wrap=wrep, hair_mm=hair_mm)
    full = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / MM for p in paths[:len(hp)]])
    rep['hair_length_drawn_over_cut_p5_p50_p95'] = [round(float(v), 3) for v in np.percentile(full / hair_mm, [5, 50, 95])]
    stepmax = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).max() / MM for p in paths[:len(hp)]])
    rep['largest_step_mm_p50_p99_max'] = [round(float(v), 1) for v in np.percentile(stepmax, [50, 99, 100])]
    allb = X.reshape(-1, 3); allb = allb[~np.isnan(allb[:, 0])].astype(float)
    dsk = HR._sample(sdf, allb)[0] / MM
    rep['bun_points_inside_skin_share'] = round(float((dsk < 0).mean()), 4)
    rep['bun_points_off_skin_mm_min_p1'] = [round(float(dsk.min()), 1), round(float(np.percentile(dsk, 1)), 1)]
    np.savez_compressed(os.path.join(out, 'chignon-paths.npz'), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gauges', 'hair'))
    import bun_smooth as BSM
    bun, headp, wb_, wh_ = BSM.split(np.array(paths, dtype=object), group, hairs, G)
    srep, SMd = BSM.measure(bun, wb_)
    rep['smooth'] = srep
    BSM.sheet(SMd, srep, os.path.join(out, 'chignon-smooth.png'))
    rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'chignon.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))
    if '--no-render' in a:
        return
    t4 = time.time()
    BW.section_sheet(head, paths, group, C, nrm, out)
    os.replace(os.path.join(out, 'bun-wind-section.png'), os.path.join(out, 'chignon-section.png'))
    # the coded pass: one colour per lap (turn), a design element each
    grp = np.r_[np.array(['L%d' % min(int(v), len(COL_TURNS) - 1) for v in last_lap]), np.array(['kept'] * len(kept))]
    BW.COL.update({'L%d' % i: c for i, c in enumerate(COL_TURNS)})
    if '--color' in a:
        import render as RD
        RD.FILL_SRGB = (0x36, 0x25, 0x1c); RD.CE, RD.CP = 2.4, 0.4; RD.SKIN_SRGB = (0xef, 0xcf, 0xb9)
        RD.OIT_EXACT = True
        BW.render(B, head, paths, group, hairs, out, 'chignon-color', coded=False, quick='--quick' in a, full=True)
    else:
        BW.render(B, head, paths, group, hairs, out, 'chignon-clay', coded=False, quick='--quick' in a)
    tm['render_s'] = round(time.time() - t4, 1); tm['stages'] = SC.report()
    rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'chignon.json'), 'w'), indent=1, default=float)
    print('timing', tm, file=sys.stderr)


if __name__ == '__main__':
    main()
