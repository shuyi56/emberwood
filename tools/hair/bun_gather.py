"""Low messy bun, stage 1: the gather. The wavy full groom's lifted roots (raised_roots.py: WAVY_LIFT, 22 mm at 75 deg,
held over 35 mm, gone by 80 mm, solved by part_lift.natural and saved in tools/hair/data/raised_roots.npz) carried into
a pull to the bun's base, with the inner layer tagged from the start (John, 2026-12-03: "unlike before you will also
need the inner layers from the beginning"; "Start working from our current lifted roots"; "Don't use the ponytail
roots use the wavy hair full lifted ones").

How the lift is carried (a stylist's order: blow-dry the roots up, then brush the lengths back to the bun):
  - tied hair: the pull to the base (pull_solve's hand, rods and stack) sets where each hair goes; the blow-dry sets how
    high its root stands. Each tied hair takes the height off the skin of the NEAR nearest wavy raised strands (same side
    of the part), by arc length, fully to HELD_MM and blended out by GONE_MM (raised_roots' own set), along the skin's
    normal. Taking the wavy strands' paths as they are would start each root toward its natural fall (away from the
    part, down) and then turn it back to the bun: a kink at 35 to 80 mm. Their height is the blow-dry; their heading
    was gravity's, which the brush replaces.
  - the hair left out (face pieces): the wavy raised strands as they are (raised_roots.graft), since that hair falls as
    the wavy groom's does.

Research and measurements: /mnt/project-files/hair-rebuild/messy-low-bun/research.md (reference-bun2.jpg, John's
reference). Nothing past the gather is built here: the tails are stubs (pull_solve.TIE_STUB) where the bun's core and
twists will start.

What changes against the ponytail, and what it comes from:
  - BUN_Z, the bun's base on the back of the head. MEASURED on both reference photos with refmeasure, unit head top
    (hair) to earlobe, because the chin is hidden by the turn in both: the bun's centre lies 0.816 (bun2) and 0.837
    (first photo) of the way from the hair's top to the earlobe. With the creator's earlobe at SF.EAR_BOTTOM (0.365)
    and the hair 0.03 HH over the crown (ponytail-recipe.md), that is z 0.487 and 0.473: 0.48. (The chin-based
    estimate, 0.37 head above the chin, disagrees by 0.1 because the chin is guessed; the earlobe is seen.)
  - Everything else is the ponytail's pull: the hand's taut pull over the skull, the rods, the stack laid on, the kept
    front locks with their even lift.

The inner layer, as the groom's own (hair_layers.py, the wavy groom's inner layer): INNER_SHARE (0.4) of the tied hair
at every place, picked per root by hash, lies closer to the skin, at (1 - INNER_LIFT) of its height over the skin
(INNER_LIFT 0.45), so the top hair, which keeps the full blow-dry lift, lies over it everywhere and no skin shows
between the top's lanes. It eases back to its own height over the last INNER_TIE_MM before the base, where the bundle
packs every hair together. It is its own colour in the coded pass, and it is the hair the bun's inside is made of.
(A first cut took the hair rooted nearest the base as the inner layer: that hair lies on top at its own roots, so
round 1's coded views showed it as an outer fan round the base. Rejected by self.)

Sections (ghd, twisted low knot: "divide your whole head into three sections", the middle tied, each side split in two
and twisted back over and under the bun): SIDE_X_MM off the midline and ahead of the ear's back edge. DRAFT: the guide
shows the split, not a measure.

    python3 tools/hair/bun_gather.py HEAD OUT --field-cache DIR --cache DIR [--guides N] [--quick]
      OUT/bun-gather-coded.png  flat design colours (inner, middle, sides, kept locks, base) over clay form
      OUT/bun-gather-clay.png   clay (pull_solve.render)
      OUT/bun-gather.json       the gauges
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import ponytail_flow as PF  # noqa: E402
import part_lift as PL  # noqa: E402
import pull_solve as PS  # noqa: E402
import raised_roots as RR  # noqa: E402

MM = SF.MM
HAIR_OVER_CROWN = 0.03          # MEASURED on the Warden's photo (ponytail-recipe.md): the photo's unit includes hair
BUN_FRAC = (0.816, 0.837)       # MEASURED: bun centre from hair top to earlobe (reference-bun2, reference-blonde)
BUN_Z = float(np.mean([(1 + HAIR_OVER_CROWN) - f * (1 + HAIR_OVER_CROWN - SF.EAR_BOTTOM) for f in BUN_FRAC]))
INNER_SHARE = 0.4               # hair_layers.INNER_SHARE (the ponytail's and the wavy groom's inner tier)
INNER_LIFT = 0.45               # hair_layers.INNER_LIFT
INNER_TIE_MM = (15.0, 40.0)     # the inner hair is at its own height within the first of these of the base, lowered past the second
SIDE_X_MM = 40.0                # DRAFT: the side sections start this far off the midline ...
SIDE_Y = SF.EAR_CANAL[1] + 0.06  # ... and ahead of this (about the ear's back edge, HH)

NEAR = RR.NEAR


def wavy_lift(paths, roots, hsdf, HR):
    """paths [m, nodes, 3] from their roots (tied hair). Each node within GONE_MM of the root raised along the skin's
    normal to the height of the wavy raised strands at the same arc length (blended as raised_roots.graft). Returns the
    raised paths and the heights before and after at 5, 10, 20, 45 mm (median, mm)."""
    from scipy.spatial import cKDTree
    D = np.load(RR.DATA)
    Q, qn, qs = D['X'].astype(float), D['n'], float(D['seg_mm']) * MM
    S_, K = Q.shape[:2]
    dq, _ = HR._sample(hsdf, Q.reshape(-1, 3))
    hq = dq.reshape(S_, K)                                                     # the wavy strands' height off the skin
    hq[np.arange(K)[None] >= qn[:, None]] = np.nan
    side = [np.where(Q[:, 0, 0] >= RR.AXIS_X)[0], np.where(Q[:, 0, 0] < RR.AXIS_X)[0]]
    kd = [cKDTree(Q[s_, 0]) for s_ in side]
    tq = np.arange(K) * qs
    out = paths.copy()
    seg = np.linalg.norm(np.diff(paths, axis=1), axis=2)
    arc = np.c_[np.zeros(len(paths)), np.cumsum(seg, 1)]
    w = 1 - RR._sm(RR.HELD_MM * MM, RR.GONE_MM * MM, arc)
    d0, g0 = HR._sample(hsdf, paths.reshape(-1, 3))
    d0 = d0.reshape(arc.shape); g0 = g0.reshape(paths.shape)
    g0 = g0 / np.maximum(np.linalg.norm(g0, axis=2, keepdims=True), 1e-9)
    for k in range(len(paths)):
        sd = int(roots[k, 0] < RR.AXIS_X)
        dd, jj = kd[sd].query(roots[k], k=NEAR); jj = side[sd][jj]
        ww = 1.0 / np.maximum(dd, 1.5 * MM); ww = ww / ww.sum()
        on = (arc[k] <= RR.GONE_MM * MM) & (arc[k] > 0)
        ht = sum(w_ * np.interp(arc[k, on], tq[:qn[j]], np.nan_to_num(hq[j, :qn[j]])) for w_, j in zip(ww, jj))
        raise_ = np.maximum(ht - d0[k, on], 0) * w[k, on]                     # (never lower: the stack may stand higher)
        out[k, on] += g0[k, on] * raise_[:, None]
    def heights(X):
        d_, _ = HR._sample(hsdf, X.reshape(-1, 3)); d_ = d_.reshape(arc.shape)
        return [round(float(np.median([np.interp(mm * MM, arc[k], d_[k]) for k in range(len(X))]) / MM), 1) for mm in (5, 10, 20, 45)]
    ref = [round(float(np.nanmedian([np.interp(mm * MM, tq[:qn[j]], hq[j, :qn[j]]) for j in range(S_)]) / MM), 1) for mm in (5, 10, 20, 45)]
    return out, dict(wavy_strands_mm_5_10_20_45=ref, before_mm=heights(paths), after_mm=heights(out))


# The face pieces at the temples, not at the part (John, 2026-12-03, on the gather's front view: "Fix this bad pill",
# circled at the part). The ponytail's kept section runs out from the part (part_lift.sections: |theta| 0.05 to 0.7,
# 25 mm deep at the part), which leaves a 10 mm strip of tied hair at the part between two arching face pieces: it
# stood up as a pill with a dark cleft each side. The bun's references leave the pieces out at the temple, in front
# of the ear (reference-bun2: two long tendrils from the temple; hair.com messy low buns: "pull out a couple of
# face-framing tendrils"; front_locks.py round 5: one section a side from the forehead's corner over the temple, 8 mm
# deep), and sweep the whole front, part and all, back to the bun.
TEMPLE_TH = (0.75, 1.35)        # rad round the head from the front: the forehead's corner to the front of the ear (DRAFT,
                                # by the creator's head: the ear's front edge is at about 1.4)
# How the pieces are sectioned (John, 2026-12-03: "Locks are too thin now fix the sectioning", then "Read more on proper
# sectioning of frontal locks on a bun or updo"). What the stylists do:
#   - the face frame is sectioned off first, before the rest is pulled back (hairfinder, updo with tendrils: "sectioning
#     off the future face-framing pieces before we pull everything else back");
#   - it is a strip along the hairline, not a block: "leave out about a quarter inch section around the front and sides"
#     (Nathan Rosenkranz, behindthechair, two updo how-tos); for tendrils that frame the face, the hair in front of the
#     ears, the region running from the temple past the ear (Mercer Street Salon: the front piece "two to three inches
#     wide", worked in "about half an inch wide" sections, each pulled forward at a slight diagonal toward the chin);
#   - the frame sits between the cheekbone and the jaw (Mandy, Sam Villa, layering and face framing);
#   - two front pieces a side, as much or as little as wanted, each twisted out away from the face (Hair Gang, face
#     frame wave); reference-bun2 shows two long and one shorter tendril a side.
# So: a strip STRIP_MM deep (half an inch, Mercer's working section; Rosenkranz's quarter inch is the wispy edge of a
# sleek twist and holds 0.2% of the hair on this scalp, whose edge is fine and sparse) along the hairline from the
# forehead's corner down in front of the ear to the sideburn (TEMPLE_TH), split along the hairline into PIECES pieces
# of equal hair, each curled on its own (pull_solve.wave_locks). On this head that is 152 mm of hairline a side and
# 1.2% of the hair. MEASURED on reference-bun2, the tendrils come to about 2.5% (2 to 3 a side, about 9 mm wide each):
# the strip holds half of that because the scalp field thins toward the hairline; flagged, not tuned.
TEMPLE_TH = (0.5, 1.55)         # rad round the head from the front: the forehead's corner to the sideburn in front of the ear
STRIP_MM = 12.7                 # half an inch (Mercer Street Salon's working section)
PIECES = 3                      # a side (reference-bun2: two long, one shorter; Mercer: half-inch sections across the front)
TEMPLE_DEPTH_MM = STRIP_MM


def temple_sections(B):
    """0: tied; 1, 2: the face-frame strip on her left and right (part_lift.sections' numbering by side)."""
    P = B['P']
    th = SF.theta(P)
    m = (B['inside_mm'] < STRIP_MM) & (np.abs(th) > TEMPLE_TH[0]) & (np.abs(th) < TEMPLE_TH[1])
    return np.where(m, np.where(P[:, 0] >= SF.AXIS[0], 1, 2), 0)


COL = {'inner': (0x3b, 0x6f, 0xd1), 'middle': (0xe0, 0xa3, 0x2c), 'side_r': (0x2c, 0xa0, 0x6e), 'side_l': (0x9b, 0x4f, 0xd0),
       'kept': (0xd8, 0x3a, 0x6a), 'base': (0x22, 0x22, 0x22)}


def inner_roots(B, tied):
    import stage_cache as SC
    return tied[SC.unit_hash(SC.point_keys(B['P'][tied]), 61) < INNER_SHARE]


def lower_inner(paths, hsdf, HR):
    """The inner hair laid closer to the skin: (1 - INNER_LIFT) of its height, eased back to its own near the base."""
    S_, N_ = paths.shape[:2]
    seg = np.linalg.norm(np.diff(paths, axis=1), axis=2)
    arc = np.c_[np.zeros(S_), np.cumsum(seg, 1)]
    to_base = arc[:, -1:] - arc
    d, g = HR._sample(hsdf, paths.reshape(-1, 3))
    d = d.reshape(S_, N_); g = (g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)).reshape(paths.shape)
    w = INNER_LIFT * PF.sm(INNER_TIE_MM[0] * MM, INNER_TIE_MM[1] * MM, to_base) * PF.sm(0.0, 3 * MM, arc)
    down = np.maximum(d - PS.ROD['clear_mm'] * MM, 0) * w
    return paths - g * down[..., None]


def groups(B, R):
    """A name per root: kept, inner, middle, side_r, side_l (tied roots only past kept)."""
    P = B['P']
    g = np.array(['middle'] * len(P), dtype=object)
    tied, kept = R['tied'], R['kept']
    g[kept] = 'kept'
    inner = inner_roots(B, tied)
    side = tied[(np.abs(P[tied, 0] - SF.AXIS[0]) > SIDE_X_MM * MM) & (P[tied, 1] < SIDE_Y)]
    g[side] = np.where(P[side, 0] < SF.AXIS[0], 'side_r', 'side_l')      # (x < 0: her right)
    g[inner] = 'inner'
    return g


def coded(B, paths, g, out, head, C, size=600, hairs=None, name='bun-gather-coded'):
    """The design-colour pass: each group's flat colour, modulated by the clay shading so the form still reads."""
    import gzip
    from PIL import Image
    import render as RD
    RD.HEAD_CLOUD = SF.load_head(head)
    RD.SCALP_F = B['F']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    H = np.maximum(B['hairs'] if hairs is None else hairs, 1e-3)
    orig_depth = PL.with_depth(RD, B['surf'])
    base_shade = RD.shade
    cols = np.array([COL[k] for k in g], float) / 255.0
    lin = cols ** 2.2

    def tinted(P_, T_, along, fwd, mode, sh, sky=None, child=None):
        c = base_shade(P_, T_, along, fwd, 'clay', sh, sky=sky, child=child)
        lum = c.mean(1, keepdims=True)
        return lum / max(float(np.percentile(lum, 95)), 1e-6) * 0.9 * lin[child]
    RD.shade = tinted
    rows = []
    for box, azs in (((-0.75, 0.75, -0.25, 1.15), (0, 60, 90, 150, 180)), ((-0.45, 0.45, 0.2, 0.95), (120, 150, 180, 210))):
        row = []
        for az in azs:
            cv = RD.Canvas(size, az, box)
            PL.DEPTH['px'] = cv.px
            bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
            img = RD.render_hair(cv, paths, 'full', bg, zb, H)
            i, j, z, ok = cv.project(C[None])                               # the base's centre, a dark cross
            if ok[0]:
                img[max(j[0] - 6, 0):j[0] + 7, i[0]] = 0; img[j[0], max(i[0] - 6, 0):i[0] + 7] = 0
            row.append((RD.to_srgb(img) * 255).astype(np.uint8))
        rows.append(np.concatenate(row, 1))
    RD.shade = orig_depth
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=235) for r in rows]
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(out, name + '.png'))


def main():
    a = sys.argv[1:]
    head, out = a[0], a[1]
    os.makedirs(out, exist_ok=True)
    PF.HEAD = head
    PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import front_locks as FL
    FL.install()
    PL.install()
    PL.TIE_Z = BUN_Z
    PL.sections = temple_sections
    PS.PIECES = PIECES
    t0 = time.time()
    B = PF.build(head)
    tm = dict(field_s=round(time.time() - t0, 1))
    # the base: on the midline at BUN_Z, its disc square to the skin's normal (the bun sits on the head, not hung)
    import root_solve as RS
    T, nT = PL.tie_point(B)
    sec = PL.sections(B)
    tied = np.where(sec == 0)[0]
    radius = np.sqrt(B['hairs'][tied].sum() * RS.HR.HAIR_AREA_MM2 / PS.TIE_PACKING / np.pi) * MM
    C = T + nT * (radius + PS.TIE_GAP_MM * MM)
    PS.TIE = dict(c=C, t=nT)
    print('bun base z %.3f, radius %.1f mm, normal %s' % (C[2], radius / MM, np.round(nT, 3)), file=sys.stderr)
    t1 = time.time()
    R = PS.rods(B, head, cache, n_guides=int(a[a.index('--guides') + 1]) if '--guides' in a else None,
                passes=int(a[a.index('--passes') + 1]) if '--passes' in a else None)
    tm['rods_s'] = round(time.time() - t1, 1)
    t2 = time.time()
    paths = PS.children(B, R)
    tm['children_s'] = round(time.time() - t2, 1)
    tied, kept = R['tied'], R['kept']
    hsdf = R['sdf']; HR = R['HR']
    paths[tied], lift_rep = wavy_lift(paths[tied], B['P'][tied], hsdf, HR)
    inn = inner_roots(B, tied)
    paths[inn] = lower_inner(paths[inn], hsdf, HR)
    def h_at(ii):                                                            # median height off the skin at 5, 10, 20, 45 mm
        X = paths[ii]; seg = np.linalg.norm(np.diff(X, axis=1), axis=2); arc = np.c_[np.zeros(len(X)), np.cumsum(seg, 1)]
        d_ = HR._sample(hsdf, X.reshape(-1, 3))[0].reshape(arc.shape)
        return [round(float(np.median([np.interp(mm * MM, arc[k], d_[k]) for k in range(len(X))]) / MM), 1) for mm in (5, 10, 20, 45)]
    top_ = np.setdiff1d(tied, inn)
    lift_rep['top_mm_5_10_20_45'] = h_at(top_); lift_rep['inner_mm_5_10_20_45'] = h_at(inn)
    for i in kept:                                                           # the face pieces: the wavy strands as they are
        sg_i = float(np.linalg.norm(paths[i, 1] - paths[i, 0]))             # (ponytail_render.resample: even steps)
        paths[i] = RR.graft(paths[i][None].copy(), np.array([paths.shape[1]]), B['P'][i][None], sg_i, hsdf, sample=HR._sample)[0][0]
    print('wavy lift', lift_rep, file=sys.stderr)
    g = groups(B, R)
    # gauges: the pull's own, the stack, the groups, and the lift at the hairline (the even lift must survive the move)
    rep = dict(R['report'], stack=R.get('stack'), wavy_lift=lift_rep, timing=tm,
               base=dict(z=round(float(C[2]), 3), y=round(float(C[1]), 3), radius_mm=round(float(radius / MM), 1),
                         bun_z_measured=round(BUN_Z, 3)),
               groups={k: int((g == k).sum()) for k in COL if k != 'base'}, temple_depth_mm=TEMPLE_DEPTH_MM)
    rep['groups_hair_share'] = {k: round(float(B['hairs'][g == k].sum() / B['hairs'].sum()), 3) for k in rep['groups']}
    json.dump(rep, open(os.path.join(out, 'bun-gather.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'bun-gather-paths.npz'), paths=paths.astype(np.float32), groups=g.astype(str),
                        base=C, normal=nT, radius=radius)
    print(json.dumps(rep, default=float))
    t3 = time.time()
    coded(B, paths, g, out, head, C)
    if '--quick' not in a:
        PS.render(B, paths, out, head, name='bun-gather-clay')
    tm['render_s'] = round(time.time() - t3, 1)
    print('timing', tm, file=sys.stderr)


if __name__ == '__main__':
    main()
