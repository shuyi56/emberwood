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
SIDE_Y = SF.EAR_CANAL[1] + 0.06  # the ear-to-ear parting: over the top behind the ear's back edge (HH)
# The three sections (ghd, twisted low knot: "Split the whole head into three sections, and tie the middle section into
# a pony"; "Split one of the side sections into two. Take the section nearest the bun and twist backwards, looping over
# the bun ... the remaining piece ... looping under the bun"; the other side under first, then over). The split is the
# ear-to-ear parting ghd's own first step takes ("a large section from ear to ear"): the back is the middle section,
# the hair ahead of it is the two sides, parted down the centre. On this scalp the middle holds about 65% of the hair
# and each side about 17%: not thirds by hair, thirds by section. (r1 to r9 also kept the sides 40 mm off the midline,
# SIDE_X_MM, which left them 7% each and sent the front top hair to the base.) Each side is split front and rear into
# equal hair. Each piece is drawn back to its own gather, GATHER_BACK_MM behind its rearmost roots on the way to the
# bun's edge it loops round (OVER/UNDER, in the bun's plane from the base: DRAFT, from the photo's bun, 0.64 x 0.52
# heads), where the hand holds it and the twist starts.
GATHER_BACK_MM = 15.0           # DRAFT: a hand's hold behind the section (a finger's width or so)
EDGE_MM = dict(over=(35.0, 40.0), under=(35.0, -40.0))     # (to the piece's own side, up) from the base: where it meets the bun
PIECE = ('middle', 'side_r_rear', 'side_r_front', 'side_l_rear', 'side_l_front')
# THE SECTIONS, LEFT, MIDDLE AND RIGHT (John, 2026-12-03: "Why is the hair not pulled as one volume"; research.md 7.5).
# ghd's three sections are a middle and two sides ("Split one of the side sections into two"); Matrix's low twisted
# knots brush everything "toward back section and create three ponytails at the nape", right, centre and left. The side
# section is the cosmetology side section: the hair below the parietal ridge ("parting lines on each side of the head
# just along the parietal ridge", the widest part of the head; hairfinder's 7-section parting) and in front of the
# ear-to-ear parting "just behind the ears" (SIDE_Y). The middle is the top between the ridges and the whole back.
# Each side is brushed back over the ear to the bun's front edge, where it is split into its two pieces and the twist
# starts (the photo shows no rope on the head: the side sheet covers the ear to 0.03 heads above the lobe and enters
# the bun along about 96 mm, 0.05 to 0.42 heads above the lobe). r1 to r10 split front and back at the ear-to-ear
# parting and gathered each front piece on the top of the head, 67 to 100 mm above the base: five pulls, humps on the
# crown and bare ears (w8, rejected by John). --ear-parting keeps that split.
EAR_PARTING = False
SIDES_TO_NAPE = True            # the side sections run back to the nape below the parietal ridge (Matrix: "three
#                                 ponytails at the nape", right, centre, left): 18% of the tied hair a side, 9% a twist
#                                 piece, which lies 22.5 x 9 mm at packing 0.165 pulled flat 2.5 to 1: the photo's twist
#                                 bands are 22 to 30 mm wide. (Stopped at the ear-to-ear parting, hairfinder's side
#                                 section: 3.4% a side, 6 mm twists, and a 137 mm middle coil: w9, rejected by self)
RIDGE_BIN_MM = 6.0
SIDE_GATHER_MM = dict(over=(43.0, 25.0), under=(49.0, -9.0))   # DRAFT: (to its side, up) mm from the base in the bun's
#                                 plane: on the coil's rim (outer radius 56 mm, bun_wind w8), 30 deg above level (over)
#                                 and 10 below (under), inside the photo's entry run of -13 to +68 mm about the base's height
ROUTE = {'side_r_rear': 'over', 'side_r_front': 'under', 'side_l_rear': 'under', 'side_l_front': 'over'}


def ridge_z(B, y):
    """The parietal ridge's height at front-back place y: where the head is widest (largest |x| on the scalp)."""
    H = SF.load_head(PF.HEAD)
    b = RIDGE_BIN_MM * MM
    out = np.zeros(len(y))
    edges = np.arange(H[:, 1].min(), H[:, 1].max() + b, b)
    zr = []
    for lo in edges:
        m = (H[:, 1] >= lo) & (H[:, 1] < lo + b) & (H[:, 2] > SF.EAR_BOTTOM)
        zr.append(H[m][np.argmax(np.abs(H[m, 0] - SF.AXIS[0])), 2] if m.sum() > 20 else np.nan)
    zr = np.array(zr); ok = ~np.isnan(zr)
    from scipy.ndimage import gaussian_filter1d
    zs = gaussian_filter1d(np.interp(edges, edges[ok], zr[ok]), 2.0)
    return np.interp(y, edges + 0.5 * b, zs)


def piece_labels(B, tied):
    """Each tied root's piece (index into PIECE)."""
    P = B['P'][tied]; h = B['hairs'][tied]
    lab = np.zeros(len(tied), int)
    side = P[:, 1] < SIDE_Y
    if not EAR_PARTING:
        side = P[:, 2] < ridge_z(B, P[:, 1])
        if not SIDES_TO_NAPE:
            side &= P[:, 1] < SIDE_Y
    for sd, (rear, front) in ((-1, (1, 2)), (1, (3, 4))):               # (x < 0: her right)
        m = np.where(side & (np.sign(P[:, 0] - SF.AXIS[0] + 1e-12) == sd))[0]
        o = m[np.argsort(P[m, 1])]
        half = np.searchsorted(np.cumsum(h[o]), h[o].sum() / 2)
        lab[o[:half]] = front; lab[o[half:]] = rear
    return lab


def piece_ties(B, tied, C, nT, T, HR):
    """pull_solve.TIES: the base, then each side piece's gather (see the sections' note)."""
    surf = B['surf']
    lab = piece_labels(B, tied)
    ex = np.array([1.0, 0.0, 0.0]); up = PF.unit(np.array([0, 0, 1.0]) - nT[2] * nT)
    ties = [dict(c=C, t=nT, T=T)]
    for k in range(1, 5):
        name = PIECE[k]; sd = -1 if '_r_' in name else 1
        P = B['P'][tied[lab == k]]; w = B['hairs'][tied[lab == k]]
        e = EDGE_MM[ROUTE[name]] if EAR_PARTING else SIDE_GATHER_MM[ROUTE[name]]
        edge = C + (ex * sd * e[0] + up * e[1]) * MM
        U0 = PF.unit((P * w[:, None]).sum(0) / w.sum() - SF.CENTRE); U1 = PF.unit(edge - SF.CENTRE)
        om = np.arccos(np.clip(U0 @ U1, -1, 1)); t = np.linspace(0, 1, 400)[:, None]
        Ua = PF.unit(np.sin((1 - t) * om) / np.sin(om) * U0 + np.sin(t * om) / np.sin(om) * U1)
        line = surf.point(Ua)
        # (ear parting: a hand's hold behind the section; three sections: at the bun's edge itself)
        i = int(np.argmax(line[:, 1] > np.percentile(P[:, 1], 95) + GATHER_BACK_MM * MM)) if EAR_PARTING else len(line) - 6
        G = line[i]; n = surf.normals(Ua[i][None])[0]
        ax = PF.unit(line[i + 5] - line[i]); ax = PF.unit(ax - (ax @ n) * n)
        r = np.sqrt(w.sum() * HR.HAIR_AREA_MM2 / PS.TIE_PACKING / np.pi) * MM
        ties.append(dict(c=G + n * (r + BASE_OFF_MM * MM), t=ax, T=G, name=name, edge=edge, route=ROUTE[name]))
    return ties

NEAR = RR.NEAR


def lifted_start(Xs, roots, hsdf, HR):
    """pull_solve.TIED_LIFT: the taut paths [G, M, 3] with the root stood up to the wavy raised strands' height (the
    NEAR nearest on the same side of the part, by arc length), full to HELD_MM and gone by GONE_MM, and none within
    40 mm of the base. This is the solve's START and the set's shape, not the result: pull_solve holds it only over
    the set and lays the lengths itself. (Pushed onto the solved hair afterwards, as gather r2 to r5 did, every hair
    made a 20 mm hump and dived back to the skin by 100 mm: pull-debug/diagnosis.md.)"""
    from scipy.spatial import cKDTree
    D = np.load(RR.DATA)
    Q, qn, qs = D['X'].astype(float), D['n'], float(D['seg_mm']) * MM
    S_, K = Q.shape[:2]
    hq = HR._sample(hsdf, Q.reshape(-1, 3))[0].reshape(S_, K)
    side = [np.where(Q[:, 0, 0] >= RR.AXIS_X)[0], np.where(Q[:, 0, 0] < RR.AXIS_X)[0]]
    kd = [cKDTree(Q[s_, 0]) for s_ in side]
    tq = np.arange(K) * qs
    out = Xs.copy()
    seg = np.linalg.norm(np.diff(Xs, axis=1), axis=2)
    arc = np.c_[np.zeros(len(Xs)), np.cumsum(seg, 1)]
    to_base = arc[:, -1:] - arc
    w = (1 - RR._sm(RR.HELD_MM * MM, RR.GONE_MM * MM, arc)) * PF.sm(10 * MM, 40 * MM, to_base)
    d0, g0 = HR._sample(hsdf, Xs.reshape(-1, 3))
    d0 = d0.reshape(arc.shape); g0 = g0.reshape(Xs.shape)
    g0 = g0 / np.maximum(np.linalg.norm(g0, axis=2, keepdims=True), 1e-9)
    for k in range(len(Xs)):
        sd = int(roots[k, 0] < RR.AXIS_X)
        dd, jj = kd[sd].query(roots[k], k=NEAR); jj = side[sd][jj]
        ww = 1.0 / np.maximum(dd, 1.5 * MM); ww = ww / ww.sum()
        ht = sum(w_ * np.interp(arc[k], tq[:qn[j]], hq[j, :qn[j]]) for w_, j in zip(ww, jj))
        out[k] += g0[k] * (np.maximum(ht - d0[k], 0) * w[k])[:, None]
    out[:, 0] = Xs[:, 0]; out[:, -1] = Xs[:, -1]
    return out


def height_along(paths, hsdf, HR, at=(10, 20, 40, 60, 80, 100, 120)):
    """Median height off the skin (mm) at these mm along each hair from its root."""
    seg = np.linalg.norm(np.diff(paths, axis=1), axis=2); arc = np.c_[np.zeros(len(paths)), np.cumsum(seg, 1)]
    d = HR._sample(hsdf, paths.reshape(-1, 3))[0].reshape(arc.shape)
    return {int(mm): round(float(np.median([np.interp(mm * MM, arc[k], d[k]) for k in range(len(paths)) if arc[k, -1] > mm * MM]) / MM), 1) for mm in at}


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
# LOOSEN (EXPERIMENTAL, --slack): stylists loosen a messy bun after pinning ("pinch and pull the hair around the bun
# to add volume", hair.com; "tug the hair at the crown", makeup.com): hair drawn back out of the base, so a hair is
# longer than its taut way. No source gives an amount, and the photos' 3/4 views do not show the skull to measure the
# volume against. A hair of length L with dL of slack bows about sqrt(3/8 L dL): 137 mm with 3% bows about 12 mm.
BASE_OFF_MM = 4.0               # DRAFT: the ring's plane off the skin (pull_solve.TIE_GAP_MM plus the nape hair passing under it)
PIECES = 3                      # a side (reference-bun2: two long, one shorter; Mercer: half-inch sections across the front)
TEMPLE_DEPTH_MM = STRIP_MM


def temple_sections(B):
    """0: tied; 1, 2: the face-frame strip on her left and right (part_lift.sections' numbering by side)."""
    P = B['P']
    th = SF.theta(P)
    m = (B['inside_mm'] < STRIP_MM) & (np.abs(th) > TEMPLE_TH[0]) & (np.abs(th) < TEMPLE_TH[1])
    return np.where(m, np.where(P[:, 0] >= SF.AXIS[0], 1, 2), 0)


COL = {'inner': (0x3b, 0x6f, 0xd1), 'middle': (0xe0, 0xa3, 0x2c), 'side_r_rear': (0x2c, 0xa0, 0x6e), 'side_r_front': (0x8f, 0xd1, 0x3a),
       'side_l_rear': (0x9b, 0x4f, 0xd0), 'side_l_front': (0x2f, 0xc4, 0xd6),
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
    g[inner] = 'inner'
    lab = piece_labels(B, tied)
    for k in range(1, 5):                                                # (a side piece is one design part, inner and top)
        g[tied[lab == k]] = PIECE[k]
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
        # (capped: hair standing clear of the head, a rope of the bun, is lit far over the 95th percentile and washed
        #  its colour out to a pale pink)
        return np.minimum(lum / max(float(np.percentile(lum, 95)), 1e-6), 1.1) * 0.9 * lin[child]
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
    # the base: an elastic's ring lying flat on the head. The hair comes to it over the skin from all round and passes
    # out through it along the skin's normal (ghd: the middle section tied in a ponytail, then wound into the bun), so
    # the ring's disc is parallel to the skin and sits BASE_OFF_MM off it. (r2 to r5 put the disc's centre a radius
    # off the skin, 14.9 mm: pull_solve's place for a hanging tail's upright disc. With this axis that left the whole
    # disc in the air and the hair climbing to it as a cone: the peg. r6 turned the axis down the nape instead and the
    # hair, arriving from all round, turned 91 deg at the base, 135 at p90: rejected by self.)
    C = T + nT * BASE_OFF_MM * MM
    PS.TIE = dict(c=C, t=nT)
    global EAR_PARTING
    EAR_PARTING = '--ear-parting' in a
    if '--one-tie' not in a:                                        # (r1 to r9: every tied hair to the base)
        PS.TIES = piece_ties(B, tied, C, nT, T, RS.HR)
        PS.TIE_LABEL = piece_labels
        for t_ in PS.TIES[1:]:
            print('gather %-13s %-5s at' % (t_['name'], t_['route']), np.round(t_['T'], 3), 'axis', np.round(t_['t'], 2), file=sys.stderr)
    # --taut (John, 2026-12-04: "Something is wrong with how you gather the hair rethink foundation", "Why are these lines
    # not converging"; research.md 7.11): tied hair is under tension and lies on the head; the loose groom's blow-dry
    # lift is NOT carried into it. With the lift the head hair's surface stood 18 to 21 mm off the skin from 85 mm out
    # and stepped down 17 mm before the bun. The fullness left is the stack (the hair's own count over its packing),
    # which thickens toward the tie. Overrides John's earlier "Start working from our current lifted roots" for the
    # tied hair; the face pieces left out keep their lift.
    PS.TIED_LIFT = None if '--taut' in a else lifted_start
    # THE STACK (John, 2026-12-03, "Go ahead"): the fullness between the crown and the bun is the hair's own thickness,
    # flux through the cut x one hair's section / packing (docs/hair/ponytail-recipe.md step 6). The packing is loose hair
    # over the head, 0.165 (groom.py PACKING, CALIBRATED; the photo's bun itself measures 0.17), and the sides keep their
    # whole stack: the ponytail's STACK_SIDES 0.15 is its hand pulling the sides sleek, which a loosened low bun does not
    # have (ghd: "loosen"; Modern Salon: "pinch and pull the hair around the bun"). No cap but the flux's own.
    if '--sleek-stack' not in a:
        PS.STACK_PACKING = PF.PHI_LOOSE
        PS.STACK_SIDES = 1.0
        PS.STACK_MAX_MM = 40.0
    if '--slack' in a:                                              # EXPERIMENTAL: the loosened pull (see LOOSEN)
        PS.SLACK = float(a[a.index('--slack') + 1])
    print('bun base z %.3f, radius %.1f mm, %.1f mm off the skin' % (C[2], radius / MM, BASE_OFF_MM), file=sys.stderr)
    t1 = time.time()
    R = PS.rods(B, head, cache, n_guides=int(a[a.index('--guides') + 1]) if '--guides' in a else None,
                passes=int(a[a.index('--passes') + 1]) if '--passes' in a else None)
    tm['rods_s'] = round(time.time() - t1, 1)
    t2 = time.time()
    paths = PS.children(B, R)
    tm['children_s'] = round(time.time() - t2, 1)
    tied, kept = R['tied'], R['kept']
    hsdf = R['sdf']; HR = R['HR']
    inn = inner_roots(B, tied)
    top_ = np.setdiff1d(tied, inn)
    before_inner = height_along(paths[inn], hsdf, HR)
    paths[inn] = lower_inner(paths[inn], hsdf, HR)
    lift_rep = dict(top_mm_along=height_along(paths[top_], hsdf, HR), inner_mm_along=height_along(paths[inn], hsdf, HR),
                    inner_before_lowering=before_inner)
    # the approach to the base: the tied guides' height off the skin over their last 25 mm, and the sharpest turn there
    G_ = len(R['gid']); kn = R['knode'][:G_]; Xg = R['Xg']
    ap = np.array([HR._sample(hsdf, Xg[q, max(kn[q] - 8, 1):kn[q] + 1])[0].max() for q in range(G_)]) / MM
    def turn(q):
        v = PF.unit(np.diff(Xg[q, max(kn[q] - 8, 0):kn[q] + 1], axis=0))
        return np.degrees(np.arccos(np.clip((v[1:] * v[:-1]).sum(1), -1, 1))).max() if len(v) > 1 else 0.0
    tn = np.array([turn(q) for q in range(G_)])
    lift_rep['approach_off_skin_mm_p50_p90'] = [round(float(v), 1) for v in np.percentile(ap, [50, 90])]
    lift_rep['sharpest_turn_per_3mm_before_base_deg_p50_p90'] = [round(float(v)) for v in np.percentile(tn, [50, 90])]
    print('lift', lift_rep, file=sys.stderr)
    g = groups(B, R)
    # gauges: the pull's own, the stack, the groups, and the lift at the hairline (the even lift must survive the move)
    rep = dict(R['report'], stack=R.get('stack'), lift=lift_rep, timing=tm,
               base=dict(z=round(float(C[2]), 3), y=round(float(C[1]), 3), radius_mm=round(float(radius / MM), 1),
                         bun_z_measured=round(BUN_Z, 3)),
               groups={k: int((g == k).sum()) for k in COL if k != 'base'}, temple_depth_mm=TEMPLE_DEPTH_MM)
    rep['groups_hair_share'] = {k: round(float(B['hairs'][g == k].sum() / B['hairs'].sum()), 3) for k in rep['groups']}
    json.dump(rep, open(os.path.join(out, 'bun-gather.json'), 'w'), indent=1, default=float)
    extra = {}
    if PS.TIES is not None:                                          # (what bun_build.py winds the bun from)
        extra = dict(tied=tied, lab=R['lab'], ring=R['pts'], head_paths=R['head_paths'].astype(np.float32), hairs=B['hairs'],
                     tie_c=np.array([t_['c'] for t_ in PS.TIES]), tie_t=np.array([t_['t'] for t_ in PS.TIES]),
                     tie_edge=np.array([t_.get('edge', C) for t_ in PS.TIES]), pieces=np.array(PIECE))
    np.savez_compressed(os.path.join(out, 'bun-gather-paths.npz'), paths=paths.astype(np.float32), groups=g.astype(str),
                        base=C, normal=nT, radius=radius, **extra)
    print(json.dumps(rep, default=float))
    t3 = time.time()
    coded(B, paths, g, out, head, C)
    if '--quick' not in a:
        PS.render(B, paths, out, head, name='bun-gather-clay')
    tm['render_s'] = round(time.time() - t3, 1)
    print('timing', tm, file=sys.stderr)


if __name__ == '__main__':
    main()
