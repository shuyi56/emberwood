"""The bun wound from the head's own hair, in a stylist's order (research.md section 7; John, 2026-12-03: "the steps
should begin with the roots and pulling back and sectioning like a stylists", then "Do the work").

Steps 1 to 3 (roots, sections, pull back) and the ties are bun_gather.py's (gather r10): every tied hair runs from its
root over the head to its section's tie. This script carries each of those hairs on past its tie for the length it has
left, as the stylist's hands move it (ghd twisted low knot):

  4. the middle pony, tied at the base;
  5. "gently twist and wind the middle pony around into a loose bun, secure with a grip": the pony leaves the elastic
     along the skin's normal (the post), then winds round that post as a coil whose turns lie side by side, each turn
     outside the last by the lock's thickness (a lock wound round its own base: MetaHuman's bun node, one centre curve
     twisted round the input point, then filled). The lock's section is a flat ellipse WIDTH_OVER_THICK wide to thick,
     its width standing off the head, its area the hair still in it at PACKING; it tapers as hairs end. Every hair keeps
     its place in the lock's section from the tie and turns with the lock's twist. The last TUCK_MM tucks under and is
     pinned;
  6. the sides: "take the section nearest the bun and twist backwards, looping over the bun. Secure with a grip at the
     other side", the other piece "looping under"; on the other side under first, then over. Each side piece is a
     twisted rope from its own gather, laid on whatever lies beneath it (the head's hair, the coil, the pieces laid
     before it), over the coil's top face or round under its rim to the other side, then on round the rim for the
     length it has left; its end tucks in and is pinned.

Every hair in the result is one path from its root to its end, so the bun's hair is the head's hair (gauge:
bun_continuity's question answered by construction; here the hair counted through cuts of each lock against the hairs
tied into it, and each hair's drawn length against its own).

  8. pin it and let it settle into one mass (bun_settle.py, with --dome BLOCK/bun-block.npz, the photo's bun measured
     by bun_block.py --fit).

    python3 tools/hair/bun_wind.py HEAD GATHER/bun-gather-paths.npz OUT --field-cache DIR --cache DIR [--quick]
        [--dome BLOCK/bun-block.npz]
      OUT/bun-wind-coded.png     design colours: the middle pony and coil, each side piece, the face pieces
      OUT/bun-wind-clay.png      clay (not with --quick)
      OUT/bun-wind-section.png   section cuts: midline, 30 mm to her left, level through the base; and the coil's axis
      OUT/bun-wind.json          gauges, the photo outline from its camera, pins, timing
      OUT/bun-wind-paths.npz     every strand root to end, its piece, its hairs

Stages cached (stage_cache): the field, the body's distance field, the coil's map (the skin under the base as a grid),
the coil ('coil', keyed on the gather and the coil's settings), each side piece in its order ('sides').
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
import bun_block as BK  # noqa: E402

MM = SF.MM
HAIR_AREA_MM2 = 0.00385         # one hair's section, 70 um (root_solve.HR.HAIR_AREA_MM2)
BUN_HAIR_CM3 = 100.0            # bun_block --fit (k3): the hair the photo's bun holds past the ties, at its packing 0.17
HAIR_MM = None                  # derived: BUN_HAIR_CM3 / the tied section + this gather's mean way over the head (the rule
#                                 that gave 428 mm with the old gather's 85 mm way; the one-sheet pull's way is 131 mm, so
#                                 475 mm: John chose "Lengthen to 47.5 cm", 2026-12-03). The old value, with its note:
HAIR_MM_K3 = 428.0                 # bun_block --fit (k3): the length the photo's bun needs from this scalp (John chose "Match
#                                 the photo, longer hair", 2026-12-03)
PACKING = 0.165                 # loose hair (ponytail_flow.PHI_LOOSE, CALIBRATED); the photo's whole bun measures 0.17
WIDTH_OVER_THICK = 1.0          # a twisted lock is round (a rope); the 2.5 of knotted-bun-research.md is the loosened
#                                 ribbon, the loosen step's (with 2.5 here the coil stood 59 mm tall round a 37 mm post and
#                                 left a crater in its middle: w3, rejected by self)
STEM_PACKING = 0.5              # the post the first wrap goes round is the pony just past its elastic, still packed as in
#                                 the tie (pull_solve.TIE_PACKING: "a tie packs to about 0.5"). Taken at the loose 0.165
#                                 the post was 19 mm in radius, the first wrap 38 mm out used 288 mm of hair, more than
#                                 the middle's median 261 mm left, so few hairs reached the crown: the coil rose 5 mm and
#                                 the bun came out 28 mm shallow at the rear (w10, rejected by John: "Yes fix")
CLIMB_DEG = 120.0               # each turn's step, out from the axis (0) toward up off the head (90): a round rope laid on
#                                 the turn before it and the post's top settles in their groove, close packed: 60 deg past
#                                 square. The coil comes out a dome two ropes deep and three wide, as the photo measures
#                                 (depth 65 to 75 mm, width 126: bun_block k3)
TWIST_PITCH_MM = 380.0          # MEASURED (rough, by eye on reference-bun2's loops): the strands lie within about 12 deg of
#                                 their loop's line on loops 22 to 30 mm wide: pitch = pi x 26 / tan 12 deg = 384 mm, one
#                                 turn of twist over the pony's length
STEP_MM = 3.0
LEAD_MM = 30.0                  # DRAFT: the pony's rise off the elastic before it turns into the first wrap (its own radius
#                                 and a little: a lock bends no tighter than its thickness)
GAP_MM = 1.0                    # the coil's lower edge over the head's hair under it
SPIN = 1.0                      # DRAFT: the wrap's hand, counter-clockwise seen from behind (from her right to her left
#                                 across the bottom); the photo does not show which
START_DEG = -90.0               # the wrap starts below the base: the twisted pony hangs before the hand lifts it round
TUCK_MM = 30.0                  # the end tucked under the last turn and pinned (ghd: "secure with a grip")
SIDE_ORDER = ('side_r_rear', 'side_r_front', 'side_l_rear', 'side_l_front')     # ghd: one side over then under, the
#                                 other side under first, then over (bun_gather.ROUTE)
SIDE_LEAD_MM = 20.0
SIDE_W_OVER_T = 2.5             # step 7, loosened: a side piece pulled flat over the bun, 2 to 3 times wider than thick
#                                 (knotted-bun-research.md section 1; ghd: "loosen"); 14.8 mm round becomes 23 x 9.4 mm, the
#                                 photo's bands measure 22 to 30 mm wide
LOOPS = 5                       # step 7: loops pulled out of the coil (reference-bun2: 4 to 5 bands seen; Modern Salon:
#                                 "pinch and pull the hair around the bun"; StyleCraze: "pull on sections for volume")
LOOP_PULL_MM = 20.0             # MEASURED: how far out the loops come, from the coil's own outline against the photo's from
#                                 the same camera (w6: rear 0.689 against 0.785 heads, 21 mm; top 0.300 against 0.370, 15 mm)
LOOP_LEN_MM = 70.0              # DRAFT: a loop's length along the lock (a pinch between finger and thumb, pulled)
SIDE_TUCK_MM = 20.0
PRESS_PACKING = 0.5             # hair held flat under the pinned bun packs as in a tie (pull_solve.TIE_PACKING)
PRESS_R_MM = 60.0               # the bun's footprint: coil outer radius 56 mm (w8) and a little
PRESS_FADE_MM = 20.0            # DRAFT: eased out past the footprint over this
LOOPS_N = 4                     # Oprah, "The Undone Chignon": "Divide the tail into four sections"; a quarter of the tail at loose
#                                 packing is a 24 mm round, inside reference-bun2's bands (22 to 30 mm)
LOOP_OFF_MM = 0.0   # (28: four small coils of their own, 4 to 7.7 turns each, towers 115 to 128 mm tall: w20, rejected by self)
LOOP_RINGS = 1   # (2: two sections each on an inner and an outer ring; the inner two stacked 3.4 to 4 turns each, 108 to 149 mm tall: w21, rejected by self. Now every section spirals out from the inner radius to the outer, LOOP_CLIMB_DEG)
LOOP_CLIMB_DEG = 0.0            # a section's second turn lies OUTSIDE its first, on the head (a flat spiral): the bun's room is two
#                                 ropes wide and about three deep, and four spirals of 1.6 turns fill it 3.2 deep
LOOP_RINGS_OLD = 2                  # the sections wind round the shared base in this many rings, inner first: four 24 mm ropes of 355 mm
#                                 are 626 cm3, the photo's dome 587: they fill it two ropes wide and about three deep
R0_SET = None                   # a loop's first-wrap radius (set per loop)
LOOP_OFF_OLD_MM = 28.0              # DRAFT: each section's loop centre from the base ("twist and wind hair up near the base of your
#                                 pony"): the loop's own first-wrap radius (19 mm) and a little, so the four touch round the
#                                 base and their outer edges reach the photo's bun radius (59 to 63 mm)
# --- the ball wind (--ball, w24): each section wound like yarn on a ball, a tilted ring round the base that walks round as it
# winds, lying on whatever is under it along the line from the bun's middle. (Four flat spirals, w22/w23, stacked as three
# discs along the axis: a drum, no band crossing the bun's face. rejected by self.) herhairdo: "loop each one into a C-shape
# and pin it close to the base"; the photo's bands cross the face of the bun at angles to each other.
BALL_AXES_MM = (63.3, 58.8, 75.3)   # MEASURED: the photo's bun as a dome (bun_block, block-k3): half width, half height, depth
BALL_IN_TOP_DEG, BALL_RIM_DEG, BALL_OUT_TOP_DEG = 25.0, 82.0, 18.0     # DRAFT, experimental: the arms' ends, from the bun's axis
BALL_TILT_DEG = 35.0            # DRAFT, experimental: the ring's own axis leans this far off the bun's axis, toward its section's side
BALL_RING_DEG = 50.0            # DRAFT, experimental: the ring's half angle: it runs from 5 deg over the head to 15 deg past the apex
BALL_WALK = 1.0                 # the ring's axis walks round by one rope's width each turn (so a turn lies beside the last, as yarn)
# --- waves in the lengths (--waves; John, 2026-12-04: "add waves as well"; research.md 7.17 step 1: curled first)
WAVE_PITCH_MM = 31.0            # MEASURED: reference-bun2's surface wave, pitch 30 to 40 px of a 247 px head = 27 to 35 mm
WAVE_AMP_MM = 3.0               # DRAFT, experimental: a 1 in iron's curl (herhairdo) drawn nearly flat by the twist; uses 9% of length
WISP_MM = 57.0                  # MEASURED: reference-bun2's nape wisps hang 0.26 heads below the bun (research.md, 247 px head; 0.26 x 219)
WISP_CLEAR_MM = 15.0            # DRAFT: the ends first go straight out of the bun this far, then turn to hang (Oprah: "leaving the ends out")
WISP_SHARE = 0.08               # DRAFT, experimental: the share of a section's hair (its longest) that hangs out as a wisp
WISP_TUFT = 0.6                 # DRAFT, experimental: a wisp's hairs drawn together toward its centre line (ends gathered in the pin)
WISP_WAVE_AMP_MM = 6.0          # DRAFT, experimental: a free end re-curled on a 1 in iron (herhairdo), half its 12.7 mm radius
# --- loosened (w29; John, 2026-12-04: "still too tight"). Measured on reference-bun2 (3x crop of the bun, 247 px head):
# the bands are flat ribbons up to 30 px wide (BAND_W_MM), and the loops are C-shapes about 47 px across with a hole about
# 17 px wide under them (41 mm and 15 mm). Pancaking: "gently tug at each section ... to flatten", "the looser your braid,
# the thicker it appears" (thefashionspot, Pancaking); babesinhairland: "gently pull apart the sections ... right on top".
BAND_W_MM = 30.0                # MEASURED: a pancaked band's width (photo 22 to 30 mm); the section's area sets its thickness
LOOP_WHOLE = True               # a pulled loop lifts the whole band off what is under it, so a hole opens under it (w27
#                                 pulled only the band's outer half: no hole, the bun read tight)
BALL_LOOP_LEN_MM = 64.0         # MEASURED: half the circumference of the photo's 41 mm loop, the band length a C-loop takes
BALL_LOOP_PULL_MM = 22.0        # MEASURED: the loop stands its 15 mm hole plus 7 mm (a band settles into its hole) off the bun
PETALS = False                  # --petals: each section looped as pinned C-loops (petal_way) instead of the whorl's arms
PETAL_TOP_DEG, PETAL_RIM_DEG, PETAL_FOOT_DEG, PETAL2_TOP_DEG = 8.0, 80.0, 86.0, 18.0   # DRAFT: the loops' ends, from the bun's axis
PETAL_FOOT_R = 0.4              # DRAFT: the foot pinned this close to the base (share of the bun's radius): "close to the base"
BALL_TUCK_DEG = 25.0            # DRAFT: how far up from the rim an arm on the nape side starts (it turns up under the bun)
BALL_APEX_PAST_DEG = 15.0       # DRAFT: how far past the axis the centre loop runs before it turns in
PULL_AT = ((0.45,), (0.45,), (0.45,), (0.45,))   # where on each outer arm a loop is pulled (share of the arm from the rim):
#                                 one each at mid-height, with the centre loop five, as the photo's 4 to 5 bands (two more low on the
#                                 arms pulled the bun's bottom 13 mm low and into the skin: w30a). (w29 placed them at random: two landed at the top back and bulged it 10 mm, rq 383)
PULL_PER_SECTION = (1, 2)       # research.md 7.17 step 8, "pull a few loops wider": one or two pulls a section, on its outer arm
WAVE_SUBLOCKS = 1               # a band waves as one: a stylist curls about an inch of hair at a time (herhairdo, 1 in iron), the
#                                 band's width (w29 waved each band as 7 strips out of step: crumpled, John 2026-12-04; rq 382)
ENDS_OUT = False                # the loops' ends are left out ("leaving the ends out"), not tucked: set by --loops
LOOP_GROUP = ('side_r_front', 'side_l_rear', 'side_l_front', 'side_r_rear')     # design colours for the four loops (coded pass)
GRID_MM = 1.0
GRID_HALF_MM = 95.0
COL = {'middle': (0xe0, 0xa3, 0x2c), 'side_r_rear': (0x2c, 0xa0, 0x6e), 'side_r_front': (0x8f, 0xd1, 0x3a),
       'side_l_rear': (0x9b, 0x4f, 0xd0), 'side_l_front': (0x2f, 0xc4, 0xd6), 'kept': (0xd8, 0x3a, 0x6a)}


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def lock_size(n_hairs, ratio=None):
    """(thickness, width) in mm of a lock holding n hairs at PACKING, its section an ellipse ratio wide to thick."""
    ratio = WIDTH_OVER_THICK if ratio is None else ratio
    area = np.asarray(n_hairs, float) * HAIR_AREA_MM2 / PACKING
    t = np.sqrt(area * 4 / (np.pi * ratio))
    return t, ratio * t


# ---------------------------------------------------------------- the coil's frame: (x, y, z) mm <-> the head
# The coil is a roll standing on the head round the skin's normal at the base: x toward her left, y up the head, z out
# along that normal, all straight (a first draft mapped z as height off the curved skin, along its normal: 50 mm out,
# every length came out a quarter too long and the lock's section turned with the fanning normals: w1, rejected by self).
def coil_map(T, ex, up, nrm, sdf, HR):
    """The frame and the skin's height in it: z_skin[x, y], the first z (mm, searched from 30 out to -100) inside."""
    g1 = np.arange(-GRID_HALF_MM, GRID_HALF_MM + 1e-9, GRID_MM)
    X, Y = np.meshgrid(g1, g1, indexing='ij')
    P0 = T[None] + (np.outer(X.ravel(), ex) + np.outer(Y.ravel(), up)) * MM
    zs = np.arange(30.0, -100.0, -0.5)
    zsk = np.full(X.size, -100.0); found = np.zeros(X.size, bool)
    for z in zs:
        d = HR._sample(sdf, P0 + nrm * z * MM)[0]
        hit = (d < 0) & ~found
        zsk[hit] = z + 0.25; found |= hit
    return dict(g1=g1, T=T, ex=ex, up=up, n=nrm, zskin=zsk.reshape(X.shape))


def to3d(M, x, y, z):
    x, y, z = (np.asarray(v, float)[..., None] for v in (x, y, z))
    return M['T'] + (x * M['ex'] + y * M['up'] + z * M['n']) * MM


def to_coil(M, X, sdf=None, HR=None, kd=None):
    D = (np.asarray(X, float) - M['T']) / MM
    return np.stack([D @ M['ex'], D @ M['up'], D @ M['n']], -1)


def even_section(a0, b0, w, sectors=24):
    """A bundle's section filled evenly: the hairs' places at the tie are clumped (the hair arrives mostly from above), which
    winds as a hollow rope. Angle by hair-weighted rank into wedges of equal hair, radius by rank inside each wedge; every hair
    keeps its order round and out from the centre (bun_pony: empty 2 mm cells in the section 32% -> 0.3%)."""
    rr = np.hypot(a0, b0); ang = np.arctan2(b0, a0)
    oa = np.argsort(ang, kind='stable'); ca = (np.cumsum(w[oa]) - 0.5 * w[oa]) / w.sum()
    th = np.empty_like(ang); th[oa] = -np.pi + 2 * np.pi * ca
    sec = np.empty(len(ang), int); sec[oa] = np.minimum((ca * sectors).astype(int), sectors - 1)
    r = np.empty_like(rr)
    for q in range(sectors):
        m = np.where(sec == q)[0]
        if len(m):
            o = m[np.argsort(rr[m], kind='stable')]
            r[o] = np.sqrt((np.cumsum(w[o]) - 0.5 * w[o]) / w[o].sum())
    return r * np.cos(th), r * np.sin(th)


# ---------------------------------------------------------------- step 5: the middle pony wound round its base
def coil(M, C, ring, rem, w_h, under_h, sdf, HR, under_v=None):
    """The coil's centre line in (x, y, h) mm by length s along the lock, and every middle hair's path past its tie.
    ring: the hairs' places at the tie; rem: each hair's length left past the tie (mm); w_h: hairs each strand stands
    for; under_h(x, y): the head's hair's height under the coil (mm)."""
    c0 = to_coil(M, C[None], sdf, HR)[0]
    rc = to_coil(M, ring, sdf, HR) - c0                                 # each hair's place round the tie, mm
    S = float(rem.max())
    s = np.arange(0, S * 1.02 + TUCK_MM, 1.0)
    order = np.sort(rem); cw = np.cumsum(w_h[np.argsort(rem)][::-1])[::-1]
    alive = np.interp(s, order, cw, right=0.0)                         # hairs still in the lock at s
    t, w = lock_size(np.maximum(alive, w_h.sum() * 0.02))
    stem = np.sqrt(w_h.sum() * HAIR_AREA_MM2 / STEM_PACKING / np.pi)    # the post: the pony's own first length, round
    th0 = np.radians(START_DEG)
    eR0 = np.array([np.cos(th0), np.sin(th0)]); eT0 = SPIN * np.array([-np.sin(th0), np.cos(th0)])
    R0 = stem + 0.5 * t[int(LEAD_MM)] if R0_SET is None else R0_SET
    # the lead: a cubic from the tie (rising along the normal) to the first wrap's start (along the wrap)
    P0 = np.array([c0[0], c0[1], c0[2]])
    x1, y1 = R0 * eR0
    P1 = np.array([x1, y1, under_h(x1, y1) + GAP_MM + 0.5 * w[int(LEAD_MM)]])
    m0 = np.array([0, 0, 1.0]) * LEAD_MM * 1.2; m1 = np.r_[eT0, 0] * LEAD_MM * 1.2
    u = np.linspace(0, 1, 400)[:, None]
    hm = (2 * u ** 3 - 3 * u ** 2 + 1) * P0 + (u ** 3 - 2 * u ** 2 + u) * m0 + (-2 * u ** 3 + 3 * u ** 2) * P1 + (u ** 3 - u ** 2) * m1
    al = np.r_[0, np.cumsum(np.linalg.norm(np.diff(hm, axis=0), axis=1))]
    lead = al[-1]
    cl = np.zeros((len(s), 3)); th = np.full(len(s), th0); Rr = np.zeros(len(s))
    inl = s <= lead
    for k in range(3):
        cl[inl, k] = np.interp(s[inl], al, hm[:, k])
    Rr[inl] = np.linalg.norm(cl[inl, :2], axis=1)
    R, a_ = R0, th0
    rise = np.zeros(len(s))
    cb, sb = np.cos(np.radians(CLIMB_DEG)), np.sin(np.radians(CLIMB_DEG))
    zr = 0.0
    for q in np.where(~inl)[0]:
        ds = s[q] - s[q - 1]
        da = ds / R
        a_ += SPIN * da
        # the first wrap lies on the head all the way round; then, over half a turn, the lock steps onto itself and the
        # post's top (one lock's thickness at CLIMB_DEG) and rides on round that groove, the bun's crown, to its tucked
        # end. (Stepped on every turn it spiralled to the axis, 6.6 turns, a 130 mm tower: w4. Stepped during the first
        # turn, no turn lay on the head and the bun stood 15 to 40 mm off it: w5. Both rejected by self.)
        p = sm(2 * np.pi, 3 * np.pi, abs(a_ - th0))
        R = R0 + p * t[q] * cb
        zr = p * t[q] * sb
        x, y = R * np.cos(a_), R * np.sin(a_)
        er = np.array([np.cos(a_), np.sin(a_)])
        hb = max(under_h(*(np.array([x, y]) + f * 0.5 * t[q] * er)) for f in (-1, 0, 1))
        cl[q] = (x, y, hb + GAP_MM + 0.5 * w[q] + zr); th[q] = a_; Rr[q] = R; rise[q] = zr
    from scipy.ndimage import gaussian_filter1d
    cl[~inl, 2] = gaussian_filter1d(cl[~inl, 2], 5.0, mode='nearest')
    # the tuck: the lock's last TUCK_MM goes in toward the axis and down into the coil's middle, where it is pinned
    end = S
    tk = sm(end - TUCK_MM, end, s)
    if ENDS_OUT:                                                       # the end flicks out of the loop and off the head
        cl[:, 2] += tk * 0.5 * t
        cl[~inl, 0] *= (1 + 0.4 * tk[~inl]); cl[~inl, 1] *= (1 + 0.4 * tk[~inl])
    else:
        cl[:, 2] -= tk * 0.5 * t
        cl[~inl, 0] *= (1 - 0.5 * tk[~inl]); cl[~inl, 1] *= (1 - 0.5 * tk[~inl])
    # each hair: its place in the section, turned with the twist
    ur = rc[:, 0] * eR0[0] + rc[:, 1] * eR0[1]
    ut = rc[:, 0] * eT0[0] + rc[:, 1] * eT0[1]
    rho = np.maximum(np.hypot(ur, ut).max(), 1e-6)
    a0, b0 = ur / rho, -ut / rho                                       # radial, along the normal (the lead turns the section 90 deg)
    a0, b0 = even_section(a0, b0, w_h)
    n = len(rem); K = int(np.ceil(S / STEP_MM)) + 2
    sk = np.minimum(np.arange(K)[None] * STEP_MM, rem[:, None])           # [n, K] each hair's own s, its end the last
    live = np.arange(K)[None] * STEP_MM < rem[:, None] + STEP_MM
    tw = 2 * np.pi * sk / TWIST_PITCH_MM
    ra = a0[:, None] * np.cos(tw) - b0[:, None] * np.sin(tw)
    rb = a0[:, None] * np.sin(tw) + b0[:, None] * np.cos(tw)
    ci = lambda arr: np.interp(sk, s, arr)
    cx, cy, ch = ci(cl[:, 0]), ci(cl[:, 1]), ci(cl[:, 2])
    T_, W_ = ci(t), ci(w)
    TH = np.where(sk <= lead, th0, ci(th))
    ex_ = cx + ra * 0.5 * T_ * np.cos(TH); ey_ = cy + ra * 0.5 * T_ * np.sin(TH)
    # the lock lies on what is under each part of it: a hair's height is the head's hair under its own place plus its
    # share of the lock's width (a stiff section standing on the curved head left its outer edge 15 mm in the air: w2,
    # level cut, rejected by self)
    # (only where the lock lies on the head: the first turn; a turn that lies on the one before keeps its round section)
    on_head = 1 - sm(0, 0.5, ci(rise) / np.maximum(T_, 1e-6))
    eh_ = ch + rb * 0.5 * W_ + on_head * np.minimum(under_v(ex_, ey_) - under_v(cx, cy), 0.0)
    be = sm(0, lead, sk)
    px = (cx + rc[:, :1]) * (1 - be) + ex_ * be
    py = (cy + rc[:, 1:2]) * (1 - be) + ey_ * be
    ph = (ch + rc[:, 2:3]) * (1 - be) + eh_ * be
    X = to3d(M, px, py, ph)
    X = X + (ring - X[:, 0])[:, None] * (1 - be)[..., None]           # (the tie's place exactly, eased out over the lead)
    X[~live] = np.nan
    rep = dict(stem_radius_mm=round(float(stem), 1), first_wrap_radius_mm=round(float(R0), 1), lead_mm=round(float(lead), 1),
               turns=round(float(abs(th[-1] - th0) / (2 * np.pi)), 2), outer_radius_mm=round(float(Rr.max() + 0.5 * t[np.argmax(Rr)]), 1),
               lock_thick_width_mm_at=dict((str(q), [round(float(t[q]), 1), round(float(w[q]), 1)]) for q in (0, 60, 120, 180, 240, 300, 360) if q < len(s)),
               coil_top_mm=round(float((cl[:, 2] + 0.5 * w).max()), 1), length_left_mm_p5_p50_p95=[round(float(v)) for v in np.percentile(rem, [5, 50, 95])])
    rep['coil_rise_mm'] = round(float(rise.max()), 1); rep['inner_radius_at_end_mm'] = round(float(Rr[int(min(S, len(s) - 1))]), 1)
    return dict(X=X.astype(np.float32), s=s, cl=cl, t=t, w=w, th=th, R=Rr, lead=lead, rep=rep, c0=c0)


def recut(Y, rem):
    """Every hair cut again at its own length (mm) along its drawn path."""
    Y = Y.copy()
    for i in range(len(Y)):
        p = Y[i]; ok = ~np.isnan(p[:, 0]); q = p[ok]
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] / MM
        j = int((a <= rem[i]).sum())
        r = np.full_like(p, np.nan); r[:j] = q[:j]
        if j < len(q):
            f = (rem[i] - a[j - 1]) / max(a[j] - a[j - 1], 1e-9); r[j] = q[j - 1] + (q[j] - q[j - 1]) * f
        Y[i] = r
    return Y


class Ball:
    """What is wound so far, by direction from the bun's middle: the outermost hair's radius, as a share of the dome's."""
    def __init__(self, rho0):
        pol = np.radians(np.arange(1.5, 100, 3.0)); az = np.radians(np.arange(0, 360, 3.0))
        Pp, Aa = np.meshgrid(pol, az, indexing='ij')
        self.D = np.stack([np.sin(Pp) * np.cos(Aa), np.sin(Pp) * np.sin(Aa), np.cos(Pp)], -1).reshape(-1, 3)
        self.H = np.full(len(self.D), rho0)

    def near(self, d, ang):
        return (self.D @ d) > np.cos(max(ang, np.radians(2.5)))


def petal_way(psi, spin, layer, A, Rm, t0):
    """A section as a stylist loops it (w32; John chose "Rebuild as pinned C-loops", 2026-12-04): up off the tie by the
    bun's middle, over the bun's face in a C to the head in its own sector, back in under itself to the base, where its
    foot is pinned; then what is left goes up again as a second, smaller C between this sector and the next (over or under
    the neighbour by place: "above or below the previous wrap", Glam) and its end is tucked into the middle and pinned.
    herhairdo: "loop each one into a C-shape and pin it close to the base"; Glam: "secure with bobby pins below the bun";
    Gaboury: "tucking the twist under itself". The four sections leave the tie together, so the middle is the tail's own
    stem: the knot is held at its centre and at every foot (John: "Knots need to be held together more")."""
    r_out = 1.0 - 0.5 * t0 / Rm
    # the second C lies over the gap between this section and the next, on top (w32a laid half of them under: the bun read
    # as four lobes with a gap on every diagonal, 13 mm deep where the photo's dome is 78 mm)
    r2 = r_out + 0.4 * t0 / Rm
    # a loop on the nape side turns in higher, under the bun (w32a's lower loops ran to the dome's rim where the skull falls
    # away and drooped 30 mm below it; the tuck that fixed w31a's bottom)
    rim = PETAL_RIM_DEG - BALL_TUCK_DEG * max(0.0, -np.sin(psi))
    rim2 = PETAL_RIM_DEG - BALL_TUCK_DEG * max(0.0, -np.sin(psi + spin * np.pi / LOOPS_N))
    R = np.radians
    def seg(th0, th1, r0, r1, p0, p1, n):
        v = np.linspace(0, 1, n)
        return th0 + (th1 - th0) * v, r0 + (r1 - r0) * sm(0, 1, v), p0 + (p1 - p0) * v
    half = np.pi / LOOPS_N                                              # half a sector
    S = [seg(R(PETAL_TOP_DEG), R(PETAL_TOP_DEG), 0.25, r_out, 0.0, 0.0, 60),                 # up the middle (the stem)
         seg(R(PETAL_TOP_DEG), R(rim), r_out, r_out, 0.0, 0.25 * half, 200),        # over the face to the head
         seg(R(rim), R(rim + 6.0), r_out, PETAL_FOOT_R, 0.25 * half, 0.5 * half, 60),   # in under itself: the foot pin
         seg(R(rim + 6.0), R(rim2), PETAL_FOOT_R, r2, 0.5 * half, 1.0 * half, 60),     # the second C rises
         seg(R(rim2), R(PETAL2_TOP_DEG), r2, r2, 1.0 * half, 1.25 * half, 200),     # over, toward the middle
         seg(R(PETAL2_TOP_DEG), R(5.0), r2, 0.3, 1.25 * half, 1.4 * half, 60),                # the end tucked into the middle
         seg(R(30.0), R(30.0), 0.3, 0.3, 1.4 * half, 1.4 * half + 6.0, 300)]                  # any more: round the stem
    th_ = np.concatenate([q[0] for q in S]); r_ = np.concatenate([q[1] for q in S]); ph_ = psi + spin * np.concatenate([q[2] for q in S])
    d = np.stack([np.sin(th_) * np.cos(ph_), np.sin(th_) * np.sin(ph_), np.cos(th_)], -1)
    return r_[:, None] * A * d, (60, 259)


def ball(M, C, ring, rem, w_h, under_h, BL, psi0, spin, waves=False, seed=0, apex=False, layer=0):
    """One section wound on the ball: its centre line (coil frame, mm) and every hair's path past the tie."""
    A = np.array(BALL_AXES_MM); Rm = float(A.mean())
    c0 = to_coil(M, C[None])[0]
    rc = to_coil(M, ring) - c0
    S = float(rem.max())
    s = np.arange(0, S * 1.02 + TUCK_MM, 1.0)
    order = np.sort(rem); cw = np.cumsum(w_h[np.argsort(rem)][::-1])[::-1]
    alive = np.interp(s, order, cw, right=0.0)
    ratio_ = BAND_W_MM ** 2 * np.pi / (4 * w_h.sum() * HAIR_AREA_MM2 / PACKING)   # flat: BAND_W_MM wide at the whole section
    t, w = lock_size(np.maximum(alive, w_h.sum() * 0.02), max(ratio_, 1.0))
    # The section's way (w25): up off the tie, down the INNER shell from near the bun's axis to the head (hidden, filling the
    # middle), a turn outward at the head, then back up the OUTER shell to near the axis: one arm of a four-armed whorl, so
    # the four arms lie side by side over the bun's face without crossing (4 x 24 mm ropes: 96 mm of the dome's meridian a
    # turn). Both go the same way round, so the turn at the head is a loop, not a fold: herhairdo's C pinned near the base.
    # (w24 wound each section as a tilted ring on whatever was under it: every ring crossed itself and the others, each
    # crossing a rope higher, and the ball grew to 3.1 times the dome. rejected by self.)
    lead_n = int(LEAD_MM)
    r_out = 1.0 - 0.5 * t[lead_n] / Rm; r_in = max(r_out - t[lead_n] / Rm, 0.3)
    # sections laid back and forth cross: a later one lies over an earlier one (Modern Salon: "Alternate the rope braids back
    # and forth"; Glam: "above or below the previous wrap"), half a band's thickness out or in
    r_out = r_out + layer * 0.5 * t[lead_n] / Rm
    # the underside tucked: an arm that starts on the nape side turns up under the bun instead of running out along the head
    # (Glam: "secure with bobby pins below the bun"; Gaboury: "tucking the twist under itself"). w30's lowest arm ran out to
    # the dome's rim, where the skull falls away below the bun, and hung as a shelf (bottom 0.205 against 0.15)
    th_a, th_r, th_e = np.radians(BALL_IN_TOP_DEG), np.radians(BALL_RIM_DEG), np.radians(BALL_OUT_TOP_DEG)
    th_s = th_r - np.radians(BALL_TUCK_DEG) * max(0.0, -np.sin(psi0))
    if apex:
        # the last section laid crosses over the middle before it goes in: the photo's centre knot. Inside 18 deg of the axis
        # four 30 mm bands have no room side by side, so every arm turned in there and left the middle 5 to 10 mm short
        # (w29: 71 mm against the photo's 76 at the axis; the outline read as a box, John 2026-12-04)
        th_e = -np.radians(BALL_APEX_PAST_DEG)
    k_out = LOOPS_N * w[lead_n] / (2 * np.pi * r_out * Rm)             # d polar / d azimuth on the outer shell: the arms tile
    S_ref = float(np.percentile(rem, 75))
    N0 = 80; n0_ = N0
    def way(c_in):
        # (w25 went down the inside first and came back over the face with its far end: the tail is whole for 200 mm past the
        # tie, 71% at 300, 25% at 400, so the face was wisps and the bun hollow. rejected by self.) Now: out along the head
        # under the bun to its edge, up over the face with the whole first length, then in at the top and down the inside
        # with the thinning ends.
        u = np.linspace(0, 1, 300)
        n0 = N0; v0 = np.linspace(0, 1, n0)
        th0_ = th_r + (th_s - th_r) * sm(0, 1, v0); r0_ = 0.35 + (r_out - 0.35) * sm(0, 1, v0); ph0_ = v0 * 0.7
        thO = th_s + (th_e - th_s) * u[1:]; phO = ph0_[-1] + (th_s - np.abs(thO)) / k_out; rO = np.full(299, r_out)
        # (lifted a band's thickness over the middle it stood 92 mm out against the photo's 76: w30a, rejected by self)
        vT = np.linspace(0, 1, 60)[1:]
        thT = th_e + (th_a - th_e) * vT; phT = phO[-1] + vT * 1.6; rT = r_out + (r_in - r_out) * sm(0, 1, vT)
        thI = th_a + (th_r - th_a) * u[1:]; phI = phT[-1] + c_in * (thI - th_a); rI = np.full(299, r_in)
        thE = np.full(200, th_r); phE = phI[-1] + np.linspace(0, 1, 201)[1:] * 3.0; rE = np.full(200, r_in)      # any more: on round the inside
        th_, ph_, r_ = np.r_[th0_, thO, thT, thI, thE], psi0 + spin * np.r_[ph0_, phO, phT, phI, phE], np.r_[r0_, rO, rT, rI, rE]
        d = np.stack([np.sin(th_) * np.cos(ph_), np.sin(th_) * np.sin(ph_), np.cos(th_)], -1)
        P = r_[:, None] * A * d
        return P, len(th_) - 201
    def arm_len(c_in):
        P, e = way(c_in); return float(np.linalg.norm(np.diff(P[:e + 1], axis=0), axis=1).sum())
    lo, hi = 0.0, 12.0
    want = float(rem.max()) - LEAD_MM
    for _ in range(40):
        mid_ = 0.5 * (lo + hi)
        lo, hi = (mid_, hi) if arm_len(mid_) < want else (lo, mid_)
    c_in = 0.5 * (lo + hi)
    P, e_ = way(c_in)
    arm_idx = (1, n0_ + 298)
    if PETALS:
        P, arm_idx = petal_way(psi0, spin, layer, A, Rm, t[lead_n])
    al_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    cl = np.zeros((len(s), 3)); rho = np.zeros(len(s))
    sq = np.clip(s[lead_n:] - LEAD_MM, 0, al_[-1])
    for k in range(3):
        cl[lead_n:, k] = np.interp(sq, al_, P[:, k])
    s_arm = (LEAD_MM + al_[arm_idx[0]], LEAD_MM + al_[arm_idx[1]])        # the outer arm, over the bun's face, by s
    cl_in = None
    if ENDS_OUT:
        cl_in = cl.copy()                                              # the path of the ends that stay in, pinned under the bun
        # the ends left out (w27): the last WISP_MM of the section leaves the inside of the bun, straight out for
        # WISP_CLEAR_MM, then hangs under gravity. (w26 wound every end into the middle.)
        g3 = unit(np.array([0.0, -M['up'][2], -M['n'][2]]))            # down, in the coil's frame
        # it goes out until it is past the bun's outer face (the outer arm's shell plus half a rope), WISP_CLEAR_MM more, then
        # hangs WISP_MM: the hair it takes is counted back from the section's end (w27a went out only 15 mm from the inner
        # shell and every wisp stayed inside the bun)
        r_face = r_out + 0.5 * t[lead_n] / Rm
        clear = 40.0
        for _ in range(3):
            q0 = int(np.searchsorted(s, S - WISP_MM - clear - WISP_CLEAR_MM))
            p0 = cl[q0]; out_ = unit(np.r_[p0[:2], 0.25 * np.linalg.norm(p0[:2])])
            k_ = np.arange(0, 120.0, 0.5)
            rr_ = np.linalg.norm((p0[None] + k_[:, None] * out_) / A, axis=1)
            clear = float(k_[np.argmax(rr_ > r_face)]) if (rr_ > r_face).any() else 120.0
        p_ = cl[q0].copy()
        for q in range(q0 + 1, len(s)):
            f = sm(clear, clear + WISP_CLEAR_MM, s[q] - s[q0])
            p_ = p_ + unit((1 - f) * out_ + f * g3) * (s[q] - s[q - 1]); cl[q] = p_
        s_wisp = float(s[q0])
    for cc_ in ([cl] if cl_in is None else [cl, cl_in]):
        for q in range(lead_n, len(s)):                                # nothing in the head's hair
            zmin = under_h(cc_[q, 0], cc_[q, 1]) + GAP_MM + 0.5 * t[q]
            cc_[q, 2] = max(cc_[q, 2], zmin)
    rho[lead_n:] = np.linalg.norm(cl[lead_n:] / A, axis=1)
    th = np.pi + c_in * (th_r - th_a) + (th_r - th_e) / k_out
    from scipy.ndimage import gaussian_filter1d
    cl[lead_n:] = gaussian_filter1d(cl[lead_n:], 6.0, axis=0, mode='nearest')
    if cl_in is not None:
        cl_in[lead_n:] = gaussian_filter1d(cl_in[lead_n:], 6.0, axis=0, mode='nearest')
    # the lead: a cubic from the tie, rising along the normal, into the ring
    P0 = c0.copy(); P1 = cl[lead_n]; m1 = (cl[lead_n + 5] - cl[lead_n]) / 5.0 * LEAD_MM
    L01 = np.linalg.norm(P1 - P0)
    u_ = np.linspace(0, 1, lead_n + 1)[:-1, None]
    m0v = np.array([0, 0, 1.0]) * L01; m1 = unit(m1) * L01
    cl[:lead_n] = (2 * u_ ** 3 - 3 * u_ ** 2 + 1) * P0 + (u_ ** 3 - 2 * u_ ** 2 + u_) * m0v + (-2 * u_ ** 3 + 3 * u_ ** 2) * P1 + (u_ ** 3 - u_ ** 2) * m1
    lead = float(LEAD_MM)
    # frames along the centre line: tangent, out of the ball, across
    Tn = unit(np.gradient(cl, axis=0)); er = unit(cl - (cl * Tn).sum(1, keepdims=True) * Tn); es = np.cross(Tn, er)
    es = unit(gaussian_filter1d(es, 4.0, axis=0, mode='nearest')); er = np.cross(es, Tn)
    eR0 = unit(es[lead_n][:2]); eT0 = np.array([-eR0[1], eR0[0]])
    ur = rc[:, 0] * eR0[0] + rc[:, 1] * eR0[1]; ut = rc[:, 0] * eT0[0] + rc[:, 1] * eT0[1]
    rho_ = np.maximum(np.hypot(ur, ut).max(), 1e-6)
    a0, b0 = even_section(ur / rho_, -ut / rho_, w_h)
    n = len(rem); K = int(np.ceil(S / STEP_MM)) + 2
    slack = 1.0 + (np.pi * WAVE_AMP_MM / WAVE_PITCH_MM) ** 2 if waves else 1.0
    sk = np.minimum(np.arange(K)[None] * STEP_MM, rem[:, None])
    live = np.arange(K)[None] * STEP_MM < rem[:, None] + STEP_MM
    tw = np.zeros_like(sk)                                             # a flat band lies flat (its strands within the photo's 12 deg)
    ra = a0[:, None] * np.cos(tw) - b0[:, None] * np.sin(tw)
    rb = a0[:, None] * np.sin(tw) + b0[:, None] * np.cos(tw)
    ci = lambda arr: np.interp(sk, s, arr)
    c3 = np.stack([ci(cl[:, k]) for k in range(3)], -1)
    wisp = np.zeros(len(rem), bool)
    if ENDS_OUT:
        # only the longest few ends hang out; the rest are pinned under the bun (Glam: "secure with bobby pins below the
        # bun"; the photo: 2 or 3 thin wisps at the nape). w31b let every end past the exit out: 71% of the lowest section
        # hung 30 mm under the bun
        reach = rem > s_wisp + clear + 5.0
        o_ = np.argsort(-rem); cw_ = np.cumsum(w_h[o_]) / w_h.sum()
        wisp[o_[cw_ <= WISP_SHARE]] = True; wisp &= reach
        c_in = np.stack([ci(cl_in[:, k]) for k in range(3)], -1)
        c3 = np.where(wisp[:, None, None], c3, c_in)
    e3 = np.stack([ci(es[:, k]) for k in range(3)], -1); r3 = np.stack([ci(er[:, k]) for k in range(3)], -1)
    T_, W_ = ci(t), ci(w)
    off = (ra * 0.5 * W_)[..., None] * e3 + (rb * 0.5 * T_)[..., None] * r3   # wide across the bun's face, thin out of it
    if ENDS_OUT:                                                       # the wisp's hairs drawn together (gathered at the pin)
        off = off * (1 - WISP_TUFT * sm(s_wisp, s_wisp + 30.0, sk) * wisp[:, None])[..., None]
    if waves:
        # each piece of the section keeps its own phase; the wave turns in the section's plane (a curl drawn out), and grows
        # in over the first 40 mm past the tie (the elastic holds the hair straight). Out of the bun, a wisp's end is free
        # and re-curled (research.md 7.17 step 9), so its wave grows to WISP_WAVE_AMP_MM.
        rng = np.random.default_rng(1000 + seed)
        piece = np.minimum((np.arctan2(b0, a0) + np.pi) / (2 * np.pi) * WAVE_SUBLOCKS, WAVE_SUBLOCKS - 1e-6).astype(int)
        ph = rng.uniform(0, 2 * np.pi, WAVE_SUBLOCKS)[piece] + rng.normal(0, 0.35, n)
        kx = 2 * np.pi * sk / WAVE_PITCH_MM + ph[:, None]
        grow = sm(10.0, 50.0, sk) * WAVE_AMP_MM
        if ENDS_OUT:
            grow = grow + (WISP_WAVE_AMP_MM - WAVE_AMP_MM) * sm(s_wisp + clear, s_wisp + clear + 20.0, sk) * wisp[:, None]
        off = off + (grow * np.cos(kx))[..., None] * e3 + (grow * 0.6 * np.sin(kx))[..., None] * r3
    be = sm(0, lead, sk)[..., None]
    Pc = (c3 + rc[:, None, :]) * (1 - be) + (c3 + off) * be
    X = to3d(M, Pc[..., 0], Pc[..., 1], Pc[..., 2])
    X = X + (ring - X[:, 0])[:, None] * (1 - be)
    X[~live] = np.nan
    X = recut(X, rem)
    full = np.array([np.nansum(np.linalg.norm(np.diff(x[~np.isnan(x[:, 0])], axis=0), axis=1)) for x in X]) / MM
    rep = dict(turns=round(float((th - np.pi) / (2 * np.pi)), 2), rope_thick_mm=round(float(t[lead_n]), 1),
               radius_share_start_end_max=[round(float(v), 2) for v in (rho[lead_n], rho[min(int(S), len(s) - 1)], rho.max())],
               reach_over_length_p50=round(float(np.median(full / rem)), 3), wave=bool(waves),
               length_left_mm_p5_p50_p95=[round(float(v)) for v in np.percentile(rem, [5, 50, 95])])
    rep['wisp_hair_share'] = round(float(w_h[wisp].sum() / w_h.sum()), 3) if ENDS_OUT else 0.0
    rep['wisp_clear_mm'] = round(clear, 1) if ENDS_OUT else 0.0
    return dict(X=X.astype(np.float32), s=s, cl=cl, t=t, w=w, th=np.zeros(len(s)), R=np.linalg.norm(cl[:, :2], axis=1), lead=lead, rep=rep, c0=c0, s_arm=s_arm)


# ---------------------------------------------------------------- step 6: the side pieces, laid on what is there
def drop(P, D, r, kd, sdf, HR, far_mm=70.0, near_mm=-15.0):
    """Each point moved along its direction D (out) to the lowest place where nothing (hair in kd, or the skin) is nearer
    than r mm, searching from far_mm out down to near_mm: it lies on what is beneath it."""
    js = np.arange(far_mm, near_mm - 1e-9, -1.0)
    out = P.copy(); hit = np.zeros(len(P), bool)
    best = np.full(len(P), near_mm)
    for j in js:
        Q = P + D * (j * MM)
        dd = kd.query(Q, distance_upper_bound=r * MM)[0]
        sk = HR._sample(sdf, Q)[0]
        blocked = np.isfinite(dd) | (sk < r * MM)
        newly = blocked & ~hit
        best[newly] = j + 1.0
        hit |= blocked
    best[~hit] = near_mm
    return P + D * (best * MM)[:, None], best


def side_piece(name, route, G, tG, ring, rem, w_h, coil_, M, kd, sdf, HR, under_h, kd_bun, wall, ring_R=None):
    """One side piece as a twisted rope: from its gather to the coil's rim, over the top face or round under the rim to
    the other side, then on round the rim; its end tucked. Returns its hairs' paths and its centre line."""
    from scipy.ndimage import gaussian_filter1d
    S = float(rem.max())
    t_s, w_s = lock_size(w_h.sum(), SIDE_W_OVER_T)
    r_clear = 0.5 * t_s + 0.5
    cl, R, th = coil_['cl'], coil_['R'], coil_['th']
    sd = -1.0 if '_r_' in name else 1.0
    top_h = float((cl[:, 2] + 0.5 * coil_['w']).max())
    # where it meets the coil: at its own gather, on the bun's front edge (bun_gather.SIDE_GATHER_MM)
    cG = to_coil(M, G[None])[0]
    phE = float(np.arctan2(cG[1], cG[0]))
    # the other side: for over, straight across the bun's face, through its middle (ghd: "looping over the bun. Secure with
    # a grip at the other side"; a chord across the top only left the coil's middle bare: w6, rejected by self)
    phE2 = phE + np.pi if route == 'over' else np.pi - phE
    w0 = float(coil_['w'][0])
    zb = lambda ph: under_h(60 * np.cos(ph), 60 * np.sin(ph))
    # its height on the coil's outer wall: just under the wall's top (over) or at its foot (under)
    zw = lambda ph: wall(ph)[1] - 0.5 * w_s if route == 'over' else wall(ph)[0] + 0.5 * w_s
    hE = zw(phE) if wall is not None else None
    far = 110.0
    beneath = route == 'under' and ring_R is not None                  # laid on the head, before the coil sits on it
    # the guesses: each with its own direction out, then dropped
    pts, dirs = [], []
    # (a) over the head from the gather to the rim's start
    if beneath:
        xE, yE = ring_R * np.cos(phE), ring_R * np.sin(phE)
        E3 = to3d(M, np.array([xE]), np.array([yE]), np.array([under_h(xE, yE) + GAP_MM + 0.5 * t_s]))[0]
    else:
        E3 = to3d(M, np.array([far * 0.6 * np.cos(phE)]), np.array([far * 0.6 * np.sin(phE)]), np.array([hE]))[0]
    seg = np.linalg.norm(E3 - G) / MM
    u = np.linspace(0, 1, max(int(seg / 2), 8))[:, None]
    m0 = tG * seg * MM; m1 = unit(E3 - G) * seg * MM
    A = (2 * u ** 3 - 3 * u ** 2 + 1) * G + (u ** 3 - 2 * u ** 2 + u) * m0 + (-2 * u ** 3 + 3 * u ** 2) * E3 + (u ** 3 - u ** 2) * m1
    nA = unit(HR._sample(sdf, A)[1])
    pts.append(A); dirs.append(nA)
    # (b) the route: over the top face (a chord to the mirrored point, dropped along the coil's normal), or round the rim
    if route == 'over':
        n_ = 60
        xs = np.linspace(far * 0.6 * np.cos(phE), far * 0.6 * np.cos(phE2), n_); ys = np.linspace(far * 0.6 * np.sin(phE), far * 0.6 * np.sin(phE2), n_)
        hh = np.full(n_, top_h)
        B3 = to3d(M, xs, ys, hh)
        nb = np.repeat(M['n'][None], n_, 0)
        pts.append(B3); dirs.append(nb)
        ph1 = phE2; dirn = 1.0 if np.cos(phE2) > 0 else -1.0                # on up the far side's rim
        h_rim = zw
    else:
        ph1 = phE; dirn = (1.0 if sd < 0 else -1.0) * (1.0 if np.sin(phE) < 0 else -1.0)   # down and round the bottom
        h_rim = zw
    # (c) on round the rim, far enough for the longest hair; or, beneath, round on the head under where the coil's first
    # wrap will sit (ring_R: the lock's centre), dropped along the coil's axis onto the head's pressed hair
    if beneath:
        span = max(2.2 * np.pi, (S + 60.0) / ring_R)                    # (as many turns as its length needs)
        phs = ph1 + dirn * np.linspace(0, span, int(300 * span / (2.2 * np.pi)))
        xs, ys = ring_R * np.cos(phs), ring_R * np.sin(phs)
        hh = np.array([under_h(x, y) for x, y in zip(xs, ys)]) + 40.0
        C3 = to3d(M, xs, ys, hh); nc = np.repeat(M['n'][None], len(phs), 0)
    else:
        phs = ph1 + dirn * np.linspace(0, 2.2 * np.pi, 300)
        xs, ys = far * np.cos(phs), far * np.sin(phs); hh = np.array([h_rim(p) for p in phs])
        C3 = to3d(M, xs, ys, hh)
        nc = unit(np.outer(np.cos(phs), M['ex']) + np.outer(np.sin(phs), M['up']))
    pts.append(C3); dirs.append(nc)
    P = np.concatenate(pts); D = np.concatenate(dirs)
    # direction for the rim and chord parts: the guesses sit far out; move them in to the start of the search
    if beneath:
        kd_bun = kd
        P2, _ = drop(P, D, r_clear, kd, sdf, HR, far_mm=0.0, near_mm=-60.0)
    else:
        P2, _ = drop(P, D, r_clear, kd_bun, sdf, HR, far_mm=10.0, near_mm=-float(far))
    # the head part searches outward from the skin instead
    nA_ = len(pts[0])
    P2[:nA_], _ = drop(A, nA, r_clear, kd, sdf, HR, far_mm=45.0, near_mm=-5.0)
    P2[0] = G
    # smooth, resample by length, drop once more past the lead (its start is the gather's), smooth lightly
    Dall = np.concatenate(dirs)
    P2 = np.stack([gaussian_filter1d(P2[:, c], 6.0, mode='nearest') for c in range(3)], 1); P2[0] = G
    al = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P2, axis=0), axis=1))] / MM
    sq = np.arange(0, al[-1], 1.0)
    P2 = np.stack([np.interp(sq, al, P2[:, c]) for c in range(3)], 1)
    D = unit(np.stack([np.interp(sq, al, Dall[:, c]) for c in range(3)], 1))
    D = unit(np.stack([gaussian_filter1d(D[:, c], 4.0, mode='nearest') for c in range(3)], 1))
    la = al[nA_ - 1]
    onA = sq <= la
    Pd = P2.copy()
    Pd[onA], _ = drop(P2[onA], D[onA], r_clear, kd, sdf, HR, far_mm=12.0, near_mm=-12.0)
    Pd[~onA], _ = drop(P2[~onA], D[~onA], r_clear, kd_bun, sdf, HR, far_mm=12.0, near_mm=-12.0)
    keep = sm(0, SIDE_LEAD_MM, sq)[:, None]
    P2 = P2 * (1 - keep) + Pd * keep
    P2 = np.stack([gaussian_filter1d(P2[:, c], 3.0, mode='nearest') for c in range(3)], 1); P2[0] = G
    s = np.arange(len(P2)) * 1.0
    if s[-1] < S:
        raise RuntimeError('%s: path %.0f mm short of %.0f mm' % (name, s[-1], S))
    # the tuck: the last SIDE_TUCK_MM goes in by the rope's thickness
    tk = sm(S - SIDE_TUCK_MM, S, s)[:, None]
    P2 = P2 - D * (tk * t_s * MM)
    # frames: up (out of what it lies on), across
    Tg = unit(np.gradient(P2, axis=0))
    U = unit(D - (D * Tg).sum(1, keepdims=True) * Tg); L = np.cross(Tg, U)
    # each hair's place round the gather, in the rope's first frame
    off = ring - G
    off = off - (off @ tG)[:, None] * tG
    u0 = off @ U[0]; v0 = off @ L[0]
    rho = max(np.hypot(u0, v0).max(), 1e-9)
    a0, b0 = u0 / rho, v0 / rho
    order = np.sort(rem); cw = np.cumsum(w_h[np.argsort(rem)][::-1])[::-1]
    alive = np.interp(s, order, cw, right=0.0)
    tt, ww = lock_size(np.maximum(alive, w_h.sum() * 0.02), SIDE_W_OVER_T)
    K = int(np.ceil(S / STEP_MM)) + 2
    sk = np.minimum(np.arange(K)[None] * STEP_MM, rem[:, None])
    live = np.arange(K)[None] * STEP_MM < rem[:, None] + STEP_MM
    tw = 2 * np.pi * sk / TWIST_PITCH_MM
    ra = a0[:, None] * np.cos(tw) - b0[:, None] * np.sin(tw)
    rb = a0[:, None] * np.sin(tw) + b0[:, None] * np.cos(tw)
    idx = np.minimum(sk.astype(int), len(s) - 1)
    be = sm(0, SIDE_LEAD_MM, sk)[..., None]
    X = P2[idx] + (U[idx] * (ra * 0.5 * tt[idx])[..., None] + L[idx] * (rb * 0.5 * ww[idx])[..., None]) * MM * be \
        + (off[:, None] * (1 - be))
    X = X + (ring - X[:, 0])[:, None] * (1 - be)
    X[~live] = np.nan
    pins = [P2[int(np.argmin(np.abs(s - S)))].tolist()]
    return dict(X=X.astype(np.float32), cl=P2[:int(S) + 1], t=t_s, w=w_s,
                rep=dict(route=route, thick_width_mm=[round(float(t_s), 1), round(float(w_s), 1)], length_left_mm_p50=round(float(np.median(rem))),
                         path_mm=round(float(s[-1])), meets_coil_deg=round(float(np.degrees(phE)))), pins=pins)


# ---------------------------------------------------------------- step 7: loosen
def loosen(X, rem, cl3, s_cl, lead, S, axis_o=None, axis_n=None, centres=None, whole=False, length=None, pull=None):
    """Loops pulled out of the coil: at LOOPS places along the lock, the hairs on its outer side drawn out from the bun's
    middle by up to LOOP_PULL_MM over LOOP_LEN_MM. A pulled hair is longer for the loop, so it ends sooner: every hair
    is cut again at its own length (the hair slides through the pins, it does not stretch)."""
    n, K, _ = X.shape
    sk = np.arange(K) * STEP_MM
    # out of the bun: from a point on the coil's axis a third of the way up its depth, through each hair (pulled out of
    # the centre line's direction instead, every loop went sideways and the bun gained no depth: w11, rear 0.651 before
    # loosening and 0.648 after, rejected by self)
    Xf = X.reshape(-1, 3); Xf = Xf[~np.isnan(Xf[:, 0])]
    zc = np.percentile((Xf - axis_o) @ axis_n, 99)
    cb = axis_o + axis_n * (zc / 3.0)
    out = unit(X - cb)
    ci = np.stack([np.interp(np.minimum(sk, s_cl[-1]), s_cl, cl3[:, c]) for c in range(3)], 1)       # centre line at each s
    o = X - ci[None]
    outer = sm(0.1, 0.8, (unit(o) * out).sum(-1)) if not whole else np.ones(o.shape[:2])   # the lock's side facing out (whole: the band)
    LL = LOOP_LEN_MM if length is None else length; PP = LOOP_PULL_MM if pull is None else pull
    if centres is None:
        centres = np.linspace(lead + 0.5 * LOOP_LEN_MM, S - TUCK_MM - 0.5 * LOOP_LEN_MM, LOOPS)
    bump = np.zeros(K)
    for c in centres:
        x = np.clip((sk - (c - 0.5 * LL)) / LL, 0, 1)
        bump = np.maximum(bump, np.sin(np.pi * x) ** 2)
    Y = X + (out * (PP * MM) * (bump[None] * outer)[..., None])
    # cut again at each hair's own length
    for i in range(n):
        p = Y[i]; ok = ~np.isnan(p[:, 0]); q = p[ok]
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] / MM
        L = rem[i]
        keep = a <= L
        j = int(keep.sum())
        r = np.full_like(p, np.nan); r[:j] = q[:j]
        if j < len(q):
            f = (L - a[j - 1]) / max(a[j] - a[j - 1], 1e-9); r[j] = q[j - 1] + (q[j] - q[j - 1]) * f
        Y[i] = r
    return Y.astype(np.float32), dict(loops=LOOPS, pull_mm=LOOP_PULL_MM, loop_len_mm=LOOP_LEN_MM,
                                      loop_centres_mm=[round(float(c)) for c in centres])


# ---------------------------------------------------------------- gauges and pictures
def strands(G, wound):
    """Every tied hair root to end: its way over the head, then its bun part (the tie point once)."""
    hp = G['head_paths'].astype(float)
    out = []
    for k in range(len(hp)):
        b = wound[k]; b = b[~np.isnan(b[:, 0])]
        out.append(np.vstack([hp[k], b[1:]]))
    return out


def section_sheet(head, paths, group, C, nrm, out):
    from PIL import Image, ImageDraw
    H = SF.load_head(head)
    W = 760
    cuts = [(0, 0.0, (1, 2), (0.05, 0.85, 0.1, 1.05), 'midline cut (x = 0), from her left (back to the right)'),
            (0, 30 * MM, (1, 2), (0.05, 0.85, 0.1, 1.05), '30 mm to her left of the midline'),
            (2, float(C[2]), (0, 1), (-0.45, 0.45, 0.0, 0.9), 'level cut through the base, from above')]
    Q = {}
    for p, g in zip(paths, group):
        q = np.concatenate([p[:-1] * (1 - f) + p[1:] * f for f in (0, 0.25, 0.5, 0.75)])
        Q.setdefault(g, []).append(q)
    Q = {g: np.concatenate(v) for g, v in Q.items()}
    panels = []
    for ax, at, (u, v), box, name in cuts:
        s = W / (box[1] - box[0]); hh = int((box[3] - box[2]) * s)
        im = Image.new('RGB', (W, hh), (245, 245, 245)); dr = ImageDraw.Draw(im)
        px = lambda a, b: ((a - box[0]) * s, (box[3] - b) * s)
        for a, b in H[np.abs(H[:, ax] - at) < 1.2 * MM][:, [u, v]]:
            dr.point(px(a, b), fill=(150, 150, 150))
        for g, q in Q.items():
            for a, b in q[np.abs(q[:, ax] - at) < 0.7 * MM][:, [u, v]]:
                x0, y0 = px(a, b); dr.rectangle([x0, y0, x0 + 1, y0 + 1], fill=COL[g])
        cx, cy = px(C[u], C[v]); dr.line([cx - 8, cy, cx + 8, cy], fill=0); dr.line([cx, cy - 8, cx, cy + 8], fill=0)
        e = C + nrm * 0.35; ex_, ey_ = px(e[u], e[v]); dr.line([cx, cy, ex_, ey_], fill=(200, 0, 0))
        dr.line([20, hh - 20, 20 + 20 * MM * s, hh - 20], fill=0, width=3); dr.text((20, hh - 16), '20 mm', fill=0)
        dr.text((10, 8), name, fill=0)
        panels.append(im)
    hm = max(p.height for p in panels)
    sheet = Image.new('RGB', (W * len(panels), hm + 22), 'white'); dr = ImageDraw.Draw(sheet)
    for i, p in enumerate(panels):
        sheet.paste(p, (W * i, 0))
    lx = 8
    for g_, c_ in COL.items():
        dr.rectangle([lx, hm + 5, lx + 12, hm + 17], fill=c_); dr.text((lx + 16, hm + 5), g_, fill=0); lx += 130
    dr.text((lx, hm + 5), '+ the tie, red: the coil\'s axis (skin normal at the base)', fill=0)
    sheet.save(os.path.join(out, 'bun-wind-section.png'))


def render(B, head, paths, group, hairs, out, name, coded=True, size=640, quick=False, full=False):
    import ponytail_render as PR
    import render as RD
    from PIL import Image, ImageDraw
    RD.HEAD_CLOUD = SF.load_head(head); RD.SCALP_F = B['F']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    if quick:                                                           # every other strand at twice the hairs, three views
        k = np.arange(0, len(paths), 2); paths = [paths[i] for i in k]; group = group[k]; hairs = np.asarray(hairs)[k] * 2
    Pd = np.array([PR.resample(p, n=150) for p in paths])
    orig = PL.with_depth(RD, B['surf'])
    base_shade = RD.shade
    lin = (np.array([COL[g] for g in group], float) / 255.0) ** 2.2
    if coded:
        def tinted(P_, T_, along, fwd, mode, sh, sky=None, child=None):
            c = base_shade(P_, T_, along, fwd, 'clay', sh, sky=sky, child=child)
            lum = c.mean(1, keepdims=True)
            return np.minimum(lum / max(float(np.percentile(lum, 95)), 1e-6), 1.1) * 0.9 * lin[child]
        RD.shade = tinted
    tiles = []
    for az, label, box in ((BK.PHOTO_AZ, "the photo's angle", (-0.95, 0.95, -0.1, 1.15)), (180, 'back', (-0.95, 0.95, -0.1, 1.15)),
                           (270, 'her right side', (-0.95, 0.95, -0.1, 1.15)), (90, 'her left side', (-0.95, 0.95, -0.1, 1.15)),
                           (BK.PHOTO_AZ, "close-up, the photo's angle", (-0.55, 0.05, 0.15, 0.8)))[:(3 if quick else 5)]:
        cv = RD.Canvas(size, az, box)
        PL.DEPTH['px'] = cv.px
        mode = 'full' if full else 'clay'
        bg, zb = RD.clay_backdrop(cv, B['surf'], body, mode)
        img = RD.render_hair(cv, Pd, mode, bg, zb, hairs)
        tiles.append(((RD.to_srgb(img) * 255).astype(np.uint8), label))
    RD.shade = orig
    hmax = max(t.shape[0] for t, _ in tiles)
    sheet = Image.new('RGB', (sum(t.shape[1] for t, _ in tiles), hmax + 26), 'white')
    x = 0; dr = ImageDraw.Draw(sheet)
    for t, label in tiles:
        sheet.paste(Image.fromarray(t), (x, 24)); dr.text((x + 8, 6), label, fill=0); x += t.shape[1]
    if coded:
        lx = 8
        for g_, c_ in COL.items():
            dr.rectangle([lx, hmax + 8, lx + 12, hmax + 20], fill=c_); dr.text((lx + 16, hmax + 8), g_, fill=0); lx += 130
    sheet.save(os.path.join(out, name + '.png'))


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
    from scipy.spatial import cKDTree
    FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
    tm = {}; t0 = time.time()
    B = PF.build(head)
    HR = RS.HR
    body = json.load(gzip.open(head))['bodies']['mannequin']
    sdf = LH.body_sdf(B['surf'], body, cache, SC.arr_key(B['surf'].u, B['surf'].r))
    tm['field_s'] = round(time.time() - t0, 1)
    G = np.load(gather, allow_pickle=True)
    C, nrm = G['base'].astype(float), G['normal'].astype(float)
    T = C - nrm * BG.BASE_OFF_MM * MM
    ex = np.array([1.0, 0, 0]); up = PF.unit(np.array([0, 0, 1.0]) - nrm[2] * nrm)
    t1 = time.time()
    M = SC.cached(cache, 'coilframe', (SC.arr_key(T, nrm), GRID_MM, GRID_HALF_MM, SC.fn_key(coil_map)),
                  lambda: coil_map(T, ex, up, nrm, sdf, HR), keep=2)
    tm['map_s'] = round(time.time() - t1, 1)
    hp = G['head_paths'].astype(float); lab = G['lab']; tied = G['tied']; pieces = list(G['pieces'])
    wh = G['hairs'][tied].astype(float)
    way = np.linalg.norm(np.diff(hp, axis=1), axis=2).sum(1) / MM
    # the bun presses the head's hair under it flat (step 7's pins hold it there): each hair's height over the skin within
    # the bun's footprint is squeezed toward the layer its section makes at the tie's packing (pull_solve.TIE_PACKING 0.5,
    # "a tie packs to about 0.5"): all the middle's hair through a ring of radius R round the base, n x a / (0.5 x 2 pi R).
    # (Unpressed, the middle's pulled hair bridged 25 mm over the skin beside the base and the coil sat on it, 10 to 15
    # mm off the head: w8, John chose "Seat it", 2026-12-03.) Order is kept: a hair higher before is higher after.
    n_mid = float(wh[lab == 0].sum())
    def press():
        X = hp.copy()
        c = to_coil(M, X.reshape(-1, 3)).reshape(X.shape)
        Rr = np.hypot(c[..., 0], c[..., 1])
        g1 = M['g1']; nn = len(g1)
        i = np.clip(np.round((c[..., 0] - g1[0]) / GRID_MM), 0, nn - 1).astype(int); j = np.clip(np.round((c[..., 1] - g1[0]) / GRID_MM), 0, nn - 1).astype(int)
        zs = M['zskin'][i, j]
        h = np.maximum(c[..., 2] - zs, 0.0)
        Lt = np.clip(n_mid * HAIR_AREA_MM2 / (PRESS_PACKING * 2 * np.pi * np.maximum(Rr, 1.0)), 1.0, 6.0)
        f = 1 - sm(PRESS_R_MM, PRESS_R_MM + PRESS_FADE_MM, Rr)
        arc = np.c_[np.zeros(len(X)), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2), axis=1)] / MM
        f = f * sm(5.0, 15.0, arc[:, -1:] - arc)                        # (the last 15 mm rise into the elastic as before)
        h2 = h * (1 - f) + (Lt * h / (h + Lt)) * f
        dz = (h2 - h)
        return (X + dz[..., None] * MM * M['n']).astype(float)
    if '--no-press' in a:                                           # a taut gather already lies on the head (research.md 7.11)
        press = lambda: G['head_paths'].astype(float)
    hp = SC.cached(cache, 'press' if '--no-press' not in a else 'nopress', (SC.arr_key(G['head_paths'], lab), SC.arr_key(M['zskin']), SC.src_key(inspect.getsource(press)), PRESS_PACKING, PRESS_R_MM, PRESS_FADE_MM), press, keep=2)
    way0 = way
    way = np.linalg.norm(np.diff(hp, axis=1), axis=2).sum(1) / MM
    global HAIR_MM, PACKING, ENDS_OUT, START_DEG, SPIN, PETALS
    PETALS = '--petals' in a
    if '--rope-packing' in a:
        PACKING = float(a[a.index('--rope-packing') + 1])
    if HAIR_MM is None:
        HAIR_MM = float(round(BUN_HAIR_CM3 * 1000 / (wh.sum() * HAIR_AREA_MM2) + (way * wh).sum() / wh.sum()))
    print('hair length %.0f mm (mean way %.0f mm)' % (HAIR_MM, (way * wh).sum() / wh.sum()), file=sys.stderr)
    rem = np.maximum(HAIR_MM - way, 5.0)
    ring = hp[:, -1]
    G = dict(G); G['head_paths'] = hp
    # the head's hair under the coil: its height over each grid cell (middle section's own last 15 mm excluded: that is
    # the pony rising into the elastic, the post the coil winds round)
    t2 = time.time()
    def under_grid():
        arc = np.c_[np.zeros(len(hp)), np.cumsum(np.linalg.norm(np.diff(hp, axis=1), axis=2), axis=1)] / MM
        to_tie = arc[:, -1:] - arc
        keep = ~((lab[:, None] == 0) & (to_tie < 15.0))
        Xh = hp[keep]
        cc = to_coil(M, Xh)
        n = len(M['g1']); Hm = M['zskin'].copy()
        ok = (np.abs(cc[:, 0]) < GRID_HALF_MM) & (np.abs(cc[:, 1]) < GRID_HALF_MM) & (cc[:, 2] < 40) & (cc[:, 2] > -100)
        i = np.round((cc[ok, 0] - M['g1'][0]) / GRID_MM).astype(int); j = np.round((cc[ok, 1] - M['g1'][0]) / GRID_MM).astype(int)
        np.maximum.at(Hm, (i, j), cc[ok, 2])
        from scipy.ndimage import maximum_filter, gaussian_filter
        return gaussian_filter(maximum_filter(Hm, size=5), 1.5)
    Hm = SC.cached(cache, 'undergrid', (SC.arr_key(hp, lab), SC.arr_key(M['zskin']), SC.src_key(inspect.getsource(under_grid))), under_grid, keep=2)
    def under_v(x, y):
        i = np.clip(np.round((np.asarray(x) - M['g1'][0]) / GRID_MM), 0, len(M['g1']) - 1).astype(int)
        j = np.clip(np.round((np.asarray(y) - M['g1'][0]) / GRID_MM), 0, len(M['g1']) - 1).astype(int)
        return Hm[i, j]
    def under_h(x, y):
        return float(under_v(x, y))
    mid = lab == 0
    # a one-tie gather (bun_pony --save-gather; John, 2026-12-04: one ponytail) has no side pieces: the whole tail is the coil
    sides = [nm for nm in SIDE_ORDER if nm in pieces and (lab == pieces.index(nm)).any()]
    # step 6a: the under pieces, laid beneath where the bun will sit (on the pressed head hair, round under the first
    # wrap's centre), so the coil sits on them (w8 laid them round the coil's foot and they hung 23 mm below the bun)
    t0 = float(lock_size(wh[mid].sum())[0]); ring_R = np.sqrt(wh[mid].sum() * HAIR_AREA_MM2 / STEM_PACKING / np.pi) + 0.5 * t0
    def unders():
        res = {}
        for name in sides:
            if BG.ROUTE[name] != 'under':
                continue
            k = pieces.index(name); sel = lab == k
            occ = np.concatenate([hp[lab != k].reshape(-1, 3)] + [r['X'][:, ::2].reshape(-1, 3) for r in res.values()])
            kd = cKDTree(occ[~np.isnan(occ[:, 0])])
            res[name] = side_piece(name, 'under', G['tie_c'][k].astype(float), PF.unit(G['tie_t'][k].astype(float)), ring[sel], rem[sel], wh[sel],
                                   dict(cl=np.zeros((2, 3)), R=np.zeros(2), th=np.zeros(2), w=np.zeros(2)), M, kd, sdf, HR, under_h, kd, None, ring_R=ring_R)
            print('under', name, res[name]['rep'], file=sys.stderr)
        return res
    ukey = (SC.arr_key(hp, lab, G['tie_c'], G['tie_t']), SC.arr_key(Hm), SC.src_key(inspect.getsource(side_piece)), SC.src_key(inspect.getsource(drop)),
            SC.fn_key(side_piece), SIDE_ORDER, SIDE_LEAD_MM, SIDE_TUCK_MM, SIDE_W_OVER_T, round(ring_R, 3))
    UN = SC.cached(cache, 'unders', ukey, unders, keep=2)
    # what the coil sits on: the head's pressed hair and the under pieces
    Hm0 = Hm
    if UN:
        Hm = Hm.copy()
        U = np.concatenate([r['X'].reshape(-1, 3) for r in UN.values()]); U = U[~np.isnan(U[:, 0])]
        cu = to_coil(M, U); g1 = M['g1']; nn = len(g1)
        ok = (np.abs(cu[:, 0]) < GRID_HALF_MM) & (np.abs(cu[:, 1]) < GRID_HALF_MM)
        i = np.round((cu[ok, 0] - g1[0]) / GRID_MM).astype(int); j = np.round((cu[ok, 1] - g1[0]) / GRID_MM).astype(int)
        Hu = np.full((nn, nn), -1e9); np.maximum.at(Hu, (i, j), cu[ok, 2])
        from scipy.ndimage import maximum_filter
        Hm = np.maximum(Hm, maximum_filter(Hu, size=3))
    ckey = (SC.arr_key(hp[mid], wh[mid]), SC.arr_key(Hm), SC.src_key(inspect.getsource(coil)), SC.fn_key(coil), HAIR_MM, PACKING, CLIMB_DEG, STEM_PACKING,
            WIDTH_OVER_THICK, TWIST_PITCH_MM, STEP_MM, LEAD_MM, GAP_MM, SPIN, START_DEG, TUCK_MM)
    loop_of = None
    if '--loops' in a:
        # the tail divided into LOOPS_N sections, each twisted and wound into its own loop near the base, ends out, one at a
        # time (research.md 7.17). A hair's section is where it sits in the bundle at the tie: wedges of equal hair round the
        # tie's axis; each wedge winds on its own side of the base. The lower loops are laid first; each rests on the head's
        # hair and the loops laid before it (the height grid, raised by every loop laid).
        ENDS_OUT = True
        def loops():
            global START_DEG, SPIN, R0_SET, CLIMB_DEG
            cd0 = CLIMB_DEG; CLIMB_DEG = LOOP_CLIMB_DEG
            im = np.where(mid)[0]
            off = to_coil(M, ring[im]) - to_coil(M, C[None])[0]
            ang = np.arctan2(off[:, 1], off[:, 0])
            oa = np.argsort(ang, kind='stable'); ca = (np.cumsum(wh[im][oa]) - 0.5 * wh[im][oa]) / wh[im].sum()
            sec = np.empty(len(im), int); sec[oa] = np.minimum((ca * LOOPS_N).astype(int), LOOPS_N - 1)
            Hk = Hm.copy(); g1 = M['g1']; nn = len(g1)
            Kc = int(np.ceil(rem[im].max() / STEP_MM)) + 2
            X = np.full((len(im), Kc, 3), np.nan, np.float32); reps = []; cls = []
            order = sorted(range(LOOPS_N), key=lambda q: np.sin(np.average(ang[sec == q], weights=wh[im][sec == q])))     # lowest first
            stem_all = np.sqrt(wh[im].sum() * HAIR_AREA_MM2 / STEM_PACKING / np.pi); t_sec = float(lock_size(wh[im].sum() / LOOPS_N)[0])
            n_laid = 0
            s0, sp0 = START_DEG, SPIN
            phis = np.array([np.arctan2(np.average(np.sin(ang[sec == q]), weights=wh[im][sec == q]), np.average(np.cos(ang[sec == q]), weights=wh[im][sec == q])) for q in range(LOOPS_N)])
            rk = np.argsort(np.argsort(phis)); base_ = np.angle(np.exp(1j * (phis - rk * 2 * np.pi / LOOPS_N)).mean())
            phi_even = base_ + rk * 2 * np.pi / LOOPS_N
            BL = Ball(stem_all / float(np.mean(BALL_AXES_MM))) if '--ball' in a else None
            for q in order:
                m = sec == q
                phi = float(np.arctan2(np.average(np.sin(ang[m]), weights=wh[im][m]), np.average(np.cos(ang[m]), weights=wh[im][m])))
                cx, cy = LOOP_OFF_MM * np.cos(phi), LOOP_OFF_MM * np.sin(phi)
                Mq = dict(M, T=M['T'] + (cx * M['ex'] + cy * M['up']) * MM)
                def uv(x, y, cx=cx, cy=cy, Hk=(Hm if BL is not None else Hk)):      # (the whorl's arms lie on shells, not on each other)
                    i = np.clip(np.round((np.asarray(x) + cx - g1[0]) / GRID_MM), 0, nn - 1).astype(int)
                    j = np.clip(np.round((np.asarray(y) + cy - g1[0]) / GRID_MM), 0, nn - 1).astype(int)
                    return Hk[i, j]
                START_DEG = float(np.degrees(phi))                          # each section starts on its own side of the base
                if BL is not None:                                          # the arms evenly round the base, in the wedges' order
                    phi = phi_even[q]
                # alternate hands by place round the base, so neighbours cross (by laying order, two neighbours turned the same
                # way, bunched on one side and left the other 15 mm short: w31a, rejected by self)
                par = (int(rk[q]) % 2) if BL is not None else (n_laid % 2)
                SPIN = 1.0 if par == 0 else -1.0                            # back and forth
                if PETALS:                                                  # every second C goes to the gap on the same side, so each
                    SPIN = 1.0                                              # gap gets one (by place, two went to one gap and left one empty: w32b)
                ring_i = n_laid * LOOP_RINGS // LOOPS_N                     # inner ring first
                R0_SET = stem_all + (0.5 + ring_i) * t_sec
                n_laid += 1
                if BL is not None:
                    cq = ball(Mq, C, ring[im][m], rem[im][m], wh[im][m], lambda x, y: float(uv(x, y)), BL, phi, SPIN, waves='--waves' in a, seed=int(q),
                              apex=(n_laid == LOOPS_N), layer=(1 if par == 0 else -1))      # one hand over, the other under, alternating round the base (by laying order
                              # the two over arms sat on her left: 15 to 20 mm proud there, 15 mm short on the right, w31a)
                else:
                    cq = coil(Mq, C, ring[im][m], rem[im][m], wh[im][m], lambda x, y: float(uv(x, y)), sdf, HR, uv)
                Xq = cq['X']
                if BL is not None and '--no-pull' not in a:              # a few loops pulled wider, at uneven places on the outer arm
                    a0_, a1_ = cq['s_arm']
                    cen = np.array([a0_ + f_ * (a1_ - a0_) for f_ in PULL_AT[(n_laid - 1) % LOOPS_N]])
                    cl3 = to3d(Mq, cq['cl'][:, 0], cq['cl'][:, 1], cq['cl'][:, 2])
                    Xq, lr_ = loosen(Xq, rem[im][m], cl3, cq['s'], cq['lead'], float(rem[im][m].max()), Mq['T'], Mq['n'], centres=cen, whole=LOOP_WHOLE, length=BALL_LOOP_LEN_MM, pull=BALL_LOOP_PULL_MM)
                    cq['rep']['pulled_at_mm'] = lr_['loop_centres_mm']
                if '--no-loosen' not in a and BL is None:
                    cl3 = to3d(Mq, cq['cl'][:, 0], cq['cl'][:, 1], cq['cl'][:, 2])
                    Xq, _ = loosen(Xq, rem[im][m], cl3, cq['s'], cq['lead'], float(rem[im][m].max()), Mq['T'], Mq['n'])
                X[m, :Xq.shape[1]] = Xq
                pts = Xq.reshape(-1, 3); pts = pts[~np.isnan(pts[:, 0])].astype(float)
                cu = to_coil(M, pts)
                ok = (np.abs(cu[:, 0]) < GRID_HALF_MM) & (np.abs(cu[:, 1]) < GRID_HALF_MM)
                i = np.round((cu[ok, 0] - g1[0]) / GRID_MM).astype(int); j = np.round((cu[ok, 1] - g1[0]) / GRID_MM).astype(int)
                Hu = np.full((nn, nn), -1e9); np.maximum.at(Hu, (i, j), cu[ok, 2])
                from scipy.ndimage import maximum_filter
                Hk = np.maximum(Hk, maximum_filter(Hu, size=3))
                reps.append(dict(cq['rep'], loop=int(q), centre_deg=round(float(np.degrees(phi))), hair_share=round(float(wh[im][m].sum() / wh[im].sum()), 3)))
                cls.append(cq)
            START_DEG, SPIN = s0, sp0; R0_SET = None; CLIMB_DEG = cd0
            c0 = cls[0]
            return dict(X=X, s=c0['s'], cl=c0['cl'], t=c0['t'], w=c0['w'], th=c0['th'], R=c0['R'], lead=c0['lead'], c0=c0['c0'],
                        rep=dict(loops=reps), sec=sec)
        lkey = (ckey, 'spin-by-place-3', '--ball' in a, '--waves' in a, SC.src_key(inspect.getsource(ball)), BALL_AXES_MM, BALL_IN_TOP_DEG, BALL_RIM_DEG, BALL_OUT_TOP_DEG, BALL_TILT_DEG, BALL_RING_DEG, BALL_WALK, WAVE_PITCH_MM, WAVE_AMP_MM, WAVE_SUBLOCKS, WISP_MM, WISP_CLEAR_MM, WISP_TUFT, WISP_WAVE_AMP_MM, PULL_PER_SECTION, '--no-pull' in a, BAND_W_MM, LOOP_WHOLE, BALL_LOOP_LEN_MM, BALL_LOOP_PULL_MM, BALL_APEX_PAST_DEG, PULL_AT, BALL_TUCK_DEG, WISP_SHARE, PETALS, PETAL_TOP_DEG, PETAL_RIM_DEG, PETAL_FOOT_DEG, PETAL2_TOP_DEG, PETAL_FOOT_R, SC.src_key(inspect.getsource(petal_way)), 'loops', LOOPS_N, LOOP_OFF_MM, LOOP_RINGS, LOOP_CLIMB_DEG, SC.src_key(inspect.getsource(loosen)), LOOPS, LOOP_PULL_MM, LOOP_LEN_MM, '--no-loosen' in a)
        CO = SC.cached(cache, 'loops', lkey, loops, keep=2)
        loop_of = CO['sec']
        a = a + ['--no-loosen']                                         # (each loop is loosened as it is laid)
    else:
        CO = SC.cached(cache, 'coil', ckey, lambda: coil(M, C, ring[mid], rem[mid], wh[mid], under_h, sdf, HR, under_v), keep=2)
    tm['coil_s'] = round(time.time() - t2, 1)
    print('coil', CO['rep'], file=sys.stderr)
    # step 7, the coil's part: its loops pulled out before the over pieces are laid, so each piece lies on the loops under
    # it (pulled after, the loops went through the pieces: w7, rope centre to coil 0.01 of its half thickness, rejected
    # by self). A stylist pulling a loop from under a laid piece lifts the piece with it: the same place.
    t5 = time.time()
    if '--no-loosen' not in a:
        cl3 = to3d(M, CO['cl'][:, 0], CO['cl'][:, 1], CO['cl'][:, 2])
        LX, lrep = SC.cached(cache, 'loosen', (ckey, SC.src_key(inspect.getsource(loosen)), LOOPS, LOOP_PULL_MM, LOOP_LEN_MM),
                             lambda: loosen(CO['X'], rem[mid], cl3, CO['s'], CO['lead'], float(rem[mid].max()), M['T'], M['n']), keep=2)
        CO = dict(CO, X=LX); CO['rep'] = dict(CO['rep'], loosen=lrep)
    tm['loosen_s'] = round(time.time() - t5, 1)
    # step 6b: the over pieces, across the bun's face, each laid on what is there before it
    t3 = time.time()
    def overs():
        cc = to_coil(M, CO['X'].reshape(-1, 3)[~np.isnan(CO['X'].reshape(-1, 3)[:, 0])])
        phc = np.arctan2(cc[:, 1], cc[:, 0]); rc_ = np.hypot(cc[:, 0], cc[:, 1])
        bins = np.linspace(-np.pi, np.pi, 73); wl = []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            q = (phc >= b0) & (phc < b1); r_ = rc_[q]; o = q.copy(); o[q] = r_ > np.percentile(r_, 60)
            wl.append(np.percentile(cc[o, 2], [3, 97]))
        wl = np.array(wl); bc = 0.5 * (bins[:-1] + bins[1:])
        wall = lambda ph: (float(np.interp(np.angle(np.exp(1j * ph)), bc, wl[:, 0], period=2 * np.pi)), float(np.interp(np.angle(np.exp(1j * ph)), bc, wl[:, 1], period=2 * np.pi)))
        res = {}
        for name in sides:
            if BG.ROUTE[name] != 'over':
                continue
            k = pieces.index(name); sel = lab == k
            laid = [r['X'][:, ::2].reshape(-1, 3) for r in list(UN.values()) + list(res.values())]
            others = np.concatenate([hp[(lab != k)].reshape(-1, 3), CO['X'][:, ::2].reshape(-1, 3)] + laid)
            others = others[~np.isnan(others[:, 0])]
            kd = cKDTree(others)
            bun = np.concatenate([CO['X'][:, ::2].reshape(-1, 3)] + laid)
            kd_bun = cKDTree(bun[~np.isnan(bun[:, 0])])
            res[name] = side_piece(name, 'over', G['tie_c'][k].astype(float), PF.unit(G['tie_t'][k].astype(float)), ring[sel], rem[sel], wh[sel], CO, M, kd, sdf, HR, under_h, kd_bun, wall)
            print('over', name, res[name]['rep'], file=sys.stderr)
        return res
    okey = (ckey, SC.arr_key(CO['X']), ukey, SC.src_key(inspect.getsource(side_piece)), SC.src_key(inspect.getsource(drop)))
    OV = SC.cached(cache, 'overs', okey, overs, keep=2)
    SD = {k: (UN.get(k) or OV.get(k)) for k in sides}
    tm['sides_s'] = round(time.time() - t3, 1)
    # every tied hair, root to end
    n = len(hp); Kmax = max([CO['X'].shape[1]] + [r['X'].shape[1] for r in SD.values()])
    wound = np.full((n, Kmax, 3), np.nan, np.float32)
    wound[mid, :CO['X'].shape[1]] = CO['X']
    for name, r in SD.items():
        k = pieces.index(name); wound[lab == k, :r['X'].shape[1]] = r['X']
    # step 8: pinned and settled into one mass (bun_settle; research.md section 7.8): the hair spreads to the photo's
    # packing inside the photo's measured bun (bun_block's dome, --dome), held by the pins, each hair its own length
    if '--dome' in a:
        import bun_settle as BS
        t6 = time.time()
        dz = np.load(a[a.index('--dome') + 1])
        HHm = 1.0 / MM
        dome = dict(P=dz['P'] * HHm, N=dz['N'], O=dz['O'] * HHm, n=dz['n'], ex=dz['ex'], up=dz['up'], half_w=float(dz['half_w_mm']), half_h=float(dz['half_h_mm']))
        sv = np.zeros(hp.shape[:2]); sv[:, 1:] = np.linalg.norm(np.diff(hp, axis=1), axis=2) * HHm * wh[:, None] * HAIR_AREA_MM2
        def skin(Y):
            d_, g_ = HR._sample(sdf, Y * MM)
            return d_ * HHm, BS._unit(g_)
        s_iters = int(a[a.index('--settle-iters') + 1]) if '--settle-iters' in a else BS.ITERS
        def settle():
            W2, srep = BS.settle(wound.astype(float) * HHm, wh, hp.reshape(-1, 3) * HHm, sv.ravel(), dome, skin, iters=s_iters,
                                 log=lambda r: print('settle', r, file=sys.stderr))
            return (W2 * MM).astype(np.float32), srep
        skey = (SC.arr_key(wound), SC.arr_key(hp, wh), SC.arr_key(dz['P']), SC.src_key(open(BS.__file__).read()), s_iters)
        gauge_before = BS.gauges(wound.astype(float) * HHm, wh, np.array([pieces[l] for l in lab]), None, None, dome)
        wb = wound.astype(float) * HHm
        gauge_before['groove_mm_by_cut_deg'] = BS.groove(hp.reshape(-1, 3) * HHm, wb[~np.isnan(wb[..., 0])], dome)
        wound, srep = SC.cached(cache, 'settle', skey, settle, keep=2)
        srep = dict(srep, before=gauge_before, after=BS.gauges(wound.astype(float) * HHm, wh, np.array([pieces[l] for l in lab]), None, None, dome))
        wb = wound.astype(float) * HHm
        srep['after']['groove_mm_by_cut_deg'] = BS.groove(hp.reshape(-1, 3) * HHm, wb[~np.isnan(wb[..., 0])], dome)
        tm['settle_s'] = round(time.time() - t6, 1)
        print('settle', srep['before'], '->', srep['after'], file=sys.stderr)
    else:
        srep = None
    paths = strands(G, wound)
    group = np.array([pieces[l] for l in lab]).astype('U12')
    if loop_of is not None:
        group[np.where(mid)[0]] = np.array(LOOP_GROUP)[loop_of % len(LOOP_GROUP)]
    kept = np.where(G['groups'] == 'kept')[0]
    paths += [p.astype(float) for p in G['paths'][kept]]
    group = np.r_[group, np.array(['kept'] * len(kept))]
    hairs = np.r_[wh, G['hairs'][kept]]
    # gauges
    rep = dict(coil=CO['rep'], sides={k: v['rep'] for k, v in SD.items()})
    if srep is not None:
        rep['settle'] = srep
    full = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / MM for p in paths[:n]])
    jump = np.array([np.linalg.norm(wound[k, 0] - hp[k, -1]) / MM for k in range(n)])
    rep['joined_to_root_share'] = round(float(wh[jump < 0.5].sum() / wh.sum()), 4)
    rep['hair_length_drawn_over_cut_p5_p50_p95'] = [round(float(v), 3) for v in np.percentile(full / HAIR_MM, [5, 50, 95])]
    # nothing in the skin
    allb = wound.reshape(-1, 3); allb = allb[~np.isnan(allb[:, 0])].astype(float)
    dsk = HR._sample(sdf, allb)[0] / MM
    rep['bun_points_inside_skin_share'] = round(float((dsk < 0).mean()), 4)
    rep['bun_points_off_skin_mm_min_p1'] = [round(float(dsk.min()), 1), round(float(np.percentile(dsk, 1)), 1)]
    # the ropes against the coil: centre line to the nearest coil hair, against the rope's half thickness
    kdc = cKDTree(CO['X'][:, ::1].reshape(-1, 3)[~np.isnan(CO['X'][:, ::1].reshape(-1, 3)[:, 0])])
    rep['rope_centre_to_coil_mm_min_over_half_thick'] = {k: round(float(kdc.query(v['cl'][int(SIDE_LEAD_MM):-int(SIDE_TUCK_MM)])[0].min() / MM / (0.5 * v['t'])), 2) for k, v in SD.items()}
    # bend: sharpest turn of each centre line, as a radius
    def min_radius(P):
        P = P[::3]; v = np.diff(P, axis=0); l = np.linalg.norm(v, axis=1); vu = v / l[:, None]
        ang = np.arccos(np.clip((vu[1:] * vu[:-1]).sum(1), -1, 1))
        return float(np.percentile((l[1:] / MM) / np.maximum(ang, 1e-6), 1))
    rep['centre_line_bend_radius_mm_p1'] = dict(coil=round(min_radius(to3d(M, CO['cl'][:, 0], CO['cl'][:, 1], CO['cl'][:, 2])), 1),
                                                **{k: round(min_radius(v['cl']), 1) for k, v in SD.items()})
    rep['pins'] = {k: v['pins'] for k, v in SD.items()}
    # the photo's outline from its camera (bun_block.profile on the hair past the ties)
    import render as RD
    cvp = RD.Canvas(700, BK.PHOTO_AZ, (-0.95, 0.95, -0.1, 1.15))
    unit_ = 1.0 + BG.HAIR_OVER_CROWN
    lobe = B['surf'].side_x(SF.EAR_BOTTOM)
    lobe3 = np.array([-abs(lobe[0]), lobe[1], SF.EAR_BOTTOM])
    cb = to_coil(M, allb)
    inb = (np.hypot(cb[:, 0], cb[:, 1]) < 85) & (cb[:, 2] > 0)                 # the bun: within 85 mm of its axis, off the base
    got = BK.profile(allb[inb], cvp, lobe3, unit_)
    rep['outline_from_photo_camera'] = {k: round(float(v), 3) for k, v in got.items()}
    rep['outline_photo'] = BK.PROFILE
    rep['outline_gap_model_minus_photo'] = {k: round(float(got[k] - BK.PROFILE[k]), 3) for k in BK.PROFILE}
    rep['timing'] = tm
    np.savez_compressed(os.path.join(out, 'bun-wind-paths.npz'), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
    json.dump(rep, open(os.path.join(out, 'bun-wind.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))
    t4 = time.time()
    if '--color' in a:
        # the Warden's own colours (the creator is the ground truth for hair): hair tone #36251c, natural level 3 dark brown
        # (hair_blonde.TONE), melanin 2.4 / 0.4 (render.py's dark brown, [PBR4]); skin #efcfb9 (hair_blonde.SKIN)
        import render as RD
        RD.FILL_SRGB = (0x36, 0x25, 0x1c); RD.CE, RD.CP = 2.4, 0.4; RD.SKIN_SRGB = (0xef, 0xcf, 0xb9)
        RD.OIT_EXACT = True                                              # a bun is thick: front-to-back blending (render.OIT_EXACT)
        render(B, head, paths, group, hairs, out, 'bun-wind-color', coded=False, quick='--quick' in a, full=True)
        tm['render_s'] = round(time.time() - t4, 1)
        json.dump(rep, open(os.path.join(out, 'bun-wind.json'), 'w'), indent=1, default=float)
        print('timing', tm, file=sys.stderr)
        return
    section_sheet(head, paths, group, C, nrm, out)
    render(B, head, paths, group, hairs, out, 'bun-wind-coded', coded=True, quick='--quick' in a)
    if '--quick' not in a or '--clay' in a:
        render(B, head, paths, group, hairs, out, 'bun-wind-clay', coded=False, quick='--quick' in a)
    tm['render_s'] = round(time.time() - t4, 1)
    tm['stages'] = SC.report()
    json.dump(rep, open(os.path.join(out, 'bun-wind.json'), 'w'), indent=1, default=float)
    print('timing', tm, file=sys.stderr)


if __name__ == '__main__':
    main()
