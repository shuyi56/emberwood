"""Half-up ponytail (John's nine-panel tutorial, panel 1) from the Warden's old wavy groom (round 156,
asset-wavyFull-groom157.json): the top section gathered at the back of the head, the rest left loose as it was.

    python3 tools/hair/half_up.py HEAD ASSET OUT [--cache DIR] [--field-cache DIR] [--quick] [--real] [--no-render]

No elastic is modelled (John 2026-12-05: "You don't need the elastic hair go back to the old hair"). The gather is
a hand's grip: each top hair is held where it passes the gather point and leaves it again as from a root.

Sources:
  * Section: from the temples, level with the tops of the ears, back to the crown, gathered at the back of the head
    (hair.com "half ponytail" steps; Paul Mitchell, Ryan Richman "Bouncy Half-Up Pony").
  * Ear top level with the brow, at 2/3 of chin to head top (Farkas, anthropometry of the head and face: the ear
    spans brow to nose base). Here z 0.64 on head-v14 (chin z 0, head top z 1).
  * Panel 1, measured (ref9/steps-john-9.png, grid at 4x, 1 px = 0.54 mm DRAFT scale from the hair's 190 mm width):
    the gather sits 45 mm below the widest of the head; the tail is 32 mm wide at the gather, 80 mm at 72 mm below,
    100 mm at 115 mm below: a fan of about 16 deg half-angle at its edges (atan(34 / 115)).
  * Fan, from rejection 422's diagnosis: (1) the fill (Bando et al. 2003 SPH density term) runs every pass, so the
    tail holds its rest packing instead of 0.287 against 0.12; (2) the grip is a clamped end (Bertails et al. 2006):
    hang_rods `clamp`; (3) the hairs start leaving the grip in the measured cone, with their own wave as the rest
    shape (hang_rods `rest`: the styled shape held against gravity, arXiv 2412.16461).
"""
import gzip
import inspect
import json
import os
import sys
import time
import base64

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solvers', 'hair'))
import stage_cache as SC  # noqa: E402

MM = 1.0 / 219.0
SECTION_Z = 0.64          # SOURCED: the tops of the ears (brow level, Farkas), the section line from temple to temple
SIDE_Z = 0.64             # SOURCED: the sides are gathered from the tops of the ears (John 2026-12-05 "the hair needs
                          # to be gathered on the sides"; hair.com: temples / ear tops back). Panel 1's grid put the V's
                          # top at z 0.77 (30 px
SIDE_X = 0.33             # (16 mm) above its widest down to the gather, 115 px (62 mm) above it; on head-v14 the widest
                          # is z 0.70 at half-width 0.34, so the V starts at z 0.77 at x +-0.33 and closes at the gather.
                          # In front of the ears the line runs level at SIDE_Z along the temples (the sides hang loose)
PHI_GRIP = 0.5            # SOURCED: pull_solve.TIE_PACKING (chignon_ponytail PHI_TIE). Round 11 tried 0.31 (our hand-held
                          # rope, PHI_ROPE) after "gathered too tightly"; John 2026-12-05 then asked for a "Tighter gather"
HAIRS_PER_TOP = 1.0       # (set by main: the hairs each gathered strand carries)
A_HAIR_MM2 = 0.00385      # one hair's section, 70 um (Robbins ch. 9; hang_rods HAIR_AREA_MM2)
TIE_Z = 0.363             # John 2026-12-06, on try 17's back view: "Move it down too high" (the second time: the first
                          # moved it from z 0.52 to 0.425 by panel 1's grid, 71 mm under the widest of the head and 19 mm
                          # over the neck's first skin; a photo taken from above the head cannot give that height on a
                          # level camera). Now set on the head, not on the photo: a low ponytail is tied at the nape
                          # (hair.com "low ponytail": gathered at the nape of the neck), and head-v14's nape hairline, its
                          # lowest roots on the midline, is at z 0.363 (T2_Z's measure). 16 mm under try 17's tie (0.437)
TIE_OFF_MM = 8.0          # DRAFT: the gathered bundle's middle off the skin (its radius at loose packing)
FAN_DEG = 16.5            # MEASURED panel 1: the tail's edge half-angle below the gather
FAN_BACK_DEG = 0.0        # DRAFT: the tail leaves the grip straight down the back (10 deg stood it out behind her in
                          # the side view, round 3; panel 1 is a back view and gives no tilt)
PILE_MM = (1.5, 6.0)      # DRAFT: the combed top's height off the skin, nearest the gather to furthest (chignon FLAT_MM floor)
BANG_LEN_MM = 200.0       # bangs (the swept fringe, f151): the groom's strands under 200 mm (80 to 160 mm; the rest is 220 up)
SIDE_FRINGE_X = 0.20      # SOURCED: the fringe section is the triangle from the top of the head to the outer corners of the eyes
                          # (the standard cutting section, Milady); ex-ex 87 to 90 mm in women (Farkas), so +-44 mm = 0.20 u.
                          # Short hair rooted outside it is side hair, not fringe
SIDE_TIP_X = 0.30          # MEASURED asset: the curtain's ends hang at 64 to 100 mm out (66 mm = 0.30 u), the forehead fringe's inside that
SIDE_GROW = True          # (try 31, John 2026-12-06 on try 30's back view, the curtains by the ears circled: "Second tail needs
                          # to pull back the sides more change the model if you have to get the full rolls") the creator's short
                          # side hair (80 to 125 mm, rooted outside the fringe triangle) cannot reach a tie 150 mm away: it is
                          # grown to the rest of the hair's median length (one-length cut) and sectioned as the hair around it.
                          # This overrides the creator's lengths on John's word; the forehead fringe and the wisps rooted in
                          # front of the ears under the parting stay as the creator has them (panel 4 keeps wisps there)
BANG_Y = 9.0             # (every short strand is the fringe: its section runs 60 mm back over the top)
GRIP_ASPECT = 1.0         # (set by main) the grip's width over its depth: 1 a round, tight bundle
TOPSY_TIE_W_MM = 60.0     # MEASURED panel 2 (John 2026-12-06: "Loosen the tie so it doesn't fan out anymore like the picture"):
                          # the tail under the tie is a column, not a fan: 70 / 66 / 61 / 57 / 50 / 40 mm across at 44 / 53 / 63
                          # / 72 / 81 / 90 mm below the tie (dark run through the midline, rows 105 to 130, 1.84 mm per px),
                          # narrowing only as the cut ends thin out; by eye 46 to 52 mm just under the rolls. 60 mm taken for
                          # the bundle at the tie. Try 25 was 20 mm at 13 mm below and fanned to 65 at 90. At the grip's depth
                          # (its radius at PHI_GRIP) a 60 mm bundle packs at about 0.22: loose combed hair (hair_volume 0.12 to 0.3)
TOPSY_TAIL_FAN = 0.0      # the share of panel 1's fan (FAN_DEG) the tail keeps under a loose tie: none, it hangs as a column
TIP_FILL, TIP_MM = 0.3, 80.0   # EXPERIMENTAL (DRAFT): see settle
JOIN_MM = 30.0            # DRAFT: the length before the grip over which a hair's depth in the stack is drawn to its place in the grip (GRIP_MM and a little)
LIFT_SPAN_MM = 25.0       # DRAFT: the length over which a combed hair's lift over the loose hair under it is evened (see start_shapes)
PULL = 0.75               # DRAFT (round 11 0.5, round 10 1.0; John: "Tighter gather"): share of the laid line the brushed-back hair holds to on its way to the grip
GRIP_MM = 25.0            # SOURCED: a fist's grip on a gathered section, about the width of a finger and thumb (DRAFT 25 mm)
SEG_MM = 5.0
REAL_HAIRS = 110000.0     # SOURCED: a brown-haired head's count (Robbins, Chemical and Physical Behavior of Human Hair,
                          # ch. 1: about 110,000 brown, 140,000 blond, 90,000 red). The creator asset's 6 per strand is a
                          # render coverage (37,380 in all): the fill carried a third of the real hair and could not fan
WAVE_REST_GAIN = 1.4      # wave_set.REST_AMP_MM / photo_waves' settled 10 mm (CALIBRATED there): the rest wave is
                          # larger than the hung one because gravity draws it out; the old groom's wave is the hung one
STRAIGHT = True          # John 2026-12-05: "get rid of the curls". Every strand but the fringe straightened and hung
STRAIGHT_SIGMA_MM = 40.0  # the wave taken out with a smoothing along the strand: a 94 mm wave (photo_waves.WAVE) is
                          # gone under a 40 mm gaussian (its gain there exp(-2 (pi sigma / lam)^2) = 0.03)
ROOT_SET_MM = 22.0        # wavy_flow's raised root (22 mm held); in a half-up the hair left down is brushed smooth
                          # first (hair.com half-ponytail steps), so its roots are laid flat (LAY_FLAT_MM) and not held
LAY_FLAT_MM = (1.5, 40.0) # DRAFT: lift off the skin (the combed floor, chignon FLAT_MM) over this length from the root
COHERE = 0.25             # wave_set.COHERE: the spray's hold, each lock's hairs move as one
FRINGE_LIFT_MM = 9.0      # DRAFT: the fringe lies no further off the skin than the combed top under it (PILE_MM top) + 3 mm
REAL_TONE = '36251c'
REAL_SKIN = 'efcfb9'


def load_asset(path):
    d = json.load(open(path))['strands']
    c = np.frombuffer(base64.b64decode(d['counts']), '<u2').astype(int)
    P = np.frombuffer(base64.b64decode(d['pos']), '<i2').reshape(-1, 3) * d['q']
    o = np.r_[0, np.cumsum(c)]
    ids = np.frombuffer(base64.b64decode(d['ids']), 'u1').reshape(-1, 2)[:, 0].astype(int)   # (lock hash, piece hash)
    return [P[o[i]:o[i + 1]].astype(float) for i in range(len(c))], float(d['hairs_per_strand']), ids


def arclen(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def resample(p, step):
    s = arclen(p); q = np.arange(0, s[-1] + 1e-9, step)
    return np.c_[[np.interp(q, s, p[:, k]) for k in range(3)]].T


def section_z(R):
    """The parting's height under each root. Try 29: level at SECTION_Z all the way round the back (hair.com "half
    ponytail": the top section is taken from the temples, level with the tops of the ears, back round the head; all the
    hair under that line stays down). The V the panels show from behind is the gathered hair's own fall from that line
    to the low tie, lying over the hair left down, and not the parting.
    Tries 1 to 28 cut the parting itself as a V from the ear tops down to the tie: with the tie at the nape hairline the
    first section took 71,000 of the head's hairs and left 11,000 behind the ears, so panel 4's side bands came out
    11 mm wide against about 37 mm, and the first tail far too heavy (John 2026-12-06: "reduce the volume of the tail
    it's too much")."""
    return np.full(len(R), SECTION_Z)


def tie_point(H, loose, off_mm=TIE_OFF_MM):
    """The gather: at the back of the head at TIE_Z, on top of the loose hair below the section (the section is
    lifted and gathered over the hair left down, so the tail lies over it as in panel 1)."""
    m = (np.abs(H[:, 0]) < 0.03) & (np.abs(H[:, 2] - TIE_Z) < 0.015)
    p = H[m][np.argmax(H[m, 1])].copy()
    p[2] = TIE_Z                                                       # (the nearest skin point sat up to 3 mm over TIE_Z: try 12's tie came out at z 0.437 for 0.425)
    if loose is not None and len(loose):
        q = loose[(np.abs(loose[:, 0]) < 15 * MM) & (np.abs(loose[:, 2] - TIE_Z) < 5 * MM)]
        if len(q):
            p[1] = max(p[1], float(np.percentile(q[:, 1], 50)))   # (the hair under the bundle, not the outer 5%: it sat 6 mm out, round 7)
    return p + np.array([0, 1, 0]) * off_mm * MM


def onto_head(Q, lift, sdf, HR):
    """Points laid on the skin at their lift: pushed along the distance field's gradient to that distance."""
    for _ in range(6):
        d, g = HR._sample(sdf, Q)
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        Q = Q - g * (d - lift)[:, None]
    return Q


def comb_path(root, tie, sdf, HR, lift=PILE_MM[0] * MM, step=3.0 * MM):
    """One gathered hair's combed line, root to tie (try 15). MEASURED panel 1 (5x grid, hair 88 px across = 0.74 head
    units): seen from behind the section's edge is a straight V at about 30 deg, half-width 35 / 52 / 66 mm at 20 / 30 /
    40 mm above the tie. The hair is brushed straight back first (hair.com half-ponytail steps: brushed back from the
    temples, then gathered), so it runs back over the skin (the way of steepest gain in y on the surface) until the
    skin under it faces the back, and from there it is drawn to the tie in a straight line as seen from behind, lying
    on the back of the head. Tries 1 to 14 ran one great circle about a fixed centre from root to tie: a side hair
    dropped at an even rate while still going round the side, which from behind is a wall straight down the head's
    edge (59 / 80 / 95 mm at the same heights: the U)."""
    ey = np.array([0.0, 1.0, 0.0]); q = np.asarray(root, float).copy(); pts = [q.copy()]
    for _ in range(120):
        _, g = HR._sample(sdf, q[None]); n = g[0] / max(np.linalg.norm(g[0]), 1e-9)
        if n[1] >= 0.05:
            break
        t = ey - (ey @ n) * n; t /= max(np.linalg.norm(t), 1e-9)
        q = onto_head((q + t * step)[None], np.array([lift]), sdf, HR)[0]; pts.append(q.copy())
    xs, zs = q[0], q[2]
    m = max(int(np.hypot(xs - tie[0], zs - tie[2]) / step), 3)
    fr = np.linspace(0, 1, m + 1)[1:]
    ys = np.linspace(0.75, -0.1, 300)
    G = np.stack([np.repeat(xs + (tie[0] - xs) * fr, len(ys)), np.tile(ys, m), np.repeat(zs + (tie[2] - zs) * fr, len(ys))], 1)
    d, _ = HR._sample(sdf, G); d = d.reshape(m, len(ys))
    yl = q[1]
    for j in range(m):                                                    # (the back of the head under each point of the line)
        hit = d[j] < lift
        if hit.any() and not hit[0]:
            k = int(np.argmax(hit)); a, b = d[j, k - 1], d[j, k]
            yl = ys[k - 1] + (ys[k] - ys[k - 1]) * (a - lift) / max(a - b, 1e-12)
        pts.append(np.array([G[j * len(ys), 0], yl, G[j * len(ys), 2]]))
    pts[-1] = np.asarray(tie, float).copy()
    return resample(np.array(pts), step)


def lay_line(Q, lift, sdf, HR):
    """A combed line raised to its lift without leaving its line as seen from behind (try 17). Where the skin faces
    the back, the point is raised straight toward the back (y), its place across and its height kept, so the taut
    line from the head's edge to the tie stays the straight line it was combed to; elsewhere it is raised square to
    the skin as before (onto_head), the two blended as the skin turns to the back. Raised square to the skin
    everywhere, the lift over the loose hair (6 mm) and the stack (12 mm) carried the V's edge 7 and then 6 to 14 mm
    out to the sides: 48 / 66 / 83 mm at 20 / 30 / 40 mm above the tie against the comb's 35 / 52 / 70 and panel 1's
    35 / 52 / 66."""
    R = onto_head(Q.copy(), lift, sdf, HR)
    _, g = HR._sample(sdf, Q); ny = g[:, 1] / np.maximum(np.linalg.norm(g, axis=1), 1e-9)
    from scipy.ndimage import gaussian_filter1d
    w = np.clip((ny - 0.05) / 0.45, 0, 1)
    w = gaussian_filter1d(np.maximum.accumulate(w), 4.0, mode='nearest')   # (once turned to the back it stays so; the
                                                                           # change spread over 25 mm: point by point it kinked at the head's edge)
    Y = Q.copy()
    for _ in range(8):
        d, g = HR._sample(sdf, Y)
        gy = np.maximum(g[:, 1] / np.maximum(np.linalg.norm(g, axis=1), 1e-9), 0.3)
        Y[:, 1] += np.clip((lift - d) / gy, -5 * MM, 5 * MM)
    return R * (1 - w)[:, None] + Y * w[:, None]


def start_shapes(strands, top, tie, sdf, HR, log, loose=None, r_grip=0.0, back_deg=FAN_BACK_DEG):
    """Each top hair: from its root combed over the skin to the gather (a great circle about the head's middle, laid
    at its pile height), then out of the grip in the measured cone, carrying its own wave (its old shape's sway off
    its own chord) for the rest of its length. One curve per hair, root to tip."""
    HCc = np.array([0.0, 0.0, 0.55])
    roots = np.array([s[0] for s in strands])
    xr = roots[top, 0]; rk = np.argsort(np.argsort(xr)) / max(top.sum() - 1, 1)          # rank across, 0 left .. 1 right
    dist = np.linalg.norm(roots[top] - tie, axis=1); dk = (dist - dist.min()) / max(np.ptp(dist), 1e-9)
    ut = tie - HCc; rt = np.linalg.norm(ut); ut /= rt
    out, clamp, rest = [], [], []
    lay = None
    if loose is not None:
        from scipy.spatial import cKDTree
        dl, _ = HR._sample(sdf, loose); lay = (cKDTree(loose), np.maximum(dl, 0))
    down = np.array([0, 0, -1.0]); back = np.array([0, 1.0, 0])
    appr = []
    # (try 19) each hair is combed to its own place in the grip, not to the grip's middle: the places are set first,
    # from a first comb to the middle (its bearing round the grip and its length give the ranks, as below), and the
    # hair is then combed again to its place. Combed to the middle, every hair met in one point 5 mm over the tie (the
    # section 13 mm across there against the grip's 20) and stepped out to its place in its last node: the pinch and
    # the step John marked on try 18 ("Fix the join"), a turn of 56 deg at the tie for the median hair
    first = [comb_path(strands[i][0], tie, sdf, HR) for i in np.where(top)[0]]
    Lh0 = np.array([arclen(q)[-1] for q in first])
    dv = np.array([q[max(len(q) - 4, 0)] - tie for q in first])
    alpha = np.arctan2(dv[:, 0], dv[:, 2])                                  # 0 from straight above, +- from the sides
    ux = 2 * np.argsort(np.argsort(alpha)) / max(len(first) - 1, 1) - 1
    uy = 2 * np.argsort(np.argsort(Lh0)) / max(len(first) - 1, 1) - 1
    sx, sy = ux * np.sqrt(1 - uy ** 2 / 2), uy * np.sqrt(1 - ux ** 2 / 2)
    slots = tie + r_grip * (np.outer(sx, [GRIP_ASPECT, 0, 0]) + np.outer(sy, [0, 1.0, 0]))    # (GRIP_ASPECT: a loose tie's bundle lies wider than deep)
    for j, i in enumerate(np.where(top)[0]):
        p = strands[i]; L = arclen(p)[-1]
        Q = comb_path(p[0], slots[j], sdf, HR)
        f = arclen(Q) / max(arclen(Q)[-1], 1e-9)
        lift = PILE_MM[0] * MM * np.minimum(1, f * 8)
        if lay is not None:                                                # (over the hair left down: on its outer face)
            nb = lay[0].query_ball_point(Q, 10 * MM)
            over = np.array([np.percentile(lay[1][b], 90) if len(b) > 3 else 0.0 for b in nb])
            # (try 16: the lift over the loose hair taken as its upper envelope along the hair, the largest within
            # LIFT_SPAN_MM either way, then smoothed over the same span: a taut hair bridges the hollows between the
            # locks under it and cannot follow bumps shorter than its own bending length (groom notes: a lone hair holds
            # a shape over 45 mm; DRAFT span 25 mm). Point by point, the lift zigzagged and 54 strands took 3 or more
            # turns over 50 deg above the ears, 20 mm off the skin: the coils)
            from scipy.ndimage import maximum_filter1d, gaussian_filter1d
            w_ = max(int(LIFT_SPAN_MM / 3.0), 1)
            over = gaussian_filter1d(maximum_filter1d(over, 2 * w_ + 1, mode='nearest'), w_ / 2.0, mode='nearest')
            lift = np.maximum(lift, (over + PILE_MM[0] * MM) * np.minimum(1, f * 8))
        Q = lay_line(Q, lift, sdf, HR); Q[0] = p[0]
        appr.append((j, i, Q, lift))
    # the stack into the grip, from the hair crossing each distance (ponytail_flow's rule: the stack's thickness is
    # the flux through the circle round the tie): H(s) = N(s) a / (phi(s) W(s)), s the distance left to the grip
    # along the hair, N(s) the hairs still on their way at s, W(s) the arc they arrive over (their spread of bearing
    # times s, never narrower than the bundle), phi rising from loose 0.165 to the grip's PHI_GRIP over the last
    # 60 mm (ponytail_flow PHI_LOOSE, PHI_NEAR_MM). Each hair lies at its place in the stack: hair from further roots
    # on top. A flat 6 mm sheet that met a 26 mm bundle in the last 5 mm made the boxy top and the step (round 6)
    Lh_ = np.array([arclen(q)[-1] for _, _, q, _ in appr])
    dv0 = np.array([q[max(len(q) - 4, 0)] - tie for _, _, q, _ in appr])
    al0 = np.arctan2(dv0[:, 0], dv0[:, 2]); span = max(np.ptp(np.percentile(al0, [5, 95])), 0.3)
    Ntot = len(appr); hl = HAIRS_PER_TOP
    Ls_ = np.sort(Lh_)
    rL = np.argsort(np.argsort(Lh_)) / max(Ntot - 1, 1)
    def H_of(sd):
        Ncross = (Ntot - np.searchsorted(Ls_, sd)) * hl
        phi = 0.165 + (PHI_GRIP - 0.165) * np.clip(1 - sd / (60 * MM), 0, 1)
        W = np.maximum(span * sd, 2 * r_grip)
        return Ncross * A_HAIR_MM2 * MM * MM / (phi * W)
    for n_, (j, i, Q, lift) in enumerate(appr):
        sd = Lh_[n_] - arclen(Q)
        rs = (np.searchsorted(Ls_, sd)) / max(Ntot, 1)
        u = np.clip((rL[n_] - rs) / np.maximum(1 - rs, 1e-6), 0, 1)
        Q2 = lay_line(Q.copy(), lift + H_of(sd) * u, sdf, HR); Q2[0] = Q[0]
        appr[n_] = (j, i, Q2)
    # the grip's cross-section: a disc of the gathered hair at its packing (r_grip), square to the tail; each hair
    # takes the slot its approach points to (its bearing round the grip kept, so no hair crosses another), the nearer
    # in, the further out (radius by rank, evenly over the disc). A single point squeezed every hair through one
    # place and the tie read as a thin point from the side (John 2026-12-05)
    # across: the side it comes from (its bearing seen from behind, ranked); through: its place in the stack (the hair
    # from further roots lies on top, so it sits on the outer side of the bundle, the nearest against the head). The
    # square of ranks is mapped onto the disc (x sqrt(1 - y^2/2), y sqrt(1 - x^2/2)). Round 6's first try took the
    # bearing in plan, so every hair came in from the head's side and the bundle was a half-disc against the skin
    slot_l = []
    for (j, i, Q), slot in zip(appr, slots):
        slot_l.append(slot)
        p = strands[i]; L = arclen(p)[-1]
        Q = Q.copy()
        sb = np.clip(1 - (arclen(Q)[-1] - arclen(Q)) / (JOIN_MM * MM), 0, 1)       # (its depth in the stack drawn to its
        Q = Q + np.outer(sb * sb * (3 - 2 * sb), slot - Q[-1])                    # place in the grip over the last JOIN_MM)
        Q[-1] = slot
        Lh = arclen(Q)[-1]
        rem = L - Lh
        if rem < 20 * MM:                                                  # (too short to reach past the grip: stays combed)
            out.append(resample(Q, SEG_MM * MM)); clamp.append(len(out[-1]) - 1); continue
        a = np.radians(FAN_DEG) * (2 * rk[j] - 1)
        dirn = np.cos(a) * down + np.sin(a) * np.array([1.0, 0, 0])
        dirn = np.cos(np.radians(back_deg)) * dirn + np.sin(np.radians(back_deg)) * back
        dirn /= np.linalg.norm(dirn)
        # its own wave: the old hair's last `rem` of length, its sway off its own chord
        s = arclen(p); seg = p[s >= s[-1] - rem]
        if len(seg) < 3:
            seg = p[-3:]
        ch = seg[-1] - seg[0]; chl = np.linalg.norm(ch); chu = ch / max(chl, 1e-9)
        sway = (seg - seg[0] - np.outer((seg - seg[0]) @ chu, chu)) * WAVE_REST_GAIN
        tq = (seg - seg[0]) @ chu
        # sway re-expressed square to the new direction (its across part kept across, its depth part kept depth)
        ax = np.cross(dirn, back); ax /= np.linalg.norm(ax); dp = np.cross(ax, dirn)
        sx = sway @ np.array([1.0, 0, 0]); sd = sway @ back
        T = slot + np.outer(tq / max(tq[-1], 1e-9) * rem, dirn) + np.outer(sx, ax) + np.outer(sd, dp)
        full = np.vstack([Q, T[1:]])
        r = resample(full, SEG_MM * MM)
        out.append(r); clamp.append(int(np.argmin(np.linalg.norm(r - slot, axis=1))))
    return out, np.array(clamp), np.array(slot_l)


def straighten(p):
    """The strand with its wave taken out: its centreline (a gaussian along its length, the root's first ROOT_SET_MM
    kept as set), drawn out to its own length again along its last direction (the wave's length becomes drop)."""
    from scipy.ndimage import gaussian_filter1d
    sig = STRAIGHT_SIGMA_MM / SEG_MM
    c = np.stack([gaussian_filter1d(p[:, k], sig, mode='nearest') for k in range(3)], 1)
    t = arclen(p) / MM; w = np.clip((t - ROOT_SET_MM) / 20.0, 0, 1)[:, None]
    q = p * (1 - w) + c * w
    L = arclen(p)[-1]; Lq = arclen(q)[-1]
    if L > Lq:
        d = q[-1] - q[-2]; d /= max(np.linalg.norm(d), 1e-12)
        q = np.vstack([q, q[-1] + d * (L - Lq)])
    return resample(q, SEG_MM * MM)


def lay_flat(p, sdf, HR):
    """The hair left down, brushed smooth before the top is gathered: its raised root (the blow-dry's lift) laid on the
    skin at the combed floor over LAY_FLAT_MM[1], the rest of the strand carried with the last laid point. The raised
    roots under the section stood out as a ledge round the back of the head below the gathered top (round 3)."""
    t = arclen(p) / MM; k = np.where(t <= LAY_FLAT_MM[1])[0]
    if len(k) < 2:
        return p
    q = p.copy()
    q[k] = onto_head(p[k].copy(), np.full(len(k), LAY_FLAT_MM[0] * MM), sdf, HR)
    q[0] = p[0]
    q[k[-1] + 1:] = p[k[-1] + 1:] + (q[k[-1]] - p[k[-1]])
    return resample(q, SEG_MM * MM)


SIDE_GATHER = False       # (round 9's second tie under the first: panel 4's step, not panel 1's; left off)
BACK_UP = True            # John 2026-12-05 ("Look at panel 1 again", "Do you see how those sides are gathered"): in
                          # panel 1 the hair behind the ears below the tie is swept up diagonally into the SAME tie from
                          # the lower left and right (the bright streaks run up to it, the scalp shows in a bow-tie of
                          # dark gaps either side of it); only the hair in front of the ears hangs loose
BACK_X = 0.20             # MEASURED panel 1 (5x grid): the swept-up back section is the bare scalp either side of the tie,
                          # 120 px each way of the tie in a 450 px hair width (0.27 of it); the hair is 0.74 head units
                          # across (head 0.68 + hair), so |x| < 0.20. Outside it the hair hangs loose (John 2026-12-05:
                          # "gathered ... too far to the sides"; round 10 took every root behind the ears)
EAR_Y = 0.0               # MEASURED head-v14: the ear (the head's widest at z 0.3 to 0.6) sits at y 0.00 to 0.01;
                          # hair rooted behind it is the back sides, in front of it stays loose by the face
SECOND_BELOW_MM = 26.0    # MEASURED panel 4 (8x grid, 1.84 mm per px): the first tie, where the first tail's rolls close, at
                          # (62, 207) px; the second, where the two side bands cross, at (63, 221): 14 px under it. The 4x
                          # grid's 37 mm (T2_Z) took the first tie at the top of its gap
SECOND_TUCK_MM = 11.0     # DRAFT: half of ROLL_THICK_MM, the second tie just under the rolls' ends (see main)
T2_Z = 0.37               # MEASURED panel 4 (grid at 4x, 0.53 mm/px DRAFT scale): the second tie 70 px (37 mm) under the
                          # first; on head-v14 that is z 0.36, kept 1 mm over the nape's lowest roots (z 0.363)
BRUSH_MM = 25.0           # DRAFT: a brush stroke's width; strands rooted this close are combed to hang alike


TOPSY_UP_MM = 75.0        # MEASURED panel 2 (5x grid): each roll runs from the side, (170, 300) and (470, 290), into the
                          # tie at (330, 380): about 180 px in a 450 px hair width (0.40 of it, 75 mm at 190 mm). Try 1
                          # turned only the last 25 mm (DRAFT) and the rolls did not read
TOPSY_TWIST_MM = 38.0     # MEASURED panel 2: the bright roped lines lie in the last 80 to 100 px before the tie (35 to 40
                          # mm); the half turn is put there (try 3 spread it over 75 mm: about 20 deg, it read flat)
TOPSY_ROLL_DEG = 30.0     # MEASURED panel 2 (5x grid, back view): the left roll's line, (170, 300) to the tie (330, 380),
                          # falls 80 px over 160 (27 deg below level); the right, (470, 290) to (330, 380), 90 over 140
                          # (33 deg); the mean is used for both. Try 4 ran the axis from the mean of the hairs' own
                          # approach points and came in at 50 to 60 deg, so the rolls read as steep spokes
TOPSY_ROLL_MM = 25.0      # MEASURED panel 2 (5x grid, 0.42 mm per px): each roll's bright band is about 60 px thick across
                          # its run where it meets the tie, 25 mm; the two side by side make the 50 mm join. Try 8 packed
                          # each roll at the grip's 0.5 (17 mm across, a 27 mm join); 25 mm is a loose roll, packing about
                          # 0.5 * (17/25)^2 = 0.23, inside the 0.12 to 0.3 of loose combed hair (hair_volume)
TOPSY_PROUD = 1.0         # the roll stands over the elastic by this many of its own radii at the middle of the turn
TOPSY_NARROW = 0.64       # MEASURED panel 2 (5x grid): the flipped tail hangs 100 px wide in a 450 px hair width (22%,
                          # about 35 mm) against round 12's 55 mm at the same depth: 35 / 55


def topsy(starts, clamp, slots, tie, r_grip, sdf, HR, log):
    """Panel 2, the topsy tail (Lulus "Topsy Ponytail": a hole behind the tie, the tail flipped up and down through it;
    Missy Sue "Half-up topsy tail": a gap directly above the band, the ends pushed through, then the sides pulled apart
    to tighten). Passing the tail through the gap turns the hair between the head and the elastic over: each half of
    the section above the elastic (left and right of the gap) takes a half twist and lies as a roll over the elastic,
    and the tail comes out under the rolls, against the head. Built as each half a rope: the hair's place across the
    rope turned through 180 degrees over the last TOPSY_UP_MM before the tie (the rope's radius from its own hair at
    the grip's packing), then the tail as it hung, from its place mirrored through the bundle (the outer hair now
    inner), drawn in to panel 2's width. One curve per hair."""
    out, cl = [], []
    up = TOPSY_UP_MM * MM
    A, side, above = [], [], []
    for r, c in zip(starts, clamp):
        s_ = arclen(r); ka = int(np.searchsorted(s_, s_[c] - up)); ka = min(max(ka, 1), c)
        A.append((ka, r[ka])); above.append(r[ka, 2] > tie[2] + 0.3 * up); side.append(r[ka, 0] < tie[0])
    above = np.array(above); side = np.array(side)
    ax = {}
    for sd in (True, False):
        m = above & (side == sd)
        if m.sum() < 2:
            continue
        nh = m.sum() * HAIRS_PER_TOP
        rr = float(np.sqrt(nh * A_HAIR_MM2 / PHI_GRIP / np.pi)) * MM
        th_ = np.radians(TOPSY_ROLL_DEG); sg = -1.0 if sd else 1.0       # (the roll's start at panel 2's angle off the
        U = tie + up * np.array([sg * np.cos(th_), 0.0, np.sin(th_)])    # tie, seen from behind, then laid on the head
        U = onto_head(U[None], rr, sdf, HR)[0]                           # with the rope's middle a radius off the skin)
        ax[sd] = (U, rr)
        log('topsy roll %s: %d strands, radius %.1f mm' % ('left' if sd else 'right', m.sum(), rr / MM))
    # each half gathered into its own rope first (try 3): the hair joins the rope where its combed path comes nearest
    # the rope's axis, and takes a place in the rope's cross-section (across by where its root lies across the rope,
    # through by its place in the stack, the further root on top, the square of ranks mapped onto the disc, as the
    # tie's slots); the rope then turns through half a twist from its start to the tie as one bundle, so a hair that
    # joins partway takes the rope's twist where it joins. Try 2 spun each hair about the axis while still spread
    # over the head, and the hairs that joined late swung round a far centre into loops and strays
    rope_of = {}
    for sd, (U, rr) in ax.items():
        idx = np.where(above & (side == sd))[0]
        t_ = tie - U; tl = np.linalg.norm(t_); tu = t_ / max(tl, 1e-12)
        d0, g0 = HR._sample(sdf, U[None]); nrm = g0[0] / max(np.linalg.norm(g0[0]), 1e-9)
        b2 = nrm - (nrm @ tu) * tu; b2 /= max(np.linalg.norm(b2), 1e-12); b1 = np.cross(tu, b2)
        acr = np.array([(starts[i][0] - U) @ b1 for i in idx]); dep = np.array([arclen(starts[i])[clamp[i]] for i in idx])
        ux = 2 * np.argsort(np.argsort(acr)) / max(len(idx) - 1, 1) - 1
        uy = 2 * np.argsort(np.argsort(dep)) / max(len(idx) - 1, 1) - 1
        sx, sy = ux * np.sqrt(1 - uy ** 2 / 2), uy * np.sqrt(1 - ux ** 2 / 2)
        for n_, i in enumerate(idx):
            r = starts[i]; c = clamp[i]
            tq = np.clip(((r[:c + 1] - U) @ tu) / tl, -1, 1)
            dq = np.linalg.norm((r[:c + 1] - U) - np.outer(tq * tl, tu), axis=1)
            ok = (tq >= -0.05) & (dq < 2.5 * rr)                         # (the first node near the rope, so a hair rooted
            kj = int(np.argmax(ok)) if ok.any() else int(np.argmin(dq + 1e9 * (tq < -0.05)))   # far off joins it there, not with a leap from its root)
            rope_of[i] = (U, tu, tl, b1, b2, rr * sx[n_], rr * sy[n_], kj, max(float(tq[kj]), 0.0))
    for i, (r, c) in enumerate(zip(starts, clamp)):
        L = arclen(r)[-1]
        tail = r[c:] - r[c]
        tail = tail * np.array([TOPSY_NARROW, 1.0, 1.0])
        e = slots[i] - tie; e = tie + np.array([e[0] * TOPSY_NARROW, -e[1], e[2]])        # (mirrored in depth)
        if i in rope_of:
            U, tu, tl, b1, b2, ox, oy, kj, fj = rope_of[i]
            k = max(int((1 - fj) * tl / (SEG_MM * MM)) * 2, 6)
            f = np.linspace(fj, 1, k)
            f0 = max(1 - TOPSY_TWIST_MM * MM / tl, 0.0)
            g = np.clip((f - f0) / max(1 - f0, 1e-9), 0, 1)
            th = np.pi * (g * g * (3 - 2 * g))
            off = np.outer(np.cos(th) * ox - np.sin(th) * oy, b1) + np.outer(np.sin(th) * ox + np.cos(th) * oy, b2)
            rope = U + np.outer(f * tl, tu) + off + np.outer(TOPSY_PROUD * rr * np.sin(np.pi * g), b2)
            rope[-1] = e
            # (the join: from the comb to its place in the rope over 15 mm)
            jn = np.linspace(0, 1, max(int(15 / SEG_MM), 2) + 1)[1:-1, None]
            q = np.vstack([r[:kj + 1], r[kj] + (rope[0] - r[kj]) * jn, rope, e + tail[1:]])
        else:
            q = np.vstack([r[:c], e[None], e + tail[1:]])
        q = fit_length(q, L)
        out.append(q); cl.append(int(np.argmin(np.linalg.norm(q - e, axis=1))))
    return out, np.array(cl)


def topsy_sheet(starts, clamp, slots, tie, r_grip, sdf, HR, log):
    """Panel 2 try 6: each half of the section above the elastic turned over as one sheet (the hair keeps its place
    across its half, as a combed section does), not gathered into a rope. Over the last TOPSY_UP_MM before the tie
    each hair's offset from its half's middle line is turned about that line's direction through a half turn
    (smoothstep over the last TOPSY_TWIST_MM), so the half lies as a twisted ribbon: its edges roll over each other
    and the turn stands off the head at mid twist (TOPSY_PROUD radii of the half's own bundle). The middle line is
    drawn onto panel 2's measured roll line (TOPSY_ROLL_DEG off the tie) over the same stretch. Try 4 and 5 built a
    round rope of packed radius and the hair joined it at a corner: thin rods and kinks (rejection 430)."""
    up = TOPSY_UP_MM * MM; M = 40
    out, cl = [], []
    info = []
    for r, c in zip(starts, clamp):
        s_ = arclen(r); ka = int(np.searchsorted(s_, s_[c] - up)); ka = min(max(ka, 1), c - 1)
        info.append((ka, r[ka, 2] > tie[2] + 0.3 * up, r[ka, 0] < tie[0]))
    # (try 10: every hair sampled over the same last TOPSY_UP_MM before the grip, in mm, so a hair rooted closer than
    # that starts partway along the sheet (froot) and takes the turn and the lift only from there, blended in over
    # 20 mm; try 9 stretched the whole turn over each such hair's own short run and its first nodes doubled back)
    seg = {}; froot = {}
    for i, (r, c) in enumerate(zip(starts, clamp)):
        s_ = arclen(r[:c + 1]); t = np.linspace(s_[-1] - up, s_[-1], M)
        seg[i] = np.c_[[np.interp(t, s_, r[:c + 1, k]) for k in range(3)]].T
        froot[i] = max(0.0, (up - s_[-1]) / up)
    sheet = {}
    for sd in (True, False):
        idx = [i for i in range(len(starts)) if info[i][1] and info[i][2] == sd]
        if len(idx) < 2:
            continue
        S = np.array([seg[i] for i in idx]); C = S.mean(0)
        rp = float(np.sqrt(len(idx) * HAIRS_PER_TOP * A_HAIR_MM2 / PHI_GRIP / np.pi)) * MM
        rr = max(0.5 * TOPSY_ROLL_MM * MM, rp)                          # (the roll's radius as measured, not packed)
        th_ = np.radians(TOPSY_ROLL_DEG); sg = -1.0 if sd else 1.0
        U = onto_head((tie + up * np.array([sg * np.cos(th_), 0.0, np.sin(th_)]))[None], rr, sdf, HR)[0]
        f = np.linspace(0, 1, M)
        # (try 8: the roll ends beside the other one over the elastic, its middle a roll radius to its own side of the
        # tie and standing on the bundle (grip radius plus its own), not drawn into the grip's packed disc: try 7's
        # join was 20 mm across at the tie against about 50 mm in panel 2, two rolls side by side)
        _, gE = HR._sample(sdf, tie[None]); nE = gE[0] / max(np.linalg.norm(gE[0]), 1e-9)
        E = tie + np.array([sg * rr, 0.0, 0.0])                         # (at the elastic's depth: a hair passes through it, it does not wrap round it; with the end set out by the grip radius too, try 8a stood 18 mm off the head and folded back 120 deg into the tail)
        # (try 12: the line runs from where the half's hair already is, 75 mm before the grip, and comes into the
        # tie along panel 2's roll angle, a cubic with its end tangent from U to E; try 11, with the tie 21 mm lower,
        # ran it out to U first, which lay beyond the hair at the sides, and 446 strands coiled there and back)
        T0 = C[1] - C[0]; T0 /= max(np.linalg.norm(T0), 1e-12); d30 = (E - U) / max(np.linalg.norm(E - U), 1e-12)
        hb = 0.4 * np.linalg.norm(E - C[0]); fb = f[:, None]
        Lb = (1 - fb) ** 3 * C[0] + 3 * (1 - fb) ** 2 * fb * (C[0] + T0 * hb) + 3 * (1 - fb) * fb ** 2 * (E - d30 * hb) + fb ** 3 * E
        Lr = onto_head(Lb, rr, sdf, HR)
        Lr[-6:] = Lb[-6:] + (Lr[-7] - Lb[-7])[None] * np.linspace(1, 0, 6)[:, None]
        w = (f * f * (3 - 2 * f))[:, None]
        C2 = C + w * (Lr - C)
        tw = 1 - min(TOPSY_TWIST_MM * MM / up, 1.0)
        g = np.clip((f - tw) / max(1 - tw, 1e-9), 0, 1); th = np.pi * g * g * (3 - 2 * g)
        T = np.gradient(C2, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        # (try 7: the elastic flips about the head's left-right axis when the tail goes through, the tail swinging out
        # from the head and up, so the two halves turn in mirror senses about their own lines; try 6 turned both the
        # same way about their own lines and the two rolls swirled round the knot as one spiral, rejection 431)
        _, gt = HR._sample(sdf, tie[None]); nt = gt[0] / max(np.linalg.norm(gt[0]), 1e-9)
        ax_ = np.array([1.0, 0.0, 0.0]) if nt[1] > 0 else np.array([-1.0, 0.0, 0.0])   # (turns -z, down, to the outward normal)
        th = th * np.sign(float(T.mean(0) @ ax_))
        _, gn = HR._sample(sdf, C2); gn /= np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-9)
        oend = S[:, -1] - C[-1]; oend = oend - (oend @ T[-1])[:, None] * T[-1]
        sc_ = rr / max(float(np.percentile(np.linalg.norm(oend, axis=1), 95)), 1e-9)   # (the half's spread at the tie
        for n_, i in enumerate(idx):                                    # opened out to the roll's measured radius)
            o = S[n_] - C
            ot = (o * T).sum(1, keepdims=True) * T; o = o - ot                     # (across the line only)
            ct, st = np.cos(th)[:, None], np.sin(th)[:, None]
            orot = o * ct + np.cross(T, o) * st + T * (T * o).sum(1, keepdims=True) * (1 - ct)
            q = C2 + orot + gn * (TOPSY_PROUD * rr * np.sin(np.pi * g))[:, None]
            q = q + (orot * (sc_ - 1)) * w
            fr = froot[i]; bl = np.clip((f - fr) / (20 * MM / up), 0, 1)[:, None]; bl = bl * bl * (3 - 2 * bl)
            q = S[n_] + (q - S[n_]) * bl
            q = q[f >= fr - 1e-9]
            sheet[i] = (q, E, T[-1])
        log('topsy sheet %s: %d strands, bundle radius %.1f mm' % ('left' if sd else 'right', len(idx), rr / MM))
    ROLL_R = 0.5 * TOPSY_ROLL_MM * MM if sheet else None
    for i, (r, c) in enumerate(zip(starts, clamp)):
        L = arclen(r)[-1]
        tail = (r[c:] - r[c]) * np.array([TOPSY_NARROW, 1.0, 1.0])
        e = slots[i] - tie; e = tie + np.array([e[0] * TOPSY_NARROW, -e[1], e[2]])
        if i in sheet:
            # (the tail starts where the roll ends: the roll's end cross-section set down under the elastic, the two
            # rolls side by side, so no hair folds back at the tie; try 7 started it from a slot flipped only in depth
            # while the roll had flipped top to bottom, and 847 of 1048 hairs turned over 60 deg there: the spikes)
            q, E, Te = sheet[i]; qe = q[-1]
            s0 = tie + (qe - E) * np.array([TOPSY_NARROW, 0.3, 1.0]) + (E - tie) * np.array([0.5, 0.0, 0.0]) - np.array([0, 0, r_grip])
            d0 = tail[1] - tail[0]; d0 = d0 / max(np.linalg.norm(d0), 1e-12)
            h = 0.5 * max(np.linalg.norm(qe - s0), r_grip)
            b = np.linspace(0, 1, 8)[1:-1, None]
            P1, P2 = qe + Te * h, s0 - d0 * h
            bz = (1 - b) ** 3 * qe + 3 * (1 - b) ** 2 * b * P1 + 3 * (1 - b) * b ** 2 * P2 + b ** 3 * s0
            pre = r[:info[i][0]] if froot[i] == 0 else r[:0]
            q = np.vstack([pre, q, bz, s0 + tail[1:]])
            e = s0                                                   # (the grip holds it under the elastic)
        elif ROLL_R is not None:
            # (try 9: the back section swept up from the nape comes into the tie from its own side, under the roll, at
            # the roll's height, and turns down into the tail behind the rolls' hair, so the turn is hidden; try 8 had
            # these 86 strands come straight up from below and every one turned about 90 deg in view, the spikes left)
            sgi = 1.0 if r[0, 0] >= tie[0] else -1.0
            dn = np.linalg.norm(r[:c + 1] - tie, axis=1); kn = int(np.argmax(dn < 2.5 * ROLL_R)) if (dn < 2.5 * ROLL_R).any() else c - 1
            kn = max(kn, 1)
            W = onto_head((tie + np.array([sgi * 1.4 * ROLL_R, 0.0, 0.3 * ROLL_R]))[None], 2 * MM, sdf, HR)[0]
            s0 = tie + np.array([e[0] - tie[0], -0.5 * ROLL_R, -r_grip])
            d0 = tail[1] - tail[0]; d0 = d0 / max(np.linalg.norm(d0), 1e-12)
            t0 = r[kn] - r[kn - 1]; t0 = t0 / max(np.linalg.norm(t0), 1e-12)
            tw = np.array([-sgi, 0.0, 0.0])
            b = np.linspace(0, 1, 8)[1:, None]
            def cub(a, ta, z, tz):
                h = 0.4 * np.linalg.norm(z - a)
                return (1 - b) ** 3 * a + 3 * (1 - b) ** 2 * b * (a + ta * h) + 3 * (1 - b) * b ** 2 * (z - tz * h) + b ** 3 * z
            tm = (s0 - W); tm = tm / max(np.linalg.norm(tm), 1e-12); tm = 0.5 * (tw + d0); tm /= max(np.linalg.norm(tm), 1e-12)
            if (W - r[kn]) @ t0 > 0.3 * np.linalg.norm(W - r[kn]) and (s0 - W) @ (W - r[kn]) > 0 * 1.0 - 1e9 and np.linalg.norm(W - r[kn]) > ROLL_R:
                q = np.vstack([r[:kn + 1], cub(r[kn], t0, W, tw), cub(W, tw, s0, d0)[1:], s0 + tail[1:]])
            else:                                                       # (rooted beside the tie already: straight in,
                q = np.vstack([r[:kn + 1], cub(r[kn], t0, s0, d0), s0 + tail[1:]])   # no detour out and back, try 9's spikes)
            e = s0
        else:
            q = np.vstack([r[:c], e[None], e + tail[1:]])
        q = fit_length(resample(q, SEG_MM * MM), L)
        out.append(q); cl.append(int(np.argmin(np.linalg.norm(q - e, axis=1))))
    return out, np.array(cl)


ROLL_DEG = 36.0           # MEASURED panel 2 again (8x grid, tie at (207, 81) px): the left roll's bright band runs (172, 57)
                          # to (200, 77), 20 px down over 28 across (36 deg below level); the right (240, 58) to (213, 78),
                          # 20 over 27 (36 deg). The 5x grid's 30 deg took the band's upper edge
ROLL_LEN_MM = 63.0        # MEASURED panel 2 (8x): each band is 34 px long; the hair is 88 px across = 0.74 head units
                          # (162 mm on head-v14), 1.84 mm per px
ROLL_HOLE = (0.8, 0.7)    # DRAFT: where along the roll a hair joins it, the midline's hair at 0.8 of the way to the tie
                          # and the section's edge hair 0.7 earlier; panel 2's dark gap over the tie between the rolls is
                          # 13 px (24 mm) across 20 px (37 mm) over the tie, so the midline's hair is drawn about 12 mm aside


ROLL_THICK_MM = 22.0      # MEASURED panel 2, two readings: the 5x grid's 60 px band (25 mm, TOPSY_ROLL_MM) and the 8x grid's
                          # 13 px down the band at x 185, 10.5 px square to a 36 deg roll (19 mm at 1.84 mm per px); their mean.
                          # At that size the roll's hair packs at about 0.2, inside loose combed hair's 0.12 to 0.3 (hair_volume)
ROLL_BEND_DEG = 35.0      # DRAFT: the most a hair turns, seen from behind, where it comes onto its roll; hair that would turn
                          # further (the hair over the middle) runs straight to the tie under the rolls
ROLL_FILLET_MM = 15.0     # DRAFT: the length that turn is rounded over


def back_y(X, Z, lift, sdf, HR, y0):
    """The back of the head under each point (X, Z) seen from behind: the y at which the skin is `lift` away."""
    ys = np.linspace(0.75, -0.1, 300); m = len(X)
    G = np.stack([np.repeat(X, len(ys)), np.tile(ys, m), np.repeat(Z, len(ys))], 1)
    d, _ = HR._sample(sdf, G); d = d.reshape(m, len(ys)); out = np.zeros(m); yl = y0
    for j in range(m):
        hit = d[j] < lift
        if hit.any() and not hit[0]:
            k = int(np.argmax(hit)); a, b = d[j, k - 1], d[j, k]
            yl = ys[k - 1] + (ys[k] - ys[k - 1]) * (a - lift) / max(a - b, 1e-12)
        out[j] = yl
    return out


def col_tail(tail):
    """A tail piece (from its grip) hung as part of a column: its sideways lean (panel 1's fan and its own sway across)
    cut to TOPSY_TAIL_FAN, its length kept (what it loses across it gains in drop)."""
    if len(tail) < 2:
        return tail
    d = np.diff(tail, axis=0); L = np.linalg.norm(d, axis=1, keepdims=True)
    d[:, 0] *= TOPSY_TAIL_FAN; d *= L / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    return np.vstack([tail[:1], tail[0] + np.cumsum(d, axis=0)])


def topsy_rolls(starts, clamp, slots, tie, r_grip, sdf, HR, log):
    """Panel 2 try 22, on the V section: each half of the gathered section becomes a roll, a rope lying along the
    section's lower edge out from the tie, turned through a half twist over its length (the tail passed up and through
    the gap over the elastic turns each half over: Lulus "Topsy Ponytail", Missy Sue "Half-up topsy tail").
    The roll lies on the line the section's edge hair is already combed along (its angle is taken from that hair, and
    checked against panel 2's measured ROLL_DEG), so that hair runs straight into it. Every other hair of the roll is
    combed in one straight line, seen from behind, to the place where it joins the roll (the edge's hair furthest
    out, the rest nearer the tie), and turns onto the roll there by no more than ROLL_BEND_DEG, the turn rounded over
    ROLL_FILLET_MM. The hair over the middle, which would have to turn further, is not in the rolls: it runs straight
    down to the tie under them, as panel 2's dark hair between the rolls does. In the roll each hair keeps its own
    place in the cross-section, and comes out under the tie into the tail.
    Try 21 drew every hair aside over its last 75 mm to the roll at panel 2's 36 deg: a knee of up to 52 deg where it
    met the roll, and a waver over it (John 2026-12-06: "Get the angle correct so there is no bend"). Tries 6 to 12
    and 20 bent each half's MEAN line onto a cubic into the tie."""
    from scipy.ndimage import gaussian_filter1d
    M = 24; n = len(starts)
    out, cl = [None] * n, np.zeros(n, int)
    # each hair's straight run to the tie seen from behind: from the node where its line first points at its end
    leg0, bear = np.zeros(n, int), np.zeros(n)
    for i, (r, c) in enumerate(zip(starts, clamp)):
        q = r[:c + 1]; ch = q[-1][[0, 2]] - q[:-1][:, [0, 2]]; tg = np.diff(q[:, [0, 2]], axis=0)
        cs = (ch * tg).sum(1) / np.maximum(np.linalg.norm(ch, axis=1) * np.linalg.norm(tg, axis=1), 1e-12)
        bad = np.where(cs[:max(len(cs) - 2, 1)] < np.cos(np.radians(8.0)))[0]
        k = int(bad[-1]) + 1 if len(bad) else 0
        leg0[i] = min(k, max(c - 2, 0))
        d_ = q[-1] - q[leg0[i]]; bear[i] = np.degrees(np.arctan2(abs(d_[0]), -d_[2]))    # 0 straight down .. 90 level
    side = np.array([r[k, 0] < tie[0] for r, k in zip(starts, leg0)])
    rep = {}
    for sd in (True, False):
        half = np.where(side == sd)[0]
        if len(half) < 4:
            continue
        sg = -1.0 if sd else 1.0
        roll_deg = ROLL_DEG; edge = 90.0 - roll_deg                              # (the roll's line from straight down)
        idx = half[bear[half] >= edge - ROLL_BEND_DEG]                           # (the rest turns further: it stays out)
        rr = float(np.sqrt(len(idx) * HAIRS_PER_TOP * A_HAIR_MM2 / PHI_GRIP / np.pi)) * MM    # (its hair at the grip's packing)
        th_ = np.radians(roll_deg); t = np.linspace(0, 1, M)
        # (try 24, John 2026-12-06 "Roll looks thin": try 23's roll cut across measured 11 mm seen from behind against
        # panel 2's ROLL_THICK_MM) the roll is a loose rope, not the elastic's packed bundle: its radius along its run
        # is half the measured thickness, drawn down to the packed radius only over the last 30% into the elastic (try 24; taken out again in try 25, below)
        # (try 25, John 2026-12-06 on panel 2, the join circled: "change the rolls so it doesn't end on a tight funnel
        # anymore") the roll keeps that radius to its end: the two rolls end side by side over the elastic, each a roll
        # radius to its own side of the tie (a join of two roll thicknesses, 44 mm; panel 2's join read about 50 mm at
        # 5x), and the hair goes down into the elastic's packed bundle only under them, out of sight. Try 24 drew the
        # roll down to the packed radius over its last 30%: the funnel
        rl = max(0.5 * ROLL_THICK_MM * MM, rr); rv = np.full(len(t), rl)
        log('topsy roll %s: radius %.1f mm along the run (packing %.2f), %.1f mm at the tie' % ('left' if sd else 'right', rl / MM, PHI_GRIP * (rr / rl) ** 2, rr / MM))
        E = tie + np.array([sg * rl, 0.0, 0.0]); A = E + ROLL_LEN_MM * MM * np.array([sg * np.cos(th_), 0.0, np.sin(th_)])
        X = A[0] + (E[0] - A[0]) * t; Z = A[2] + (E[2] - A[2]) * t
        Y = back_y(X, Z, rl + PILE_MM[0] * MM, sdf, HR, tie[1])
        Y = Y + (E[1] - Y) * np.clip((t - 0.7) / 0.3, 0, 1) ** 2                  # (into the elastic's depth at the tie)
        AX = np.stack([X, Y, Z], 1)
        T = np.gradient(AX, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        _, g = HR._sample(sdf, AX); b2 = g - (g * T).sum(1, keepdims=True) * T; b2 /= np.maximum(np.linalg.norm(b2, axis=1, keepdims=True), 1e-9)
        b1 = np.cross(T, b2)
        u = np.clip((bear[idx] - (edge - ROLL_BEND_DEG)) / ROLL_BEND_DEG, 0, 1)   # 0 the hair nearest the middle .. 1 the edge
        dep = np.array([arclen(starts[i][:clamp[i] + 1])[-1] for i in idx]); v = np.argsort(np.argsort(dep)) / max(len(idx) - 1, 1)
        ur = np.argsort(np.argsort(u)) / max(len(idx) - 1, 1)
        ux, uy = 2 * ur - 1, 2 * v - 1
        ox, oy = rr * ux * np.sqrt(1 - uy ** 2 / 2), rr * uy * np.sqrt(1 - ux ** 2 / 2)
        bends = []
        for n_, i in enumerate(idx):
            r = starts[i]; c = clamp[i]; L = arclen(r)[-1]
            tj = ROLL_HOLE[0] - ROLL_HOLE[1] * u[n_]
            tt = np.linspace(tj, 1, max(int((1 - tj) * ROLL_LEN_MM / 3.0), 3))
            ph = sg * np.pi * tt                                                  # (the half twist, mirrored left and right)
            ax = np.stack([np.interp(tt, t, AX[:, k]) for k in range(3)], 1)
            B1 = np.stack([np.interp(tt, t, b1[:, k]) for k in range(3)], 1); B2 = np.stack([np.interp(tt, t, b2[:, k]) for k in range(3)], 1)
            sc = (np.interp(tt, t, rv) / rr)[:, None]
            roll = ax + sc * ((np.cos(ph) * ox[n_] - np.sin(ph) * oy[n_])[:, None] * B1 + (np.sin(ph) * ox[n_] + np.cos(ph) * oy[n_])[:, None] * B2)
            # its straight run re-aimed at the join: every node of the run moved in proportion to its way along it, so
            # the line stays straight seen from behind; each node keeps its own height off the skin
            # (try 23, John 2026-12-06 on try 21's back view, the hair of each half circled where its run begins: "Start
            # there so you don't have to bend") its run to the tie replaced, from where the run begins, by one curve that
            # leaves along the run's own direction and comes onto the roll along the roll's line: the whole turn is spread
            # over the run (a cubic seen from behind), none of it left for the join. Each node keeps its height off the skin
            q = r[:c + 1].copy(); k0 = leg0[i]; s_ = arclen(q)
            w = np.clip((s_ - s_[k0]) / max(s_[-1] - s_[k0], 1e-9), 0, 1)
            d0_, _ = HR._sample(sdf, q)
            P0 = q[k0, [0, 2]]; J = roll[0][[0, 2]]
            t0 = q[min(k0 + 1, len(q) - 1), [0, 2]] - P0; t0 /= max(np.linalg.norm(t0), 1e-12)
            t1 = (roll[1] - roll[0])[[0, 2]]; t1 /= max(np.linalg.norm(t1), 1e-12)
            hb = 0.35 * np.linalg.norm(J - P0); wb = w[:, None]
            bzc = (1 - wb) ** 3 * P0 + 3 * (1 - wb) ** 2 * wb * (P0 + t0 * hb) + 3 * (1 - wb) * wb ** 2 * (J - t1 * hb) + wb ** 3 * J
            q[k0:, 0] = bzc[k0:, 0]; q[k0:, 2] = bzc[k0:, 1]
            for k in range(k0 + 1, len(q) - 1):
                q[k, 1] = back_y(q[k:k + 1, 0], q[k:k + 1, 2], max(d0_[k], PILE_MM[0] * MM), sdf, HR, q[k, 1])[0]
            q[k0 + 1:, 1] += w[k0 + 1:] ** 3 * (roll[0][1] - q[-1, 1])                 # (the last of it into its depth in the roll)
            q[-1] = roll[0]
            # out under the roll into the tail: its place in the grip mirrored in depth (the outer hair now inner)
            tail = col_tail(r[c:] - r[c])
            # (try 27: across, it leaves under the roll where the roll set it down, the rolls' two thicknesses opened to the
            # column's width, so no hair crosses under the tie; try 26 sent it to its old place in the grip by its bearing,
            # the edge's hair out to the column's far side: 354 hairs turned over 90 deg there and the column's top was square)
            e = slots[i] - tie
            e = tie + np.array([(roll[-1][0] - tie[0]) * max(r_grip * GRIP_ASPECT / (2 * rl), 1.0), -e[1], e[2]]) - np.array([0, 0, 0.5 * rr])
            d0 = tail[1] - tail[0] if len(tail) > 1 else np.array([0, 0, -1.0]); d0 = d0 / max(np.linalg.norm(d0), 1e-12)
            Te = roll[-1] - roll[-2]; Te /= max(np.linalg.norm(Te), 1e-12)
            h = 0.5 * max(np.linalg.norm(roll[-1] - e), 0.5 * rr); b = np.linspace(0, 1, 8)[1:-1, None]
            bz = (1 - b) ** 3 * roll[-1] + 3 * (1 - b) ** 2 * b * (roll[-1] + Te * h) + 3 * (1 - b) * b ** 2 * (e - d0 * h) + b ** 3 * e
            up_ = resample(np.vstack([q, roll[1:]]), SEG_MM * MM)
            p2 = up_[::3][:, [0, 2]]; tg = np.diff(p2, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
            bends.append(float(np.degrees(np.arccos(np.clip((tg[:-1] * tg[1:]).sum(1), -1, 1))).max()) if len(tg) > 1 else 0.0)
            full = fit_length(resample(np.vstack([up_, bz, e + tail]), SEG_MM * MM), L)
            out[i] = full; cl[i] = int(np.argmin(np.linalg.norm(full - e, axis=1)))
        b_ = np.percentile(bends, [50, 90, 100])
        log('topsy roll %s: %d of %d strands, radius %.1f mm, %.0f mm long at %.1f deg (panel 2: %.0f); sharpest turn in 15 mm, seen from behind, p50 %.0f p90 %.0f max %.0f deg'
            % ('left' if sd else 'right', len(idx), len(half), rr / MM, ROLL_LEN_MM, roll_deg, ROLL_DEG, b_[0], b_[1], b_[2]))
    for i in range(n):
        if out[i] is None:                                                  # (the hair over the middle: straight to the tie, its tail a column too)
            r = starts[i]; c = clamp[i]
            out[i] = fit_length(np.vstack([r[:c], r[c] + col_tail(r[c:] - r[c])]), arclen(r)[-1]); cl[i] = c
    return out, cl


def fit_length(q, L):
    """The strand cut, or drawn on along its last direction, to length L (a hair keeps its own length)."""
    sq = arclen(q)
    if sq[-1] >= L:
        return resample(q[sq <= L + 1e-9] if (sq <= L + 1e-9).sum() >= 3 else q, SEG_MM * MM)
    d = q[-1] - q[-2]; d /= max(np.linalg.norm(d), 1e-12)
    return resample(np.vstack([q, q[-1] + d * (L - sq[-1])]), SEG_MM * MM)


def through_second(starts, clamp, slots, tie, r1, t2out):
    """The first tail taken into the second tie (panel 4): each hair runs from its place in the first grip straight
    to the same place in the first tail's disc at the second tie (outer side, over the side sections), and on below
    as it hung. Returns the strands and the node of each at the second grip (-1: does not reach it)."""
    out, g2 = [], []
    for r, c, sl in zip(starts, clamp, slots):
        L = arclen(r)[-1]
        below = np.where((np.arange(len(r)) > c) & (r[:, 2] <= t2out[2]))[0]
        if not len(below):
            out.append(r); g2.append(-1); continue
        k = below[0]
        rel = (sl - tie) / max(r1, 1e-9); rel[2] = 0
        tg = t2out + rel * r1
        ln = np.linspace(0, 1, max(int(np.linalg.norm(tg - r[c]) / (SEG_MM * MM)), 2))[1:, None]
        q = np.vstack([r[:c + 1], r[c] + (tg - r[c]) * ln, r[k + 1:] - r[k] + tg])
        q = fit_length(q, L)
        out.append(q); g2.append(int(np.argmin(np.linalg.norm(q - tg, axis=1))))
    return out, np.array(g2)


def brush_together(strands):
    """The hair left down, brushed smooth (hair.com: brush the hair smooth before sectioning): past its flat root each
    strand hangs as its neighbours do (the mean hang of the strands rooted within BRUSH_MM, each taken from its own
    laid point and set on this one's), so the side starts as one combed sheet and not as separate ribbons."""
    if not strands:
        return strands
    from scipy.spatial import cKDTree
    R = np.array([q[0] for q in strands]); tr = cKDTree(R)
    k0 = [int(np.searchsorted(arclen(q), LAY_FLAT_MM[1] * MM)) for q in strands]
    rel = [q[min(k, len(q) - 1):] - q[min(k, len(q) - 1)] for q, k in zip(strands, k0)]
    out = []
    for i, q in enumerate(strands):
        k = min(k0[i], len(q) - 1); m = len(rel[i])
        nb = [j for j in tr.query_ball_point(R[i], BRUSH_MM * MM) if len(rel[j]) >= m] or [i]
        mean = np.mean([rel[j][:m] for j in nb], 0)
        out.append(resample(np.vstack([q[:k], q[k] + mean]), SEG_MM * MM))
    return out


def lock_groups(ids, roots):
    """Each lock's strands: the asset's lock hash (one byte, so it repeats across the head) split by where the root
    sits (30 mm cells), so a group is one lock and not every lock that shares its hash."""
    cell = np.floor(roots / (30 * MM)).astype(int)
    key = np.c_[ids, cell]
    return np.unique(key, axis=0, return_inverse=True)[1].ravel()


def lay_fringe(p, sdf, HR):
    """A fringe strand laid onto the combed top: built over the raised top, it stood off the head once the top was
    combed flat. Its points over the head (above the brow) are brought down to FRINGE_LIFT_MM off the skin, the rest
    carried down with the last one moved, and the strand cut back to its own length."""
    d, g = HR._sample(sdf, p); g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    ex = np.maximum(d - FRINGE_LIFT_MM * MM, 0) * (p[:, 2] > 0.72)
    k = np.where(p[:, 2] > 0.72)[0]
    q = p - g * ex[:, None]
    if len(k) and k[-1] + 1 < len(p):
        q[k[-1] + 1:] = p[k[-1] + 1:] + (q[k[-1]] - p[k[-1]])
    L = arclen(p)[-1]; s = arclen(q); keep = s <= L
    return q[keep] if keep.sum() >= 3 else p


def body_sdf(head, cache):
    import scalp_field as SF
    import loose_hang as LH
    surf = SF.Surface(SF.load_head(head)); body = json.load(gzip.open(head))['bodies']['mannequin']
    return LH.body_sdf(surf, body, cache, SC.arr_key(surf.u, surf.r))


def settle(starts, clamp, w, under, sdf, log, groups=None, n_free=0, grip2=None):
    import loose_hang as LH
    import root_solve as RS
    import hair_volume as HV
    HR = RS.HR; L = LH.LOOSE; sg = SEG_MM * MM
    N = max(len(p) for p in starts)
    X0 = np.zeros((len(starts), N, 3)); n = np.array([len(p) for p in starts])
    for i, p in enumerate(starts):
        X0[i, :len(p)] = p; X0[i, len(p):] = p[-1]
    hold = (clamp, X0[np.arange(len(n)), clamp], L['passes'] + 1, True)
    fw = np.clip((np.arange(N)[None] - clamp[:, None] - 1) / 3.0, 0, 1)
    # (try 29, John 2026-12-06: "reduce the volume of the tail at the ends it's too much") EXPERIMENTAL: the fill's
    # push eased toward each hair's tip, to TIP_FILL of it over the last TIP_MM. The fill holds every part of the tail
    # at loose combed hair's packing, tips too, and the tail measured 126 mm across 130 mm under the tie; panel 2's tail
    # narrows toward its ends (70 mm across at 44 mm under the tie, 40 at 90), the tips of a lock lying together
    tip = np.clip((n[:, None] - 1 - np.arange(N)[None]) * SEG_MM / TIP_MM, 0, 1); tip = tip * tip * (3 - 2 * tip)
    fw = fw * (TIP_FILL + (1 - TIP_FILL) * tip)
    # the grip: a fist holds the gathered section over GRIP_MM, so the hairs leave it at the angle they were laid
    # (a clamp fixes the direction as well as the place; a single held node let every hair swing to vertical)
    # the pull: the top section is drawn tight from its roots to the grip, so each hair lies as a taut line over the
    # head; a string pulled taut over a surface lies along its geodesic (the shortest way over it), which is the start
    # path's great circle laid on the skin. Held there (the tension carries its weight), it no longer sags or puffs
    # (John 2026-12-05: "Pony tail should be a tight triangular pull"; the triangle is the V section)
    gw = (np.arange(N)[None] <= clamp[:, None] + int(GRIP_MM / SEG_MM)).astype(float)
    # (the pull eased: the hair from root to grip is drawn back but not pulled taut, held at PULL of its laid line and
    # free to settle out the rest; John 2026-12-05 "gathered too tightly". The grip itself stays held)
    near = (np.arange(N)[None] >= clamp[:, None] - 1)
    gw = np.where(near, gw, gw * PULL)
    wcoh = COHERE * np.clip((np.arange(N)[None] - clamp[:, None] - int(GRIP_MM / SEG_MM)) / 3.0, 0, 1)
    if n_free:
        # the hair left down, sprayed: each side (left and right of the parting down the back) held as one body, past
        # its brushed-flat root (John 2026-12-05: "Get the back sides to hold as one shape now like the picture")
        wcoh[-n_free:] = COHERE * np.clip((np.arange(N)[None] * SEG_MM - LAY_FLAT_MM[1]) / 15.0, 0, 1)
    if n_free:                                                          # (the hair left down: brushed flat, nothing held)
        gw[-n_free:] = 0.0
    if grip2 is not None:                                               # (the second tie's grip on the first tail)
        for r_, g_ in enumerate(grip2):
            if g_ >= 0:
                gw[r_, max(g_ - 1, 0):g_ + int(GRIP_MM / SEG_MM) + 1] = 1.0
    Xr, rep = HR.solve(X0, n, sdf, sg, hairs=w, rest=X0.copy(), under=under, hold=hold, fill_w=fw, styled=(X0.copy(), gw), cohere=None if groups is None else (groups, wcoh), passes=L['passes'],
                       gravity=L['gravity'], bend=L['bend'], bend_tip=L['bend_tip'], clear=L['clear_mm'] * MM,
                       friction=L['friction'], fill_rest=HV.PACKING, fill_every=1,
                       fill_voxel=L['fill_voxel_mm'] * MM, mm=MM, log=log, clamp=clamp)
    return [Xr[i, :n[i]] for i in range(len(n))], {k: v for k, v in rep.items() if not isinstance(v, np.ndarray)}


def tail_widths(paths, tie, below_mm=(0, 30, 60, 72, 115, 160)):
    """The tail's width across (x, p5 to p95 of its points) at heights below the gather, its points behind the head."""
    P = np.concatenate([p for p in paths]); out = {}
    for b in below_mm:
        m = (np.abs(P[:, 2] - (tie[2] - b * MM)) < 4 * MM) & (P[:, 1] > tie[1] - 30 * MM)
        if m.sum() > 20:
            lo, hi = np.percentile(P[m, 0], [5, 95]); dlo, dhi = np.percentile(P[m, 1], [5, 95])
            out[str(b)] = dict(width_mm=round(float(hi - lo) / MM, 1), depth_mm=round(float(dhi - dlo) / MM, 1))
    return out


def real_render(head, paths, hairs, out, name, size=750, views=((180, 'back'), (135, 'back 3/4'), (90, 'side'))):
    import crossover_chignon as XC
    XC.REAL_TONE, XC.REAL_SKIN = REAL_TONE, REAL_SKIN
    XC.real_render(head, paths, hairs, out, name, size=size, views=views)


def main():
    a = sys.argv[1:]
    head, asset, out = a[:3]
    os.makedirs(out, exist_ok=True)
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    log = lambda m: print(m, file=sys.stderr, flush=True)
    tm = {}; t0 = time.time()
    import scalp_field as SF
    import root_solve as RS
    HR = RS.HR
    strands, per_c, ids = load_asset(asset)
    per = per_c * REAL_HAIRS / (per_c * len(strands))
    strands = [resample(s, SEG_MM * MM) for s in strands]
    ok = np.array([len(s) >= 3 for s in strands]); ids = ids[ok]
    strands = [s for s, k in zip(strands, ok) if k]
    H = SF.load_head(head)
    roots = np.array([s[0] for s in strands]); L = np.array([arclen(s)[-1] / MM for s in strands])
    bang = (L < BANG_LEN_MM)
    if SIDE_GROW:
        # (try 32) and the creator's face-framing locks: short hair rooted inside the triangle whose ends hang beside the
        # face (past the triangle's edge), not over the forehead; try 31 left them, and the curtains by the ears stayed
        tipx = np.array([abs(s_[-1][0]) for s_ in strands])
        grow = bang & ((np.abs(roots[:, 0]) > SIDE_FRINGE_X) | (tipx > SIDE_TIP_X))
        L_long = float(np.median(L[~bang]))
        strands = [fit_length(s_, L_long * MM) if g_ else s_ for s_, g_ in zip(strands, grow)]
        log('side hair grown: %d strands (%.0f hairs) from %.0f mm (median) to %.0f mm; fringe left %d strands' % (grow.sum(), grow.sum() * per, np.median(L[grow]), L_long, (bang & ~grow).sum()))
        L = np.where(grow, L_long, L); bang = bang & ~grow
    top = (roots[:, 2] > section_z(roots)) & ~bang
    if BACK_UP:
        top = top | (~bang & (roots[:, 1] > EAR_Y) & (np.abs(roots[:, 0]) < BACK_X) & (roots[:, 2] < TIE_Z))   # (swept UP: only hair rooted below the tie; with the tie at the nape hairline the hair beside it hangs, try 19)
    if STRAIGHT:
        strands = [s_ if b_ else straighten(s_) for s_, b_ in zip(strands, bang)]
    r_grip = float(np.sqrt(top.sum() * per * A_HAIR_MM2 / PHI_GRIP / np.pi))          # mm: the grip's bundle
    log('grip: %d hairs, radius %.1f mm' % (top.sum() * per, r_grip))
    global GRIP_ASPECT
    GRIP_ASPECT = max(TOPSY_TIE_W_MM / (2 * r_grip), 1.0) if '--topsy' in a else 1.0
    log('grip aspect %.2f: %.0f mm across, %.0f mm deep, packing %.2f' % (GRIP_ASPECT, 2 * r_grip * GRIP_ASPECT, 2 * r_grip, PHI_GRIP / GRIP_ASPECT))
    K = int(a[a.index('--guides') + 1]) if '--guides' in a else 1
    wt = np.full(len(strands), per)
    if K > 1:                                                           # (the cheap pass: a guide for 1/K of the strands,
        g_ = SC.unit_hash(SC.point_keys(roots), 37) < 1.0 / K           #  each carrying its neighbours' hair)
        keep = g_ | bang
        wt = np.where(bang, per, per * K)[keep]
        strands = [s_ for s_, k_ in zip(strands, keep) if k_]; roots = roots[keep]; L = L[keep]; bang = bang[keep]; top = top[keep]; ids = ids[keep]
        log('guides 1/%d: %d strands' % (K, len(strands)))
    tie = tie_point(H, np.concatenate([s_ for s_, t_, b_ in zip(strands, top, bang) if not t_ and not b_]), off_mm=r_grip + PILE_MM[0])
    log('strands %d: top %d, loose %d, bangs %d' % (len(strands), top.sum(), (~top & ~bang).sum(), bang.sum()))
    t1 = time.time(); sdf = body_sdf(head, cache); tm['sdf_s'] = round(time.time() - t1, 1)
    akey = SC.arr_key(np.concatenate(strands))
    k_start = (akey, SC.arr_key(tie), r_grip, K, BACK_UP, EAR_Y, BACK_X, SIDE_Z, SIDE_X, SC.src_key(inspect.getsource(section_z)), WAVE_REST_GAIN, STRAIGHT, STRAIGHT_SIGMA_MM, ROOT_SET_MM, SECTION_Z, TIE_Z, TIE_OFF_MM, FAN_DEG, FAN_BACK_DEG, PILE_MM, LIFT_SPAN_MM, JOIN_MM, BANG_LEN_MM, BANG_Y, SEG_MM, SIDE_GROW, SIDE_FRINGE_X, SIDE_TIP_X, 'grow2',
               SC.src_key(inspect.getsource(start_shapes)), SC.src_key(inspect.getsource(onto_head)), SC.src_key(inspect.getsource(comb_path)), SC.src_key(inspect.getsource(lay_line)))
    t1 = time.time()
    global HAIRS_PER_TOP
    HAIRS_PER_TOP = float(np.median(wt[top]))
    # the tail lies on the hair under it: it leaves the grip along the back of the head below the tie (the skin's
    # slope over the 30 mm under it, on the midline), not straight down; straight down left a 6 to 9 mm air wedge
    # between the tail and the hair below (round 6's cut)
    sk = lambda z: H[(np.abs(H[:, 0]) < 0.02) & (np.abs(H[:, 2] - z) < 0.01), 1].max()
    back_deg = -float(np.degrees(np.arctan2(sk(tie[2]) - sk(tie[2] - 30 * MM), 30 * MM)))
    log('tail leaves along the back: %.1f deg' % back_deg)
    k_start = k_start + (HAIRS_PER_TOP, back_deg, PHI_GRIP, GRIP_ASPECT)
    starts, clamp, slots = SC.cached(cache, 'hu-start', k_start, lambda: start_shapes(strands, top, tie, sdf, HR, log, r_grip=r_grip * MM, back_deg=back_deg, loose=np.concatenate([s_ for s_, t_ in zip(strands, top) if not t_])))
    tm['start_s'] = round(time.time() - t1, 1)
    loose = [s for s, t in zip(strands, top) if not t]
    fixed = [s_ for s_, b_ in zip(loose, bang[~top]) if b_] if STRAIGHT else loose
    if '--snapshot' in a:                                               # (the roll sandbox's inputs: tools/hair/roll_sandbox.py)
        np.savez_compressed(a[a.index('--snapshot') + 1], starts=np.array(starts, dtype=object), clamp=np.asarray(clamp), slots=np.asarray(slots),
                            tie=tie, r_grip=r_grip * MM, grip_aspect=GRIP_ASPECT, hairs_per_top=HAIRS_PER_TOP, wt=wt[top], head=head, cache=cache)
        log('snapshot written'); return
    if '--topsy' in a:                                                  # (panel 2: the tail passed through above the elastic)
        k_start = k_start + ('topsy', TOPSY_UP_MM, TOPSY_NARROW, TOPSY_TWIST_MM, TOPSY_PROUD, TOPSY_ROLL_DEG, TOPSY_ROLL_MM, ROLL_DEG, ROLL_LEN_MM, ROLL_HOLE, ROLL_THICK_MM, TOPSY_TAIL_FAN, SC.src_key(inspect.getsource(col_tail)), ROLL_BEND_DEG, ROLL_FILLET_MM, SC.src_key(inspect.getsource(topsy_rolls)), SC.src_key(inspect.getsource(back_y)))
        starts, clamp = SC.cached(cache, 'hu-topsy7', k_start, lambda: topsy_rolls(starts, clamp, slots, tie, r_grip * MM, sdf, HR, log))
    second = SIDE_GATHER or '--second' in a
    side = ~top & ~bang & ((roots[:, 1] > EAR_Y) | SIDE_GROW) & second     # (try 32: the hair rooted in front of the ears is swept back over them too)
    starts2, clamp2, slots2, grip2 = [], np.zeros(0, int), np.zeros((0, 3)), -np.ones(len(starts), int)
    if side.any():
        # panels 3 and 4 (John 2026-12-06: "gather the sides and build the second tail"): the hair left down behind the
        # ears is swept back from both sides and tied, with the first tail, in a second tie SECOND_BELOW_MM under the
        # first, on the midline. The first tail lies against the neck (inner); the side sections come in over it (outer:
        # panel 4's two bright bands cross over the first tail's top and meet at the tie), each bundle at the grip's packing
        # (try 30, John 2026-12-06: "The second tail is wrong it should be inside the ridges formed by the rolls") the
        # second tie sits in the V where the two rolls meet, tucked just under their ends (SECOND_TUCK_MM under the
        # first tie, half a roll's thickness), not SECOND_BELOW_MM down on the neck (try 28 and 29); the side sections,
        # rooted under the first section's parting, come in under the rolls' ridges against the head (inner), and the
        # first tail goes through the tie over them (outer)
        t2z = TIE_Z - SECOND_TUCK_MM * MM
        r_side = float(np.sqrt(wt[side].sum() * A_HAIR_MM2 / PHI_GRIP / np.pi))
        y2 = float(back_y(np.array([0.0]), np.array([t2z]), PILE_MM[0] * MM, sdf, HR, tie[1])[0])
        t2side = np.array([0.0, y2 + r_side * MM, t2z])                     # the side sections' bundle, on the skin
        t2first = t2side + np.array([0, 1.0, 0]) * (r_side + r_grip) * MM   # the first tail's bundle, over it
        back2 = -float(np.degrees(np.arctan2(sk(t2z) - sk(t2z - 30 * MM), 30 * MM)))
        log('second tie at z %.3f (%.0f mm under the first): side sections %d strands, %d hairs, radius %.1f mm; leaves at %.1f deg' % (t2z, SECOND_TUCK_MM, side.sum(), wt[side].sum(), r_side, back2))
        k2 = k_start + ('side4', 'coltail', EAR_Y, SECOND_TUCK_MM, r_side, back2, SC.src_key(inspect.getsource(through_second)), SC.src_key(inspect.getsource(fit_length)))
        starts2, clamp2, slots2 = SC.cached(cache, 'hu-start2', k2, lambda: start_shapes(strands, side, t2side, sdf, HR, log, r_grip=r_side * MM, back_deg=back2))
        if '--topsy' in a:                                              # (the side hair's tail a column too, as the first tail's: its
            starts2 = [fit_length(np.vstack([r_[:c_], r_[c_] + col_tail(r_[c_:] - r_[c_])]), arclen(r_)[-1]) for r_, c_ in zip(starts2, clamp2)]   # fan spread the ends to 161 mm across, try 30a)
            clamp2 = np.array([int(np.argmin(np.linalg.norm(q_ - sl_, axis=1))) for q_, sl_ in zip(starts2, slots2)])
        starts, grip2 = through_second(starts, clamp, slots, tie, r_grip * MM, t2first)
        k_start = k2
    free = [lay_flat(s_, sdf, HR) for s_, b_, d_ in zip(loose, bang[~top], side[~top]) if not b_ and not d_] if STRAIGHT else []
    free = brush_together(free)
    under = (np.concatenate(fixed), np.full(sum(len(s) for s in fixed), per * HR.HAIR_AREA_MM2 * SEG_MM))
    import hair_volume as HV
    hr_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solvers', 'hair', 'hang_rods.py')).read()
    k_set = (k_start, 'spray-slots-sides-t2', PULL, BRUSH_MM, SC.src_key(inspect.getsource(brush_together)), SC.src_key(hr_src), SC.src_key(inspect.getsource(settle)), SC.src_key(inspect.getsource(lay_flat)), LAY_FLAT_MM, HV.PACKING, per, COHERE, TIP_FILL, TIP_MM)
    # the spray: the gathered section held as one body, each hair moving with its neighbours in the bundle (8 mm cells
    # of its place in the grip), so the tail keeps the shape it was combed to and does not part into ribbons
    gt_ = np.unique(np.floor((slots - tie) / (8 * MM)).astype(int), axis=0, return_inverse=True)[1].ravel()
    if len(starts2):
        g2_ = np.unique(np.floor((slots2 - slots2.mean(0)) / (8 * MM)).astype(int), axis=0, return_inverse=True)[1].ravel()
        gt_ = np.r_[gt_, gt_.max() + 1 + g2_]
    t1 = time.time()
    settled, rep_s = SC.cached(cache, 'hu-settle', k_set, lambda: settle(list(starts) + list(starts2) + free, np.r_[clamp, clamp2, np.zeros(len(free), int)].astype(int),
                                                                         np.r_[wt[top], wt[side], wt[~top & ~bang & ~side]], under, sdf, log,
                                                                         groups=np.r_[gt_, gt_.max() + 1 + (np.array([f_[0, 0] for f_ in free]) > 0).astype(int)], n_free=len(free),
                                                                         grip2=np.r_[grip2, -np.ones(len(starts2) + len(free), int)]))
    n1, n2 = len(starts), len(starts2)
    s2_ = iter(settled[n1:n1 + n2]); hung = iter(settled[n1 + n2:]); settled = settled[:n1]
    loose = [s_ if b_ else (next(s2_) if d_ else next(hung)) for s_, b_, d_ in zip(loose, bang[~top], side[~top])]
    tm['settle_s'] = round(time.time() - t1, 1)
    log('settle ' + json.dumps(rep_s, default=float))
    loose = [lay_fringe(s_, sdf, HR) if b_ else s_ for s_, b_ in zip(loose, bang[~top])]
    paths = list(settled) + loose
    group = np.array(['middle'] * len(settled) + ['side_l_front' if b else ('side_l_rear' if d else 'side_r_rear') for b, t, d in zip(bang, top, side) if not t])
    hairs = np.r_[wt[top], wt[~top]]
    Ls = np.array([arclen(p)[-1] / MM for p in settled]); L0 = L[top]
    rep = dict(strands=len(paths), top=int(top.sum()), loose=int((~top & ~bang).sum()), bangs=int(bang.sum()),
               tie=tie.tolist(), settle=rep_s, tail_width_below_gather=tail_widths(settled, tie),
               panel1_width_mm={'0': 32, '72': 80, '115': 100},
               gauges=dict(pieces_per_hair=1, joins=0, length_change_mm_p99=round(float(np.percentile(np.abs(Ls - L0), 99)), 1)))
    np.savez_compressed(os.path.join(out, 'half-up.npz'), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
    if '--no-render' not in a:
        import bun_wind as BW
        import ponytail_flow as PF
        import part_lift as PL
        import front_locks as FL
        PF.HEAD = head
        PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
        FL.install(); PL.install()
        t1 = time.time(); Bb = PF.build(head)
        BW.render(Bb, head, paths, group, hairs, out, 'half-up-coded', coded=True, quick=True)
        BW.render(Bb, head, paths, group, hairs, out, 'half-up-clay', coded=False, quick='--quick' in a)
        tm['render_s'] = round(time.time() - t1, 1)
    if '--real' in a:
        t1 = time.time(); real_render(head, paths, hairs, out, 'half-up-real'); tm['real_render_s'] = round(time.time() - t1, 1)
    tm['total_s'] = round(time.time() - t0, 1); rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'half-up.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float))


if __name__ == '__main__':
    main()
