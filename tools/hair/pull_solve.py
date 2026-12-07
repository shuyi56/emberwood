"""Pull solve: a low ponytail with the front locks left out, SOLVED from the roots as rods on the head's own geometry.

Why (John, 2026-12-01: "Stop being lazy and do it properly from the roots with proper 3d solving for the pulling of
the hand and the proper 3d geometry"): part_lift.py's pulled-back rounds DREW every hair (a walk off the part, a great
arc to the tie with a set height, a plumb line for the loose locks). A drawn path is right only where its author
looked: the locks lay painted on the cheek, hung as a bundle, stood off the neck. Here nothing past the root is drawn.

The solve, in the order a stylist's hands work:
  1. THE HAND'S PULL (`taut`). Each tied hair is drawn taut from its root to its place in the tie: a string under
     tension over the head's signed distance field comes to the shortest way round the skull that stays outside the
     skin (over or behind the ear, whichever is shorter). Its length is how much of the hair the hand has drawn
     through to the tie; what is left of the hair's own length is the tail.
  2. THE TIE (`ring`). The tie's section is a disc sized by the hair in it (all the tied hairs' cross-sections at
     TIE_PACKING); a hair's place in it follows where it comes from: hair from above lies on the outside of the bundle,
     the nape's on the inside, left on the left, the farthest roots outermost.
  3. THE RODS (solvers/hair/hang_rods.py). Every guide hair is an inextensible rod of its own length, clamped at its
     root along the direction it leaves the scalp (root_solve._exit: the field's exit angle, toward where it is
     pulled), bent by its stiffness, weighed by gravity, kept out of the head and the body by their signed distance
     field with friction, and stacked on the other hair by the fill. A tied rod's node at the taut length (plus SLACK
     for the root's bend and the stack) is held at its place in the tie for the whole solve: the elastic. Past it the
     rod hangs as the tail and lies on the neck and the back. The kept front locks are not held anywhere: they are
     set at the root (the blow-dried lift: hang_rods `styled` and `floor` over the first 45 mm, Iben et al. 2019) and
     fall where their weight and the face, the neck and the collarbone leave them.
  4. EVERY HAIR FROM THE GUIDES (`children`). A third of the tied roots are guides carrying their neighbours' hair;
     each other root takes the blend of its three nearest guides, starting at its own root (the offset fades over the
     first quarter of the way to the tie). Every kept root is its own guide.

    python3 tools/hair/pull_solve.py HEAD OUT --field-cache DIR --cache DIR [--guides N] [--passes N]
      writes OUT/pull-solve.png (front, 3/4, side, back; and close) and OUT/pull-solve.json (the gauges)

Gauges (pull-solve.json): the rod solve's own (moved_mm at the last pass: over 0.5 is not at rest; inside: nodes
under the skin; stretch_worst: over 2% means a hair is too short for where it is held), the taut length against the
hair's length (too_short: hairs that cannot reach the tie), the tie's radius, and the kept locks' height off the skin
at 5, 10, 20 and 40 mm from the root.

Constants are DRAFT unless cited.
"""
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import ponytail_flow as PF  # noqa: E402
import part_lift as PL  # noqa: E402

MM = SF.MM
SEG_MM = 3.0                    # the rod's step
GUIDE_MIRROR = -1             # the side the guides are picked on (-1: her right, x < 0) and mirrored from; 0: each side by hash
GUIDE_SHARE = 1 / 3             # tied roots solved as rods (loose_hang.GUIDE_SHARE: every root at once is too many)
SLACK = 0.005                   # a tied rod's length to the tie over its taut length (the root's bend). 0.03 let the side hair sag
#   about 16 mm under gravity between root and tie (sag ~ sqrt(3/8 L dL)): it hung low round the ear, John 2026-12-02:
#   "hair still not pulled up above the ear". A hand pulls it taut; the stack is laid on after (stack_lift)
TIE_PACKING = 0.5               # hair volume per volume inside the tie (hair_volume.py: "a tie packs to about 0.5")
TIE_GAP_MM = 2.0                # the bundle's inner edge off the skin
TAUT = dict(nodes=48, passes=260, clear_mm=1.5)
TAUT_BRUSH = 0.0               # mm a pass: the brush's lift on the side hair's pull (see taut)
ROD = dict(passes=1200, gravity=0.05, bend=0.6, bend_tip=0.1, clear_mm=1.5, friction=0.6, fill_voxel_mm=5.0, fill_push=0.15)
# (fill_push: the tie packs the hair to TIE_PACKING, four times the loose fill; at the solver's 0.5 the fill threw the
# tail's first nodes out of the tie each pass faster than the lengths were restored: segments stretched to 3x)
# The kept locks' set is a COMB-OVER's (John, 2026-12-01: "Research combovers which is really what needs to be done to
# get that sweep"). What the barbers say:
#   - the root is dried against the fall, then laid over: "pull the hair in the opposite direction of where they want
#     it to fall, blow-dry it at the roots, then smooth it back" (Matty Conrad, behindthechair.com, 4 blow-drying tips);
#   - at 90 degrees off the scalp for lift, past it for the most: "Blow-dry at 90 degrees off the scalp in areas where
#     volume is desired" (American Salon, directional blow-dry); a roller base at 135 degrees gives "maximum volume and
#     root lift" (cosmetology roller-base scale);
#   - the lengths go "back off your face and over to the side" (Man For Himself, comb over), a centre part's fronts
#     "outward and slightly back" (Dyson, how to style bangs);
#   - and it holds because it cooled there: the bonds "reform in the new position as the hair dries and cools".
# So: the root leaves at COMB_EXIT_DEG from the sweep's direction (past upright, leaning back toward the part), the
# sweep off the part and round to the temple is the rod's REST shape and is held as a set over SET_MM (the length a
# brush dries in one pass), and past it the lock is free. No source gives the arc's height: KEPT_LIFT is by eye.
COMB_EXIT_DEG = 90.0     # was 110 (leaning back against the sweep): with the turn below, straight off the scalp is
                         # the lift ("Blow-dry at 90 degrees off the scalp", American Salon) without the hook
ROOT_TURN_MM = 18.0      # DRAFT: the root's turn from its exit into the sweep (a round brush's radius, 1 to 1.5 in)
LOCK_ROUND_MM = 9.0      # DRAFT: the lock's line smoothed over this (a Gaussian's sigma along it), past ...
LOCK_ROUND_FROM_MM = 12.0  # ... this far from the root, eased in
ROOT_TURN_T = (0.6, 1.0)
LIFT_LEFT_MM = 0.0        # her left's lock arch raised this much more. 6 (v8) made the two sides uneven (John, 2026-12-02: "Should be even root lifts"); the shade that made her left read flat is the hair's fill (pull_creator_asset light_gain)
LIFT_LEFT_AT_MM = (20.0, 45.0, 95.0)   # up over the first, held to the second, gone by the third (the set's span) # Hermite tangent lengths (exit, sweep) over the chord
SET_MM = (45.0, 95.0)
SET_W = 0.3
HAIR_MM = PL.HAIR_MM
TIE_FUNNEL_MM = (25.0, 50.0)    # no fill push on a tied rod within this of its held node, all of it past this
#   (the elastic packs the bundle to TIE_PACKING, four times the rest fill: pushed apart there every pass, the rods
#   never came to rest: 3.6 mm a pass after 500, round 1)
WAVE_HOLD = 0.12                # the waved locks' set along their whole length (root_solve.FREE_CURL's hold)
WAVE_PASSES = 1500
PIECES = 0                      # >1: each side's kept hair split into this many pieces of equal hair along the hairline (bun_gather); 0: PIECE_SHARE
PIECE_SHARE = 1.0               # the front piece's share of a side's kept hair (John, 2026-12-01: "Back to single locks": 1.0 is one piece a side; 0.6 split it in two)


def log(m):
    print(m, file=sys.stderr, flush=True)


# Another ponytail's tie to pull to (John, 2026-12-01: "Port over the new locks to the existing pony tail update it to
# use the new roots"): dict(c=centre, t=the tail's axis) from that ponytail's asset (pull_creator_asset --tail-from).
# None: the low tie at part_lift.TIE_Z. With it, a tied rod is solved only a few nodes past the tie (TIE_STUB): its
# tail is that ponytail's own solved tail, grafted on at the tie.
TIE = None
TIE_STUB = 4
# The tied hair's root lift SOLVED (bun_gather, 2026-12-03). A function (Xs [G, M, 3] taut paths, roots, sdf, HR) ->
# the same paths with the blow-dried root stood up. With it the tied rods get what the kept locks have: the lifted
# start is their rest shape and a set over TIED_SET_MM (hang_rods `styled`), with its height as a floor there, their
# length is the lifted path's, and past the set the solve lays them (tension to the tie, gravity, the other hair).
# None: the tied hair lies at the clearance (the ponytail's solves, unchanged).
TIED_LIFT = None
# Several ties at once (bun_gather, 2026-12-03: the middle section to the bun's base, each side piece to its own twist).
# TIES: a list of dict(c=disc centre, t=axis, T=the skin point the hair is drawn toward); TIE_LABEL(B, tied) -> each
# tied root's index into it. Each tie's disc is sized from its own hair at TIE_PACKING, and a hair is blended only from
# guides of its own tie. All the rods are still solved together (one fill, one contact). None: the one tie above.
TIES = None
TIE_LABEL = None
TIED_SET_MM = (35.0, 80.0)      # raised_roots.HELD_MM, GONE_MM: the wavy groom's root set


def ring(B, sel, radius):
    """Each tied hair's place in the tie's disc (see the module's docstring), and the disc's centre."""
    import stage_cache as SC
    T, nT = PL.tie_point(B)
    C = T + nT * (radius + TIE_GAP_MM * MM)
    P = B['P'][sel]
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = PF.unit(nT - np.array([0, 0, 1.0]) * nT[2])            # (out from the neck, level: the tail hangs down)
    v = P - T
    if TIE is not None:                                          # (the disc square to the given tail's axis; "up" in it
        C = np.asarray(TIE['c'], float)                          #  is the side away from the head, where hair from
        t_ = PF.unit(np.asarray(TIE['t'], float))                #  above lies)
        e2 = PF.unit(np.array([0, 0, 1.0]) - t_[2] * t_)
        v = P - C
    phi = np.arctan2(v[:, 2], v[:, 0] * 1.0)                    # above the tie: outside; below: inside; left stays left
    far = np.linalg.norm(v, axis=1)
    rank = np.argsort(np.argsort(far)) / max(len(sel) - 1, 1)
    u = SC.unit_hash(SC.point_keys(P), 71)
    r = radius * np.sqrt(0.75 * rank + 0.25 * u)
    return C[None] + r[:, None] * (np.cos(phi)[:, None] * e1[None] + np.sin(phi)[:, None] * e2[None]), C


def ring_multi(B, sel, HR):
    """ring() for TIES: (each tied hair's place in its own tie's disc, its tie's index, each tie's radius)."""
    import stage_cache as SC
    lab = np.asarray(TIE_LABEL(B, sel), int)
    P = B['P'][sel]
    out = np.zeros((len(sel), 3)); radii = []
    for k, tie in enumerate(TIES):
        m = np.where(lab == k)[0]
        radius = np.sqrt(B['hairs'][sel[m]].sum() * HR.HAIR_AREA_MM2 / TIE_PACKING / np.pi) * MM
        radii.append(radius)
        C = np.asarray(tie['c'], float); t_ = PF.unit(np.asarray(tie['t'], float))
        e2 = PF.unit(np.array([0, 0, 1.0]) - t_[2] * t_); e1 = np.cross(t_, e2)
        v = P[m] - C
        phi = np.arctan2(v @ e2, v @ e1)
        far = np.linalg.norm(v, axis=1)
        rank = np.argsort(np.argsort(far)) / max(len(m) - 1, 1)
        u = SC.unit_hash(SC.point_keys(P[m]), 71)
        r = radius * np.sqrt(0.75 * rank + 0.25 * u)
        out[m] = C[None] + r[:, None] * (np.cos(phi)[:, None] * e1[None] + np.sin(phi)[:, None] * e2[None])
    return out, lab, radii


def taut(B, sel, pts, sdf, HR, skin=None):
    """The hand's pull: each hair a string from its root to its place in the tie, shortened (every node toward the
    middle of its neighbours) and kept outside the skin, until it is the shortest way round. Returns (X [S, M, 3],
    length [S])."""
    surf = B['surf']
    M = TAUT['nodes']
    P = B['P'][sel]
    T, nT = PL.tie_point(B)
    U0 = PF.unit(P - SF.CENTRE); UT = PF.unit(T - SF.CENTRE)
    UT = np.repeat(UT[None], len(P), 0) if skin is None else PF.unit(skin - SF.CENTRE)      # (TIES: each hair's own tie)
    om = np.arccos(np.clip((U0 * UT).sum(1), -1, 1))[:, None, None]; so = np.maximum(np.sin(om), 1e-9)
    t = np.linspace(0, 1, M)[None, :, None]
    Ua = PF.unit(np.sin((1 - t) * om) / so * U0[:, None] + np.sin(t * om) / so * UT[:, None])
    X = (surf.point(Ua.reshape(-1, 3)) + surf.normals(Ua.reshape(-1, 3)) * 2 * MM).reshape(len(sel), M, 3)
    bl = PF.sm(0.7, 1.0, t)
    X = X * (1 - bl) + pts[:, None] * bl
    X[:, 0] = P; X[:, -1] = pts
    clear = TAUT['clear_mm'] * MM
    # the brush (John, 2026-12-02: "hair still not pulled up above the ear", "Push the locks more diagonally"): the
    # shortest way from above the ear to the band wraps round the back of the skull nearly level (2.4 deg through its
    # middle, measured). A brush drawn up and back lifts the side hair on a rising diagonal: an upward pull on the
    # string's middle, TAUT_BRUSH of the tension's step a pass, for hair rooted on the side (none on the crown or nape)
    side_w = PF.sm(0.35, 0.75, np.abs(PF.unit(P - SF.CENTRE)[:, 0]))[:, None]
    lift = np.sin(np.pi * np.linspace(0, 1, M))[None, 1:-1] * side_w * TAUT_BRUSH * MM
    for _ in range(TAUT['passes']):
        X[:, 1:-1] += 0.5 * (0.5 * (X[:, 2:] + X[:, :-2]) - X[:, 1:-1])
        X[:, 1:-1, 2] += lift
        d, g = HR._sample(sdf, X[:, 1:-1].reshape(-1, 3))
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        X[:, 1:-1] += (g * np.maximum(clear - d, 0)[:, None]).reshape(len(sel), M - 2, 3)
    return X, np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1)


def _resample_len(p, sg, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.minimum(np.arange(n) * sg, s[-1])
    return np.c_[[np.interp(t, s, p[:, c]) for c in range(3)]].T


def _even(p, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    return np.c_[[np.interp(t, s, p[:, c]) for c in range(3)]].T


def rods(B, head, cache, n_guides=None, passes=None):
    """Steps 1 to 3. Returns dict(tied, gid (the tied guides), kept, Xg, n, knode, hairs, report)."""
    import hair_volume as HV
    import loose_hang as LH
    import root_solve as RS
    import stage_cache as SC
    HR = RS.HR
    surf = B['surf']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    sdf = LH.body_sdf(surf, body, cache, SC.arr_key(surf.u, surf.r))
    sec = PL.sections(B)
    tied = np.where(sec == 0)[0]; kept = np.where(sec > 0)[0]
    keys = SC.point_keys(B['P'])
    share = GUIDE_SHARE if n_guides is None else min(1.0, n_guides / len(tied))
    gid = tied[SC.unit_hash(keys[tied], 83) < share]
    if GUIDE_MIRROR:
        # the same guides on both sides: picked on one side and mirrored to the root nearest each on the other. Picked
        # by hash on each side, her left had 62 guides over the front of the head to her right's 70, none at the top
        # corner behind the front lock (her right had one 3 mm from it), so the hair there was blended from guides
        # 12 mm further back and rolled into a ridge above the temple (John, 2026-12-02: "Your solve for this side is
        # wrong compare with the left where it's a smoove deformation from the top")
        from scipy.spatial import cKDTree
        P_ = B['P']; src = GUIDE_MIRROR
        g1 = gid[np.sign(P_[gid, 0] - SF.AXIS[0]) == src]
        oth = tied[np.sign(P_[tied, 0] - SF.AXIS[0]) == -src]
        _, j = cKDTree(P_[oth]).query(P_[g1] * np.array([-1.0, 1.0, 1.0]))
        mid = gid[np.abs(P_[gid, 0] - SF.AXIS[0]) < 1e-9]
        gid = np.unique(np.r_[g1, oth[j], mid])
    sg = SEG_MM * MM
    # 2. the tie
    area = B['hairs'][tied].sum() * HR.HAIR_AREA_MM2 / TIE_PACKING
    radius = np.sqrt(area / np.pi) * MM
    pts_all, C = ring(B, tied, radius)
    lab_all = np.zeros(len(tied), int); skin = None
    if TIES is not None:
        pts_all, lab_all, radii = ring_multi(B, tied, HR)
        C, radius = np.asarray(TIES[0]['c'], float), radii[0]
        skin = np.array([t_['T'] for t_ in TIES])[lab_all[np.searchsorted(tied, gid)]]
    pts = pts_all[np.searchsorted(tied, gid)]
    lab_g = lab_all[np.searchsorted(tied, gid)]
    # 1. the pull
    Xs, taut_len = SC.cached(cache, 'pulltaut', (SC.arr_key(B['P'][gid], pts), sorted(TAUT.items()), SC.src_key(open(__file__).read().split('def _resample_len')[0])),
                             lambda: taut(B, gid, pts, sdf, HR, skin), keep=2)
    if TIED_LIFT is not None:
        Xs = TIED_LIFT(Xs, B['P'][gid], sdf, HR)
        taut_len = np.linalg.norm(np.diff(Xs, axis=1), axis=2).sum(1)
    # 3. the rods
    Lh = (HAIR_MM[0] + (HAIR_MM[1] - HAIR_MM[0]) * SC.unit_hash(keys, 53)) * MM
    ids = np.r_[gid, kept]; S = len(ids)
    n = np.maximum((Lh[ids] / sg).astype(int) + 1, 6); N = int(n.max())
    X0 = np.zeros((S, N, 3)); knode = np.ones(S, int); hpt = np.zeros((S, 3))
    # the direction each root leaves along: the field's exit angle, toward where the hair is drawn
    from scipy.spatial import cKDTree
    F = B['F']
    _, site = cKDTree(F['P']).query(B['P'][ids])
    Nn = F['N'][site]
    import inspect
    paths_k = SC.cached(cache, 'grownpaths', (SC.arr_key(B['P']), sorted(PL.PART.items()), sorted(PL.NAT_LIFT.items()), sorted(PL.KEPT_LIFT.items()),
                                              PL.NAT_FACE_TH, PL.NAT_LAT, PL.NAT_END_Z, PL.SECTION_DEPTH_MM, PL.SECTION_TH, PL.SECTION_TH_MIN,
                                              SC.src_key(inspect.getsource(PL.grown_paths) + inspect.getsource(PL.head_radius) + inspect.getsource(PL.sections))),
                        lambda: PL.grown_paths(B, head)[0], keep=2)   # (the kept locks' start: laid off the part, lifted, falling; 20 s a run)
    lead = np.zeros((S, 3))
    lead[:len(gid)] = Xs[:, 2] - Xs[:, 0]
    lead[len(gid):] = paths_k[kept][:, 3] - paths_k[kept][:, 0]
    ex = np.r_[F['exit_deg'][site][:len(gid)], np.full(len(kept), COMB_EXIT_DEG)]
    T1 = RS._exit(B['P'][ids], Nn, lead.copy(), ex)
    too_short = 0
    for q in range(len(gid)):
        k = int(np.ceil(taut_len[q] * (1 + SLACK) / sg))
        if k > n[q] - 3:
            too_short += 1; k = n[q] - 3
        X0[q, :k + 1] = _even(Xs[q], k + 1)
        j = np.arange(1, N - k)
        X0[q, k + 1:] = pts[q] + np.c_[np.zeros(len(j)), 0.15 * j * sg, -j * sg] / np.hypot(1, 0.15)
        if TIE is not None:                                         # (the tail comes from the other ponytail: a stub)
            X0[q, k + 1:] = pts[q] + np.outer(j, PF.unit(np.asarray((TIE if TIES is None else TIES[lab_g[q]])['t'], float))) * sg
            n[q] = min(n[q], k + 1 + TIE_STUB)
        knode[q] = k; hpt[q] = pts[q]
    # the kept locks are cut where the front locks of the wavy hair are (front_locks.py: ends below the chin, END_Z, each
    # hair its own share of STAGGER_HH higher, more short ones than long so a piece tapers to wisps): without it every
    # hair ran to the shoulder (John: "Why did you add hair to the ends of the sides")
    import front_locks as FL
    zend = FL.END_Z + FL.STAGGER_HH * SC.unit_hash(SC.point_keys(B['P'][kept]), 5) ** 0.5
    for q, i in enumerate(kept):
        p = paths_k[i]
        below = np.where(p[:, 2] <= zend[q])[0]
        p = p[:(below[0] + 1 if len(below) else len(p))]
        s_len = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        m_ = min(N, int(s_len / sg) + 1)
        n[len(gid) + q] = max(6, m_)                                    # (the cut length: left at the hair's full length the locks hung to the collarbone)
        X0[len(gid) + q, :m_] = _resample_len(p, sg, m_)
        j = np.arange(1, N - m_ + 1)                                    # (the hair's own length: straight on down past the start's end)
        X0[len(gid) + q, m_:] = X0[len(gid) + q, m_ - 1] + np.c_[np.zeros(len(j)), np.zeros(len(j)), -j * sg]
    X0[:, 0] = B['P'][ids]
    X0[:, 1] = X0[:, 0] + T1 * sg
    # the kept lock's root turned into its sweep over ROOT_TURN_MM, not in one step: with only the first segment along
    # the exit and the sweep's own path from the second node on, the lock stood out of the hairline and turned 70 deg
    # out to the side within 5 mm, held there by the set (John, 2026-12-02: "Fix that awkward bend", a hook above the
    # temple in the three-quarter view; measured on the asset: 2.5 deg/mm at the root, 5.3 at 15 mm)
    K = int(round(ROOT_TURN_MM / SEG_MM))
    for q in range(len(kept)):
        r = len(gid) + q; m_ = int(n[r])
        if m_ <= K + 2:
            continue
        p0, p1 = X0[r, 0], X0[r, K]
        L_ = np.linalg.norm(p1 - p0)
        m0 = T1[r] * L_ * ROOT_TURN_T[0]
        m1 = PF.unit(X0[r, K + 1] - X0[r, K - 1]) * L_ * ROOT_TURN_T[1]
        h = np.linspace(0, 1, 40)[:, None]
        hp = (2 * h ** 3 - 3 * h ** 2 + 1) * p0 + (h ** 3 - 2 * h ** 2 + h) * m0 + (-2 * h ** 3 + 3 * h ** 2) * p1 + (h ** 3 - h ** 2) * m1
        X0[r, :m_] = _resample_len(np.r_[hp, X0[r, K + 1:m_]], sg, m_)
    # and its corner where the walk over the skin ends and the plumb fall begins (part_lift.grown_paths joins the two
    # with no turn) rounded: the lock turned 100 deg in 10 mm there, 40 mm from its root, inside the set, a break above
    # the temple (John, 2026-12-02: "Follow the roots more smoothly like the left"; the tied hair beside it turns 33)
    from scipy.ndimage import gaussian_filter1d
    for q in range(len(kept)):
        r = len(gid) + q; m_ = int(n[r])
        if m_ < 8:
            continue
        c0 = X0[r, :m_].copy()
        sm_ = gaussian_filter1d(c0, LOCK_ROUND_MM / SEG_MM, axis=0, mode='nearest')
        w_ = PF.sm(0.0, LOCK_ROUND_FROM_MM, np.arange(m_) * SEG_MM)[:, None]
        c1 = c0 * (1 - w_) + sm_ * w_
        tail = c1[-1] + np.outer(np.arange(1, m_ + 1), [0.0, 0.0, -sg])        # (the length the rounding took, back at the end)
        X0[r, :m_] = _resample_len(np.r_[c1, tail], sg, m_)
    # her left's lock lifted further off the scalp (John, 2026-12-02: "Left needs more lift like the right"). Both sides
    # stood the same height off the scalp (to 0.5 mm, and the same with the hair mirrored), but the key light is on her
    # right: her left's arch is in its shade and read flat. LIFT_LEFT_MM more along the root's normal over the arch.
    if LIFT_LEFT_MM:
        for q, i in enumerate(kept):
            if B['P'][i, 0] <= SF.AXIS[0]:
                continue
            r = len(gid) + q; m_ = int(n[r]); a_ = np.arange(m_) * SEG_MM
            prof = PF.sm(0.0, LIFT_LEFT_AT_MM[0], a_) * (1 - PF.sm(LIFT_LEFT_AT_MM[1], LIFT_LEFT_AT_MM[2], a_))
            X0[r, :m_] = X0[r, :m_] + Nn[len(gid) + q][None] * (LIFT_LEFT_MM * MM * prof)[:, None]
            X0[r, :m_] = _resample_len(np.r_[X0[r, :m_], X0[r, m_ - 1] + np.outer(np.arange(1, m_ + 1), [0.0, 0.0, -sg])], sg, m_)
    hpt[len(gid):] = X0[len(gid):, 1]
    # each guide carries the hair of the tied roots nearest it
    _, near = cKDTree(B['P'][gid]).query(B['P'][tied])
    if TIES is not None:                                                # (of its own tie)
        for k in range(len(TIES)):
            mg, mt = np.where(lab_g == k)[0], np.where(lab_all == k)[0]
            near[mt] = mg[cKDTree(B['P'][gid[mg]]).query(B['P'][tied[mt]])[1]]
    hairs = np.r_[np.bincount(near, B['hairs'][tied], len(gid)), B['hairs'][kept]]
    # the kept locks' root set
    arc = np.arange(N)[None] * sg * np.ones((S, 1))
    wset = (1 - PF.sm(SET_MM[0] * MM, SET_MM[1] * MM, arc)) * (np.arange(S) >= len(gid))[:, None]
    if TIED_LIFT is not None:                                           # (the tied hair's root set, let go before the tie)
        to_tie = np.maximum(knode[:, None] - np.arange(N)[None], 0) * sg
        wt_ = (1 - PF.sm(TIED_SET_MM[0] * MM, TIED_SET_MM[1] * MM, arc)) * PF.sm(10 * MM, 40 * MM, to_tie)
        wset = np.where((np.arange(S) < len(gid))[:, None], wt_, wset)
    d0 = HR._sample(sdf, X0.reshape(-1, 3))[0].reshape(S, N)
    R = dict(ROD, passes=passes or ROD['passes'])
    # the rest shape: straight for tied hair; the kept locks' own sweep (the heat set: Takahashi and Batty's rest shape)
    rest = np.zeros_like(X0); rest[..., 2] = -np.arange(N)[None] * sg
    rest[len(gid):] = X0[len(gid):]
    if TIED_LIFT is not None:
        rest[:len(gid)] = X0[:len(gid)]
    rest[len(gid):] = X0[len(gid):, :1] + (X0[len(gid):] - X0[len(gid):, :1]) * 1.0
    wr = wset[..., None]
    line = X0[:, :1] + (X0[:, 1:2] - X0[:, :1]) * np.arange(N)[None, :, None]
    rest = rest * wr + line * (1 - wr)                                  # (past the set the hair's rest is straight)
    away = np.abs(np.arange(N)[None] - knode[:, None]) * SEG_MM
    fill_w = np.where((np.arange(S) < len(gid))[:, None], PF.sm(TIE_FUNNEL_MM[0], TIE_FUNNEL_MM[1], away), 1.0)
    key = (SC.arr_key(X0, n, hairs, knode, hpt, rest, fill_w), sorted(R.items()), HV.PACKING, SET_MM, SET_W, SC.src_key(open(HR.__file__).read()))
    Xg, rep = SC.cached(cache, 'pullrods', key, lambda: HR.solve(
        X0, n, sdf, sg, hairs=hairs, rest=rest, passes=R['passes'], gravity=R['gravity'], bend=R['bend'], bend_tip=R['bend_tip'],
        clear=R['clear_mm'] * MM, friction=R['friction'], fill_rest=HV.PACKING, fill_voxel=R['fill_voxel_mm'] * MM, fill_push=R['fill_push'], mm=MM,
        hold=(knode, hpt, 10 ** 9, True), fill_w=fill_w, styled=(X0, wset * SET_W), floor=(np.maximum(d0, 0) * wset, 1.0), log=log), keep=2)
    # every segment at its exact length, from the root down (the solve restores lengths by tension passes and leaves
    # the tail's first few segments past the tie a little long, where the fill opens the bundle); how far that moved
    # a held node off its place in the tie is gauged (tie_miss_mm)
    rep = dict(rep); rep['stretch_worst_in_solve'] = rep.pop('stretch_worst')
    Xg = HR._lengths(Xg.copy(), n, sg, newton=0, final=True)
    G_ = len(gid)
    rep['tie_miss_mm_p50_p95'] = [round(float(v / MM), 1) for v in np.percentile(np.linalg.norm(Xg[np.arange(G_), knode[:G_]] - hpt[:G_], axis=1), [50, 95])]
    # the kept locks waved (stage B), then anything left under the skin put back out and the lengths made exact again
    G_ = len(gid)
    Xw, wrep = wave_locks(B, Xg[G_:], n[G_:], hairs[G_:], kept, sdf, sg, wset[G_:], np.maximum(d0, 0)[G_:], cache)
    Xg[G_:] = Xw
    rep.update({'locks_' + k_: v for k_, v in wrep.items() if k_ in ('passes', 'moved_mm', 'stretch_worst', 'bend_radius_mm_p1')})
    live = np.arange(N)[None] < n[:, None]
    for _ in range(4):
        dd, g = HR._sample(sdf, Xg.reshape(-1, 3))
        g = (g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)).reshape(S, N, 3)
        push = g * (np.maximum(0.5 * MM - dd.reshape(S, N), 0) * live)[..., None]
        push[:, :2] = 0
        Xg = HR._lengths(Xg + push, n, sg, newton=0, final=True)
    dr = HR._sample(sdf, Xg.reshape(-1, 3))[0].reshape(S, N)
    rep['inside_past_root'] = int(((dr < 0) & live)[:, 2:].sum())
    rep.update(tied_roots=int(len(tied)), tied_guides=int(len(gid)), kept_roots=int(len(kept)), seg_mm=SEG_MM,
               tie_radius_mm=round(float(radius / MM), 1), too_short=int(too_short),
               taut_mm_p5_p50_p95=[round(float(v / MM), 0) for v in np.percentile(taut_len, [5, 50, 95])],
               tail_mm_p5_p50_p95=[round(float(v), 0) for v in np.percentile((n[:len(gid)] - 1 - knode[:len(gid)]) * SEG_MM, [5, 50, 95])],
               kept_off_skin_mm_at_5_10_20_40=[round(float(np.median(dr[len(gid):, int(round(v / SEG_MM))] / MM)), 1) for v in (5, 10, 20, 40)],
               tied_off_skin_mm_at_5_10_20_40=[round(float(np.median(dr[:len(gid), int(round(v / SEG_MM))] / MM)), 1) for v in (5, 10, 20, 40)])
    return dict(tied=tied, gid=gid, kept=kept, Xg=Xg, n=n, knode=knode, hairs=hairs, report=rep, sdf=sdf, HR=HR,
                tie=dict(c=C, r=radius), lab=lab_all, lab_g=lab_g, pts=pts_all)


LOCK_IN = 1.0           # the share of a lock's gap off the cheek kept: 1, not drawn in (0.45 lay on the face, "too close"; John then:
#   "Just go back to the old locks")
LOCK_CLEAR_MM = 3.0     # (it still lies this far off the skin at least)


def wave_locks(B, X, n, hairs, kept, sdf, sg, wset, d0, cache):
    """Stage B: the kept locks curled. As the free locks of the wavy hair (root_solve.hang_free: "gathered and styled
    from the settled hang"): each side's hairs are drawn to their piece's middle line and wound in the iron's loose
    coil from below the sweep (root_solve._style with FREE_CURL: a 25 mm iron's curl brushed out and dropped, one and a
    half turns down the cheek, turning toward the face; "curled away from the face" on a 1 inch iron, Sexy Hair
    Education Workbook, Upstyling, 2025; a 1.5 inch iron, HJI's bridal ponytail), that shape is the rods' rest shape
    and a light set along their length (WAVE_HOLD), and they are hung again to rest. The comb-over's root set stays."""
    import hair_volume as HV
    import root_solve as RS
    import stage_cache as SC
    HR = RS.HR
    P = B['P'][kept]
    keys = SC.point_keys(P)
    # two pieces a side, the larger at the front (front_locks.PIECES, John 2026-12-01: "should be two, one larger than the
    # other"): the front piece takes the first PIECE_SHARE of the side's hair from the part, the thinner one the rest;
    # each is wound round the iron as one coil, with a turn of its own
    th_ = np.abs(SF.theta(P)); side = (P[:, 0] >= SF.AXIS[0]).astype(int)
    gr = np.zeros(len(P), int)
    for sd in (0, 1):
        m_ = side == sd
        if PIECES > 1 and m_.any():                                     # (equal hair per piece, ordered along the hairline)
            o = np.argsort(th_[m_]); c = np.cumsum(hairs[m_][o]); c = c / c[-1]
            k_ = np.minimum((c * PIECES).astype(int), PIECES - 1)
            gg = np.empty(m_.sum(), int); gg[o] = k_
            gr[m_] = sd * PIECES + gg
            continue
        cut = np.percentile(th_[m_], 100 * PIECE_SHARE) if m_.any() else 0
        gr[m_] = sd * 2 + (th_[m_] > cut)
    u, ur = SC.unit_hash(keys, 91), SC.unit_hash(keys, 97)
    gph = 2 * np.pi * SC.unit_hash(gr, 14)
    Y = RS._style(X, n, gr, sg, u, ur, gph)
    Y = X * wset[..., None] + Y * (1 - wset[..., None])                 # (the sweep off the part is the comb-over's, not the iron's)
    Y[:, :2] = X[:, :2]
    # the locks drawn in to the face (John, 2026-12-02: "pull the locks in more as well"): below the comb-over's set,
    # each node's gap off the skin, across (not up or down), closed to LOCK_IN of what it was
    d_, g_ = HR._sample(sdf, Y.reshape(-1, 3))
    g_ = g_.reshape(Y.shape); g_[..., 2] = 0
    g_ /= np.maximum(np.linalg.norm(g_, axis=-1, keepdims=True), 1e-9)
    gap = np.maximum(d_.reshape(Y.shape[:2]) - LOCK_CLEAR_MM * MM, 0) * (1 - wset)
    Y = Y - g_ * (gap * (1 - LOCK_IN))[..., None]
    Y = HR._lengths(Y, n, sg, newton=0, final=True)
    w = np.maximum(wset * SET_W, WAVE_HOLD)
    key = (SC.arr_key(Y, n, hairs, w), sorted(RS.FREE_CURL.items()), sorted(RS.STYLE.items()), ROD['gravity'], WAVE_PASSES,
           SC.src_key(open(HR.__file__).read()))
    return SC.cached(cache, 'pulllocks', key, lambda: HR.solve(
        Y, n, sdf, sg, hairs=hairs, rest=Y, passes=WAVE_PASSES, gravity=ROD['gravity'], bend=ROD['bend'], bend_tip=ROD['bend_tip'],
        clear=ROD['clear_mm'] * MM, friction=ROD['friction'], fill_rest=HV.PACKING, fill_voxel=ROD['fill_voxel_mm'] * MM,
        fill_push=ROD['fill_push'], mm=MM, styled=(Y, w), floor=(d0 * wset, 1.0), log=log), keep=2)


# The stack (John, 2026-12-02: "Fix the flatness that wasn't there before"). The guides lie at the solver's clearance
# and every hair is blended from them, so all the pulled hair lay in one sheet on the skin and the back of the head read
# as painted on: the old ponytail's --volume stage laid the hair in layers (hair_volume.py). Hair combed to a tie is a
# stack: at any place on the head its thickness is the volume of the hair passing over it over its packing
# (hair_volume.PACKING: loose hair, 0.12), and a hair lies the higher in it the further it has come from its root
# (hair rooted upstream lies over hair rooted under it). Each hair is raised off the skin by its share of that
# thickness, eased in from its root and out into the tie over STACK_TIE_MM before its held node (the elastic packs it).
STACK_R_MM = 6.0        # the column the thickness is measured over (DRAFT: a few hairs' spacing at the guides)
STACK_MAX_MM = 14.0     # DRAFT: a cap on the thickness
STACK_TIE_MM = (8.0, 30.0)
STACK_SOFT = 1.5        # voxels: the thickness and the longest way measured over a soft neighbourhood
STACK_SIDES = 0.15       # DRAFT: the share of the stack kept on the sides and the nape (pulled tight)
STACK_CROWN_NZ = (0.3, 0.75)   # the skin's upward share where the crown's full stack begins and is whole
BACKCOMB_MM = 0.0       # DRAFT, by eye from John's photo: the teased cushion's height at the crown
BACKCOMB_ROOT_MM = 20.0
BACKCOMB_NZ = (0.25, 0.7)    # where the skin faces up (normal's z) ...
BACKCOMB_NY = (-0.35, 0.25)  # ... and back (normal's y, back positive): the crown behind the head's top
STACK_ALONG = 7         # nodes: the lift eased along each hair
STACK_PACKING = None    # the stack's packing; None: hair_volume.PACKING (a caller with a loose style sets its own)


def stack_lift(H, hairs, HR, sdf):
    """H [hairs, nodes, 3] from the root to the tie. Returns the raised paths and a report."""
    import hair_volume as HV
    S_, N_ = H.shape[:2]
    seg = np.linalg.norm(np.diff(H, axis=1), axis=2)
    arc = np.c_[np.zeros(S_), np.cumsum(seg, 1)]
    to_tie = arc[:, -1:] - arc
    vol = (hairs[:, None] * np.c_[seg, seg[:, -1:]] / MM * HR.HAIR_AREA_MM2).ravel()     # mm3 per node
    X = H.reshape(-1, 3)
    # (on a voxel grid: a ball round every node held millions of neighbour lists and ran out of memory)
    from scipy import ndimage
    vx = STACK_R_MM / 2 * MM
    lo = X.min(0) - 3 * vx
    ijk = np.floor((X - lo) / vx).astype(int)
    shp = tuple(ijk.max(0) + 4)
    flat = np.ravel_multi_index(ijk.T, shp)
    V = np.bincount(flat, vol, int(np.prod(shp))).reshape(shp)
    A = np.zeros(int(np.prod(shp))); np.maximum.at(A, flat, arc.ravel()); A = A.reshape(shp)
    side = 3                                                                   # (a cube of three voxels: STACK_R_MM * 1.5 a side)
    Vs = ndimage.gaussian_filter(V, STACK_SOFT, mode='constant') * (side ** 3)   # (soft: a box's edges showed as a crease)
    thick = Vs.ravel()[flat] / (side * vx / MM) ** 2 / (STACK_PACKING or HV.PACKING)   # mm
    thick = np.minimum(thick, STACK_MAX_MM)
    a_ = arc.ravel()
    amax = ndimage.gaussian_filter(ndimage.maximum_filter(A, side + 2, mode='constant'), STACK_SOFT, mode='constant').ravel()[flat]
    frac = a_ / np.maximum(amax, 1e-9)
    ease = (PF.sm(0.0, 10.0, a_ / MM) * PF.sm(STACK_TIE_MM[0], STACK_TIE_MM[1], to_tie.ravel() / MM))
    h = (thick * np.minimum(frac, 1.0) * ease * MM).reshape(S_, N_)
    k_ = np.ones(STACK_ALONG) / STACK_ALONG                                   # (and eased along each hair: no hair steps
    h = np.array([np.convolve(np.pad(r, STACK_ALONG // 2, mode='edge'), k_, 'valid') for r in h]).ravel()   #  up or down)
    _, g = HR._sample(sdf, X)
    g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    # the hand pulls the sides tight: above the ears and at the nape the hair lies flat on the head, and only the crown
    # (where the skin faces up) keeps its stack (John, 2026-12-02, photo: "Tighter pull all above ears")
    tight = STACK_SIDES + (1 - STACK_SIDES) * PF.sm(STACK_CROWN_NZ[0], STACK_CROWN_NZ[1], g[:, 2])
    tight = np.array([np.convolve(np.pad(r, STACK_ALONG // 2, mode='edge'), np.ones(STACK_ALONG) / STACK_ALONG, 'valid') for r in tight.reshape(S_, N_)]).ravel()
    h = h * tight
    # the backcombed crown (the stylists' step before the top section is smoothed over and tied: "backcomb the crown",
    # Natalie Anne, Bangstyle, HJI; "backbrush for height", Biolage): a teased cushion under the top hair where the skin
    # faces up and back, behind the head's top and ahead of the tie. No guide gives its depth: BACKCOMB_MM from John's
    # photo (2026-12-02), by eye. Every hair passing over it lies on it; it eases in over the first BACKCOMB_ROOT_MM of a
    # hair (the teased roots stand under the smoothed lengths) and out into the band as the stack does
    crown = PF.sm(BACKCOMB_NZ[0], BACKCOMB_NZ[1], g[:, 2]) * PF.sm(BACKCOMB_NY[0], BACKCOMB_NY[1], g[:, 1]) * (1 - PF.sm(0.45, 0.8, np.abs(g[:, 0])))
    cush = BACKCOMB_MM * crown * PF.sm(0.0, BACKCOMB_ROOT_MM, a_ / MM) * PF.sm(STACK_TIE_MM[0], STACK_TIE_MM[1], to_tie.ravel() / MM)
    cush = np.array([np.convolve(np.pad(r, STACK_ALONG // 2, mode='edge'), np.ones(STACK_ALONG) / STACK_ALONG, 'valid') for r in cush.reshape(S_, N_)]).ravel()
    h = h + cush * MM
    Y = (X + g * h[:, None]).reshape(H.shape)
    ok = ease.reshape(S_, N_) > 0.5
    rep = dict(thick_mm_p50_p95=[round(float(v), 1) for v in np.percentile(thick.reshape(S_, N_)[ok], [50, 95])],
               lift_mm_p50_p95=[round(float(v / MM), 1) for v in np.percentile(h.reshape(S_, N_)[ok], [50, 95])],
               crown_cushion_mm_max=round(float(cush.max()), 1))
    print('stack', rep, file=sys.stderr)
    return Y, rep


def children(B, R, nodes_head=44, nodes_tail=36):
    """Step 4: every root's hair from the guides. Returns paths [roots, nodes_head + nodes_tail - 1, 3]."""
    from scipy.spatial import cKDTree
    import ponytail_render as PR
    tied, gid, kept, Xg, n, knode = R['tied'], R['gid'], R['kept'], R['Xg'], R['n'], R['knode']
    m = len(B['P']); G = len(gid)
    Hh = np.array([_even(Xg[q, :knode[q] + 1], nodes_head) for q in range(G)])
    Tt = np.array([_even(Xg[q, knode[q]:n[q]], nodes_tail) for q in range(G)])
    d, j = cKDTree(B['P'][gid]).query(B['P'][tied], k=3)
    if TIES is not None:                                               # (a hair is blended from guides of its own tie)
        for k in range(len(TIES)):
            mg, mt = np.where(R['lab_g'] == k)[0], np.where(R['lab'] == k)[0]
            d_, j_ = cKDTree(B['P'][gid[mg]]).query(B['P'][tied[mt]], k=3)
            d[mt] = d_; j[mt] = mg[j_]
    w = 1.0 / np.maximum(d, 0.2 * MM) ** 2
    w[d[:, 0] < 1e-9, 1:] = 0                                          # (a guide is itself)
    w /= w.sum(1, keepdims=True)
    head_ = (Hh[j] * w[..., None, None]).sum(1)
    tail_ = (Tt[j] * w[..., None, None]).sum(1)
    off = B['P'][tied] - head_[:, 0]
    fade = 1 - PF.sm(0.0, 0.25, np.linspace(0, 1, nodes_head))
    head_ = head_ + off[:, None] * fade[None, :, None]
    HR, sdf = R['HR'], R['sdf']
    head_, R['stack'] = stack_lift(head_, B['hairs'][tied], HR, sdf)
    P = np.concatenate([head_, tail_[:, 1:]], 1)
    # (a blend of guides can cut a corner of the skin: back out to the clearance)
    for _ in range(3):
        dd, g = HR._sample(sdf, P.reshape(-1, 3))
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        push = (g * np.maximum(0.5 * MM - dd, 0)[:, None]).reshape(P.shape)
        push[:, 0] = 0
        P = P + push
    R['head_paths'] = P[:, :nodes_head].copy()                         # (each tied root's hair as far as its tie)
    out = np.zeros((m, PR.NODES, 3))
    for q, i in enumerate(tied):
        out[i] = PR.resample(P[q])
    # the kept locks cut once hung, as a stylist cuts them: ends below the chin, each its own share of the stagger higher
    # (front_locks.END_Z, STAGGER_HH, more short than long). Cut before the hang, the sweep over the head ran long and the
    # hair hung on past the collarbone
    import front_locks as FL
    import stage_cache as SC
    zend = FL.END_Z + FL.STAGGER_HH * SC.unit_hash(SC.point_keys(B['P'][kept]), 5) ** 0.5
    for q, i in enumerate(kept):
        c = Xg[G + q, :n[G + q]]
        below = np.where((c[:, 2] <= zend[q]) & (np.arange(len(c)) > 8))[0]
        out[i] = PR.resample(c[:below[0] + 1] if len(below) else c)
    return out


def render(B, paths, out, head, size=750, name='pull-solve'):
    from PIL import Image
    import render as RD
    RD.HEAD_CLOUD = SF.load_head(head)
    RD.SCALP_F = B['F']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    H = np.maximum(B['hairs'], 1e-3)
    orig = PL.with_depth(RD, B['surf'])
    rows = []
    for box, azs in (((-0.75, 0.75, -0.55, 1.2), (0, 45, 90, 180)), ((-0.5, 0.5, 0.35, 1.15), (0, 30, 90, 150))):
        row = []
        for az in azs:
            cv = RD.Canvas(size, az, box)
            PL.DEPTH['px'] = cv.px
            bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
            row.append((RD.to_srgb(RD.render_hair(cv, paths, 'full', bg, zb, H)) * 255).astype(np.uint8))
        rows.append(np.concatenate(row, 1))
    RD.shade = orig
    w = min(r.shape[1] for r in rows)
    Image.fromarray(np.concatenate([r[:, :w] for r in rows], 0)).save(os.path.join(out, name + '.png'))


def main():
    a = sys.argv[1:]
    head, out = a[0], a[1]
    os.makedirs(out, exist_ok=True)
    PF.HEAD = head
    PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'cache')
    cache = a[a.index('--cache') + 1] if '--cache' in a else None
    import front_locks as FL
    FL.install()
    PL.install()
    B = PF.build(head)
    R = rods(B, head, cache, n_guides=int(a[a.index('--guides') + 1]) if '--guides' in a else None,
             passes=int(a[a.index('--passes') + 1]) if '--passes' in a else None)
    json.dump(R['report'], open(os.path.join(out, 'pull-solve.json'), 'w'), indent=1)
    print(json.dumps(R['report']))
    if '--no-render' not in a:
        render(B, children(B, R), out, head)


if __name__ == '__main__':
    main()
