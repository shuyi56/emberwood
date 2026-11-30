"""The bangs combed and then cut, as a stylist finishes a curtain fringe (John, 2026-11-30: "properly comb and trim
bangs now"). Runs after the noise, on the fringe's fibres only, and replaces hair_trim's fringe cut (which ran before
the noise and the root solve, so the noise and the solved roots moved the cut ends again).

What the craft does, and where each step comes from:
  1. Comb. The section is combed forward from the crown and every kink smoothed out (Sam Villa, "Twist Cut Fringe
     Technique": "Comb the hair from the top of the crown, forward", "Be sure to smooth out all kinks"). Here: each
     bang fibre's heading along its length is blended toward the mean heading of the fibres rooted round it
     (COMB_MM), by COMB, and rebuilt from its root at its own segment lengths, so neighbours run together and the
     noise's strays and crossings are taken in. The tip's flick is combed out: over the last TIP_SHARE of a fibre the
     heading is held to the heading just before it (MEASURED before this stage: tips turned 20 deg median, 35 deg p90,
     over their last 15 mm; the wavy hair's tufts at the brow were the same fault, ends bent 75 deg out, PR #99).
  2. Length. A cut needs hair longer than the line: "cut longer first" (behindthechair, "How To Cut & Style Long
     Curtain Bangs"). Fibres that end above their cut line are grown on along their own heading, eased down the face
     by gravity and kept off the skin, by up to GROW_MM. MEASURED before this stage: half the fringe ended above the
     line (tips p90 20 mm over it), so the edge between the middle and the temples ran shorter than the middle, an
     upside-down umbrella.
  3. Cut. An umbrella: "the middle is the shortest, and either end is longer" (Sam Villa), the sides slide cut
     downward, which "will give needed length to the sides" (Kenra, "Fringe 101", curtain fringe). The line is
     hair_trim.line (John's lengths: 9 mm over the pupil in the middle, 10 mm under it at the sides). The ends are
     point cut, the scissors "at a 45 degree angle" chipping into the ends "versus a blunt line" (Sam Villa; Kenra:
     point cutting "will allow for even more softness"): each fibre ends a random depth up to POINT_MM above the
     line (DRAFT: no source gives a depth), deeper toward the sides where the slide cut thins the edge.
"""
import numpy as np
import scalp_field as SF
import hair_trim as HT

MM = SF.MM
COMB = 0.65             # DRAFT: how far a fibre's heading is drawn to its neighbours' mean (1: one sheet)
COMB_MM = 6.0           # DRAFT: the neighbours: fibres rooted within this (a comb's tooth spacing is 1 to 3 mm; a few teeth)
COMB_K = 16
TIP_SHARE = 0.2         # the last share of a fibre whose flick is combed out
GROW_MM = 45.0          # the most a fibre is grown on to reach its cut line
CLEAR_MM = 1.5          # grown hair stays this far off the skin
POINT_MM = (4.0, 9.0)   # DRAFT: point-cut depth in the middle and at the sides
# The sweep (John, 2026-11-30, lines drawn on the render: "it should trace a curve, follow those lines"): the centre
# piece leaves the split swept across the forehead toward +x and rolls down toward the temple, as a fringe dried over a
# round brush; the short side from the split curves down toward -x the same way. A heading's turn away from straight
# down the skin, at the root and at the tip, by side of the split. DRAFT angles, read off John's strokes.
SPLIT_X = -35.0 * MM      # bangs_flow's 'curtain-swept' split_mm
SWEEP_DEG = {+1: (45.0, 5.0), -1: (20.0, 0.0)}
SPLIT_EASE_MM = 25.0      # DRAFT
SWEEP_W = 0.6             # DRAFT: how far a heading is drawn to the sweep (the rest to its neighbours)
SWEEP_OUT_X = (0.30, 0.42)  # the sweep fades out over the temples, where the corners already run to the ear
# The edge: an arch, shortest in the middle and curving down to the sides with no level stretch (John: "should not
# end on flat line"). Middle BROW_MM above the pupil (hair_trim's); the sides ARCH_SIDE_MM below it at ARCH_SIDE_X,
# the photo's 21 mm (refmeasure side_end; John chose it over 10 mm on 2026-11-30). ARCH_POW below 2 keeps it curving
# near the middle too (1.4, centred on the split, hid the far eye: rejected).
ARCH_SIDE_MM = 21.0
ARCH_SIDE_X = 0.36
ARCH_POW = 1.8


def edge(x):
    """The cut line's height over x: an arch from the middle."""
    x = np.asarray(x, float)
    d = np.clip(np.abs(x) / ARCH_SIDE_X, 0, 1)
    return SF.PUPIL[1] + (HT.BROW_MM - (HT.BROW_MM + ARCH_SIDE_MM) * d ** ARCH_POW) * MM


def _frame(q):
    """Down the skin and across it (+x) at points q, both tangent to the skin."""
    N = q - SF.CENTRE; N /= np.linalg.norm(N, axis=-1, keepdims=True)
    f = np.array([0, -1.0, -1.0]) / np.sqrt(2)
    g = f - (N @ f)[..., None] * N; g /= np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-12)
    x = np.array([1.0, 0, 0])
    a = x - (N @ x)[..., None] * N; a = a - (a * g).sum(-1, keepdims=True) * g
    a /= np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    return g, a


def _arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def comb(paths, sel, surf, seed=13, long=False):
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    Q = np.array(paths, float)
    idx = np.where(sel)[0]
    K = 48
    R = np.zeros((len(idx), K, 3)); T = np.zeros_like(R); L = np.zeros(len(idx))
    for k, i in enumerate(idx):
        p = Q[i][~np.isnan(Q[i][:, 0])]
        s = _arc(p); L[k] = s[-1]
        u = np.linspace(0, s[-1], K)
        R[k] = np.c_[[np.interp(u, s, p[:, c]) for c in range(3)]].T
        t = np.gradient(R[k], axis=0); T[k] = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    # 1. comb: headings toward the neighbours' mean, the flick combed out
    d, nn = cKDTree(R[:, 0]).query(R[:, 0], k=min(COMB_K, len(idx)))
    w = (d < COMB_MM * MM).astype(float)
    Tm = (T[nn] * w[..., None, None]).sum(1) / np.maximum(w.sum(1), 1)[:, None, None]
    Tc = (1 - COMB) * T + COMB * Tm
    # the sweep: each heading drawn toward a turn across the skin that eases from the root's angle to the tip's
    x0 = R[:, 0, 0]
    sg = np.where(x0 >= SPLIT_X, 1.0, -1.0)
    a0 = np.where(sg > 0, SWEEP_DEG[1][0], SWEEP_DEG[-1][0]); a1 = np.where(sg > 0, SWEEP_DEG[1][1], SWEEP_DEG[-1][1])
    # both sides ease in from 0 at the split over SPLIT_EASE_MM, so they do not open a bare V there (they did: rejected)
    o = SF.sm(0.0, SPLIT_EASE_MM * MM, np.abs(x0 - SPLIT_X)); a0 = a0 * o; a1 = a1 * o
    sv = np.linspace(0, 1, K)[None]
    ang = np.radians(a0[:, None] + (a1 - a0)[:, None] * sv)
    g, ac = _frame(R)
    Ts = np.cos(ang)[..., None] * g + (sg[:, None] * np.sin(ang))[..., None] * ac
    ws = SWEEP_W * (1 - SF.sm(SWEEP_OUT_X[0], SWEEP_OUT_X[1], np.abs(x0)))[:, None] * SF.sm(0.0, 0.12, sv)
    ws = ws * SF.sm(-6 * MM, 0.0, -(R[:, :, 1] - SF.CENTRE[1]) - 0.0)   # (only over the face side of the head)
    Tc = Tc / np.maximum(np.linalg.norm(Tc, axis=2, keepdims=True), 1e-12)
    Tc = (1 - ws[..., None]) * Tc + ws[..., None] * Ts
    kt = int(round(K * (1 - TIP_SHARE)))
    ramp = np.clip((np.arange(K) - kt) / max(K - 1 - kt, 1), 0, 1)[None, :, None]
    Tc = Tc * (1 - ramp) + Tc[:, kt:kt + 1] * ramp
    Tc /= np.maximum(np.linalg.norm(Tc, axis=2, keepdims=True), 1e-12)
    Tc[:, :3] = T[:, :3]                                                # (the solved root is kept)
    step = (L / (K - 1))[:, None, None]
    C = R[:, :1] + np.concatenate([np.zeros((len(idx), 1, 3)), np.cumsum(Tc[:, :-1] * step, 1)], 1)
    # laid back at each node's own height off the skin (the stack is kept; the sweep runs across the skin, not off it)
    U0 = R - SF.CENTRE; r0 = np.linalg.norm(U0, axis=2); h0 = r0 - surf.radius((U0 / r0[..., None]).reshape(-1, 3)).reshape(r0.shape)
    U1 = C - SF.CENTRE; r1 = np.linalg.norm(U1, axis=2); U1 /= r1[..., None]
    rs = surf.radius(U1.reshape(-1, 3)).reshape(r1.shape)
    C = SF.CENTRE + U1 * np.maximum(rs + np.maximum(h0, CLEAR_MM * MM), np.where(h0 > 15 * MM, r1, 0))[..., None]
    moved = np.linalg.norm(C - R, axis=2) / MM
    if long:
        return _lengthen(Q, idx, C, moved, surf, rng)
    # 2. grow on to the line, 3. cut with a point cut
    zp = SF.PUPIL[1]
    grown, cut, ends = [], [], []
    for k, i in enumerate(idx):
        c = C[k]
        zl = edge(c[:, 0])
        side = SF.sm(HT.CENTRE_HH, HT.SIDE_HH, abs(c[-1, 0]))
        depth = (POINT_MM[0] + (POINT_MM[1] - POINT_MM[0]) * side) * rng.random() * MM
        if c[-1, 2] > edge(c[-1:, 0])[0] and c[-1, 1] < SF.CENTRE[1]:
            e = c[-1] - c[-2]; e /= max(np.linalg.norm(e), 1e-12)
            extra = []
            q = c[-1].copy(); h = 1.0 * MM; gone = 0.0
            while gone < GROW_MM * MM and q[2] > edge(q[0]) - 2 * MM:
                e = e + np.array([0, 0, -0.04]); e /= np.linalg.norm(e)          # (eased down by its weight)
                q = q + e * h; gone += h
                U = q - SF.CENTRE; r = np.linalg.norm(U); U /= r
                rs = surf.radius(U[None])[0] + CLEAR_MM * MM
                if r < rs:
                    q = SF.CENTRE + U * rs
                extra.append(q.copy())
            if extra:
                c = np.r_[c, np.array(extra)]
                grown.append(gone / MM)
            zl = edge(c[:, 0])
        lim = zl + depth
        below = (c[:, 2] < lim) & (c[:, 1] < SF.CENTRE[1])
        below[:4] = False
        if below.any():
            j = int(np.argmax(below))
            fa, fb = c[j - 1, 2] - lim[j - 1], c[j, 2] - lim[j]
            t = fa / (fa - fb) if fa != fb else 0.0
            cut.append(float(_arc(c[j - 1:])[-1]) / MM)
            c = np.r_[c[:j], (c[j - 1] + t * (c[j] - c[j - 1]))[None]]
        ends.append(((c[-1, 2] - edge(c[-1:, 0])[0]) / MM, abs(c[-1, 0])))
        row = np.full_like(Q[i], np.nan)
        s = _arc(c); n = min(len(row), len(row))
        u = np.linspace(0, s[-1], n)
        row[:] = np.c_[[np.interp(u, s, c[:, cc]) for cc in range(3)]].T
        Q[i] = row
    ends = np.array(ends)
    mid = ends[:, 1] < HT.CENTRE_HH; sides = ends[:, 1] > 0.2
    rep = dict(fibres=int(len(idx)), comb_move_mm_p50_p95=[round(float(np.median(moved)), 1), round(float(np.percentile(moved, 95)), 1)],
               grown=int(len(grown)), grown_mm_p50=round(float(np.median(grown)), 1) if grown else 0.0, cut=int(len(cut)),
               tip_over_line_mm_p10_50_90=[round(float(v), 1) for v in np.percentile(ends[:, 0], [10, 50, 90])],
               tip_over_line_mm_middle_sides=[round(float(np.median(ends[mid, 0])), 1) if mid.any() else None,
                                              round(float(np.median(ends[sides, 0])), 1) if sides.any() else None])
    return Q, rep


# Front locks in place of the fringe (John, 2026-11-30, with a photo of a high ponytail whose front is left out in a
# thin lock each side: "Locks in the front instead of bangs", "Let front grow longer as well", "can't you just
# extend"). The combed fringe is kept, roots and all, and each hair is grown on from its tip: out along the brow to
# its own side, then down in front of the ear over the cheek in a soft S to just below the chin, as the photo's lock
# falls. The hairs keep their order across the lock, which narrows toward the end.
LOCK_TH = 0.55           # rad round the head: where the lock hangs, in front of the ear (the photo's lock: the temple)
LOCK_SPREAD = 0.15       # share of a tip's own angle kept round LOCK_TH (the lock narrows to a ribbon, order kept)
LOCK_END_Z = -0.04       # HH over the chin: the lock ends just below the chin (John: "let front grow longer")
LOCK_STAGGER = 0.12      # DRAFT: the ends spread up from LOCK_END_Z by up to this (a point-cut end, not a blunt one)
LOCK_OUT_T = 0.3         # the share of the new length over which the hair crosses to its side, above the eye
LOCK_ACROSS_DROP = 0.12  # the share of the drop taken while crossing (grown straight down from the brow, the first
                         # build hung the whole fringe over the eyes and nose: rejected)
LOCK_FROM_Z = 0.64       # HH: the combed fringe is kept down to here (above the brow) and grown on from there
LOCK_OFF_MM = 7.0        # DRAFT: the hanging lock's stand-off from the cheek
LOCK_WAVE_MM, LOCK_WAVE_RAD = 75.0, 0.06    # DRAFT: the photo's soft S (about one and a half bends over the lock)


def _on_skin(surf, th, z):
    """The skin point at each (th, z), along the horizontal ray out from the head's axis; and that ray. Nodes given
    top to bottom: the hair hangs plumb from the widest point above it (the cheekbone), so it never tucks in under the
    jaw (the first version followed the jaw in and the lock went inside the creator's wider face: rejected)."""
    th = np.asarray(th, float); z = np.asarray(z, float)
    d = np.c_[np.sin(th), -np.cos(th), np.zeros_like(th)]
    o = np.c_[np.full_like(th, SF.AXIS[0]), np.full_like(th, SF.AXIS[1]), z]
    lo, hi = np.zeros_like(th), np.full_like(th, 0.8)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        ins = surf.depth(o + mid[:, None] * d) > 0
        lo = np.where(ins, mid, lo); hi = np.where(ins, hi, mid)
    S = o + lo[:, None] * d
    for j in range(1, len(S)):                      # (a hair hangs plumb from the widest point above it: never inward)
        if lo[j] < lo[j - 1]:
            lo[j] = lo[j - 1]
    S = o + lo[:, None] * d
    return S, d


def _lengthen(Q, idx, C, moved, surf, rng):
    """Each combed hair kept down to the brow (LOCK_FROM_Z), then grown on: across above the eye to its side while
    dropping only LOCK_ACROSS_DROP of the way, then down in front of the ear to its end."""
    cs = []
    for k in range(len(idx)):
        c = C[k]
        j = np.where(c[:, 2] < LOCK_FROM_Z)[0]
        j = j[j > 4]
        cs.append(c[:j[0]] if len(j) else c)
    tips = np.array([c[-1] for c in cs])
    tht = SF.theta(tips)
    sx = np.where(tht >= 0, 1.0, -1.0)
    th_e = sx * (LOCK_TH + LOCK_SPREAD * (np.abs(tht) - np.median(np.abs(tht))))
    z_e = LOCK_END_Z + LOCK_STAGGER * rng.random(len(idx))
    ph = rng.random(len(idx)) * 2 * np.pi
    n = 80
    t = np.linspace(0, 1, n + 1)[1:]
    gz = np.where(t < LOCK_OUT_T, LOCK_ACROSS_DROP * t / LOCK_OUT_T,
                  LOCK_ACROSS_DROP + (1 - LOCK_ACROSS_DROP) * (t - LOCK_OUT_T) / (1 - LOCK_OUT_T))
    for _ in range(20):
        gz[1:-1] = 0.25 * gz[:-2] + 0.5 * gz[1:-1] + 0.25 * gz[2:]
    lens = []
    for k, i in enumerate(idx):
        c = cs[k]
        z = c[-1, 2] + (z_e[k] - c[-1, 2]) * gz
        Lmm = (c[-1, 2] - z_e[k]) / MM
        th = tht[k] + (th_e[k] - tht[k]) * SF.sm(0.0, LOCK_OUT_T, t) \
            + sx[k] * LOCK_WAVE_RAD * SF.sm(LOCK_OUT_T, 0.5, t) * np.sin(2 * np.pi * t * Lmm / LOCK_WAVE_MM + ph[k])
        S, d = _on_skin(surf, th, z)
        h_t = float(np.linalg.norm((c[-1] - S[0])[:2]))
        off = (h_t + (LOCK_OFF_MM * MM - h_t) * SF.sm(0.0, LOCK_OUT_T, t))
        ext = S + d * off[:, None]
        ext += (c[-1] - ext[0])[None] * SF.sm(0.1, 0.0, t)[:, None]       # (joined to the tip without a step)
        c = np.r_[c, ext]
        s = _arc(c); lens.append(s[-1] / MM)
        u = np.linspace(0, s[-1], Q.shape[1])
        Q[i] = np.c_[[np.interp(u, s, c[:, cc]) for cc in range(3)]].T
    rep = dict(fibres=int(len(idx)), comb_move_mm_p50_p95=[round(float(np.median(moved)), 1), round(float(np.percentile(moved, 95)), 1)],
               length_mm_p10_50_90=[round(float(v)) for v in np.percentile(lens, [10, 50, 90])],
               end_z_hh_over_chin=[round(float(v), 3) for v in np.percentile(z_e, [10, 50, 90])])
    return Q, rep


def gauge(paths, sel):
    """Tip kick (the last 15 mm against the 20 before), the tips against the cut line by |x|, and how far each fibre's
    heading runs from its neighbours' (the comb's spread)."""
    from scipy.spatial import cKDTree
    idx = np.where(sel)[0]
    kick, over, ax = [], [], []
    H = []
    for i in idx:
        p = paths[i][~np.isnan(paths[i][:, 0])]
        s = _arc(p) / MM
        j = np.searchsorted(s, s[-1] - 15); k = np.searchsorted(s, s[-1] - 35)
        a_, b_ = p[-1] - p[j], p[j] - p[k]
        kick.append(np.degrees(np.arccos(np.clip(a_ @ b_ / max(np.linalg.norm(a_) * np.linalg.norm(b_), 1e-12), -1, 1))))
        over.append((p[-1, 2] - edge(p[-1:, 0])[0]) / MM); ax.append(abs(p[-1, 0]))
        u = np.linspace(0, s[-1], 12)
        q = np.c_[[np.interp(u, s, p[:, c]) for c in range(3)]].T
        t = np.diff(q, axis=0); H.append(t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12))
    H = np.array(H); R0 = paths[idx, 0]
    _, nn = cKDTree(R0).query(R0, k=min(9, len(idx)))
    Hm = H[nn[:, 1:]].mean(1); Hm /= np.maximum(np.linalg.norm(Hm, axis=2, keepdims=True), 1e-12)
    spread = np.degrees(np.arccos(np.clip((H * Hm).sum(2), -1, 1))).mean(1)
    kick, over, ax = np.array(kick), np.array(over), np.array(ax)
    pc = lambda v: [round(float(x), 1) for x in np.percentile(v, [10, 50, 90])]
    bands = {}
    for lo, hi in ((0, 0.08), (0.08, 0.2), (0.2, 0.33), (0.33, 0.6)):
        m = (ax >= lo) & (ax < hi)
        if m.any():
            bands['%.2f-%.2f' % (lo, hi)] = dict(n=int(m.sum()), tip_over_line_mm=pc(over[m]))
    return dict(fibres=int(len(idx)), tip_kick_deg_p10_50_90=pc(kick), comb_spread_deg_p10_50_90=pc(spread),
                strays_over_25deg=int((spread > 25).sum()), tips_by_x=bands)
