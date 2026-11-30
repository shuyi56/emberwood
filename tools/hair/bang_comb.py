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


def _arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def comb(paths, sel, surf, seed=13):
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
    kt = int(round(K * (1 - TIP_SHARE)))
    ramp = np.clip((np.arange(K) - kt) / max(K - 1 - kt, 1), 0, 1)[None, :, None]
    Tc = Tc * (1 - ramp) + Tc[:, kt:kt + 1] * ramp
    Tc /= np.maximum(np.linalg.norm(Tc, axis=2, keepdims=True), 1e-12)
    Tc[:, :3] = T[:, :3]                                                # (the solved root is kept)
    step = (L / (K - 1))[:, None, None]
    C = R[:, :1] + np.concatenate([np.zeros((len(idx), 1, 3)), np.cumsum(Tc[:, :-1] * step, 1)], 1)
    moved = np.linalg.norm(C - R, axis=2) / MM
    # 2. grow on to the line, 3. cut with a point cut
    zp = SF.PUPIL[1]
    grown, cut, ends = [], [], []
    for k, i in enumerate(idx):
        c = C[k]
        zl = HT.line(c[:, 0])
        side = SF.sm(HT.CENTRE_HH, HT.SIDE_HH, abs(c[-1, 0]))
        depth = (POINT_MM[0] + (POINT_MM[1] - POINT_MM[0]) * side) * rng.random() * MM
        if c[-1, 2] > HT.line(c[-1:, 0])[0] and c[-1, 1] < SF.CENTRE[1]:
            e = c[-1] - c[-2]; e /= max(np.linalg.norm(e), 1e-12)
            extra = []
            q = c[-1].copy(); h = 1.0 * MM; gone = 0.0
            while gone < GROW_MM * MM and q[2] > HT.line(np.array([q[0]]))[0] - 2 * MM:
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
            zl = HT.line(c[:, 0])
        lim = zl + depth
        below = (c[:, 2] < lim) & (c[:, 1] < SF.CENTRE[1])
        below[:4] = False
        if below.any():
            j = int(np.argmax(below))
            fa, fb = c[j - 1, 2] - lim[j - 1], c[j, 2] - lim[j]
            t = fa / (fa - fb) if fa != fb else 0.0
            cut.append(float(_arc(c[j - 1:])[-1]) / MM)
            c = np.r_[c[:j], (c[j - 1] + t * (c[j] - c[j - 1]))[None]]
        ends.append(((c[-1, 2] - HT.line(c[-1:, 0])[0]) / MM, abs(c[-1, 0])))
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
        over.append((p[-1, 2] - HT.line(p[-1:, 0])[0]) / MM); ax.append(abs(p[-1, 0]))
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
