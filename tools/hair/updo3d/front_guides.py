"""Guide curves for the updo's front (messy bun with bangs), groomed the way a Blender groom is: a few guides, the lift
in each guide's own shape, combed away from the part on both sides; Blender's Interpolate Hair Curves then grows the
hair from them, parted so no hair blends across the part or between the fringe and the top (John 2026-12-07: "read how
to lift hair in blender").

Sources. Blender manual, Interpolate Hair Curves ("Part by Mesh Islands: use mesh islands of the surface geometry for
parting"; "Interpolation Guides: amount of guides to be used for interpolation per curve"); Blender Studio, "Procedural
hair nodes" (parent hairs edited by hand, children spawned on top); Blender manual, Puff Curves ("aligns the curve with
the surface normal"); yelzkizi, hair curves guide ("groom the guide hairs along the part line so they comb away from
it", "a few hundred guide curves with an Interpolate node"); CharlyTuts on bang volume (the lift is the strand rising
"before gravity pulls the strand down", read in the side silhouette). Base control: half-off base, the root held at
90 deg, medium volume (John's choice). The brush: 35 mm round, radius 17.5 mm (ghd).

b27 to b29 had no guides: 9,657 hairs computed one by one and pushed off the scalp as a slab, lifted forward only. The
cross cuts (d07) showed a flat roof 20 to 25 mm up with a slit at the part, and the cap beside it lying flat. A part is
lowest at its line; the hair arcs up and away on both sides. Here a guide leaves its root along the scalp's normal and
winds a quarter circle of radius R toward its fall (away from the part), so the height over the part line is 0 and R is
reached R to the side.

Four islands, each with its own guides: the fringe (the triangle of front_style.fringe_section) to her right and to her
left of the part, falling forward into the curtain measured on panel 10 (front_style.OPEN_D, OPEN_H); and the top beside
it, lifted away from the part and settling back into the cap's flow to the bun.
"""
import numpy as np
from scipy.spatial import cKDTree
import scalp_field as SF
import front_style as FS

MM = SF.MM
R_PART_MM = 17.5             # the lift's radius by the part: the 35 mm round brush
R_EDGE_MM = 6.0              # DRAFT: and 70 mm to the side of the part (the lift fades toward the temples)
R_FADE_MM = 70.0
FRONT_MM = 60.0              # the front region's depth back from the hairline (the fringe section's depth)
SIDE_MM = 72.0               # and its reach to either side of the part
FALL_OUT_DEG = 35.0          # a fringe guide's fall off straight forward, away from the part (panel 10's opening edge runs
                             # 27 to 48 deg off the vertical in its first 0.16 W)
TOP_EASE_MM = 60.0           # DRAFT: the length over which a top guide's lift settles into the cap
FRINGE_EASE_MM = 45.0        # DRAFT: the length over which a fringe guide comes down onto the forehead past the hairline
END_OFF_MM = 2.5             # DRAFT: a fringe guide's stand-off at its end
FRINGE_GRID = ((4.0, 13.0, 23.0, 34.0, 46.0), (0.04, 0.2, 0.42, 0.65, 0.88))   # depth (mm) x share of the triangle's half-width there.
                             # A column right at the part: Blender shapes a child from its guides' offsets from their roots, so a
                             # hair at the part blended with guides further out swept less than the opening's edge (b31: her
                             # left edge stayed 14 mm inside the measured line)
TOP_GRID = ((8.0, 24.0, 40.0, 56.0), (6.0, 18.0, 32.0, 48.0, 64.0))  # depth (mm) x distance from the part (mm)
STEP_MM = 1.0


def _frame(skin, r):
    nb = skin.pts[skin.near.query_ball_point(r, 6 * MM)]
    n = np.linalg.svd(nb - nb.mean(0))[2][2] if len(nb) >= 4 else (r - skin.c)
    n = n / np.linalg.norm(n)
    return n if np.dot(n, r - skin.c) > 0 else -n


def radius_mm(d_mm):
    return R_PART_MM + (R_EDGE_MM - R_PART_MM) * np.clip(d_mm / R_FADE_MM, 0, 1)


def lift(lane, skin, R_mm, off_mm):
    """A guide from its lane (a line on or over the skin, root first, STEP_MM apart): the root stands on the normal and
    winds a quarter circle of radius R toward the lane's heading; from there the lane, raised by off_mm (per point,
    0 keeps the lane's own height)."""
    r0 = lane[0]; n = _frame(skin, r0)
    j = min(len(lane) - 1, 6)
    f = lane[j] - r0; f -= np.dot(f, n) * n; f /= np.linalg.norm(f) + 1e-12
    R = R_mm * MM
    th = np.radians(np.arange(0, 91, 3.0))[:, None]
    arc = r0 + R * f * (1 - np.cos(th)) + R * n * np.sin(th)
    k0 = min(len(lane) - 2, int(round(R_mm / STEP_MM)))
    d = lane[k0:] - skin.c; u = d / np.linalg.norm(d, axis=1)[:, None]
    rest = lane[k0:] + u * (np.asarray(off_mm)[k0:] * MM)[:, None]
    Q = FS._resample(np.r_[arc, rest[1:]], STEP_MM * MM)
    na = int(np.pi / 2 * R_mm / STEP_MM)
    for _ in range(6):                                  # the join only: the arc stays as wound
        Q[na:-1] = 0.25 * Q[na - 1:-2] + 0.5 * Q[na:-1] + 0.25 * Q[na + 1:]
    return Q


def regions(roots, hl):
    """Per cap root: (front region, fringe, side of the part, depth mm, distance from the part mm)."""
    xs = FS.PART_X_MM * MM
    fr, depth = FS.fringe_section(roots, hl)
    d = np.abs(roots[:, 0] - xs)
    front = (roots[:, 1] < 0.05) & (depth <= FRONT_MM * MM) & (d <= SIDE_MM * MM)
    return front, fr & front, np.where(roots[:, 0] >= xs, 1, -1), depth / MM, d / MM


def fringe_lane(r0, s, d_mm, dp_mm, hl, hz, skin, rng):
    """The lane of a fringe guide on the skin: from the root forward and out to the hairline, then down the forehead
    along the measured curtain to the cut."""
    W = FS.W_MM * MM; xs = FS.PART_X_MM * MM; tz = FS.TRICHION_Z
    xh = r0[0] + s * np.tan(np.radians(FALL_OUT_DEG)) * 0.5 * dp_mm * MM          # where it crosses the hairline
    u = float(np.clip(abs(xh - xs) / (0.5 * FS.BASE * W), 0, 1))
    dend = FS.EDGE_C + (FS.EDGE_S - FS.EDGE_C) * u
    dd = np.linspace(0, dend, 60)
    x_in = xs + s * (FS._open_half(dd) + 0.5 * MM / W) * W
    x_out = xs + s * (0.5 * FS.BASE * W + FS.FLARE * W * (dd / FS.EDGE_S) ** 2)
    xd = x_in + u * (x_out - x_in)
    Hh = hl[hz.query([[xd[0]]])[1][0]]
    a = np.array([r0, np.array([xd[0], Hh[1], max(Hh[2], tz)])])
    a = FS._resample(a, STEP_MM * MM) if np.linalg.norm(a[1] - a[0]) > STEP_MM * MM else r0[None]
    down = np.c_[xd, np.full(len(dd), Hh[1]), tz - dd * W]
    P = FS._resample(np.r_[a, down[1:]], STEP_MM * MM)
    return skin.onto(P, np.zeros(len(P))), len(a) * STEP_MM


def groom(cap, skin_pts, trichion_z, seed=31):
    """cap: the cap's strands (NaN padded, HH). Returns dict(guides=list of (n, 3), island=per guide 0..3 (fringe right,
    fringe left, top right, top left of the part), root index per guide, front/fringe masks and side per cap root)."""
    FS.TRICHION_Z = float(trichion_z)
    rng = np.random.default_rng(seed)
    skin = FS.Skin(skin_pts)
    roots = cap[:, 0]
    hl = FS._hairline_roots(roots); hz = cKDTree(hl[:, :1])
    front, fringe, side, dep, d = regions(roots, hl)
    W = FS.W_MM * MM
    guides, island, gi = [], [], []
    for s in (-1, 1):
        # fringe guides: by depth and by share of the triangle's half-width at that depth
        m = np.where(fringe & (side == s))[0]
        half = 0.5 * FS.BASE * FS.W_MM * (1 - dep[m] / FS.DEPTH_MM)
        for dg in FRINGE_GRID[0]:
            for fg in FRINGE_GRID[1]:
                cost = np.abs(dep[m] - dg) + np.abs(d[m] - fg * 0.5 * FS.BASE * FS.W_MM * (1 - dg / FS.DEPTH_MM))
                i = m[np.argmin(cost)]
                if i in gi:
                    continue
                lane, la = fringe_lane(roots[i], s, d[i], dep[i], hl, hz, skin, rng)
                R = float(radius_mm(d[i]))
                t = np.arange(len(lane)) * STEP_MM
                g = np.clip((t - max(la, R)) / FRINGE_EASE_MM, 0, 1); g = g * g * (3 - 2 * g)
                guides.append(lift(lane, skin, R, R + (END_OFF_MM - R) * g)); island.append(0 if s < 0 else 1); gi.append(i)
        # top guides: beside the fringe, the cap hair's own line with the root lifted away from the part
        m = np.where(front & ~fringe & (side == s))[0]
        for dg in TOP_GRID[0]:
            for xg in TOP_GRID[1]:
                cost = np.abs(dep[m] - dg) + np.abs(d[m] - xg)
                i = m[np.argmin(cost)]
                if i in gi or cost.min() > 8:
                    continue
                p = cap[i]; p = p[np.isfinite(p).all(1)]
                lane = FS._resample(p, STEP_MM * MM)
                R = float(radius_mm(d[i]))
                t = np.arange(len(lane)) * STEP_MM
                g = np.clip((t - R) / TOP_EASE_MM, 0, 1); g = g * g * (3 - 2 * g)
                guides.append(lift(lane, skin, R, R * (1 - g))); island.append(2 if s < 0 else 3); gi.append(i)
    return dict(guides=guides, island=np.array(island), root=np.array(gi), front=front, fringe=fringe, side=side, hl=hl)


def patch(roots, G, seed=1, edge_mm=8.0):
    """The front's scalp as a mesh of four islands (Delaunay over a sixth of each island's roots, seen from above), the
    surface Blender's Interpolate Hair Curves spreads the hair on and parts by. Returns (V, F, area in HH^2, island per vertex)."""
    from scipy.spatial import Delaunay
    rng = np.random.default_rng(seed)
    isl = np.where(G['fringe'], np.where(G['side'] < 0, 0, 1), np.where(G['side'] < 0, 2, 3))
    V, F, VI, n0 = [], [], [], 0
    for k in range(4):
        idx = np.where(G['front'] & (isl == k))[0]
        keep = set(G['root'][G['island'] == k].tolist())          # the guides' own roots are vertices
        pick = rng.permutation(idx)[:max(300, len(idx) // 6)]
        p = roots[np.array(sorted(set(pick.tolist()) | keep))]
        tri = Delaunay(p[:, :2]).simplices
        e = np.max([np.linalg.norm(p[tri[:, a]] - p[tri[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
        tri = tri[e < edge_mm * MM]
        nrm = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
        flip = (nrm * (p[tri[:, 0]] - np.asarray(SF.CENTRE))).sum(1) < 0; tri[flip] = tri[flip][:, ::-1]
        V.append(p); F.append(tri + n0); VI.append(np.full(len(p), k)); n0 += len(p)
    V = np.concatenate(V); F = np.concatenate(F)
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
    return V, F, float(area), np.concatenate(VI)


def restyle(H, surf, skin_pts):
    """The parts with the front regroomed from guides: the front region's hairs leave the cap (Blender grows them from
    front_guides on front_v/front_f), the fringe's leave the under layer, the front wisps leave free, the framing
    locks (front_style.locks) are a part of their own."""
    L = SF.landmarks(surf); tz = float(L['trichion'][2])
    H = dict(H); cap = H['cap']; roots = cap[:, 0]
    G = groom(cap, skin_pts, tz)
    V, F, area, VI = patch(roots, G)
    skin = FS.Skin(skin_pts)
    Lk, used = FS.locks(roots, skin)
    take = G['front'].copy(); take[used] = True
    r_under = H['under'][:, 0]
    sec_under, _ = FS.fringe_section(r_under, G['hl'])
    keep_u = ~(sec_under | (cKDTree(roots[used]).query(r_under)[0] < 2.5 * MM))
    f = H['free']
    with np.errstate(invalid='ignore'):
        front_free = ((f[..., 2] < tz - 10 * MM) & (f[..., 1] < -20 * MM) & (np.abs(f[..., 0]) < 95 * MM)).any(1)

    def pad(lst):
        n = max(len(p) for p in lst); A = np.full((len(lst), n, 3), np.nan)
        for i, p in enumerate(lst):
            A[i, :len(p)] = p
        return A
    out = dict(cap=cap[~take], under=H['under'][keep_u], free=f[~front_free], locks=pad(Lk), front_guides=pad(G['guides']),
               front_island=G['island'], front_vi=VI, front_v=V, front_f=F, front_area=area, front_count=int(G['front'].sum()))
    rep = dict(guides=len(G['guides']), per_island=np.bincount(G['island']).tolist(), front_hairs=int(G['front'].sum()),
               cap_taken=int(take.sum()), under_taken=int((~keep_u).sum()), lock_hairs=len(Lk), patch_area_cm2=area * (SF.HH_MM / 10) ** 2)
    return out, rep


# The existing hair lifted (John 2026-12-07 on b34, "Don't add new hair lift up the existing hair"): no hair is added
# or grown. Every cap hair whose root lies in the front region keeps its root and its own line back to the bun, and
# gets the half-off-base lift (90 deg, John's pick) on that line: the root stands on the scalp normal and winds a
# quarter circle of the round brush's radius (ghd, 35 mm brush: R 17.5 mm by the part) into its own heading, then the
# lift settles into the cap over TOP_EASE_MM. The radius fades away from the part (radius_mm) and back from the
# hairline (LIFT_DEPTH_MM), so the lifted hair meets the flat cap without a step (the b34 gap on her right).
LIFT_DEPTH_MM = (45.0, 90.0)   # DRAFT: full lift up to 45 mm behind the hairline, none past 90 mm (smoothstep between)
LIFT_SIDE_MM = 90.0            # DRAFT: and none past 90 mm to either side of the part
MIN_R_MM = 2.0                 # below this the lift is a no-op


def lift_existing(H, surf, skin_pts):
    """H: dict cap/under/free (NaN padded, HH). Returns the same parts, the cap's front hairs lifted in place (same
    hairs, same roots, same length), plus the framing locks (front_style.locks, from cap roots, not added hair)."""
    L = SF.landmarks(surf); FS.TRICHION_Z = float(L['trichion'][2])
    H = dict(H); cap = H['cap'].copy(); roots = cap[:, 0]
    skin = FS.Skin(skin_pts)
    hl = FS._hairline_roots(roots)
    _, depth = FS.fringe_section(roots, hl)
    dep = depth / MM; d = np.abs(roots[:, 0] - FS.PART_X_MM * MM) / MM
    def ss(t):
        t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)
    w = (1 - ss((dep - LIFT_DEPTH_MM[0]) / (LIFT_DEPTH_MM[1] - LIFT_DEPTH_MM[0]))) * (1 - ss((d - 0.6 * LIFT_SIDE_MM) / (0.4 * LIFT_SIDE_MM)))
    w[roots[:, 1] > 0.05] = 0
    Rm = radius_mm(d) * w
    Lk, ui = FS.locks(roots, skin)
    used = np.zeros(len(roots), bool); used[ui] = True
    n_l, Rs = 0, []
    for i in np.where((Rm >= MIN_R_MM) & ~used)[0]:
        p = cap[i]; p = p[np.isfinite(p).all(1)]
        if len(p) < 3:
            continue
        L0 = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        lane = FS._resample(p, STEP_MM * MM)
        if len(lane) < int(2 * Rm[i] / STEP_MM) + 8:
            continue
        R = float(Rm[i]); t = np.arange(len(lane)) * STEP_MM
        g = ss((t - R) / TOP_EASE_MM)
        Q = lift(lane, skin, R, R * (1 - g))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        Q = Q[s <= L0 + 1e-9]                                # same hair, same length: the lift spends length, the tip ends sooner
        Q = FS._resample(Q, L0 / (len(p) - 1))[:len(p)]
        cap[i, :] = np.nan; cap[i, :len(Q)] = Q
        n_l += 1; Rs.append(R)
    r_under = H['under'][:, 0]
    keep_u = cKDTree(roots[used]).query(r_under)[0] >= 2.5 * MM if used.any() else np.ones(len(r_under), bool)
    n = max(len(p) for p in Lk); A = np.full((len(Lk), n, 3), np.nan)
    for i, p in enumerate(Lk):
        A[i, :len(p)] = p
    out = dict(cap=cap[~used], under=H['under'][keep_u], free=H['free'], locks=A)
    rep = dict(lifted=n_l, cap=len(cap), lock_hairs=len(Lk), R_mm_median=float(np.median(Rs)) if Rs else 0, R_mm_max=float(max(Rs)) if Rs else 0)
    return out, rep


# The lift as one smooth sheet (John 2026-12-07 on b35, "lift is not smooth"; diagnosis d08: lifting each hair by its
# own root's radius left a hollow, ragged cloud, envelope roughness 2.5 mm against b19's 1.1 to 1.8). Here the lift is
# a height field h over the scalp, a smooth function of position: every point of every existing hair (cap, under,
# free: the layers move together, so the sheet stays filled and keeps b19's order) is pushed out from the head centre
# by h at that point. The root rises on a quarter circle of radius h(root) (the half-off-base 90 deg lift, John's
# pick: vertical at the scalp, tangent to the sheet at the top), so the rise and the sheet join without a kink.
# h: 17.5 mm by the part (ghd, 35 mm round brush), easing to 6 mm 70 mm out and to nothing by 100 mm; full up to
# 45 mm behind the hairline, nothing past 90 mm; a soft dip of 35 % on the part itself (the part line reads, b34 cuts).
SHEET_SIDE_MM = (70.0, 100.0)   # DRAFT: R_PART -> R_EDGE by 70 mm from the part, then to 0 by 100 mm
SHEET_DEPTH_MM = (45.0, 90.0)   # DRAFT
PART_DIP = (0.35, 6.0)          # DRAFT: depth share and width (mm, gaussian sigma) of the dip on the part
FOREHEAD_FADE_MM = 12.0         # in front of the hairline the sheet goes to 0 over this
SECTION_HALF_MM = 43.0          # the bang section's half-base on the scalp: to the outer eye corners (Curl Centric, "how to cut
                                # curtain bangs": base from the outer corner of each eye, no wider than the brows; Farkas
                                # ex-ex, women, about 87 mm). The 0.62 W base (109 mm, panel 10) is where the bangs fall on
                                # the forehead, not the section: taking all of it made 9,600 bangs and bared the top (b36)
RECOMB_DEPTH_MM = 30.0          # DRAFT: hair rooted up to this far behind the bang section is combed over in the bangs' place
RECOMB_EASE_MM = 120.0          # DRAFT: over this length a re-combed hair eases from its own root onto the bang hair's old line
JOIN_U = (0.55, 0.95)           # DRAFT: fringe hairs by share of the half-base: from 0.55 their ends run on down the lock
                                # line, the outermost (0.95) all the way to the lock's end (panel 10: the bang edge at
                                # 0.44 W flows into the lock that starts at 0.55 W, measure.json)


def _ss(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


class Sheet:
    def __init__(self, hl):
        self.hl = hl; self.t = cKDTree(hl)
        self.zh = np.poly1d(np.polyfit(hl[:, 0], hl[:, 2], 4))

    def h_mm(self, P):
        dx = np.abs(P[:, 0] - FS.PART_X_MM * MM) / MM
        hx = R_PART_MM + (R_EDGE_MM - R_PART_MM) * _ss(dx / SHEET_SIDE_MM[0])
        hx *= 1 - _ss((dx - SHEET_SIDE_MM[0]) / (SHEET_SIDE_MM[1] - SHEET_SIDE_MM[0]))
        hx *= 1 - PART_DIP[0] * np.exp(-0.5 * (dx / PART_DIP[1]) ** 2)
        d = self.t.query(P)[0] / MM
        behind = P[:, 2] >= self.zh(P[:, 0]) - 2 * MM
        dep = np.where(behind, d, -d)
        hd = np.where(dep >= 0, 1 - _ss((dep - SHEET_DEPTH_MM[0]) / (SHEET_DEPTH_MM[1] - SHEET_DEPTH_MM[0])), 1 - _ss(-dep / FOREHEAD_FADE_MM))
        h = hx * hd
        h[P[:, 1] > 0.05] = 0
        return h


def _rise(p, c, h_along, h_root):
    """Push a hair (root first) out from c by h_along (mm per point), ramped in on a quarter circle of radius h_root
    along its length; keep its length (the lift spends length, the tip ends sooner)."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM
    Ls = max(h_root, 1.5)
    t = np.clip(s / Ls, 0, 1); ramp = np.sqrt(1 - (1 - t) ** 2)
    u = p - c; u /= np.linalg.norm(u, axis=1)[:, None]
    Q = p + u * (h_along * ramp * MM)[:, None]
    L0 = s[-1] * MM
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    tt = np.linspace(0, min(L0, S[-1]), len(p))
    return np.c_[[np.interp(tt, S, Q[:, j]) for j in range(3)]].T


def _lock_tail(side, d_from, rng):
    """The lock line (front_style.LOCK_LINE, front view x, z) from depth d_from (W) on, as front-view control points."""
    W = FS.W_MM * MM; tz = FS.TRICHION_Z
    return [np.array([side * lx * W, ly * MM, tz - lz * W]) for (lx, lz), ly in zip(FS.LOCK_LINE, FS.LOCK_Y_MM) if lz > d_from + 0.03]


def bang_join(r0, s, dp_mm, hl, hz, skin, u, rng):
    """A fringe hair's lane on the skin: fringe_lane's curtain, and past its cut, for the outer hairs (u over JOIN_U[0]),
    on down the lock line, the farther the further out the hair lies (graduated, so bangs and lock read as one)."""
    lane, la = fringe_lane(r0, s, 0, dp_mm, hl, hz, skin, rng)
    # u: the lane's own share across the curtain (fringe_lane's, from where it crosses the hairline), not the root's
    W = FS.W_MM * MM; xs = FS.PART_X_MM * MM
    xh = r0[0] + s * np.tan(np.radians(FALL_OUT_DEG)) * 0.5 * dp_mm * MM
    u = float(np.clip(abs(xh - xs) / (0.5 * FS.BASE * W), 0, 1))
    j = _ss((u - JOIN_U[0]) / (JOIN_U[1] - JOIN_U[0]))
    if j <= 0.02:
        return lane, la
    W = FS.W_MM * MM; tz = FS.TRICHION_Z
    dend = (tz - lane[-1][2]) / W
    tail = _lock_tail(np.sign(lane[-1][0] - 0.0) if abs(lane[-1][0]) > 5 * MM else s, dend, rng)
    if not tail:
        return lane, la
    from scipy.interpolate import splprep, splev
    dlast = (tz - tail[-1][2]) / W
    dstop = dend + j * (dlast - dend)
    k = max(2, len(lane) // 8)
    C = np.r_[lane[-3 * k:-k:k], lane[-1:], np.array(tail)]
    for q in C[len(lane[-3 * k:-k:k]) + 1:]:
        fy = skin.front_y(q[0], q[2])
        if fy is not None:
            q[1] = min(q[1], fy - FS.LOCK_OFF_MM * MM)
    tck, _ = splprep(C.T, s=0, k=min(3, len(C) - 1))
    T = np.array(splev(np.linspace(0, 1, 800), tck)).T
    T = T[(tz - T[:, 2]) / W <= dstop + 1e-6] if (T[:, 2] < tz - dstop * W).any() else T
    i0 = int(np.argmin(np.linalg.norm(T - lane[-1], axis=1)))
    P = FS._resample(np.r_[lane[:-1], T[i0:]], STEP_MM * MM)
    for _ in range(8):
        P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
    Lr = FS._resample(lane, STEP_MM * MM); k = min(len(Lr), len(P)) - 3
    P[:k] = Lr[:k]                                   # the curtain part stays as drawn; only the join and tail are smoothed
    return P, la


def sheet_lift(H, surf, skin_pts, seed=41):
    """H: cap/under/free (NaN padded, HH). The same hairs, none added: cap, under and free lifted by the Sheet; the
    cap's fringe hairs combed into curtain bangs whose outer hairs run into the locks; the locks from cap roots."""
    L = SF.landmarks(surf); FS.TRICHION_Z = float(L['trichion'][2])
    rng = np.random.default_rng(seed)
    skin = FS.Skin(skin_pts); c = skin.c
    roots = H['cap'][:, 0]
    hl = FS._hairline_roots(roots); hz = cKDTree(hl[:, :1])
    sh = Sheet(hl)
    Lk, ui = FS.locks(roots, skin)
    used = np.zeros(len(roots), bool); used[ui] = True
    fr, depth = FS.fringe_section(roots, hl)
    fr &= ~used & (np.abs(roots[:, 0] - FS.PART_X_MM * MM) <= SECTION_HALF_MM * MM * (1 - depth / (FS.DEPTH_MM * MM)))
    xs = FS.PART_X_MM * MM; W = FS.W_MM * MM
    out = {}; rep = {}
    for nm in ('cap', 'under', 'free'):
        A = H[nm].copy(); n = 0
        for i in range(len(A)):
            if nm == 'cap' and (used[i] or fr[i]):
                continue
            ok = np.isfinite(A[i]).all(1); p = A[i][ok]
            if len(p) < 3:
                continue
            h = sh.h_mm(p)
            if h.max() < 0.3:
                continue
            A[i][ok] = _rise(p, c, h, float(h[0])); n += 1
        out[nm] = A; rep['lifted_' + nm] = n
    # re-comb from the part (John 2026-12-07, b37): in b19 the top beside the part is covered by hairs rooted at the
    # hairline by the part (median root 14 mm behind it), so the bang section takes the cover with it. The hair rooted
    # just behind the section, on the same side of the part, is combed over in their place: each takes the line of one
    # bang hair (one to one, nearest root first), moved to its own root and easing back to that line by RECOMB_EASE_MM.
    cap = out['cap']
    donors = np.where(fr)[0]
    sd = np.sign(roots[:, 0] - xs)
    behind = (~fr & ~used & (roots[:, 1] < 0.05) & (depth > 0) & (np.abs(roots[:, 0] - xs) <= (SECTION_HALF_MM + 10) * MM)
              & (depth <= (FS.DEPTH_MM + RECOMB_DEPTH_MM) * MM))
    taken = np.zeros(len(roots), bool); nre = 0
    order = np.argsort(depth[np.where(behind)[0]])
    bi = np.where(behind)[0][order]
    from scipy.spatial import cKDTree as _T
    for side in (-1, 1):
        dn = donors[sd[donors] == side]; rc = bi[sd[bi] == side]
        if not len(dn) or not len(rc):
            continue
        t = _T(roots[dn]); free = np.ones(len(dn), bool)
        for i in rc:
            k = min(16, free.sum())
            if k == 0:
                break
            dd, jj = t.query(roots[i], k=min(len(dn), 64)); jj = np.atleast_1d(jj)
            jj = [j for j in jj if free[j]]
            if not jj:
                continue
            j = jj[0]; free[j] = False
            p = H['cap'][dn[j]]; p = p[np.isfinite(p).all(1)]
            q0 = H['cap'][i]; L0 = np.linalg.norm(np.diff(q0[np.isfinite(q0).all(1)], axis=0), axis=1).sum()
            sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            Q = p + (roots[i] - p[0])[None] * (1 - _ss(sl / (RECOMB_EASE_MM * MM)))[:, None]
            Q = skin.onto(Q, 0.5 * MM, push_only=True)
            h = sh.h_mm(Q); Q = _rise(Q, c, h, float(h[0]))
            S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
            Q = Q[S <= max(L0, S[-1] * 0.6)]
            n = np.isfinite(cap[i]).all(1).sum() or cap.shape[1]
            cap[i] = np.nan; m = min(cap.shape[1], max(n, 3)); cap[i, :m] = FS._resample(Q, max(1e-9, np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() / (m - 1)))[:m]
            nre += 1
    rep['recombed'] = nre
    # bangs: the fringe's own cap hairs, recombed (cut to the lane's length: bangs are cut)
    nb = 0; joined = 0
    for i in np.where(fr)[0]:
        r0 = roots[i]; s = 1 if r0[0] >= xs else -1
        half = 0.5 * FS.BASE * W * max(1e-3, 1 - depth[i] / (FS.DEPTH_MM * MM))
        u = float(np.clip(abs(r0[0] - xs) / (0.5 * FS.BASE * W), 0, 1))
        lane, la = bang_join(r0, s, depth[i] / MM, hl, hz, skin, u, rng)
        joined += len(lane) > la / STEP_MM + 1.25 * FS.EDGE_S * FS.W_MM
        sl = np.arange(len(lane)) * STEP_MM
        h0 = float(sh.h_mm(r0[None])[0]); h0 = max(h0, 0.6 * R_PART_MM)
        g = _ss((sl - max(la, h0)) / FRINGE_EASE_MM)
        hal = h0 + (END_OFF_MM - h0) * g
        Q = _rise(lane, c, hal, h0)
        Q = skin.clear(Q, np.r_[np.zeros(3), np.full(len(Q) - 3, 1.0 * MM)])
        Lh = np.isfinite(H['cap'][i]).all(1).sum()
        cap[i] = np.nan; m = min(len(Q), cap.shape[1]); cap[i, :m] = FS._resample(Q, np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() / (m - 1))[:m]
        nb += 1
    out['cap'] = cap[~used]
    r_under = H['under'][:, 0]
    out['under'] = out['under'][cKDTree(roots[used]).query(r_under)[0] >= 2.5 * MM]
    n = max(len(p) for p in Lk); A = np.full((len(Lk), n, 3), np.nan)
    for i, p in enumerate(Lk):
        A[i, :len(p)] = p
    out['locks'] = A
    rep.update(bangs=nb, bangs_into_locks=int(joined), lock_hairs=len(Lk), cap=len(out['cap']))
    return out, rep


# b35 smoothed and its bangs run into the locks (John 2026-12-07 on b39, "you almost got it right 2 iterations ago",
# and on b35, "lift is not smooth, bangs need to be connected with the locks"). b35's look is kept: no bang section, no
# re-comb; the lift is the smooth Sheet (round the measured part, 21.5 mm) instead of b35's per-hair arcs. The framing
# locks are no longer separate hairs rooted at the temple under the bangs' ends (the gap John circled): a stylist pulls
# face-framing pieces out of the front section, so each lock is cap hair rooted at the hairline between the part and
# the temple, combed with the side-swept front hair down to where that hair ends at the temple, and on from there down
# the lock line (front_style.LOCK_LINE). The bangs' ends and the locks' tops are then the same place.
FRAME_ROOT_MM = (30.0, 38.0, 46.0)  # DRAFT: the three locks' roots a side, from the part along the hairline
FRAME_WIN = (35.0, 90.0)             # the temple window (|x| mm) where b35's side-swept front hair ends


# John's line on b41 (2026-12-07, "left lock should fall from there", "this line"): her right lock starts at the part,
# runs along the front edge of the swept hair across the top of the forehead and falls at the outer end of the brow.
# Read off his front-view drawing with the pupils as the scale (61.4 mm apart, 145 px; pupil z 116.5 mm): (x, z) mm.
DRAWN_LOCK = {-1: ((20.0, 201.0), (-22.0, 186.0), (-56.0, 148.0), (-73.0, 110.0)),
              # her left, mirrored (John 2026-12-08 on b48, "still wrong", his outline on the 3/4 view; d12: the old
              # temple lock started 150 mm up and hung behind the temple): from the part over the temple, the face
              # points mirrored about the face's centre (x 0), panel 10's locks being symmetric (0.40 W out at 0.55 W)
              1: ((24.0, 201.0), (40.0, 184.0), (56.0, 148.0), (73.0, 110.0))}
DRAWN_ROOT_MM = (4.0, 9.0, 14.0)     # the drawn lock's three locks: roots this far from the part along the hairline


LOCK_SMOOTH = 240               # passes of the 1-2-1 filter on the drawn lock below the brow (1 mm steps)
SUB_N = 5                       # sub-locks a lock: the reference's wisps are 1.1 to 1.9 mm wide and 4 to 5.6 mm apart
SUB_W_MM = 1.5                  # (build.py, measured on refA's front, scaled by the eye spacing); b46's locks were one
SUB_GAP_MM = (1.2, 3.2)         # flat 8 mm band of hairs and read as paper (John). Gap at the root -> at the tip.


def pt_frame(L, c):
    """A parallel-transport frame along a line (tangent, normal, binormal): cross(T, up) flips where the line turns
    vertical, which kinked every strand of the hanging locks 40 deg in 4 mm at the temple (b47 try 1)."""
    T = np.gradient(L, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    n0 = L[0] - c; n0 -= np.dot(n0, T[0]) * T[0]; n0 /= np.linalg.norm(n0) + 1e-12     # first normal: away from the head
    N = np.zeros_like(L); N[0] = n0
    for k in range(1, len(L)):
        n = N[k - 1] - np.dot(N[k - 1], T[k]) * T[k]
        N[k] = n / (np.linalg.norm(n) + 1e-12)
    B = np.cross(T, N)
    return T, B, N          # (B lies across the lock, along the head; N away from the head)


GAP_BROW_Z_MM = (135.0, 160.0)  # the joined hairs spread to the hairline above 160 mm (the brow is at about 135)
LEFT_BAND_MM = 6.0              # matched to her right: 12 mm took 1,269 hairs, twice the 653 joined on her right
LEFT_BAND_X_MM = 45.0           # DRAFT: the gap fill's fade length, the same reach as on her right
GAP_DOWN_MM = 22.0              # DRAFT: read off John's mark (the hook reaches about 22 mm under the part's root)
GAP_DOWN_FADE_MM = 45.0
WISP_KEEP = (0.45, 1.0)         # DRAFT: each lock hair keeps this share of its length past the brow (staggered ends: a wisp)


def wisp_cut(P, rng, brow_z=GAP_BROW_Z_MM[0] * MM):
    """Cut a lock hair at a random share of its length past the brow, so the lock thins to a wisp, not a blunt end
    (John on b47: "it should end as a wisp like the right side")."""
    sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    below = np.where(P[:, 2] < brow_z)[0]
    if not len(below):
        return P
    s0 = sl[below[0]]; keep = rng.uniform(*WISP_KEEP) ** 0.7
    return P[sl <= s0 + keep * (sl[-1] - s0)]


def sublock_offset(rng, nrm, bi, s_):
    """A hair's offset from its lock's centre line: one of SUB_N round sub-locks (SUB_W_MM across), the sub-locks
    SUB_GAP_MM apart, parting a little toward the tips; each hair narrows into its sub-lock toward the tip."""
    k = rng.integers(SUB_N)
    gap = (SUB_GAP_MM[0] + (SUB_GAP_MM[1] - SUB_GAP_MM[0]) * s_) * MM
    cu = (k - (SUB_N - 1) / 2) * gap
    cv = rng.normal(0, 1.0) * MM                     # (b47: three sub-locks in one plane read as ruled lines)
    o = rng.normal(0, 0.5, 2) * SUB_W_MM * MM
    taper = 1 - 0.6 * s_
    return nrm * (cu + o[0] * taper) + bi * (cv + o[1] * taper)


# Wisps (John on b49: "the lock does not read as hair, it's too stiff and straight", "fix that ugly splitting").
# d13 found every lock hair a fixed offset of one centre line: below the brow the hairs pointed within 3.7 deg of each
# other (sd), a rope. The reference's face-framing cards (refA messy_low_bun.glb, measured by refcards.py) are 9 to 18
# separate wisps a side, each pointing its own way (sd 15.1 to 15.7 deg) and bowing 0.14 to 0.17 of its length, pointed
# at the tip. A lock is now WISPS_PER_LINE wisps on each of its centre lines: below the brow each wisp turns by its own
# angle about the head's outward normal and bows by its own amount, and its hairs clump onto it toward the tip, the way
# wisp-cluster hair models build hair (Kim & Neumann 2002, "Interactive multiresolution hair modeling and editing";
# Blender's Clump Hair Curves node: hairs pulled onto a clump guide by a factor that rises toward the tip).
WISPS_PER_LINE = 4              # 3 centre lines x 4 = 12 wisps a lock (the reference: 9 to 18)
WISP_ANGLE_SD = 15.0            # deg, the reference's spread between wisps
WISP_BOW_SD = 0.05              # each wisp's own bow, a share of its length, on top of the line's own S (0.19 now; ref 0.14 to 0.17)
WISP_GAP_MM = 3.0               # wisps' spacing across the lock at the brow (the reference wisps are 4 to 5.6 mm apart at the tips)
WISP_R_MM = 1.6                 # a wisp's hair spread (sd) at the brow; the reference wisps are 1.1 to 1.9 mm wide at the tips
WISP_CLUMP = 0.85               # share of the spread pulled in at the wisp's tip: a point, not a blunt end
WISP_KEEP = (0.55, 1.0)         # DRAFT: each wisp's length past the brow, a share of the line's (staggered wisps, a graduated lock)
WISP_SPLIT_MM = 15.0            # wisps part over this distance either side of the brow; above it the lock is one sheet


LOCK_GUIDES = 5                 # guide curves a lock ("a few guides give the flow"; each is one big clump's centre)
LOCK_GUIDE_GAP_MM = 6.0         # DRAFT: 5 guides, a 24 mm lock at the brow (b49's was 17 to 32 mm; at 4.5 mm the lock was a 10 mm rope, b51 try 1)
LOCK_GUIDE_TAPER = 0.0          # b53: the guides keep their spacing to the tip, so the lock ends as 2 or 3 wisps (measure.json, panel 10:
                                # 2 to 3 locks a side) and not one rope; at 0.5 her right lock closed to 12 mm and read as a rope with fuzz (John on b52)
LOCK_EASE_FROM_Z_MM = 160.0     # the easing runs from the brow band down (GAP_BROW_Z_MM[1]); tried from 185 mm (just under the part):
                                # her left fell to 19 mm where its line starts, her right rose only 35 -> 38 mm
TURN_HALF = 5                   # the radius is read over 10 mm of line
LOCK_BRIDGE_MM = 6.0            # off (= LOCK_OFF_MM): standing the line up to 16 mm off the skin made her left worse (39 -> 22 mm), her right 16 -> 26 mm
LOCK_TURN_R_MM = 75.0           # DRAFT: the least radius where the lock turns down at the temple (front view). b52 had 33 to 39 mm (John: "too
                                # tight"); his drawn line's three lower points lie on a 150 mm arc, the reference's line then drops vertically
LOCK_GUIDE_BOW_SD = 0.04        # DRAFT: each guide's own bow, a share of its hanging length: guides differ, so no hair is a copy
LOCK_GUIDE_KEEP = (0.7, 1.0)    # DRAFT: guides end at different lengths (a graduated lock)
LOCK_GUIDE_PTS = 64
SHEET_GUIDES = 6                # guides along the hairline for the sheet above the brow (about one per 8 mm of the 45 mm band)
UNDER_HANG_Z_MM = 120.0         # below the ear's top
FACE_LOOSE_Y_MM = -5.0          # in front of the ear (her ear's front edge is about y 0)
LOCK_FLY_SHARE = 0.0            # John on b52, "get rid of the loose strands": overrides the 5% strays of an XGen groom (The Rookies breakdown)


def make_wisps(L, skin, rng, brow_z=GAP_BROW_Z_MM[0] * MM, n=WISPS_PER_LINE):
    """n wisp paths from one lock centre line: (path, across offset, keep share)."""
    sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
    below = np.where(L[:, 2] < brow_z)[0]
    kb = int(below[0]) if len(below) else len(L) - 1
    _, B, N = pt_frame(L, skin.c)
    out = []
    for w in range(n):
        th = np.radians(rng.normal(0, WISP_ANGLE_SD))
        # (turned in the front view's plane, the plane the reference's 15.7 deg was measured in: b50 try 1 turned about
        # the head's normal, which at the cheek lies sideways, and gave 6.9 to 8.2 deg in the front view)
        ax = np.array([0.0, -1.0, 0.0])
        P = L.copy()
        span = max(sl[-1] - sl[kb], 1e-6)
        u = np.clip((sl - sl[kb]) / span, 0, 1)
        ramp = _ss((sl - sl[kb]) / (20 * MM))                   # the turn grows in over 20 mm: no kink at the brow
        for k in range(kb, len(L)):
            v = L[k] - L[kb]; a = th * ramp[k]
            v = v * np.cos(a) + np.cross(ax, v) * np.sin(a) + ax * np.dot(ax, v) * (1 - np.cos(a))   # Rodrigues
            P[k] = L[kb] + v
        P = P + B * (rng.normal(0, WISP_BOW_SD) * span * np.sin(np.pi * u))[:, None]
        P[kb:] = skin.onto(P[kb:], np.full(len(P) - kb, FS.LOCK_OFF_MM * MM), push_only=True)
        for _ in range(10):
            P[kb:-1] = 0.25 * P[kb - 1:-2] + 0.5 * P[kb:-1] + 0.25 * P[kb + 1:]
        out.append((P, (w - (n - 1) / 2) * WISP_GAP_MM * MM, rng.uniform(*WISP_KEEP)))
    return out


def wisp_hair(Wp, across, keep, skin, rng, brow_z=GAP_BROW_Z_MM[0] * MM, sheet_mm=None):
    """One hair on a wisp: a sheet above the brow (a uniform place across the lock), parting into its wisp over
    WISP_SPLIT_MM either side of the brow, then clumping onto the wisp toward its tip; ends staggered within the wisp."""
    sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Wp, axis=0), axis=1))]
    below = np.where(Wp[:, 2] < brow_z)[0]
    kb = int(below[0]) if len(below) else len(Wp) - 1
    end = sl[kb] + keep * (sl[-1] - sl[kb]) * rng.uniform(0.85, 1.0)
    u = np.clip((sl - sl[kb]) / max(end - sl[kb], 1e-6), 0, 1)
    cl = 1 - WISP_CLUMP * u ** 0.8
    _, B, N = pt_frame(Wp, skin.c)
    half = (sheet_mm if sheet_mm is not None else WISPS_PER_LINE * WISP_GAP_MM / 2) * MM
    o_sheet = rng.uniform(-1, 1) * half
    o = rng.normal(0, WISP_R_MM, 2) * MM
    a = _ss((sl - sl[kb] + WISP_SPLIT_MM * MM) / (2 * WISP_SPLIT_MM * MM))
    cu = (1 - a) * o_sheet + a * (across + o[0] * cl)
    cv = (0.6 * o[1] * cl)
    P = Wp + B * cu[:, None] + N * cv[:, None]
    return P[sl <= end]


def frame_locks(cap, roots, hl, skin, seed=22, front=None):
    frame_locks.centres = {}; frame_locks.wisps = {}
    """Locks from the hairline, through where the front hair ends at each temple, down the lock line. Returns
    (strands, indices of the cap hairs they are made of)."""
    from scipy.interpolate import splprep, splev
    rng = np.random.default_rng(seed)
    W = FS.W_MM * MM; tz = FS.TRICHION_Z; xs = FS.PART_X_MM * MM
    tips = np.array([p[np.isfinite(p).all(1)][-1] for p in cap])
    mids = []
    for p in cap:
        q = p[np.isfinite(p).all(1)]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        mids.append(q[np.searchsorted(s, max(0, s[-1] - 25 * MM))])
    mids = np.array(mids)
    tree = cKDTree(roots); out, used = [], []
    hlt = cKDTree(hl[:, :1])
    for side in (-1, 1):
        sx = side * tips[:, 0]
        win = (sx > FRAME_WIN[0] * MM) & (sx < FRAME_WIN[1] * MM) & (tips[:, 1] < -30 * MM) & (tips[:, 2] < tz - 0.05 * W) & (tips[:, 2] > tz - 0.5 * W)
        if win.sum() >= 20:
            via = [np.median(mids[win], 0), np.median(tips[win], 0)]
        else:                                            # (too few on this side: the other side's, mirrored about x = 0)
            w2 = ((-sx) > FRAME_WIN[0] * MM) & ((-sx) < FRAME_WIN[1] * MM) & (tips[:, 1] < -30 * MM) & (tips[:, 2] < tz - 0.05 * W) & (tips[:, 2] > tz - 0.5 * W)
            via = [np.median(mids[w2], 0) * [-1, 1, 1], np.median(tips[w2], 0) * [-1, 1, 1]]
        drawn = side in DRAWN_LOCK and front is not None
        if drawn:
            via = []
            for (x, z) in DRAWN_LOCK[side][1:]:
                q = np.array([x * MM, 0.0, z * MM]); fy = front(q[0], q[2])
                q[1] = fy - 1.0 * MM; via.append(q)
        dv = (tz - via[-1][2]) / W
        for j, rm in enumerate(DRAWN_ROOT_MM if drawn else FRAME_ROOT_MM):
            x0 = xs + side * rm * MM
            c = hl[hlt.query([[x0]])[1][0]]
            c = roots[tree.query(c)[1]]
            idx = [i for i in tree.query(c, k=3 * FS.LOCK_HAIRS)[1] if i not in used][:FS.LOCK_HAIRS]
            used += idx
            ctrl = [c] + [v + (np.array([side * j * 2 * MM, -j * 1.0 * MM, -j * 2 * MM]) if drawn else np.array([side * j * 4 * MM, 0, -j * 3 * MM])) for v in via]
            ctrl += [np.array([side * (lx * W + rng.normal(0, 3) * MM), ly * MM, tz - lz * W]) for (lx, lz), ly in zip(FS.LOCK_LINE, FS.LOCK_Y_MM) if lz > dv + 0.08]
            ctrl[-1][2] += j * FS.LOCK_STAGGER * W / 2 + rng.random() * 0.03 * W
            for q in ctrl[1:]:
                fy = skin.front_y(q[0], q[2])
                if fy is not None:
                    q[1] = min(q[1], fy - FS.LOCK_OFF_MM * MM)
            C = np.array(ctrl)
            tck, _ = splprep(C.T, s=0, k=3)
            L = FS._resample(np.array(splev(np.linspace(0, 1, 800), tck)).T, STEP_MM * MM)
            ramp = np.minimum(1, np.linspace(0, 1, len(L)) * 6) * FS.LOCK_OFF_MM * MM
            if drawn:                                   # over the swept hair: on its front surface, not through it
                for k in range(len(L)):
                    fy = front(L[k, 0], L[k, 2])
                    if np.isfinite(fy):
                        L[k, 1] = min(L[k, 1], fy - 1.0 * MM)
            for _ in range(6):
                L = skin.clear(L, np.maximum(ramp, 0.5 * MM))
                for _ in range(15):
                    L[1:-1] = 0.25 * L[:-2] + 0.5 * L[1:-1] + 0.25 * L[2:]
            if drawn:
                # b46 (John, side view: "bad bend"): below the brow the line went back 13 mm toward the ear and forward
                # again (turns of 13 to 18 deg per 4 mm at z 89 to 121 mm): the drawn point at the brow's end sat on the
                # face's side while the lock line runs in front of it. The line below the forehead is low-passed
                # (LOCK_SMOOTH passes, about a 15 mm wavelength) and held off the skin again.
                k0 = int(np.argmax(L[:, 2] < tz - 0.15 * W))
                # (held off the skin by a radial push, which is smooth along the line; skin.clear pushes each point
                # to its own nearest skin point and turned the line 40 deg in 4 mm at the temple)
                for _ in range(4):
                    for _ in range(LOCK_SMOOTH // 4):
                        L[k0:-1] = 0.25 * L[k0 - 1:-2] + 0.5 * L[k0:-1] + 0.25 * L[k0 + 1:]
                    L[k0:] = skin.onto(L[k0:], np.full(len(L) - k0, FS.LOCK_OFF_MM * MM), push_only=True)
            frame_locks.centres[(side, j)] = L.copy()
            T = np.gradient(L, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
            nrm = np.cross(T, np.array([0, 0, 1.0])); nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-12
            bi = np.cross(T, nrm)
            s_ = np.linspace(0, 1, len(L))[:, None]; t_mm = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))] / MM
            w = _ss(1 - t_mm / (25.0 if drawn else 12.0))[:, None]
            if drawn:
                frame_locks.wisps[(side, j)] = make_wisps(L, skin, rng)
            for h in idx:
                if drawn:
                    Wp, acr, kp = frame_locks.wisps[(side, j)][rng.integers(WISPS_PER_LINE)]
                    P = wisp_hair(Wp, acr, kp, skin, rng)
                    w = _ss(1 - np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] / (25 * MM))[:, None]
                    out.append(P + (roots[h] - P[0]) * w)
                    continue
                o = rng.normal(0, 0.5, 2) * FS.LOCK_W_MM * MM * 1.6          # (wider at the top: the lock is the bangs' edge there)
                P = L + (nrm * o[0] + bi * o[1] * 0.4) * (1 - 0.75 * s_)
                P = P + (roots[h] - P[0]) * w
                out.append(P)
    return out, np.array(used)


def lift_smooth(H, surf, skin_pts):
    """b35 with the Sheet's smooth lift and the framing locks drawn out of the front hair (frame_locks)."""
    L = SF.landmarks(surf); FS.TRICHION_Z = float(L['trichion'][2])
    skin = FS.Skin(skin_pts); c = skin.c
    roots = H['cap'][:, 0]
    hl = FS._hairline_roots(roots); sh = Sheet(hl)
    out = {}; rep = {}
    for nm in ('cap', 'under', 'free'):
        A = H[nm].copy(); n = 0
        for i in range(len(A)):
            ok = np.isfinite(A[i]).all(1); p = A[i][ok]
            if len(p) < 3:
                continue
            h = sh.h_mm(p)
            if h.max() < 0.3:
                continue
            A[i][ok] = _rise(p, c, h, float(h[0])); n += 1
        out[nm] = A; rep['lifted_' + nm] = n
    Lk, ui = frame_locks(out['cap'], roots, hl, skin)
    Lk = [_rise(p, c, sh.h_mm(p), float(sh.h_mm(p[:1])[0])) for p in Lk]
    used = np.zeros(len(roots), bool); used[ui] = True
    out['cap'] = out['cap'][~used]
    n = max(len(p) for p in Lk); A = np.full((len(Lk), n, 3), np.nan)
    for i, p in enumerate(Lk):
        A[i, :len(p)] = p
    out['locks'] = A
    rep.update(lock_hairs=len(Lk), cap=len(out['cap']))
    return out, rep


# b35's lift, smoothed (John 2026-12-07: "what did you do right there, that's a proper lift, just needs to be smoother").
# The same lift: each existing front hair keeps its root, stands up on the scalp normal (90 deg, half-off base),
# turns over a quarter circle of R (17.5 mm by the part, the 35 mm round brush, radius_mm by distance from the part,
# faded back from the hairline), then eases back into its own line over TOP_EASE_MM. What made b35 rough (d08) and
# what changes:
#  1. each root took its own normal from 6 mm of skin, so neighbours rose at different angles: the normal is now
#     averaged over the roots within NORMAL_SMOOTH_MM (gaussian);
#  2. the quarter circle was drawn straight along the root's tangent plane and the lane picked up again R along it,
#     a kink 18 mm along: the circle is now a height profile over the hair's own line, h(t) = sqrt(R^2 - (R - t)^2)
#     for t < R (vertical at the root, level at t = R, where the ease starts level too), so the rise follows the head;
#  3. the push turns from the smoothed root normal to the head's radial direction over the rise, never in one step.
NORMAL_SMOOTH_MM = 8.0          # DRAFT: about two root rows of the cap
STRAY_HALF_MM = 35.0            # the middle of the forehead either side of the part (John's "inner hairs in the middle")
STRAY_LEFT_MM = 15.0            # DRAFT: how far past the part (her left) the middle reaches
JOIN_W_MM = 8.0                 # DRAFT: the drawn lock's width where the hanging hairs join it (it carries the sweep's edge)


COMB_ON = False                 # EXPERIMENTAL, off: averaging shapes across neighbours (b45) halved the neighbour spread
                                # (p90 at 20 mm 3.2 -> 1.3 mm) but mixed hair across the part, flattened the lift on her
                                # left and roughened the outline (y -30: 2.0 -> 5.2 mm). Stopped after two tries.
COMB_SIGMA_MM = 4.0             # DRAFT: a comb's tooth spacing is 2 to 5 mm; one sigma of neighbours averaged
COMB_N = 48                     # samples along each hair for the average


def comb_smooth(cap, sel, roots, passes=2, step_mm=2.0):
    """Each hair's shape (points less its root, by millimetres along it) averaged with its neighbours' over the length
    they share; no rescaling (scaling an averaged, shorter path back to length pushed it off the scalp, b45 try 1)."""
    sh = {}
    for i in sel:
        ok = np.isfinite(cap[i]).all(1); p = cap[i][ok]
        if len(p) < 3:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.arange(0, s[-1], step_mm * MM)
        sh[i] = np.c_[[np.interp(t, s, p[:, j]) for j in range(3)]].T - p[0]
    ids = np.array(list(sh)); R = roots[ids]; tr = cKDTree(R)
    n = max(len(v) for v in sh.values())
    S = np.full((len(ids), n, 3), np.nan)
    for k, i in enumerate(ids):
        S[k, :len(sh[i])] = sh[i]
    m = np.isfinite(S[:, :, 0]); j6 = min(6, n - 1)
    D = np.nan_to_num(S[:, j6]); D /= np.linalg.norm(D, axis=1)[:, None] + 1e-12
    for _ in range(passes):
        S2 = S.copy()
        for k, r in enumerate(R):
            nb = np.array(tr.query_ball_point(r, 2.5 * COMB_SIGMA_MM * MM))
            nb = nb[(D[nb] @ D[k]) > 0.7]
            w = np.exp(-0.5 * (np.linalg.norm(R[nb] - r, axis=1) / (COMB_SIGMA_MM * MM)) ** 2)
            L = m[k].sum()
            W = w[:, None] * m[nb, :L]
            avg = (np.nan_to_num(S[nb, :L]) * W[:, :, None]).sum(0) / np.maximum(W.sum(0), 1e-12)[:, None]
            S2[k, :L] = avg
        S = S2
    out = cap.copy()
    for k, i in enumerate(ids):
        ok = np.isfinite(cap[i]).all(1); nn = ok.sum()
        q = roots[i] + S[k][m[k]]
        s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        t = np.linspace(0, s_[-1], nn)
        out[i] = np.nan; out[i, :nn] = np.c_[[np.interp(t, s_, q[:, j]) for j in range(3)]].T
    return out


def lift_existing_smooth(H, surf, skin_pts):
    L = SF.landmarks(surf); FS.TRICHION_Z = float(L['trichion'][2])
    H = dict(H); skin = FS.Skin(skin_pts); c = skin.c
    roots = H['cap'][:, 0]
    hl = FS._hairline_roots(roots)
    _, depth = FS.fringe_section(roots, hl)
    dep = depth / MM; d = np.abs(roots[:, 0] - FS.PART_X_MM * MM) / MM
    w = (1 - _ss((dep - LIFT_DEPTH_MM[0]) / (LIFT_DEPTH_MM[1] - LIFT_DEPTH_MM[0]))) * (1 - _ss((d - 0.6 * LIFT_SIDE_MM) / (0.4 * LIFT_SIDE_MM)))
    w[roots[:, 1] > 0.05] = 0
    Rm = radius_mm(d) * w
    used = np.zeros(len(roots), bool)
    sel = np.where(Rm >= MIN_R_MM)[0]
    N0 = np.array([_frame(skin, r) for r in roots[sel]])
    t = cKDTree(roots[sel]); N = np.zeros_like(N0)
    for k, r in enumerate(roots[sel]):
        nb = t.query_ball_point(r, 2 * NORMAL_SMOOTH_MM * MM)
        wt = np.exp(-0.5 * (np.linalg.norm(roots[sel][nb] - r, axis=1) / (NORMAL_SMOOTH_MM * MM)) ** 2)
        v = (N0[nb] * wt[:, None]).sum(0); N[k] = v / np.linalg.norm(v)
    cap = H['cap'].copy(); kinks = []
    for k, i in enumerate(sel):
        ok = np.isfinite(cap[i]).all(1); p = cap[i][ok]
        if len(p) < 3:
            continue
        R = float(Rm[i])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM
        hgt = np.where(s < R, np.sqrt(np.clip(R * R - (R - s) ** 2, 0, None)), R * (1 - _ss((s - R) / TOP_EASE_MM)))
        u = p - c; u /= np.linalg.norm(u, axis=1)[:, None]
        b = _ss(s / R)[:, None]
        dr = (1 - b) * N[k][None] + b * u; dr /= np.linalg.norm(dr, axis=1)[:, None]
        Q = p + dr * (hgt * MM)[:, None]
        # the same hair, the same length: the lift spends length, the tip ends sooner
        S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        tt = np.linspace(0, min(s[-1] * MM, S[-1]), len(p))
        cap[i][ok] = np.c_[[np.interp(tt, S, Q[:, j]) for j in range(3)]].T
    # the front layer combed smooth (John 2026-12-07 on b44, "smooth the front most layer of hair"): each lifted hair's
    # shape (its points less its root, at the same fractions of its length) becomes the gaussian average of its
    # neighbours' within COMB_SIGMA_MM, the way a comb lays neighbouring hairs together, so the layer reads as one
    # sheet instead of separate stringy clumps. Only neighbours heading the same way are averaged (the part stays).
    if COMB_ON:                                   # off: b45 (both tries) was worse than b44, see COMB_ON
        cap = comb_smooth(cap, sel, roots)
    P = cap.reshape(-1, 3); P = P[np.isfinite(P).all(1)]; P = P[P[:, 1] < 0]
    fxz = cKDTree(P[:, [0, 2]])
    def front(x, z):
        i = fxz.query_ball_point([x, z], 2.5 * MM)
        fs = skin.front_y(x, z)
        v = [P[i, 1].min()] if i else []
        if fs is not None:
            v.append(fs)
        return min(v) if v else np.nan
    # framing locks drawn out of the front hair (frame_locks), laid on the lifted hair
    Lk, ui = frame_locks(cap, roots, hl, skin, front=front)
    used[ui] = True
    # the hairs hanging below the drawn line, down the middle of the forehead (John on b41, "get rid of the inner hairs
    # in the middle"): on her right of the part they join the drawn lock (combed onto its line, each its own length,
    # so the lock is graduated and has the sweep's weight); on the other side of the part they go
    tz = FS.TRICHION_Z; xs = FS.PART_X_MM * MM
    dl = np.array(DRAWN_LOCK[-1]) * MM; o_ = np.argsort(dl[:, 0])
    def zline(x):                                    # past the part (her left), the middle's own edge: 20 mm under the hairline
        return np.where(x <= xs, np.interp(x, dl[o_, 0], dl[o_, 1]), tz - 6 * MM)     # (b43: a stray at 175 mm stayed at 20 mm)
    def hanging(A):
        m = np.zeros(len(A), bool)
        for i, p in enumerate(A):
            q = p[np.isfinite(p).all(1)]
            k = (q[:, 0] > dl[:, 0].min()) & (q[:, 0] < xs + STRAY_LEFT_MM * MM) & (q[:, 1] < -60 * MM) & (q[:, 2] < zline(q[:, 0]) - 4 * MM) & (q[:, 2] > tz - 120 * MM)
            m[i] = k.sum() > 3
        return m
    rng = np.random.default_rng(7)
    Lcs = {sd: [frame_locks.centres[(sd, j)] for j in range(len(DRAWN_ROOT_MM))] for sd in (-1, 1)}
    joined = []
    zh = Sheet(hl).zh
    Ws = {sd: [wv for j in range(len(DRAWN_ROOT_MM)) for wv in frame_locks.wisps[(sd, j)]] for sd in (-1, 1)}
    def comb_in(p, r0, sd=-1, v=None):
        Wp, acr, kp = Ws[sd][rng.integers(len(Ws[sd]))]
        L = Wp.copy()
        # the gap between the hairline and the lock (John on b47, "fill that gap with hair"): above the brow each joined
        # hair lies a share v of the way from the lock's line up to the hairline, on the front surface, so the joined
        # hairs make a sheet from the hairline down to the line; below the brow they all run into the lock
        if v is None:
            v = rng.random()
        f = _ss((L[:, 2] - GAP_BROW_Z_MM[0] * MM) / ((GAP_BROW_Z_MM[1] - GAP_BROW_Z_MM[0]) * MM))
        up = np.maximum(zh(L[:, 0]) - 2 * MM - L[:, 2], 0)
        # and the wedge under the part (John's second mark on b47, the hook at the part): the bare forehead between the
        # lock leaving the part and the hair on her left of it. Half the joined hairs drape below the lock's line there,
        # down to GAP_DOWN_MM under it at the part, fading out GAP_DOWN_FADE_MM along toward her temple.
        if rng.random() < 0.5:
            dn = GAP_DOWN_MM * MM * (1 - _ss(np.abs(xs - L[:, 0]) / (GAP_DOWN_FADE_MM * MM))) * f
            up = -dn
        L[:, 2] += v * f * up
        for k in np.where(np.abs(v * f * up) > 0.5 * MM)[0]:
            fy = front(L[k, 0], L[k, 2])
            if np.isfinite(fy):
                L[k, 1] = fy - 1.0 * MM
        for _ in range(20):
            L[1:-1] = 0.25 * L[:-2] + 0.5 * L[1:-1] + 0.25 * L[2:]
        # b50: on a wisp (wisp_hair), and the lock's full length: d13 found her left lock's joined hairs cut to their cap
        # length (median 71 mm), ending at the cheekbone; the hair goes on into the bun, so a lock drawn out of it is long
        P = wisp_hair(L, acr, kp, skin, rng)
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        # from its own root onto the lock's line over the first 25 mm
        i0 = int(np.argmin(np.linalg.norm(P - r0, axis=1)))
        P = P[i0:]; sl = sl[i0:] - sl[i0]
        wgt = (1 - _ss(sl / (25 * MM)))[:, None]
        return P + (r0 - P[0]) * wgt
    def sort(A, nm):
        hm = hanging(A); keep = np.ones(len(A), bool); n_j = n_r = 0
        for i in np.where(hm)[0]:
            p = A[i][np.isfinite(A[i]).all(1)]
            if p[0, 0] < xs and nm == 'cap':
                joined.append(comb_in(p, p[0])); n_j += 1
            keep[i] = False; n_r += 1
        return A[keep], n_j, n_r - n_j
    # her left framing section's hair: the front band of her left of the part (roots within LEFT_BAND_MM of the
    # hairline, out to LEFT_BAND_X_MM from the part), which ran straight back to the bun, combed into her left lock
    band = (~used & (roots[:, 1] < 0) & (roots[:, 0] > xs + 2 * MM) & (roots[:, 0] < xs + LEFT_BAND_X_MM * MM)
            & (depth <= LEFT_BAND_MM * MM) & (roots[:, 2] >= GAP_BROW_Z_MM[1] * MM))
    # b53 (d15): only the band above the temple. Her left hairline drops from 188 mm by the part to 136 mm at the
    # temple; hair rooted down there had to climb 20 to 50 mm to the lock's start and fold back (a 5 to 10 mm hairpin,
    # the braided look John circled twice). Above GAP_BROW_Z_MM[1] the roots sit beside the part, as on her right.
    for i in np.where(band)[0]:
        p = cap[i][np.isfinite(cap[i]).all(1)]
        if len(p) >= 3:
            # b50 (d13: 45 mm of hairline squeezed onto the lock lines in 25 mm twisted a rope at the part): each band
            # hair keeps its place in the sheet, rooted farther from the part, higher toward the hairline
            vv = float(np.clip((p[0, 0] - xs) / (LEFT_BAND_X_MM * MM), 0, 1)) * 0.9 + 0.1 * rng.random()
            joined.append(comb_in(p, p[0], 1, v=vv))
    used |= band
    rep_band = int(band.sum())
    capk = cap[~used]
    capk, j1, r1 = sort(capk, 'cap')
    # the lifted front hairs as a part of their own, so the render can clump them less (build.py REF['capfront'])
    lifted = np.zeros(len(roots), bool); lifted[sel] = True
    fr_keep = lifted[~used]
    hm_ = hanging(cap[~used])                        # (sort() dropped these rows: match its order)
    fr_keep = fr_keep[~hm_]
    out = dict(cap=capk[~fr_keep], capfront=capk[fr_keep], under=H['under'], free=H['free'])
    out['free'], j2, r2 = sort(H['free'], 'free')
    # b53 (John on b52: "get rid of the loose strands and the fuzz on the left behind the main lock"): the loose
    # strands hanging beside her right cheek, in front of the ear (y < FACE_LOOSE_Y_MM) from the jaw to the brow, go;
    # her right lock carries the face framing there alone, as on her left
    def by_cheek(p, sd=-1):
        q = p[np.isfinite(p).all(1)]
        m = (sd * q[:, 0] > 40 * MM) & (q[:, 2] > 40 * MM) & (q[:, 2] < 170 * MM) & (q[:, 1] < FACE_LOOSE_Y_MM * MM)
        return m.sum() > 3
    kf = np.array([not by_cheek(p) for p in out['free']], bool)
    out['free'] = out['free'][kf]; r2 += int((~kf).sum())
    # b54 (John on b53: "the right screen side has those wispy strands behind the lock while the left only has
    # fuzz"): behind her left lock the face-side hair is the reference's loose cards (part free, clumped into 5 mm
    # wisps); behind her right it was cap hair (8 mm clumps at 0.35 over a dense layer), which read as fuzz. Her
    # right cheek's cap hairs go, and her left's loose wisps are mirrored across the face's centre (x = 0) in their
    # place: panel 10's face framing is symmetric (measure.json, the lock line at 0.40 W either side)
    kc = np.ones(len(out['cap']), bool)              # b55: the cap hair by her right cheek stays (d16: it was not the fuzz)
    mir = np.array([p for p in out['free'] if by_cheek(p, 1)])
    if len(mir):
        mir = mir * np.array([-1.0, 1.0, 1.0])
        n = max(out['free'].shape[1], mir.shape[1])
        padf = lambda A: np.concatenate([A, np.full((len(A), n - A.shape[1], 3), np.nan)], 1) if A.shape[1] < n else A
        out['free'] = np.concatenate([padf(out['free']), padf(mir)])
    out['cap'] = out['cap'][kc]
    rep_cheek = dict(cap_cheek_removed=int((~kc).sum()), wisps_mirrored=len(mir))
    rep_stray = dict(joined_lock=j1, removed_cap=r1, removed_free=r2, left_band=rep_band, **rep_cheek)
    Lk = list(Lk) + joined
    r_under = H['under'][:, 0]
    ku = cKDTree(roots[used]).query(r_under)[0] >= 2.5 * MM
    out['under'] = H['under'][ku]
    # b55 (d16, John: the fuzz behind her right lock, raised three times): 128 hairs of the rooted inner layer, rooted
    # at her right sideburn, followed the reference's hanging card down past the jaw (tips at z 13 mm), a 12 x 25 mm
    # slab of fine hair at the cheek; on her left the same roots all run back to the bun. A sideburn hair that ends in
    # front of the ear, below UNDER_HANG_Z_MM and away from the bun, takes the line of the nearest-rooted hair of the
    # other side that does reach the bun, mirrored about x = 0 and eased from its own root over 25 mm.
    U = out['under'].copy(); ur = U[:, 0]
    ut = np.array([p[np.isfinite(p).all(1)][-1] for p in U])
    bun_c = np.median(ut[np.abs(ur[:, 0]) < 30 * MM], 0)          # where the layer's hair ends: at the bun
    hang = (ut[:, 1] < 20 * MM) & (ut[:, 2] < UNDER_HANG_Z_MM * MM) & (np.linalg.norm(ut - bun_c, axis=1) > 80 * MM) & (np.abs(ur[:, 0]) > 50 * MM)
    n_back = 0
    for sd in (-1, 1):
        hs = np.where(hang & (sd * ur[:, 0] > 0))[0]
        don = np.where(~hang & (sd * ur[:, 0] < 0))[0]
        if not len(hs) or not len(don):
            continue
        dt = cKDTree(ur[don] * np.array([-1.0, 1.0, 1.0]))
        for i in hs:
            q = U[don[dt.query(ur[i])[1]]]; q = q[np.isfinite(q).all(1)] * np.array([-1.0, 1.0, 1.0])
            sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            q = q + (ur[i] - q[0]) * (1 - _ss(sl / (25 * MM)))[:, None]
            q = skin.onto(q, np.full(len(q), 0.5 * MM), push_only=True); q[0] = ur[i]
            m = min(len(q), U.shape[1]); U[i] = np.nan; U[i, :m] = q[:m]; n_back += 1
    out['under'] = U; rep_stray['under_sideburn_to_bun'] = n_back
    n = max(len(p) for p in Lk); A = np.full((len(Lk), n, 3), np.nan)
    for i, p in enumerate(Lk):
        A[i, :len(p)] = p
    out['locks'] = A
    # b51 (John on b50, "research how to do locks properly in blender this is worse than previous"): the locks as
    # GUIDES for Blender's own hair tools, not as finished hairs. b49 placed every hair as a copy of one line (a rope),
    # b50 fanned twelve wisps 15 deg (all flyaways). Blender's workflow [Blender manual, Hair nodes: Interpolate Curves,
    # Clump Hair Curves; Blender Studio, "Procedural hair nodes"; XGen groom stacks: clump big, then small, then noise,
    # strays about 5%]: a few guide curves give the flow, Interpolate Curves shapes each hair from the guides nearest
    # its root, clump levels gather them, noise and a random trim finish. The hairs keep their own roots (no new hair).
    from scipy.interpolate import interp1d
    def resamp(P, n=LOCK_GUIDE_PTS):
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        return interp1d(sl, P, axis=0)(np.linspace(0, sl[-1], n))
    def sheet_guide(r0, sd, v, down=False):
        L = frame_locks.centres[(sd, 1)].copy()
        f = _ss((L[:, 2] - GAP_BROW_Z_MM[0] * MM) / ((GAP_BROW_Z_MM[1] - GAP_BROW_Z_MM[0]) * MM))
        up = np.maximum(zh(L[:, 0]) - 2 * MM - L[:, 2], 0)
        if down:
            up = -GAP_DOWN_MM * MM * (1 - _ss(np.abs(xs - L[:, 0]) / (GAP_DOWN_FADE_MM * MM))) * f
        L[:, 2] += v * f * up
        for k in np.where(np.abs(v * f * up) > 0.5 * MM)[0]:
            fy = front(L[k, 0], L[k, 2])
            if np.isfinite(fy):
                L[k, 1] = fy - 1.0 * MM
        for _ in range(20):
            L[1:-1] = 0.25 * L[:-2] + 0.5 * L[1:-1] + 0.25 * L[2:]
        below = np.where(L[:, 2] <= r0[2] - 3 * MM)[0]               # b53: joined below its root, never above (d15)
        i0 = int(below[np.argmin(np.linalg.norm(L[below] - r0, axis=1))]) if len(below) else int(np.argmin(np.linalg.norm(L - r0, axis=1)))
        P = L[i0:]; sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        return P + (r0 - P[0]) * (1 - _ss(sl / (25 * MM)))[:, None]
    lr = np.array([p[0] for p in Lk]); lside = np.array([np.sign(p[-1][0]) for p in Lk]).astype(int)
    grng = np.random.default_rng(51); G_, gs = [], []
    def ease_turn(L, k0, R):
        # 1-2-1 passes below the brow until the front view's least radius (10 mm baseline) reaches R, held off the skin
        def rmin(Q):                                 # over the turn at the temple only, z 90 to 170 mm (the tip's outward curl is the reference's)
            a, b, c = Q[:-2 * TURN_HALF:2, [0, 2]], Q[TURN_HALF:-TURN_HALF:2, [0, 2]], Q[2 * TURN_HALF::2, [0, 2]]
            A = np.linalg.norm(b - c, axis=1); B = np.linalg.norm(a - c, axis=1); C = np.linalg.norm(a - b, axis=1)
            s2 = (A + B + C) / 2; ar = np.sqrt(np.maximum(s2 * (s2 - A) * (s2 - B) * (s2 - C), 1e-18))
            r = A * B * C / (4 * ar); z = b[:, 1]
            m = (z > 90 * MM) & (z < 170 * MM)
            return r[m].min() / MM if m.any() else 1e9
        def rpt(Q):                                  # per point of Q, the 10 mm radius (1e9 outside the turn)
            r = np.full(len(Q), 1e9)
            aa, bb, cc = Q[:-2 * TURN_HALF, [0, 2]], Q[TURN_HALF:-TURN_HALF, [0, 2]], Q[2 * TURN_HALF:, [0, 2]]
            A = np.linalg.norm(bb - cc, axis=1); B = np.linalg.norm(aa - cc, axis=1); C = np.linalg.norm(aa - bb, axis=1); s2 = (A + B + C) / 2
            r[TURN_HALF:-TURN_HALF] = A * B * C / (4 * np.sqrt(np.maximum(s2 * (s2 - A) * (s2 - B) * (s2 - C), 1e-18)))
            r[(Q[:, 2] <= 90 * MM) | (Q[:, 2] >= 170 * MM)] = 1e9
            return r
        # A lock bridges a hollow instead of following it (a hair's bending stiffness spans concave skin: the
        # 4.5 mm a lone hair holds a shape over, many times over for a lock). Smoothing alone pulled the line into
        # the temple and the push off the skin put the corner back (her right: 22 -> 17 mm in 400 rounds), so where
        # the turn is still tighter than R the line stands farther off the skin, up to LOCK_BRIDGE_MM.
        L = L.copy(); r_in = rmin(L[k0:]); off = np.full(len(L) - k0, FS.LOCK_OFF_MM * MM)
        for it in range(400):
            if rmin(L[k0:]) >= R:
                break
            for _ in range(10):
                L[k0:-1] = 0.25 * L[k0 - 1:-2] + 0.5 * L[k0:-1] + 0.25 * L[k0 + 1:]
            off[rpt(L[k0:]) < R * MM] += 0.5 * MM
            for _ in range(10):
                off[1:-1] = 0.25 * off[:-2] + 0.5 * off[1:-1] + 0.25 * off[2:]
            off = np.clip(off, FS.LOCK_OFF_MM * MM, LOCK_BRIDGE_MM * MM)
            L[k0:] = skin.onto(L[k0:], off, push_only=True)
        Q = L[k0:]; aa, bb, cc = Q[:-2 * TURN_HALF:2, [0, 2]], Q[TURN_HALF:-TURN_HALF:2, [0, 2]], Q[2 * TURN_HALF::2, [0, 2]]
        A = np.linalg.norm(bb - cc, axis=1); B = np.linalg.norm(aa - cc, axis=1); C = np.linalg.norm(aa - bb, axis=1); s2 = (A + B + C) / 2
        r = A * B * C / (4 * np.sqrt(np.maximum(s2 * (s2 - A) * (s2 - B) * (s2 - C), 1e-18))); r[(bb[:, 1] <= 90 * MM) | (bb[:, 1] >= 170 * MM)] = 1e9
        print('lock turn: least radius %.0f -> %.0f mm in %d rounds, at x %.0f z %.0f; line z %.0f to %.0f' % (r_in, rmin(L[k0:]), it, *(bb[np.argmin(r)] / MM), Q[0, 2] / MM, Q[-1, 2] / MM))
        return L
    for sd in (-1, 1):
        L0 = frame_locks.centres[(sd, 1)]
        kb0 = max(1, int(np.where(L0[:, 2] < LOCK_EASE_FROM_Z_MM * MM)[0][0]))
        L = frame_locks.centres[(sd, 1)] = ease_turn(L0, kb0, LOCK_TURN_R_MM)
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
        below = np.where(L[:, 2] < GAP_BROW_Z_MM[0] * MM)[0]; kb = int(below[0])
        u = np.clip((sl - sl[kb]) / (sl[-1] - sl[kb]), 0, 1)
        _, B, _ = pt_frame(L, skin.c)
        rs = lr[lside == sd]; rt = cKDTree(rs)
        # b56 (d17, John on b55: "bad twist"): roots in order ACROSS the lock, along the binormal B the guides are
        # spread on (read at the line's point nearest each root), so guide k, the k-th offset, takes the k-th root and
        # no two guides cross. Ordered by distance from the part, the highest root at the part took the innermost line
        # and the four guides there crossed in their first 20 mm; Interpolate Curves then blended across them (a twist).
        jn = cKDTree(L).query(rs)[1]
        across = np.einsum('ij,ij->i', rs - L[jn], B[jn]); oa = np.argsort(across)
        ro = rs[oa]; ra = across[oa]
        for k in range(LOCK_GUIDES):
            # and each guide is the line moved across by its own root's place across the lock (within the old 24 mm
            # spread), so it starts beside its root instead of reaching over the others to a fixed offset
            kq = int((k + 0.5) / LOCK_GUIDES * (len(ro) - 1))
            acr = float(np.clip(ra[kq], -0.5 * (LOCK_GUIDES - 1) * LOCK_GUIDE_GAP_MM * MM, 0.5 * (LOCK_GUIDES - 1) * LOCK_GUIDE_GAP_MM * MM))
            Qg = L + B * (acr * (1 - LOCK_GUIDE_TAPER * u))[:, None]
            Qg = Qg + B * (grng.normal(0, LOCK_GUIDE_BOW_SD) * (sl[-1] - sl[kb]) * np.sin(np.pi * u))[:, None]
            Qg[kb:] = skin.onto(Qg[kb:], np.full(len(Qg) - kb, FS.LOCK_OFF_MM * MM), push_only=True)
            for _ in range(10):
                Qg[1:-1] = 0.25 * Qg[:-2] + 0.5 * Qg[1:-1] + 0.25 * Qg[2:]
            Qg = Qg[sl <= sl[kb] + grng.uniform(*LOCK_GUIDE_KEEP) * (sl[-1] - sl[kb])]
            # b53 (d15): each guide from a root of its own across this side's roots, joining the line at its nearest
            # point BELOW the root: a guide that joined above its root climbed and folded back (her left's hairpin)
            r0 = ro[kq]
            below = np.where(Qg[:, 2] <= r0[2] - 3 * MM)[0]
            i0 = int(below[np.argmin(np.linalg.norm(Qg[below] - r0, axis=1))]) if len(below) else 0
            Qg = Qg[i0:]; s2 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Qg, axis=0), axis=1))]
            G_.append(resamp(Qg + (r0 - Qg[0]) * (1 - _ss(s2 / (25 * MM)))[:, None])); gs.append(sd)
        # the sheet above the brow: guides rooted along the hairline where this side's lock hairs are rooted, each
        # farther from the part lying higher toward the hairline, all running into the lock below the brow
        far = rs[np.abs(rs[:, 0] - xs) > 8 * MM]
        if len(far) >= SHEET_GUIDES:
            o2 = np.argsort(np.abs(far[:, 0] - xs))
            for q in np.linspace(0.05, 0.95, SHEET_GUIDES):
                r0 = far[o2[int(q * (len(far) - 1))]]
                v = float(np.clip(np.abs(r0[0] - xs) / (LEFT_BAND_X_MM * MM), 0, 1))
                G_.append(resamp(sheet_guide(r0, sd, v))); gs.append(sd)
        if sd == -1:                                 # the wedge under the part (John on b47): two guides draped below the line
            near = rs[np.abs(rs[:, 0] - xs) <= 15 * MM]
            for q in (0.3, 0.7):
                if len(near) > 4:
                    r0 = near[np.argsort(near[:, 0])[int(q * (len(near) - 1))]]
                    G_.append(resamp(sheet_guide(r0, sd, 0.6, down=True))); gs.append(sd)
    out['lock_guides'] = np.array(G_); out['lock_guide_side'] = np.array(gs)
    out['lock_roots'] = lr; out['lock_root_side'] = lside
    out['lock_fly'] = (np.random.default_rng(52).random(len(lr)) < LOCK_FLY_SHARE)
    rep = dict(lifted=len(sel), lock_hairs=len(Lk), cap=len(out['cap']), R_mm_median=float(np.median(Rm[sel])), stray_removed=rep_stray)
    return out, rep
