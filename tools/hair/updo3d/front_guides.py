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
