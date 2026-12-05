"""The low chignon traced from the roots: every hair one unbroken curve from its follicle to its tip.

John, 2026-12-05: "Redo from scratch from the roots with no pulls or joins or anything, the proper method."
Nothing here is solved, pulled to a point, or stitched from pieces. Each section of the head is ONE volume that starts
as the scalp itself and is swept to the hair's ends (Yuksel, Schaefer and Keyser 2009, "Hair Meshes": a volume
extruded from the scalp in layers, each strand traced through it by keeping its own coordinates in the volume's
cross-section). A hair's place in the cross-section is fixed by where it is rooted, so neighbours on the scalp stay
neighbours all the way to the tips and no two parts of a hair are ever built apart and joined.

A section's volume has three stretches, one after the other on the same curve:

  fan    the hair brushed over the head toward the section's gathering point. A hair runs the great circle from its
         root to its own slot in the bundle, at a height over the skin equal to the hair rooted under it: with roots
         spread evenly, hair rooted between ring d and its own root d_i, over an arc that narrows as d, is
         K (d_i^2 - d^2) / d thick (area kept: K = scalp density x a hair's area / (2 x packing)).
  slot   the bundle's cross-section at the gathering point. The middle third is a ponytail: hair arrives from all
         round and turns out of the head, so the hair that lay on top (rooted farthest) is at the tail's outside and
         each hair keeps the side it came from. A side piece is a sheet brushed back: its slot keeps the sheet's order
         across (upper roots above) and through (far roots on top).
  rope   the bundle twisted about its centre line (the cross-section turns as it runs), laid as the coil (middle) or
         run along the head and wrapped round the coil (sides), thinning as its hairs end.

The hairdressing order is ghd's "twisted low knot" (steps 6 to 11: the head in three, the middle tied and coiled, each
side split in two, the four pieces twisted and taken over or under the knot) with Red Seal / Modern Salon's chignon as a
coil pinned flat against the head. Sources and measured values are named at each constant; unsourced values say DRAFT.

    python3 tools/hair/chignon_roots.py HEAD GATHER OUT [--cache DIR] [--field-cache DIR] [--quick] [--no-render]

GATHER supplies only the roots (the first point of each hair), the hairs each stands for, the tie's place and the
loose face-framing hair that stays out of the knot. Stages cached: cr-headgrid, cr-middle, cr-sides.
"""
import inspect
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'solvers', 'hair')]
import band_gather as BGa  # noqa: E402
import lock_rods as LR  # noqa: E402

MM = BGa.MM
HC = BGa.HEAD_C
A_HAIR_MM2 = LR.HAIR_AREA * 1e6     # a hair's cross-section, mm2 (lock_rods: 70 micron hair)
HAIR_MM = 484.0                     # the cut length (John's 47.5 cm plus the root's rise; band_twist.HAIR_MM)
PHI_HEAD = 0.30                     # DRAFT: hair brushed sleek on the head, between loose (0.165) and the elastic (0.5)
PHI_TIE = 0.5                       # pull_solve.TIE_PACKING: the elastic
PHI_KNOT = 0.30                     # MEASURED on our own solved rope: lay 10 (John's baseline) settled at 0.309 once twisted and pinned
TILT_DEG = 20.0                     # DRAFT: each side piece's loop leans this far from the knot's axis
LOOP_W_MM = 27.0                    # MEASURED on reference-chignon5: the knot's loops are 30.7, 23.1 and 24.6 mm wide (mean 26)
LOOP_LAT_DEG = (24.0, 36.0, 48.0, 60.0)     # DRAFT: how far up the knot each piece's loop lies, in the order laid (the lowest clears the skin)
LOOP_LEAN_DEG = (60.0, 150.0, 240.0, 330.0)  # DRAFT: which way each loop's axis leans, a quarter turn apart so the loops cross
PSI_MAX_DEG = 80.0                  # DRAFT: the bands stop this far up the knot (higher, a hair would wind a circle under 8 mm)
RHO_MIN_MM = 8.0                    # DRAFT: no hair winds a tighter circle than this
S0 = 0.2                            # DRAFT: the core's inner fifth left to the elastic and the tail's root
SIDE_OVER_MM = 2.0                  # DRAFT: a side sheet lies this far over the hair it is brushed across
SPIN = 1.0                          # hair from her left goes over the knot, from her right under it (reference-chignon5; ghd steps 9 to 11)
BASE_MM = 1.0                       # DRAFT: the lowest hair's height over the skin
STEP_MM = 2.0
KF = 40                             # points of a hair's way over the head
# ghd steps 9 to 11: the order the four side pieces are laid onto the knot
STRANDS = ('side_l_rear', 'side_l_front', 'side_r_rear', 'side_r_front')


def sm(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- the head as a radius by direction (built once)
_GRID = {}


def head_grid(head):
    """The head's radius from HC on a 1 degree grid of directions (band_gather.head_r, tabulated: a tree query for every
    point of every hair took minutes)."""
    BGa._HR['path'] = head
    th = np.radians(np.arange(0.0, 180.5, 1.0)); ph = np.radians(np.arange(-180.0, 181.0, 1.0))
    T, P = np.meshgrid(th, ph, indexing='ij')
    u = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    return BGa.head_r(HC + u * 0.5).reshape(T.shape)


def head_r(u):
    """Radius of the skin along unit directions u (..., 3), bilinear on the grid."""
    g = _GRID['g']; sh = u.shape[:-1]; u = u.reshape(-1, 3)
    t = np.degrees(np.arccos(np.clip(u[:, 2], -1, 1))); p = np.degrees(np.arctan2(u[:, 1], u[:, 0])) + 180.0
    t0 = np.clip(np.floor(t).astype(int), 0, 179); p0 = np.clip(np.floor(p).astype(int), 0, 359)
    ft, fp = t - t0, p - p0
    r = (g[t0, p0] * (1 - ft) * (1 - fp) + g[t0 + 1, p0] * ft * (1 - fp) + g[t0, p0 + 1] * (1 - ft) * fp + g[t0 + 1, p0 + 1] * ft * fp)
    return r.reshape(sh)


def on_head(P, h_mm):
    """Points carried along their direction from HC to h_mm over the skin."""
    u = unit(np.asarray(P, float) - HC)
    return HC + u * (head_r(u) + np.asarray(h_mm) * MM)[..., None]


def height_mm(P):
    d = np.asarray(P, float) - HC; r = np.linalg.norm(d, axis=-1)
    return (r - head_r(d / r[..., None])) / MM


def slerp(u0, u1, f):
    """Great-circle points between unit directions: u0, u1 (N, 3), f (K,) -> (N, K, 3)."""
    om = np.arccos(np.clip((u0 * u1).sum(1), -1, 1))[:, None]; so = np.sin(om)
    ok = so > 1e-6
    a = np.where(ok, np.sin((1 - f)[None] * om) / np.where(ok, so, 1), (1 - f)[None])
    b = np.where(ok, np.sin(f[None] * om) / np.where(ok, so, 1), f[None])
    return unit(a[..., None] * u0[:, None] + b[..., None] * u1[:, None])


def wrank(x, w):
    """Each value's weighted rank in (0, 1]."""
    o = np.argsort(x, kind='stable'); c = np.cumsum(w[o]) / w.sum(); r = np.empty(len(x)); r[o] = c
    return r


def wpct(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(c, q), len(x) - 1)])


def disc(u, v):
    """The square [-1, 1]^2 onto the unit disc, areas kept (Shirley and Chiu 1997, concentric map)."""
    r = np.where(np.abs(u) > np.abs(v), u, v)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(np.abs(u) > np.abs(v), (np.pi / 4) * v / u, np.pi / 2 - (np.pi / 4) * u / v)
    t = np.nan_to_num(t)
    return r * np.cos(t), r * np.sin(t)


# ---------------------------------------------------------------- the knot: one solid, every hair wound on its own circle
def pile_fn(roots, w, apex):
    """The brushed hair's pile over the head for a section fanned toward apex: hair rooted between ring d and its own
    root d_i, over an arc that narrows as d, is K (d_i^2 - d^2) / d thick. Returns d_i (mm) and K."""
    u0, ua = unit(roots - HC), unit(apex - HC)
    Ra = float(head_r(ua[None])[0]) / MM
    di = np.arccos(np.clip(u0 @ ua, -1, 1)) * Ra
    D = wpct(di, w, 0.95)
    e1 = unit(np.cross([0, 0, 1.0], ua)); e2 = np.cross(ua, e1)
    az = np.degrees(np.arctan2((u0 - ua) @ e2, (u0 - ua) @ e1))
    span = np.radians(10.0 * len(np.unique(np.floor(az[di > 0.15 * D] / 10.0))))
    K = w.sum() * A_HAIR_MM2 / PHI_HEAD / (span * D * D / 2.0) / 2.0
    return di, K, D, Ra


def finish(pts):
    """One hair as a single polyline: evenly stepped, smoothed as one curve from root to tip, cut to length."""
    out = []; kink = []
    for p in pts:
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1); p = p[np.r_[True, seg > 1e-9]]
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM
        q = np.arange(0, t[-1], STEP_MM)
        p = np.stack([np.interp(q, t, p[:, j]) for j in range(3)], 1)
        for _ in range(12):
            p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM
        p = p[:max(int(np.searchsorted(t, HAIR_MM)), 2)]
        d = unit(np.diff(p, axis=0))
        kink.append(float(np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1))).max()) if len(d) > 1 else 0.0)
        out.append(p)
    return out, np.array(kink)


def arclen_mm(P):
    return np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1) / MM


def frame(tie, nrm):
    n = unit(nrm); up = np.array([0, 0, 1.0]); up = unit(up - n * (up @ n)); ac = np.cross(n, up)        # ac: toward her left (+x)
    return dict(n=n, up=up, ac=ac, tie=tie)


def polar(Fr, r_mm, th, z_mm):
    """A point of the knot: r from the tie at angle th in the knot's plane (0 = her left, 90 degrees = up), z over the skin."""
    q = Fr['tie'] + (np.asarray(r_mm) * MM)[..., None] * (np.cos(th)[..., None] * Fr['ac'] + np.sin(th)[..., None] * Fr['up'])
    return on_head(q, z_mm)


def knot(roots, w, sec, Fr, log):
    """Every tied hair, root to tip.

    The knot is one solid: half an ellipsoid on the head round the tie, its volume the hair's own (each hair's length
    left at the knot x its area / PHI_KNOT). A hair's place in it is a circle round the knot's axis (radius, height),
    places spread evenly through the volume, and the hair winds that circle until its length ends.

    The middle third (tied first: ghd step 6) fills the core: it fans to the elastic as a ponytail, turns out of the
    head through it and swirls out to its circle. The four side pieces fill the outside as four bands, rim to top in
    the order they are laid (ghd steps 9 to 11). A side piece is NOT gathered before the knot (John, 2026-12-05: "the
    full section of hair from the sides, not just one tiny lock connecting"): each hair runs from its root straight to
    the point where its line touches its own circle, so the section reaches the knot as a sheet at its full width and
    lays onto it like a belt onto a spool. Wound counter to the clock seen from her left-up, hair from her left goes over
    the knot and hair from her right under it, as in the photo."""
    tie = Fr['tie']; ua = unit(tie - HC); u0 = unit(roots - HC); N = len(w)
    Ra = float(head_r(ua[None])[0]) / MM
    g = np.arccos(np.clip(u0 @ ua, -1, 1)) * Ra                                   # root to tie over the head, mm
    b = np.arctan2((u0 - ua) @ Fr['up'], (u0 - ua) @ Fr['ac'])                    # its bearing in the knot's plane
    mid = sec == 'middle'
    # ---- the core: the middle third as a ball centred on the tie, its size from that hair's own volume (length left =
    # cut length less the way over the head, about g). A ball on a head touches it at the tie and stands clear of it at
    # its sides (the undercut), so the hair fills it down to the skin: from sin(psi) = -r / (2 x head radius) to PSI_MAX.
    rem0 = np.clip(HAIR_MM - g, 50, None)
    Vm = float((w * rem0)[mid].sum() * A_HAIR_MM2 / PHI_KNOT)                     # mm3
    sin_max = float(np.sin(np.radians(PSI_MAX_DEG)))
    Rc = 40.0
    for _ in range(30):
        Rc = float((Vm / ((2 * np.pi / 3) * (1 - S0 ** 3) * (sin_max + 0.75 * Rc / (2 * Ra) - 0.03))) ** (1 / 3))
    q_m = wrank(g[mid], w[mid])                                                   # the far-rooted hair (the tail's outside) on the outer shells
    ref = np.arctan2((w[mid] * np.sin(b[mid])).sum(), (w[mid] * np.cos(b[mid])).sum())
    rel = (b[mid] - ref + np.pi) % (2 * np.pi) - np.pi
    c_m = wrank(rel, w[mid])
    Sm = (S0 ** 3 + q_m * (1 - S0 ** 3)) ** (1 / 3); lo = -Sm * Rc / (2 * Ra) + 0.03
    sp = lo + c_m * (sin_max - lo)
    rho_m = np.maximum(Sm * Rc * np.sqrt(1 - sp ** 2), RHO_MIN_MM); zc_m = Sm * Rc * sp
    tie_h = float(height_mm(tie[None])[0])
    flat = lambda r, th, z: tie + ((np.asarray(r) * np.cos(th))[..., None] * Fr['ac'] + (np.asarray(r) * np.sin(th))[..., None] * Fr['up'] + np.asarray(z)[..., None] * Fr['n']) * MM
    f = np.linspace(0, 1, KF)
    pts = [None] * N; rem = np.zeros(N); kpts = []
    # ---- the middle third: ponytail fan to the elastic, out of the head, swirled out to its circle
    im = np.where(mid)[0]; Wm = w[mid].sum()
    r_tie = float(np.sqrt(Wm * A_HAIR_MM2 / PHI_TIE / np.pi)); cap = 2 * r_tie
    di, K, D, _ = pile_fn(roots[mid], w[mid], tie); rho0 = K * D * D / cap
    phi = ref + 2 * np.pi * (c_m - 0.5); rs = r_tie * np.sqrt(q_m)
    slot = polar(Fr, rs, phi, BASE_MM + q_m * cap)
    U = slerp(u0[mid], unit(slot - HC), f); d = np.arccos(np.clip(U @ ua, -1, 1)) * Ra
    h = BASE_MM * sm(0, 0.08, f)[None] + K * np.clip(di[:, None] ** 2 - d ** 2, 0, None) / (d + rho0)
    gbl = sm(0.55, 1.0, f)[None]; h = h * (1 - gbl) + (BASE_MM + q_m * cap)[:, None] * gbl
    Pm = HC + U * (head_r(U) + h * MM)[..., None]
    lm = arclen_mm(Pm)
    for n_, i in enumerate(im):
        rem[i] = HAIR_MM - lm[n_]
        al = np.linspace(0, 1, 60) ** 0.7 * 1.5 * np.pi                           # the swirl out of the elastic
        r1 = rs[n_] * (1 - sm(0, np.pi / 2, al)); r2 = rho_m[n_] * sm(0, 1.5 * np.pi, al)
        zs = BASE_MM + q_m[n_] * cap - tie_h
        z = zs + (zc_m[n_] + cap - zs) * sm(0, 0.5 * np.pi, al) - cap * sm(0.6 * np.pi, 1.5 * np.pi, al)
        th = phi[n_] + SPIN * al
        xy = r1[:, None] * np.array([np.cos(phi[n_]), np.sin(phi[n_])]) + r2[:, None] * np.c_[np.cos(th), np.sin(th)]
        sw = tie + (xy[:, :1] * Fr['ac'] + xy[:, 1:] * Fr['up'] + z[:, None] * Fr['n']) * MM
        na = max(int(rem[i] / STEP_MM), 2); a2 = 1.5 * np.pi + np.arange(1, na) * STEP_MM / rho_m[n_]
        wind = flat(np.full(len(a2), rho_m[n_]), phi[n_] + SPIN * a2, np.full(len(a2), zc_m[n_]))
        pts[i] = np.vstack([Pm[n_], sw[1:], wind]); kpts.append(wind[::8])
    # ---- the side pieces: each a loop on the core. The photo's knot is three visible loops 23 to 31 mm wide lying
    # across one another off-centre (reference-chignon5: loop1 30.7, loop2 23.1, loop3 24.6 mm), not one smooth dome
    # (cr 4, self). A piece's loop is a band LOOP_W wide round its own axis, leaned from the knot's, thickest along its
    # middle (a lens: area = the piece's hair / PHI_KNOT). It lies on whatever is under it there: the core plus the
    # loops laid before it (draped, no air between layers), and on itself once it has gone round.
    hw = 0.5 * LOOP_W_MM / (Rc + 5.0)                                             # the band's half-width as an angle on the ball
    xt = np.linspace(-1, 1, 201); ct = (3 * xt - xt ** 3 + 2) / 4.0                # the lens's share across the band
    # What a loop lies on is read from the hair already laid, not from a formula: a field of the knot's outer radius by
    # direction from the tie (2 degree cells), raised by each piece's own points once it is laid and blurred over a
    # loop's half-width. A formula summed the loops even where they did not overlap and left arches of air (cr 5, self).
    from scipy.ndimage import gaussian_filter, maximum_filter
    CELL = 2.0; nla, nlo = int(180 / CELL), int(360 / CELL)
    surf = np.full((nla, nlo), Rc)
    def cell(u_):
        la = np.degrees(np.arcsin(np.clip(u_ @ Fr['n'], -1, 1))); lo_ = np.degrees(np.arctan2(u_ @ Fr['up'], u_ @ Fr['ac']))
        return np.clip(((la + 90) / CELL).astype(int), 0, nla - 1), (((lo_ + 180) / CELL).astype(int)) % nlo
    def under(u_):
        a_, b_ = cell(u_); return surf[a_, b_] - Rc
    def raise_surf(P_):
        v_ = (P_ - tie) / MM; r_ = np.linalg.norm(v_, axis=1); a_, b_ = cell(v_ / r_[:, None])
        new = np.zeros_like(surf); np.maximum.at(new, (a_, b_), r_)
        new = maximum_filter(new, size=3, mode=('nearest', 'wrap'))
        sig = 0.5 * np.degrees(hw) / CELL
        wts = gaussian_filter((new > 0).astype(float), sig, mode=('nearest', 'wrap')); val = gaussian_filter(new, sig, mode=('nearest', 'wrap'))
        sm_ = np.where(wts > 0.05, val / np.maximum(wts, 1e-9), 0)
        surf[:] = np.maximum(surf, np.where(wts > 0.25, sm_, 0))
    raise_surf(np.concatenate(kpts))
    bands = []; srep = {}
    for j, k in enumerate(STRANDS):
        ii = np.where(sec == k)[0]; wi = w[ii]
        e = np.cos(np.radians(LOOP_LEAN_DEG[j])) * Fr['ac'] + np.sin(np.radians(LOOP_LEAN_DEG[j])) * Fr['up']
        ax = np.cos(np.radians(TILT_DEG)) * Fr['n'] + np.sin(np.radians(TILT_DEG)) * e
        e1 = unit(Fr['ac'] - (Fr['ac'] @ ax) * ax); e2 = Fr['up'] - (Fr['up'] @ ax) * ax; e2 = unit(e2 - (e2 @ e1) * e1)
        lat0 = np.radians(LOOP_LAT_DEG[j])
        T = 1.5 * wi.sum() * A_HAIR_MM2 / PHI_KNOT / (2 * hw * (Rc + 5.0))        # the lens's thickness along its middle, mm

        # a hair's place in the band: across it, the hair whose line passes farther from the tie takes the wider circle
        pv = (roots[ii] - tie) / MM; px, py = pv @ e1, pv @ e2; gp = np.hypot(px, py); bp = np.arctan2(py, px)
        bm = np.arctan2((wi * np.sin(bp)).sum(), (wi * np.cos(bp)).sum())
        c = wrank(SPIN * np.sin(bp - bm) * gp, wi); q = wrank(g[ii], wi)
        x = np.interp(1 - c, ct, xt); lat = lat0 + x * hw; L = 1 - x ** 2
        r0 = Rc + L * T * q
        th_t = bp + SPIN * np.arccos(np.clip(r0 * np.cos(lat) / np.maximum(gp, 1e-6), 0, 1))       # where its line touches its circle
        dirs = lambda th_, lat_: np.sin(lat_)[..., None] * ax + np.cos(lat_)[..., None] * (np.cos(th_)[..., None] * e1 + np.sin(th_)[..., None] * e2)
        ut = dirs(th_t, lat); r_t = r0 + under(ut)
        tgt = tie + ut * (r_t * MM)[:, None]; h_t = height_mm(tgt)
        di, K, D, _ = pile_fn(roots[ii], wi, tie); rho0 = K * D * D / (2 * r_tie)
        U = slerp(u0[ii], unit(tgt - HC), f); d = np.arccos(np.clip(U @ ua, -1, 1)) * Ra
        h = BASE_MM * sm(0, 0.08, f)[None] + SIDE_OVER_MM * sm(0.05, 0.4, f)[None] + K * np.clip(di[:, None] ** 2 - d ** 2, 0, None) / (d + rho0)
        # over the knot the sheet lies on what is there (the core and the loops under it), not on a shell of its own
        G0 = HC + U * head_r(U)[..., None]; v3 = (G0 - tie) / MM
        vx = v3 - (v3 @ Fr['n'])[..., None] * Fr['n']; dp = np.linalg.norm(vx, axis=-1)
        ug = unit(vx + np.sqrt(np.clip(Rc ** 2 - dp ** 2, 0, None))[..., None] * Fr['n'])
        rs_ = Rc + under(ug) + 1.0 + 2.0 * q[:, None]
        sh = np.sqrt(np.clip(rs_ ** 2 - dp ** 2, 0, None)) + dp ** 2 / (2 * Ra) + tie_h
        near = np.linalg.norm(v3, axis=-1) < rs_ + 5.0                            # only by the knot: across the front of the head dp is small too (cr 5: a spike off the forehead)
        h = np.where(near & (dp < rs_), np.maximum(h, sh), h)
        gb = sm(0.8, 1.0, f)[None]; h = h * (1 - gb) + h_t[:, None] * gb
        Ps = HC + U * (head_r(U) + h * MM)[..., None]
        ls = arclen_mm(Ps); rem[ii] = HAIR_MM - ls
        # the sheet's width where it meets the knot (the core's rim)
        bU = np.array([np.arctan2(vx[n_, kk] @ Fr['up'], vx[n_, kk] @ Fr['ac']) for n_, kk in enumerate(np.argmax(dp < Rc + 10, axis=1))])
        o_ = np.argsort((bU - np.median(bU) + np.pi) % (2 * np.pi) - np.pi); bs = ((bU - np.median(bU) + np.pi) % (2 * np.pi) - np.pi)[o_]
        cw_ = np.cumsum(wi[o_]) / wi.sum()
        arc = float(bs[np.searchsorted(cw_, 0.95)] - bs[np.searchsorted(cw_, 0.05)]) * (Rc + 10)
        circ = 2 * np.pi * (Rc + T / 2) * np.cos(lat0)
        kp_j = []
        for n_, i in enumerate(ii):
            rho_i = r0[n_] * np.cos(lat[n_])
            na = max(int(rem[i] / STEP_MM), 2); a2 = np.arange(1, na) * STEP_MM / rho_i
            uu = dirs(th_t[n_] + SPIN * a2, np.full(len(a2), lat[n_]))
            rr = Rc + under(uu) + L[n_] * T * (q[n_] + np.minimum(a2 / (2 * np.pi), 2.0)) + 0.5   # on what is under it; round again, on itself
            Q = tie + uu * (rr * MM)[:, None]; hq = height_mm(Q)
            Q = np.where((hq < BASE_MM)[:, None], on_head(Q, BASE_MM), Q)
            pts[i] = np.vstack([Ps[n_], Q]); kp_j.append(Q[::4])
        raise_surf(np.concatenate(kp_j)); kpts += kp_j
        bands.append(dict(ax=ax, lat0=lat0, T=T))
        srep[k] = dict(loop_wide_mm=LOOP_W_MM, photo_loops_mm=[30.7, 23.1, 24.6], loop_thick_mm=round(T, 1), up_the_knot_deg=LOOP_LAT_DEG[j], leans_toward_deg=LOOP_LEAN_DEG[j],
                       sheet_width_at_rim_mm=round(arc, 0), reach_mm_p50=round(wpct(g[ii], wi, 0.5), 0),
                       length_at_knot_mm_p5_p50_p95=[round(wpct(rem[ii], wi, x_), 0) for x_ in (0.05, 0.5, 0.95)],
                       turns_wound_p50=round(wpct(rem[ii], wi, 0.5) / circ, 2))
        log(k + ' ' + json.dumps(srep[k]))
    paths, kink = finish(pts)
    # the knot as built: its points past each hair's way over the head
    kp = np.concatenate(kpts); kv = (kp - tie) / MM
    across = 2 * float(np.percentile(np.linalg.norm(kv - (kv @ Fr['n'])[:, None] * Fr['n'], axis=1), 99))
    proud = float(np.percentile(kv @ Fr['n'], 99)) + tie_h
    rep = dict(knot_mm=dict(across=round(across, 1), proud_of_head=round(proud, 1), photo_across=[101, 103], packing=PHI_KNOT, core_r_mm=round(Rc, 1)),
               middle=dict(elastic_r_mm=round(r_tie, 1), length_at_knot_mm_p5_p50_p95=[round(wpct(rem[mid], w[mid], x_), 0) for x_ in (0.05, 0.5, 0.95)]),
               sides=srep, sheet_at_rim_total_mm=round(sum(v['sheet_width_at_rim_mm'] for v in srep.values()), 0), photo_sheet_at_rim_mm=160)
    log('knot ' + json.dumps(rep['knot_mm']))
    return paths, dict(rep=rep, R=across / 2, kink=kink)


def cuts(paths, group, Fr, R, out):
    """Section cuts through the knot (contour inspection): the hair within 1.5 mm of a vertical and a level plane through
    the tie, and the hair's density across the vertical cut."""
    from PIL import Image, ImageDraw
    cols = dict(middle=(60, 60, 60), side_l_rear=(214, 39, 40), side_l_front=(255, 127, 14), side_r_rear=(31, 119, 180), side_r_front=(44, 160, 44), kept=(170, 170, 170))
    S = 5.0; half = R + 45; Wd = int(2 * half * S); Hd = int(110 * S)
    im = Image.new('RGB', (Wd, 2 * Hd + 40), (255, 255, 255)); dr = ImageDraw.Draw(im)
    for row, (ax, lab) in enumerate((('up', 'vertical cut through the tie (left = down, right = up; height = out of the head)'),
                                     ('ac', 'level cut through the tie (left = her right, right = her left)'))):
        other = 'ac' if ax == 'up' else 'up'
        y0 = row * (Hd + 20) + 20
        dr.text((6, y0 - 16), lab, fill=(0, 0, 0))
        for p, g in zip(paths, group):
            q = (p - Fr['tie']) / MM
            m = np.abs(q @ Fr[other]) < 1.5
            if not m.any():
                continue
            a = q[m] @ Fr[ax]; d = q[m] @ Fr['n']
            for x, y in zip(a, d):
                px, py = int((x + half) * S), int(y0 + Hd - (y + 45) * S)
                if 0 <= px < Wd and y0 <= py < y0 + Hd:
                    im.putpixel((px, py), cols.get(str(g), (0, 0, 0)))
    im.save(os.path.join(out, 'cr-cuts.png'))


def main():
    a = sys.argv[1:]
    head, gather, out = a[:3]
    os.makedirs(out, exist_ok=True)
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import stage_cache as SC
    log = lambda m: print(m, file=sys.stderr, flush=True)
    t0 = time.time(); tm = {}
    G = np.load(gather, allow_pickle=True)
    roots = G['head_paths'][:, 0].astype(float); wh = G['hairs'][G['tied']].astype(float); tie = G['tie_c'][0].astype(float)
    _GRID['g'] = SC.cached(cache, 'cr-headgrid', (os.path.basename(head), SC.arr_key(HC), SC.src_key(inspect.getsource(head_grid)), SC.src_key(inspect.getsource(BGa.head_r))),
                           lambda: head_grid(head), keep=2)
    tm['headgrid_s'] = round(time.time() - t0, 1)
    sec, srep = BGa.sections(G['head_paths'][:, :1].astype(float), wh)
    Fr = frame(tie, G['normal'].astype(float))
    consts = repr(sorted((k, repr(v)) for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple))))
    key = (SC.arr_key(roots, wh, tie), consts) + tuple(SC.src_key(inspect.getsource(f_)) for f_ in (knot, pile_fn, finish, polar, on_head, head_r, slerp, height_mm))
    t1 = time.time()
    tp, Kn = SC.cached(cache, 'cr-knot', key, lambda: knot(roots, wh, sec, Fr, log), keep=2)
    tm['knot_s'] = round(time.time() - t1, 1)
    order = np.concatenate([np.where(sec == k)[0] for k in ('middle',) + STRANDS])
    paths = [tp[i] for i in order]; group = [str(sec[i]) for i in order]; hairs = [wh[i] for i in order]
    n_tied = len(paths)
    kept = np.where(G['groups'] == 'kept')[0]
    paths += [p.astype(float) for p in G['paths'][kept]]; group += ['kept'] * len(kept); hairs += list(G['hairs'][kept])
    group = np.array(group); hairs = np.array(hairs, float)
    np.savez_compressed(os.path.join(out, 'cr-paths.npz'), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
    R_out = Kn['R']
    cuts(paths, group, Fr, R_out, out)
    # gauges on the finished hair
    L = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / MM for p in paths[:n_tied]])
    low = np.array([float(height_mm(p[3:]).min()) if len(p) > 3 else 0.0 for p in paths[:n_tied]])
    kn = Kn['kink']
    allp = np.concatenate([p for p in paths[:n_tied]]); q = allp - tie
    rad = np.linalg.norm(q - (q @ Fr['n'])[:, None] * Fr['n'], axis=1) / MM
    knot_pts = allp[rad < R_out + 2]
    rep = dict(sections=srep, **Kn['rep'], knot_measured_mm=dict(deep_p98=round(float(np.percentile(height_mm(knot_pts), 98)), 1)),
               gauges=dict(hairs=n_tied, pieces_per_hair=1, joins=0,
                           length_mm_p1_p50_p99=[round(float(np.percentile(L, x)), 1) for x in (1, 50, 99)], cut_mm=HAIR_MM,
                           sharpest_bend_deg_per_2mm_p50_p99_max=[round(float(np.percentile(kn, x)), 1) for x in (50, 99, 100)],
                           under_skin_share=round(float((low < -0.5).mean()), 4), lowest_mm_p1=round(float(np.percentile(low, 1)), 2)))
    if '--no-render' not in a:
        import bun_wind as BW
        import ponytail_flow as PF
        import part_lift as PL
        import bun_gather as BG
        import front_locks as FL
        PF.HEAD = head
        PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
        FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
        t3 = time.time(); Bb = PF.build(head)
        BW.render(Bb, head, paths, group, hairs, out, 'cr-coded', coded=True, quick=True)
        BW.render(Bb, head, paths, group, hairs, out, 'cr-clay', coded=False, quick='--quick' in a)
        tm['render_s'] = round(time.time() - t3, 1)
    tm['total_s'] = round(time.time() - t0, 1); tm['stages'] = SC.report(); rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'cr.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
