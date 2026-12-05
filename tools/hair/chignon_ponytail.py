"""The low chignon in the hairstylist's order, every hair one unbroken curve from its root to its tip.

John, 2026-12-05: "Sequencing is wrong, go back to the proper hair stylist's sequence of gathering first to a ponytail."
The stylist's order for a low chignon (L'Oreal Paris, "How to do a low bun"; Red Seal hairstylist, chignon; Modern
Salon): (1) brush all the hair back and gather it into a ponytail at the nape, (2) secure it with an elastic, (3) twist
the ponytail, (4) wrap the twist round the base of the ponytail, coiled flat against the head, (5) tuck the ends under
and pin. Every stage here is a stretch of the same hair curves, built in that order:

  gather  each hair brushed over the head along the great circle from its root to its own slot in the elastic, at the
          height of the hair rooted under it (with roots spread evenly, hair rooted between ring d and its own root d_i,
          over an arc that narrows as d, is K (d_i^2 - d^2) / d thick). The hair that lay on top (rooted farthest) is
          at the tail's outside and each hair keeps the side of the head it came from (no crossing at the elastic).
  twist   the tail's cross-section turns ROPE_TURNS over its length (lay 10, John's baseline: two turns).
  coil    the twisted tail laid round the elastic, flat on the head, turns touching, thinning as its hairs end.
  tuck    the last of each hair turned under the coil's outer edge.

Nothing is solved, pulled to a point or stitched from pieces (John, 2026-12-05: "no pulls or joins").

    python3 tools/hair/chignon_ponytail.py HEAD GATHER OUT [--cache DIR] [--field-cache DIR] [--quick] [--no-render]

GATHER supplies only the roots (the first point of each hair), the hairs each stands for, the tie's place and the
loose face-framing hair that stays out of the knot. Stages cached: cp-headgrid, cp-chignon.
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
PHI_ROPE = 0.30                     # MEASURED on our own solved rope: lay 10 (John's baseline) settled at 0.309 after two turns
PHI_SIDE = LR.PHI_LOOSE             # a side twist along the head, loose (ghd: "gently pull on the edges for a softer, fuller twist")
TUCK_LEFT = 0.2                     # DRAFT: the tuck starts where a fifth of the tail's hair is left
TUCK_MM = 30.0                      # DRAFT: the tucked end turns under over this length (Red Seal: ends tucked under and pinned)
TAIL_SECTIONS = 4                   # Oprah.com, "The Undone Chignon": "Divide the ponytail into four sections", each twisted and wound up toward the base and pinned
SPLIT_AT_MM = (15.0, 60.0)          # DRAFT: the hand parts the sections from just past the elastic, apart by 60 mm down the tail
SPLIT_GAP = 1.35                    # DRAFT: a held section's centre this far out in tail radii (the sub-tails touch, not overlap)
TAIL_SPLIT = True                   # with --ponytail: show the tail parted into its sections
PONY = False                        # --ponytail: stop after the gather (the tail hangs, no twist, no coil)
ROPE_TURNS = 2.0                    # lay 10: two turns over the tail (Hearle 1969: twist binds the fibres round a bend)
SIDE_TURNS_PER_M = 11.4             # MEASURED on reference-chignon5: about 1.5 turns over the twist's 132 mm
TWIST_RUN_MM = 132.0                # MEASURED on reference-chignon5: the side twist's visible run to the bun
TWIST_DROP_DEG = 13.5               # MEASURED on reference-chignon5: the twist runs this far below level toward the bun
FLAT = 1.0                          # a twisted rope stays round (lay 10's solved rope did). 1.3 (wider than deep) was a guess and spread the knot to 163 mm (cr 1)
SPIN = 1.0                          # the coil runs counter-clockwise seen from behind (photo; bun_wind.SPIN)
FLAT_MM = 1.5                       # band_gather.FLAT_MM: hair brushed flat lies a few hairs' layers (1.5 mm) over the skin
BASE_MM = 1.0                       # DRAFT: the lowest hair's height over the skin
RUN_BASE_MM = 4.0                   # the brushed hair's thickness under a side twist's run (band gather measured 1.5 to 15 mm, 4 there)
LOCKS_ROPE, LOCKS_SIDE = 7, 3       # lay 10's rope is seven locks (a centre and six); DRAFT: a side piece reads as three
CLUMP = 0.22                        # DRAFT: how far a hair is drawn to its lock's centre (0 = an even rope, no locks showing)
STEP_MM = 2.0
KF = 40                             # points of a hair's fan
# ghd steps 9 to 11: her left rear piece over the knot, left front under, right rear under, right front over
STRANDS = (('side_l_rear', 'over'), ('side_l_front', 'under'), ('side_r_rear', 'under'), ('side_r_front', 'over'))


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


# ---------------------------------------------------------------- stretch 1: the fan over the head
def fan(roots, w, apex, slot, cap_mm):
    """Each hair from its root to its slot along the great circle, at the height of the hair rooted under it.
    Returns the points (N, KF, 3) and the section's numbers."""
    u0, u1, ua = unit(roots - HC), unit(slot - HC), unit(apex - HC)
    Ra = float(head_r(ua[None])[0]) / MM                                         # the head's radius at the apex, mm
    di = np.arccos(np.clip(u0 @ ua, -1, 1)) * Ra                                  # root to apex over the head, mm
    D = wpct(di, w, 0.95)
    # the arc the section fills about its apex (occupied 10 degree bins of bearing)
    e1 = unit(np.cross([0, 0, 1.0], ua)); e2 = np.cross(ua, e1)
    far = di > 0.15 * D
    az = np.degrees(np.arctan2((u0 - ua) @ e2, (u0 - ua) @ e1))
    span = np.radians(10.0 * len(np.unique(np.floor(az[far] / 10.0))))
    K = w.sum() * A_HAIR_MM2 / PHI_HEAD / (span * D * D / 2.0) / 2.0             # thickness = K (d_i^2 - d^2) / d
    rho0 = K * D * D / cap_mm                                                     # the pile stops growing at the bundle's own height
    f = np.linspace(0, 1, KF)
    U = slerp(u0, u1, f)
    d = np.arccos(np.clip(U @ ua, -1, 1)) * Ra
    h_fan = FLAT_MM * sm(0, 0.02, f)[None] + K * np.clip(di[:, None] ** 2 - d ** 2, 0, None) / (d + rho0)   # brushed flat hair stays FLAT_MM clear of the skin: at 0 to 1 mm the nape's hair sank into the head and the nape read bare (ponytail 1, xc step 2)
    h_slot = height_mm(slot)[:, None]
    g = sm(0.55, 1.0, f)[None]
    h = h_fan * (1 - g) + h_slot * g
    P = HC + U * (head_r(U) + h * MM)[..., None]
    return P, dict(reach_mm_p50_p95=[round(wpct(di, w, 0.5), 1), round(D, 1)], arc_deg=round(float(np.degrees(span))),
                   thickness_k=round(K, 4), pile_mm_at_30_60_90=[round(K * (D * D - x * x) / (x + rho0), 1) for x in (30, 60, 90)])


# ---------------------------------------------------------------- stretch 3: the rope along a centre line
def transport(C, e1, e2):
    """Tangents and a frame carried along the line without twist (parallel transport)."""
    T = unit(np.gradient(C, axis=0)); E1 = np.zeros_like(C); e = unit(e1 - (e1 @ T[0]) * T[0])
    for k in range(len(C)):
        e = unit(e - (e @ T[k]) * T[k]); E1[k] = e
    E2 = np.cross(T, E1)
    return T, E1, E2 * np.sign(E2[0] @ e2)                                        # the slots' own handedness kept (a mirrored frame crossed every hair at the elastic: cr 1)


def lock_centres(n):
    if n <= 1:
        return np.zeros((1, 2))
    a = np.arange(n - (n > 3)) * 2 * np.pi / (n - (n > 3))
    ring = np.c_[np.cos(a), np.sin(a)] * (0.62 if n > 3 else 0.5)
    return np.vstack([np.zeros((1, 2)), ring]) if n > 3 else ring


def rope(C, e1, e2, xy, s0, rem, w, r_mm, flat, psi, n_locks):
    """Hairs traced along the centre line C (1 mm apart). xy: each hair's place in the unit disc; s0: where it enters;
    rem: its length left there. r_mm(s): the rope's radius; flat(s): (wide, deep) factors of the pinned cross-section;
    psi(s): the twist's angle. The rope thins as its hairs end. Returns one polyline per hair."""
    n = len(C); s = np.arange(n, dtype=float)
    T, E1, E2 = transport(C, e1, e2)
    nh = unit(C - HC); nd = nh - (nh * T).sum(1)[:, None] * T; wq = np.linalg.norm(nd, axis=1); nd = unit(nd); rd = np.cross(T, nd)
    end = s0 + rem
    alive = np.array([w[end > x].sum() for x in s]) / w.sum()
    thin = np.sqrt(np.clip(alive, 0.03, 1.0))
    cen = lock_centres(n_locks); lk = np.argmin(((xy[:, None] - cen[None]) ** 2).sum(2), axis=1)
    out = []
    for i in range(len(xy)):
        k = np.arange(int(np.ceil(s0[i])), min(n, int(end[i]) + 12), int(STEP_MM))
        if len(k) < 2:
            out.append(np.zeros((0, 3))); continue
        g = CLUMP * sm(0, 25, k - s0[i])                                          # locks form past the gathering point
        x = xy[i, 0] + (cen[lk[i], 0] - xy[i, 0]) * g; y = xy[i, 1] + (cen[lk[i], 1] - xy[i, 1]) * g
        c, sn = np.cos(psi[k]), np.sin(psi[k])
        off = ((x * c - y * sn)[:, None] * E1[k] + (x * sn + y * c)[:, None] * E2[k]) * (r_mm[k] * thin[k] * MM)[:, None]
        ka = 1 + (flat[k, 0] - 1) * wq[k]; kb = 1 + (flat[k, 1] - 1) * wq[k]
        a_, b_ = (off * rd[k]).sum(1), (off * nd[k]).sum(1)
        off = off + ((ka - 1) * a_)[:, None] * rd[k] + ((kb - 1) * b_)[:, None] * nd[k]
        out.append(C[k] + off)
    return out, alive


def rope_split(C, e1, e2, xy, sub, s0, rem, w, r_mm, flat, psi):
    """As rope, but each hair moves from its place in the tail (xy) to its place in its held section (sub) over
    SPLIT_AT_MM past the elastic. No twist, no flattening: the ponytail as held, sections parted."""
    n = len(C); T, E1, E2 = transport(C, e1, e2); out = []
    for i in range(len(xy)):
        k = np.arange(int(np.ceil(s0[i])), min(n, int(s0[i] + rem[i]) + 12), int(STEP_MM))
        if len(k) < 2:
            out.append(np.zeros((0, 3))); continue
        g = sm(SPLIT_AT_MM[0], SPLIT_AT_MM[1], k - s0[i])[:, None]
        p2 = xy[i][None] * (1 - g) + sub[i][None] * g
        out.append(C[k] + (p2[:, :1] * E1[k] + p2[:, 1:] * E2[k]) * (r_mm[k] * MM)[:, None])
    return out, np.ones(n)


def finish(fanp, ropep):
    """One hair: its fan and its rope as a single polyline, evenly stepped, smoothed as one curve and cut to length."""
    out = []; kink = []
    for a, b in zip(fanp, ropep):
        p = np.vstack([a, b]) if len(b) else a
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1); keep = np.r_[True, seg > 1e-9]; p = p[keep]
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM
        q = np.arange(0, t[-1], STEP_MM)
        p = np.stack([np.interp(q, t, p[:, j]) for j in range(3)], 1)
        for _ in range(12):                                                       # one curve: the same smoothing from root to tip
            p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM
        m = int(np.searchsorted(t, HAIR_MM)); p = p[:max(m, 2)]
        d = unit(np.diff(p, axis=0))
        kink.append(float(np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1))).max()) if len(d) > 1 else 0.0)
        out.append(p)
    return out, np.array(kink)


def arclen_mm(P):
    return np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1) / MM


# ---------------------------------------------------------------- the bun's plane
def frame(tie, nrm):
    n = unit(nrm); up = np.array([0, 0, 1.0]); up = unit(up - n * (up @ n)); ac = np.cross(n, up)        # ac: toward her left (+x)
    return dict(n=n, up=up, ac=ac, tie=tie)


def polar(Fr, r_mm, th, z_mm):
    """A point of the bun: r from the tie at angle th in the bun's plane (0 = across, 90 degrees = up), z over the skin."""
    q = Fr['tie'] + (np.asarray(r_mm) * MM)[..., None] * (np.cos(th)[..., None] * Fr['ac'] + np.sin(th)[..., None] * Fr['up'])
    return on_head(q, z_mm)


def resample(C, step_mm=1.0):
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))] / MM
    q = np.arange(0, t[-1], step_mm)
    return np.stack([np.interp(q, t, C[:, j]) for j in range(3)], 1)


# ---------------------------------------------------------------- the middle third: ponytail fan, twisted rope, coil
def middle(roots, w, Fr, log):
    tie = Fr['tie']; W = w.sum()
    r_tie = float(np.sqrt(W * A_HAIR_MM2 / PHI_TIE / np.pi)); r_rope = float(np.sqrt(W * A_HAIR_MM2 / PHI_ROPE / np.pi))
    cap = 2 * r_tie
    a_c, b_c = r_rope * np.sqrt(FLAT), r_rope / np.sqrt(FLAT)                     # a pinned turn: half-width in the bun's plane, half-depth
    # slots: bearing kept (evened so the tail is full all round), the far-rooted hair outside
    ua = unit(tie - HC); u0 = unit(roots - HC)
    di = np.arccos(np.clip(u0 @ ua, -1, 1))
    bx, by = (u0 - ua) @ Fr['ac'], (u0 - ua) @ Fr['up']
    az = np.arctan2(by, bx); ref = np.arctan2((w * by).sum(), (w * bx).sum())
    rel = (az - ref + np.pi) % (2 * np.pi) - np.pi
    phi = ref + 2 * np.pi * (wrank(rel, w) - 0.5)
    q = wrank(di, w)
    rho = np.sqrt(q)
    xy = np.c_[rho * np.cos(phi), rho * np.sin(phi)]
    # the tail's sections: wedges of the tail round its axis, equal in hair count, the boundaries vertical and level so
    # each section is one quarter of the head (upper left and right, lower left and right) and no hair crosses another.
    # phi is already spread evenly by hair count, so a wedge of the tail is a quarter of the hair.
    a_sec = np.radians(45.0 + 90.0 * np.arange(TAIL_SECTIONS))                  # wedge centres: her upper left, upper right, lower right, lower left
    dphi = (phi[:, None] - a_sec[None] + np.pi) % (2 * np.pi) - np.pi
    tsec = np.argmin(np.abs(dphi), axis=1); loc = dphi[np.arange(len(phi)), tsec] / (np.pi / TAIL_SECTIONS)
    slot = polar(Fr, rho * r_tie, phi, BASE_MM + q * cap)
    P, frep = fan(roots, w, tie, slot, cap)
    rem = HAIR_MM - arclen_mm(P)
    # the coil's centre line: out of the elastic along the normal, over into the first turn round its own base, then out
    # one turn's width a turn. It lies on the brushed hair, whose pile near the tie is the fan's.
    K, D = frep['thickness_k'], frep['reach_mm_p50_p95'][1]; rho0 = K * D * D / cap
    pile = lambda r: BASE_MM + 0.9 * K * D * D / (r + rho0) * np.clip(1 - (r / D) ** 2, 0, 1)
    pitch = 2 * a_c * (1 - 0.38 * CLUMP) + 0.3; r0 = a_c + 0.35 * r_tie          # the locks draw the rope in by 0.38 x CLUMP: turns touching (cr 1 left 6 mm gaps)
    th = np.linspace(0, 9 * np.pi, 6000)
    rr = (r0 + pitch * th / (2 * np.pi)) * (1 - np.exp(-(th / 0.9) ** 2))
    zz = BASE_MM + (pile(rr) + b_c - BASE_MM) * (1 - np.exp(-th / 0.45)) + cap * np.exp(-th / 0.45) * (1 - np.exp(-th / 0.1))
    C = resample(polar(Fr, rr, -np.pi / 2 + SPIN * th, zz))                       # it leaves downward: the tail falls before it winds
    if PONY:
        # the ponytail alone, before any twist or coil (John: "show me the ponytail, don't do any folds"): out of the
        # elastic along the head's normal, bending under its own weight to hang straight down
        ss = np.arange(0, 600.0, 1.0)
        dn = np.array([0, 0, -1.0]); tdir = unit(Fr['n'][None] * (1 - sm(0, 60, ss))[:, None] + dn[None] * sm(0, 60, ss)[:, None])
        C = tie + np.cumsum(tdir, axis=0) * MM + (cap * MM) * Fr['n'] * sm(0, 10, ss)[:, None] * 0
    C = C[:int(rem.max() + cap + 20)]
    s = np.arange(len(C), dtype=float)
    # tuck: the coil's last stretch (where under a fifth of the hair is left) turns in under the turn before it
    end_s = s0_ = q * cap
    alive0 = np.array([w[(s0_ + rem) > x].sum() for x in s]) / w.sum()
    k_t = int(np.searchsorted(-alive0, -TUCK_LEFT)); tuck = sm(k_t, k_t + TUCK_MM, s) * (0.0 if PONY else 1.0)
    zc_ = height_mm(C)
    C = on_head(C, zc_ - tuck * (zc_ - BASE_MM - 0.3 * b_c))
    rin = (C - tie) - ((C - tie) @ Fr['n'])[:, None] * Fr['n']
    C = C - (tuck * 0.6 * a_c * MM)[:, None] * unit(rin)
    r_s = r_tie + (r_rope - r_tie) * sm(cap, cap + 25, s)
    fl = sm(cap + 5, cap + 45, s)
    flat = np.c_[1 + (np.sqrt(FLAT) - 1) * fl, 1 + (1 / np.sqrt(FLAT) - 1) * fl]
    psi = 2 * np.pi * ROPE_TURNS * SPIN * s / max(float(np.median(rem)), 1.0) * (0.0 if PONY else 1.0)
    s0 = q * cap
    if PONY and TAIL_SPLIT:
        # each section held apart in its own hand: its wedge of the tail mapped onto a sub-tail of a quarter of the area
        # (concentric map: across the wedge -> u, radius squared -> v, so hair keeps its neighbours), the sub-tail's centre
        # out along the wedge's middle
        u_, v_ = disc(np.clip(loc, -1, 1), 2 * rho ** 2 - 1)
        ac_ = a_sec[tsec]; ca, sa = np.cos(ac_), np.sin(ac_)
        sub = np.c_[SPLIT_GAP * ca + 0.5 * (v_ * ca - u_ * sa), SPLIT_GAP * sa + 0.5 * (v_ * sa + u_ * ca)]
        rp, alive = rope_split(C, Fr['ac'], Fr['up'], xy, sub, s0, rem, w, r_s, flat, psi)
    else:
        rp, alive = rope(C, Fr['ac'], Fr['up'], xy, s0, rem, w, r_s, flat, psi, 1 if PONY else LOCKS_ROPE)
    paths, kink = finish(P, rp)
    # where the coil ends for the pieces laid round it: the turn still holding half its hair
    k_half = int(np.searchsorted(-alive, -0.5)); rc = np.linalg.norm((C - tie) - ((C - tie) @ Fr['n'])[:, None] * Fr['n'], axis=1) / MM
    R_coil = float(rc[:k_half].max() + a_c)
    rep = dict(fan=frep, elastic_r_mm=round(r_tie, 1), rope_r_mm=round(r_rope, 1), turn_wide_x_deep_mm=[round(2 * a_c, 1), round(2 * b_c, 1)],
               pitch_mm=round(pitch, 1), tail_mm_p5_p50_p95=[round(wpct(rem, w, x), 0) for x in (0.05, 0.5, 0.95)],
               coil_r_mm=round(R_coil, 1), turns=round(float(np.interp(wpct(rem, w, 0.5), np.arange(len(C)), np.interp(np.linspace(0, 1, len(C)), np.linspace(0, 1, len(th)), th))) / (2 * np.pi), 2),
               kink_deg_p99_max=[round(float(np.percentile(kink, 99)), 1), round(float(kink.max()), 1)])
    log('middle ' + json.dumps(rep))
    return paths, dict(rep=rep, R_coil=R_coil, a_c=a_c, b_c=b_c, pile_k=(K, D, rho0), kink=kink, tsec=tsec)


# ---------------------------------------------------------------- a side piece: sheet fan, twist along the head, wrap
def side(name, route, roots, w, Fr, M, tier, later, log):
    tie = Fr['tie']; W = w.sum(); lr = 1.0 if '_l_' in name else -1.0; front = name.endswith('front')
    r_run = float(np.sqrt(W * A_HAIR_MM2 / PHI_SIDE / np.pi)); r_bun = float(np.sqrt(W * A_HAIR_MM2 / PHI_ROPE / np.pi))
    a_w, b_w = r_bun * np.sqrt(FLAT), r_bun / np.sqrt(FLAT)
    K, D, rho0 = M['pile_k']
    # The twists are wrapped onto the knot's face, not round its rim: round the rim they made a collar that took the knot
    # to 157 mm across and stood off the head like a flange (cr 1, self). ghd step 9: the piece is taken "over the knot".
    # Each lies in a lane on the coil's face, its outer edge at the coil's edge; half-way round it meets its pair coming
    # the other way and moves one lane in, the later-laid of the two riding over the other. The second pair lies on the
    # first, in the valley between its lanes.
    rc = M['a_c']; lane = 2 * a_w + 1.0
    top = lambda r: BASE_MM + 0.9 * K * D * D / (r + rho0) * np.clip(1 - (r / D) ** 2, 0, 1) + 2 * rc     # the coil's face over the skin
    R_ring = M['R_coil'] - a_w - 1.0 - tier * a_w; R_out = M['R_coil']
    seat = 0.75 * a_w + tier * 1.6 * a_w
    z_ring = float(top(R_ring)) + seat
    # the gathering point: on the photo's line (the twist runs TWIST_DROP_DEG below level to the bun), as far from the
    # bun as the piece's nearest roots allow, at most the photo's run. The front piece is brushed back above the rear one.
    ua = unit(tie - HC); u0 = unit(roots - HC); Ra = float(head_r(ua[None])[0]) / MM
    g = np.arccos(np.clip(u0 @ ua, -1, 1)) * Ra
    bear = np.radians(TWIST_DROP_DEG + (22.0 if front else 0.0))                  # DRAFT: the front piece's line 22 degrees above the rear's
    bear = bear if lr > 0 else np.pi - bear                                       # her left is +across (angle 0), her right angle 180
    g_ap = float(np.clip(wpct(g, w, 0.05) - 5.0, R_ring + 30.0, R_ring + TWIST_RUN_MM))
    apex = polar(Fr, np.array(g_ap), np.array(bear), np.array(RUN_BASE_MM + r_run))
    # the wrap: tangent onto the ring toward the top (over) or the bottom (under), then round it
    goal = np.pi / 2 if route == 'over' else -np.pi / 2
    sg = np.sign((goal - bear + np.pi) % (2 * np.pi) - np.pi)
    th_in = bear + sg * np.arccos(np.clip(R_ring / g_ap, 0, 1))
    n_run = 40
    run = slerp(unit(apex - HC)[None], unit(polar(Fr, np.array(R_ring), np.array(th_in), np.array(0.0)) - HC)[None], np.linspace(0, 1, n_run))[0]
    t = np.linspace(0, 1, n_run)
    z_run = (RUN_BASE_MM + r_run) * (1 - sm(0.5, 1, t)) + z_ring * sm(0.5, 1, t)
    th = th_in + sg * np.linspace(0, 2.2 * np.pi, 900)[1:]
    al = np.abs(th - th_in)
    r_th = R_ring - lane * sm(np.radians(150), np.radians(210), al) - lane * sm(np.radians(510), np.radians(570), al)
    ring = polar(Fr, r_th, th, top(r_th) + seat + (1.8 * a_w * (np.exp(-((al - np.pi) / 0.45) ** 2) + np.exp(-((al - 2 * np.pi) / 0.45) ** 2)) if later else 0.0))
    C = resample(np.vstack([HC + run * (head_r(run) + z_run * MM)[:, None], ring]))
    for _ in range(20):                                                           # the bend onto the ring eased
        C[1:-1] = 0.25 * C[:-2] + 0.5 * C[1:-1] + 0.25 * C[2:]
    C = resample(C)
    T0 = unit(C[3] - C[0]); nh = unit(C[0] - HC); bl = unit(np.cross(T0, nh))
    # slots: the sheet's order kept across (roots to one side stay that side) and through (far roots on top)
    uu = 2 * wrank((roots - apex) @ bl, w) - 1; vv = 2 * wrank(np.arccos(np.clip(u0 @ unit(apex - HC), -1, 1)), w) - 1
    x, y = disc(uu, vv); xy = np.c_[x, y]
    slot = C[0] + (x[:, None] * bl + y[:, None] * nh) * r_run * MM
    P, frep = fan(roots, w, apex, slot, 2 * r_run)
    rem = HAIR_MM - arclen_mm(P)
    C = C[:int(rem.max() + 20)]
    s = np.arange(len(C), dtype=float)
    run_mm = float(np.linalg.norm(np.diff(HC + run * (head_r(run) + z_run * MM)[:, None], axis=0), axis=1).sum() / MM)
    on = sm(run_mm - 25, run_mm + 15, s)
    r_s = r_run + (r_bun - r_run) * on
    flat = np.c_[1 + (np.sqrt(FLAT) - 1) * on, 1 + (1 / np.sqrt(FLAT) - 1) * on]
    psi = -lr * 2 * np.pi * SIDE_TURNS_PER_M * s / 1000.0
    rp, alive = rope(C, bl, nh, xy, np.zeros(len(w)), rem, w, r_s, flat, psi, LOCKS_SIDE)
    paths, kink = finish(P, rp)
    arc = np.degrees(np.clip(np.array([wpct(rem, w, x) for x in (0.05, 0.5, 0.95)]) - run_mm, 0, None) / R_ring)
    rep = dict(route=route, fan=frep, apex_from_tie_mm=round(g_ap, 1), run_mm=round(run_mm, 1), photo_run_mm=TWIST_RUN_MM,
               twist_wide_run_mm=round(2 * r_run, 1), photo_wide_mm=19.0, wide_x_deep_on_bun_mm=[round(2 * a_w, 1), round(2 * b_w, 1)],
               ring_r_mm=round(R_ring, 1), tier=tier, left_at_apex_mm_p5_p50_p95=[round(wpct(rem, w, x), 0) for x in (0.05, 0.5, 0.95)],
               wrapped_deg_p5_p50_p95=[round(float(v)) for v in arc],
               kink_deg_p99_max=[round(float(np.percentile(kink, 99)), 1), round(float(kink.max()), 1)])
    log(name + ' ' + json.dumps(rep))
    return paths, dict(rep=rep, R_out=R_out, z_top=z_ring + b_w, kink=kink)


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
    im.save(os.path.join(out, 'cp-cuts.png'))


def main():
    a = sys.argv[1:]
    head, gather, out = a[:3]
    global PONY
    PONY = '--ponytail' in a
    os.makedirs(out, exist_ok=True)
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import stage_cache as SC
    log = lambda m: print(m, file=sys.stderr, flush=True)
    t0 = time.time(); tm = {}
    G = np.load(gather, allow_pickle=True)
    roots = G['head_paths'][:, 0].astype(float); wh = G['hairs'][G['tied']].astype(float); tie = G['tie_c'][0].astype(float)
    _GRID['g'] = SC.cached(cache, 'cp-headgrid', (os.path.basename(head), SC.arr_key(HC), SC.src_key(inspect.getsource(head_grid)), SC.src_key(inspect.getsource(BGa.head_r))),
                           lambda: head_grid(head), keep=2)
    tm['headgrid_s'] = round(time.time() - t0, 1)
    sec, srep = BGa.sections(G['head_paths'][:, :1].astype(float), wh)
    Fr = frame(tie, G['normal'].astype(float))
    consts = repr(sorted((k, repr(v)) for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple))))
    common = (SC.arr_key(roots, wh, tie), consts) + tuple(SC.src_key(inspect.getsource(f)) for f in (fan, rope, finish, transport, polar, on_head, head_r, slerp, disc, lock_centres))
    t1 = time.time()
    mp, M = SC.cached(cache, 'cp-chignon', (common, SC.src_key(inspect.getsource(middle))), lambda: middle(roots, wh, Fr, log), keep=2)
    tm['chignon_s'] = round(time.time() - t1, 1)
    paths = list(mp); hairs = list(wh)
    if PONY:                                                                                    # coloured by the tail's section
        names = np.array(['side_l_rear', 'side_r_rear', 'side_r_front', 'side_l_front'])
        group = [str(x) for x in names[M['tsec']]]
    else:
        group = [str(g_) for g_ in sec]                                                         # coloured by where each hair grew
    n_tied = len(paths)
    kept = np.where(G['groups'] == 'kept')[0]
    paths += [p.astype(float) for p in G['paths'][kept]]; group += ['kept'] * len(kept); hairs += list(G['hairs'][kept])
    group = np.array(group); hairs = np.array(hairs, float)
    np.savez_compressed(os.path.join(out, 'cp-paths.npz'), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
    R_out = M['R_coil']
    cuts(paths, group, Fr, R_out, out)
    # gauges on the finished hair
    L = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / MM for p in paths[:n_tied]])
    low = np.array([float(height_mm(p[3:]).min()) if len(p) > 3 else 0.0 for p in paths[:n_tied]])
    kn = M['kink']
    allp = np.concatenate([p for p in paths[:n_tied]]); q = allp - tie
    rad = np.linalg.norm(q - (q @ Fr['n'])[:, None] * Fr['n'], axis=1) / MM
    knot = allp[rad < R_out + 2]; qk = knot - tie
    rep = dict(sections=srep, chignon=M['rep'],
               knot_mm=dict(across=round(2 * R_out, 1), deep_p98=round(float(np.percentile(height_mm(knot), 98)), 1), photo=[101, 103, 24]),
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
        BW.render(Bb, head, paths, group, hairs, out, 'cp-coded', coded=True, quick=True)
        BW.render(Bb, head, paths, group, hairs, out, 'cp-clay', coded=False, quick='--quick' in a)
        tm['render_s'] = round(time.time() - t3, 1)
    tm['total_s'] = round(time.time() - t0, 1); tm['stages'] = SC.report(); rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'cp.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
