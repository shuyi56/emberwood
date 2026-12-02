"""Roots solved in 3D for hair combed to a tie: the wavy hair's root solve (PR #99, photo_waves.ROOT_SOLVE) ported to
the ponytail. John, 2026-11-30: "real roots being first and foremost".

Why. The ponytail field lays every line ON the skin, tangent to it from the root (the great arc to the tie), and
hair_volume then stands the whole stack ROOT_MM (2 mm, DRAFT) off the skin over its first 5 mm. So no hair leaves the
skin the way it grows: a hairline root that grows forward and down leaves backward, along the comb, and the top reads
as a moulded cap. The wavy hair had the same fault (MEASURED there: every root one arch, neighbours 2 degrees apart)
and it was fixed by solving the roots.

The model, per strand (each a rod in tools/solvers/hair/hang_rods.py, all strands in ONE solve so they stack):
  1. Exit. The strand leaves the skin in the scalp field's GROWTH direction (scalp_field 'dir') at the field's EXIT
     angle (scalp_field 'exit_deg': 15 deg at the frontal hairline [P23 10-20, W25 15-25], 12.5 at the lateral
     hairline [W25 10-15], 35 mid-scalp [P23 30-40]), with JITTER_DEG of its own (DRAFT, as photo_waves).
  2. Turn. It then turns into the way it is combed to the tie. Hair combed to a tie is held by TENSION, not by a
     blow-dried set (the wavy hair's 45 mm set and 25 deg lift do not apply): a rod under end tension T leaves a
     bend over a boundary layer of length lambda = sqrt(E I / T) (linear elastica: theta(s) = theta0 exp(-s / lambda);
     Audoly and Pomeau, Elasticity and Geometry, 2010, ch. 3). E 3.9 GPa and a 80 um shaft (Robbins ch. 9;
     scalp_field.SHAFT_UM), so E I = 7.8e-9 N m2. The least tension a tied hair carries is the weight of its own tail
     below the tie, rho g A L (rho 1.3 g/cm3, Robbins), about 2.4e-5 N for the Warden's tail: lambda 18 mm. The band
     and the brush add tension on top (PRETENSION, DRAFT: no source gives a number for a styled ponytail; StatPearls
     and Samrao 2011 are qualitative). The start and rest shape of each strand is that turn, the tangent rotated from
     the exit direction to the combed line's by 1 - exp(-s / lambda).
  3. Settle. The solve then lets each strand lie under gravity on the skin (contact, friction), on the other hair (the
     fill: hair volume share held under FILL, the stack's thickness), no nearer the skin than the stack height the
     volume stage gave it (the floor: Iben et al., "Holding the Shape in Hair Simulation", Pixar 2019), drawn at its
     far end along the line toward the tie (the tension, as photo_waves' comb pull), and held lightly to its turn over
     the first 3 lambda (the styled weight).
  4. Hand back. Each path takes the solved change by arc length from its root, the change along the skin kept only
     within the turn and the change off the skin (its height in the stack) kept to FADE_MM before the end of the
     solved reach, so the funnel to the tie and the tail are as they were.

Cached as stages keyed on their own inputs (stage_cache.py): the head's distance field once per head, the solve on
the arrays it is given and the solver's syntax tree.
"""
import math
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'hair'))
import hang_rods as HR          # noqa: E402
import scalp_field as SF        # noqa: E402
import stage_cache as SC        # noqa: E402

MM = SF.MM

E_PA = 3.9e9                    # SOURCED: Robbins ch. 9, Young's modulus of hair
RHO = 1300.0                    # SOURCED: Robbins, kg/m3
G = 9.81
PRETENSION = 11.0               # CALIBRATED to the photo: the tension at the root as a multiple of the tail's own weight
                                # per hair (band and brush; 1 is the floor physics gives). Round 1 took 3 (DRAFT): lambda 11.5
                                # mm, and the hair stood 12.2 mm over the vertex (p95) against the photo's 6.6 (refmeasure
                                # head_top_hair 0.03 HH). The fold's height goes as lambda, so lambda 6 mm: 3 x (11.5 / 6)^2 = 11,
                                # about 0.27 mN a hair (27 mg force)
UNTIED_LAMBDA_MM = 15.0         # hair not held by the tie (the fringe, the loose locks) turns over the wavy hair's SET instead:
                                # 45 mm, what a blow-dried set holds (Iben et al. 2019; photo_waves.ROOT_SOLVE set_mm), 95% at 3 lambda
LAMBDA_MM = (4.0, 25.0)         # the boundary layer is kept inside this (DRAFT bounds, not a fit)
TURN_LAMBDAS = 3.0              # the turn is 95% done at 3 lambda (exp(-3) = 0.05)
JITTER_DEG = (6.0, 12.0)        # DRAFT (photo_waves.ROOT_SOLVE): each strand's own exit angle, and turn about the normal
SEG_MM = 2.0                    # the rod's step (a 10 mm boundary layer over 5 nodes at least)
REACH_MM = 70.0                 # the solved stretch from the root; past it the path is as the field drew it
FADE_MM = 20.0                  # the change runs out over the last of the reach
CLEAR_MM = 0.5                  # the root's nearest approach to the skin past its first node
SOLVE = dict(passes=700, gravity=0.05, bend=0.6, bend_tip=0.25, friction=0.6, stick=0.05, fill_voxel_mm=4.0,
             voxel_mm=3.0, pull=(0.1, 0.25), floor_w=0.5, styled_w=0.6, comb_hold=0.05)   # DRAFT, photo_waves.ROOT_SOLVE's values
                                # (pull: the far end's draw per pass and the share of the strand drawn; styled_w: the
                                # hold to the turn at the root, falling to 0 at 3 lambda)


def lam_mm(tail_mm):
    """The bend's boundary layer length, mm, for a hair whose tail below the tie is tail_mm long."""
    d = SF.SHAFT_UM * 1e-6
    EI = E_PA * math.pi * d ** 4 / 64.0
    A = math.pi * d * d / 4.0
    T = PRETENSION * RHO * G * A * np.maximum(np.asarray(tail_mm, float), 10.0) * 1e-3
    return np.clip(np.sqrt(EI / T) * 1e3, *LAMBDA_MM)


def head_sdf(surf, cache, head_key):
    return SC.cached(cache, 'headsdf', (head_key, SOLVE['voxel_mm'], SC.src_key(open(HR.__file__).read().split('def _sample')[0])),
                     lambda: HR.body_field(lambda X: surf.depth(X) > 0, (-0.62, -0.68, 0.15), (0.62, 0.72, 1.2),
                                           SOLVE['voxel_mm'] * MM), keep=2)


def _arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def _slerp(a, b, t):
    """Unit vectors a -> b by share t (rows)."""
    c = np.clip((a * b).sum(-1, keepdims=True), -1.0, 1.0)
    om = np.arccos(c)
    so = np.sin(om)
    small = so < 1e-6
    w0 = np.where(small, 1 - t, np.sin((1 - t) * om) / np.where(small, 1, so))
    w1 = np.where(small, t, np.sin(t * om) / np.where(small, 1, so))
    v = w0 * a + w1 * b
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _exit(roots, Nn, gd, exit_deg, seed=11):
    """Each root's exit direction: the growth direction at the scalp's exit angle, with the hair's own tilt (fixed to
    its root: see SC.unit_hash)."""
    pk = SC.point_keys(roots)
    a = np.radians(exit_deg + (2 * SC.unit_hash(pk, seed) - 1) * JITTER_DEG[0])
    b = np.radians((2 * SC.unit_hash(pk, seed + 1) - 1) * JITTER_DEG[1])
    gd = gd - (gd * Nn).sum(1, keepdims=True) * Nn
    gd /= np.maximum(np.linalg.norm(gd, axis=1, keepdims=True), 1e-12)
    gd = np.cos(b)[:, None] * gd + np.sin(b)[:, None] * np.cross(Nn, gd)
    return np.cos(a)[:, None] * gd + np.sin(a)[:, None] * Nn


def start_shapes(paths, sel, F, lam, seed=11):
    """Each selected path's first REACH_MM as a rod at SEG_MM: the exit, then the turn into the line. Returns
    (X0 [S, N, 3], n [S], Y the line itself at the same steps [S, N, 3], T1 exit directions, info)."""
    from scipy.spatial import cKDTree
    idx = np.where(sel)[0]
    sg = SEG_MM * MM
    N = int(REACH_MM / SEG_MM) + 1
    _, site = cKDTree(F['P']).query(paths[idx, 0])
    Nn = F['N'][site]; gd = F['dir'][site]
    T1 = _exit(paths[idx, 0], Nn, gd, F['exit_deg'][site], seed)
    X0 = np.zeros((len(idx), N, 3)); Y = np.zeros_like(X0); n = np.zeros(len(idx), int)
    t = np.arange(N) * sg
    for k, i in enumerate(idx):
        p = paths[i]; p = p[~np.isnan(p[:, 0])]
        s = _arc(p)
        y = np.c_[[np.interp(t, s, p[:, c]) for c in range(3)]].T
        if t[-1] > s[-1]:                                  # (a short hair: straight on past its end)
            e = (p[-1] - p[-2]) / max(np.linalg.norm(p[-1] - p[-2]), 1e-12)
            y[t > s[-1]] = p[-1] + (t[t > s[-1]] - s[-1])[:, None] * e
        Y[k] = y
        tl = np.gradient(y, axis=0); tl /= np.maximum(np.linalg.norm(tl, axis=1, keepdims=True), 1e-12)
        w = (1 - np.exp(-t / (lam[i] * MM)))[:, None]
        # (the turn goes OVER the root: where the comb pulls against the growth, the skin and the hair on it leave
        # the hair no way down or aside, so it turns through the skin's normal. Round 1 slerped the shortest way, and
        # a hair turned 130 deg turned sideways: hooks 10 to 15 mm across seen from above)
        A_ = np.repeat(T1[k][None], N, 0)
        over = np.clip(1.0 - (A_ * tl).sum(1, keepdims=True), 0.0, 2.0)
        mid = A_ + tl + over * Nn[k][None]
        mid /= np.maximum(np.linalg.norm(mid, axis=1, keepdims=True), 1e-12)
        tg = np.where(w < 0.5, _slerp(A_, mid, np.minimum(2 * w, 1)), _slerp(mid, tl, np.clip(2 * w - 1, 0, 1)))
        c = y[0] + np.r_[np.zeros((1, 3)), np.cumsum(tg[:-1] * sg, 0)]
        # (past the turn the rod comes back onto the line: its place, not only its heading, is the comb's)
        bk = SF.sm(TURN_LAMBDAS * lam[i] * MM, 2 * TURN_LAMBDAS * lam[i] * MM, t)[:, None]
        X0[k] = c * (1 - bk) + y * bk
        X0[k, 1] = X0[k, 0] + T1[k] * sg
        n[k] = N
    return X0, n, Y, T1, idx


# Reuse by hair (John, 2026-11-30: "don't re-solve the roots", "figure out how to reuse properly"). The whole solve
# is cached on all its inputs, so moving a few hundred hairs (the front locks) re-solved all 22 thousand, 18 minutes.
# Each solved hair is now also kept by its root, with the start shape it was solved from. A new solve takes a kept
# hair when its root, length and hair count match and its start shape lies within REUSE_TOL_MM of the kept one, moved
# by the difference (the volume stage stacks every hair on the others, so moving a few hundred hairs shifts all the
# rest by fractions of a mm; a key on the exact start shape, the first version, matched none: rejected). It solves
# only the rest, plus the kept hairs whose start shape comes within REUSE_NEAR_MM of a changed one (the fill couples
# neighbours), lying on the others as a fixed fill (hang_rods `under`). Past REUSE_MAX_SHARE changed, everything is
# solved together, as before.
REUSE_TOL_MM = 0.5
REUSE_NEAR_MM = 2.5            # hair in contact: a changed hair pushes only the hairs it touches (John, 2026-11-30: the 8 mm ring re-solved 8259 hairs for 158 changed)
REUSE_MAX_SHARE = 0.5
REUSE_TIE_MM = 25.0            # (the funnel into the tie, taken out of the contact test)


def _store_path(cache, gkey):
    return None if not cache else os.path.join(cache, 'rootsolve-byroot-%s.pkl' % SC.arr_key(np.frombuffer(repr(gkey).encode(), np.uint8)))


def _rk(X0, n, hairs, k):
    return SC.arr_key(X0[k, 0], n[k], hairs[k])


def _store(cache, gkey, X0, n, hairs, Xr):
    f = _store_path(cache, gkey)
    if f is None:
        return
    D = pickle.load(open(f, 'rb')) if os.path.exists(f) else {}
    for k in range(len(X0)):
        D[_rk(X0, n, hairs, k)] = (X0[k].astype(np.float32), Xr[k].astype(np.float32))
    pickle.dump(D, open(f + '.tmp', 'wb'), protocol=4); os.replace(f + '.tmp', f)


def _reuse(cache, gkey, X0, n, hairs, sg, run, log):
    from scipy.spatial import cKDTree
    f = _store_path(cache, gkey)
    D = pickle.load(open(f, 'rb')) if f and os.path.exists(f) else {}
    S_, N = X0.shape[:2]
    live = np.arange(N)[None] < n[:, None]
    Xr = np.array(X0, float)
    have = np.zeros(S_, bool)
    for k in range(S_):
        e = D.get(_rk(X0, n, hairs, k))
        if e is None:
            continue
        d = X0[k] - e[0]
        if np.abs(d[live[k]]).max() <= REUSE_TOL_MM * MM:
            have[k] = True; Xr[k] = e[1] + d
    if not have.any() or (~have).mean() > REUSE_MAX_SHARE:
        log('root solve: %d of %d hairs kept, solving all' % (int(have.sum()), S_))
        return run(np.arange(S_))
    new = np.where(~have)[0]
    # (contact is tested off the tie: every line meets every other in the last REUSE_TIE_MM before the tie, where the
    # tie holds them, so a ring tested there took in half the head for 449 changed hairs: 11654 beside them, MEASURED)
    reach = live & (np.arange(N)[None] * sg < (n[:, None] - 1) * sg - REUSE_TIE_MM * MM)
    tree = cKDTree(X0[new][reach[new]])
    near = np.zeros(S_, bool)
    for k in np.where(have)[0]:
        near[k] = bool(np.isfinite(tree.query(X0[k][reach[k]], distance_upper_bound=REUSE_NEAR_MM * MM)[0]).any())
    sub = np.where(~have | near)[0]
    fix = np.where(have & ~near)[0]
    vol = (hairs[fix][:, None] * HR.HAIR_AREA_MM2 * (sg / MM) * np.ones((1, N)))[live[fix]]
    log('root solve: %d of %d hairs kept; solving %d changed and %d beside them, on the rest' % (len(fix), S_, len(new),
        int(near.sum())))
    Xs, rep = run(sub, under=(Xr[fix][live[fix]], vol))
    Xr[sub] = Xs
    return Xr, dict(rep, reused=int(len(fix)), solved=int(len(sub)), changed=int(len(new)))


def solve(paths, sel, surf, F, hairs, tail_mm, cache=None, head_key=None, log=None, tied=None):
    """paths [P, M, 3] (NaN padded), sel [P] the paths to solve, hairs [P] per path, tail_mm [P] each path's length
    below the tie. Returns (new paths, report)."""
    log = log or (lambda m: print(m, file=sys.stderr))
    lam = lam_mm(tail_mm)
    if tied is not None:
        lam = np.where(tied, lam, UNTIED_LAMBDA_MM)
    X0, n, Y, T1, idx = start_shapes(paths, sel, F, lam)
    S_, N = X0.shape[:2]
    sg = SEG_MM * MM
    hsdf = head_sdf(surf, cache, head_key)
    t = np.arange(N) * sg
    # the floor: each node at least as far off the skin as the stack the volume stage gave the line there
    dY = HR._sample(hsdf, Y.reshape(-1, 3))[0].reshape(S_, N)
    floor = np.maximum(dY, CLEAR_MM * MM)
    floor[:, :int(2 * lam.min() / SEG_MM)] = np.minimum(floor[:, :int(2 * lam.min() / SEG_MM)], CLEAR_MM * MM)
    turn = TURN_LAMBDAS * lam[idx][:, None] * MM
    floor = np.where(t[None] < turn, np.minimum(floor, CLEAR_MM * MM + (floor - CLEAR_MM * MM) * t[None] / turn), floor)
    setw = SOLVE['styled_w'] * np.clip(1 - t[None] / turn, 0, 1) ** 2
    # (and the combed line held lightly all along the reach, photo_waves' comb_hold: with the turn held only at the
    # root, the pull on the far end drew each strand taut and straight from its root. Round 2: nape hair, which grows
    # down and is combed up to the tie, left the neck in a straight line and stood 30 mm off it at 40 mm, MEASURED)
    setw = np.maximum(setw, SOLVE['comb_hold'] * (t[None] >= turn))
    pull = Y[:, -1] - Y[:, -4]; pull /= np.maximum(np.linalg.norm(pull, axis=1, keepdims=True), 1e-12)
    from scipy.ndimage import gaussian_filter  # noqa: F401  (hang_rods needs scipy)
    import hair_volume as HV
    gkey = (head_key, round(sg, 8), sorted(SOLVE.items()), HV.PACKING, CLEAR_MM, SC.src_key(open(HR.__file__).read()))
    key = (gkey[0], SC.arr_key(X0, n, hairs[idx], setw, floor, pull)) + gkey[1:]

    def run(sub, under=None):
        return HR.solve(
            X0[sub], n[sub], hsdf, sg, hairs=hairs[idx][sub], rest=X0[sub], styled=(X0[sub], setw[sub]),
            floor=(floor[sub], SOLVE['floor_w']), under=under,
            passes=SOLVE['passes'], gravity=SOLVE['gravity'], bend=SOLVE['bend'], bend_tip=SOLVE['bend_tip'],
            clear=CLEAR_MM * MM, friction=SOLVE['friction'], stick=SOLVE['stick'], fill_rest=HV.PACKING,
            fill_voxel=SOLVE['fill_voxel_mm'] * MM, comb=(pull[sub], SOLVE['pull'][0], SOLVE['passes'], SOLVE['pull'][1]),
            mm=MM, log=log)
    Xr, rep = SC.cached(cache, 'rootsolve', key, lambda: _reuse(cache, gkey, X0, n, hairs[idx], sg, run, log),
                        keep=8, log=log)
    _store(cache, gkey, X0, n, hairs[idx], Xr)
    log('root solve %s' % {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items()})
    # hand back by arc length from the root, faded out before the reach's end. Along the skin the change is kept only
    # within two turn lengths, where the hair turns out of its growth direction; past that the hair keeps the comb's
    # course and takes only its height off the skin (photo_waves' rule: kept all the way, the solve's drift crossed
    # neighbouring lines at the temple, a crosshatch in the round 2 clay)
    D = Xr - Y
    gn = HR._sample(hsdf, Y.reshape(-1, 3))[1].reshape(S_, N, 3)
    gn /= np.maximum(np.linalg.norm(gn, axis=2, keepdims=True), 1e-9)
    Dn = (D * gn).sum(2, keepdims=True) * gn
    D = Dn + (D - Dn) * (1 - SF.sm(turn, 2 * turn, t[None]))[..., None]
    fade = (1 - SF.sm(REACH_MM - FADE_MM, REACH_MM - 2, t / MM))[:, None]
    out = np.array(paths, float)
    for k, i in enumerate(idx):
        p = out[i]; ok = ~np.isnan(p[:, 0]); q = p[ok]
        s = _arc(q)
        m = s < t[-1]
        Dk = D[k] * fade
        dq = np.c_[[np.interp(s[m], t, Dk[:, c]) for c in range(3)]].T
        q[m] = q[m] + dq
        q[0] = p[0]
        p[ok] = q; out[i] = p
    rep['lambda_mm_median'] = round(float(np.median(lam[idx])), 1)
    rep['lambda_mm_range'] = [round(float(lam[idx].min()), 1), round(float(lam[idx].max()), 1)]
    return out, rep, dict(X0=X0, X=Xr, Y=Y, T1=T1, idx=idx, sdf=hsdf, lam=lam)


# Unbound hair (John, 2026-11-30: "Don't add locks, let the locks come from unbound hair from the roots"). The hair a
# stylist leaves out of the tie ("two thin strands at the temples", HairsAide; left out when the hair is tied, kept
# "jawline-length or shorter", Hershesons; the hair waved with a large barrel iron, Biolage) is not drawn: each hair is
# a rod its whole length, pinned at its root in its own exit direction, hung under gravity on the head and on the tied
# hair (a fixed fill), bending toward a rest shape that carries the set's wave. Where it lies, how it clears the
# cheek and where its end comes to are results. The wave is the rest shape's only design: its length and size are
# DRAFT (read off John's photo), growing in from the root as on the wavy hair (photo_waves WAVE_ROOT_MM: straight
# roots, the S from the mid lengths), one phase per side with a little of each hair's own.
FREE = dict(seg_mm=2.5, passes=2000, gravity=0.05, bend=0.6, bend_tip=0.1, clear_mm=1.5, friction=0.6, fill_voxel_mm=4.0)
FREE_WAVE = dict(len_mm=70.0, amp_mm=7.0, in_mm=(20.0, 60.0), own_phase=0.5)   # (round 1: the wave hung out nearly straight)
# Curls (John, 2026-11-30: "it needs to be curly"). The set is a spiral: the hair wound round a 25 mm iron comes off as
# a coil about the iron's size. DRAFT: radius 9 mm, pitch 28 mm (a tight spiral, opened by gravity), growing in over
# in_mm from the root (the root left straight, as tied-back pieces are curled below the hairline). The coil is the
# rest shape and the start shape; the hang decides how far it opens.
# (round 5, the photo's loose front section: a long S from the cheekbone down, its strands out of step)
# (round 6: radius 6, pitch 75 read as a crimp, three waves down the cheek; the photo has one and a half)
FREE_CURL = dict(r_mm=7.0, pitch_mm=110.0, in_mm=(30.0, 70.0), exit_mm=3.0, own_phase=0.15, r_var=0.3, hold=0.12)
# (round 3, John 2026-11-30: "Curl is too exaggerated": radius 8, pitch 42 (1.56 mm of hair per mm of drop) eased to
# radius 5, pitch 60 (1.13): a soft open S, as a brushed-out curl drops by the next day. DRAFT by eye.)
# (round 2, from the research in front_locks.py: a 1 inch (25 mm) iron winds a coil about 25 mm across; cooled and
# brushed out with the fingers it loosens and drops: radius 8, pitch 42 mm, DRAFT by eye. A piece is one coil, so its
# hairs share the turn (own_phase only parts them a little, as the brushing does), and each hair's radius differs by
# r_var. The root is left flat for in_mm (the hair is curled from below the hairline). Round 1, radius 9, pitch 28,
# every hair its own phase: tight ringlets, a column of separate springs)


def _coils(roots, n, N, sg, u, gph, ur, surf):
    """Each hair's start and rest shape: lying on the skin from its root, down the temple in its growth direction, until
    it passes the widest point below (the cheekbone), then hanging plumb from there (bang_comb._on_skin); and round that
    line a curl growing in over in_mm, its axis one radius plus the clearance off the skin, so the coil's inner side
    touches the face. (Rounds 1 to 3 left the skin along the root's exit and fell plumb from 3 mm out: the piece stood
    13 mm off the cheek from its root down (MEASURED, median) and read as a lock stuck onto the hairline, not hair from
    the roots. John, 2026-11-30: "everything must come from roots, your locks look attached".)"""
    import bang_comb as BC
    c = FREE_CURL
    out = np.zeros((len(roots), N, 3))
    th = SF.theta(roots)
    for k in range(len(roots)):
        drop = np.linspace(0, n[k] * sg * 1.2, 1500)
        S, d = BC._on_skin(surf, np.full_like(drop, th[k]), roots[k, 2] - drop)
        f = np.cross(np.array([0, 0, 1.0]), d)
        r = c['r_mm'] * MM * (1 + c['r_var'] * (2 * ur[k] - 1)) * SF.sm(c['in_mm'][0] * MM, c['in_mm'][1] * MM, drop)
        ph = 2 * np.pi * drop / (c['pitch_mm'] * MM) + gph[k] + 2 * np.pi * c['own_phase'] * u[k]
        q = S + d * (FREE['clear_mm'] * MM + r)[:, None] \
            + (-np.cos(ph)[:, None] * d + np.sin(ph)[:, None] * f * np.sign(roots[k, 0] + 1e-9)) * r[:, None]
        q = np.r_[roots[k][None], q[1:]]
        s = _arc(q)
        t = np.arange(N) * sg
        out[k] = np.c_[[np.interp(t, s, q[:, cc]) for cc in range(3)]].T
    return out


# Styling a left-out section, as a stylist does after it hangs (hang_free style=True): GATHER it into its pieces (each
# hair drawn toward its piece's middle line, growing in from gather_in_mm below the root, so the roots keep their
# place on the hairline and the pieces form lower down: the photo's section, two or three twisted pieces), then a soft
# wave round each piece's line (FREE_CURL's radius and pitch, the piece's hairs sharing its phase), set as the rest
# shape and held lightly. DRAFT amounts, by eye against John's photo (2026-11-30, the sleek pony with a loose front).
# Round 15 (John, 2026-12-01, the photo: "give the locks more lift from the fringes"): each piece rises off the hairline
# and arcs out before it falls, as a section dried with lift at the root. Every hair is set lift_mm off the skin along
# its root's normal, rising over lift_in_mm, and held harder near the root (root_hold, easing to the wave's hold over
# root_hold_mm) so the arc stands. DRAFT, by eye against the photo.
# Round 16 ("yes do both": more lift, wispier ends): lift 9 -> 14 mm over 22 mm, held 0.7 at the root; and each
# hair let go of its piece over its last share (end_free) so the ends part into wisps instead of ending as one lock.
STYLE = dict(gather=0.65, gather_in_mm=(15.0, 60.0), lift_mm=14.0, lift_in_mm=(0.0, 22.0), root_hold=0.7,
             root_hold_mm=(25.0, 60.0), end_free=(0.7, 1.0), end_free_share=-0.3)
# (round 17, John: "fix the ends, make them end cleanly": parted ends read as fraying. A twisted piece ends in a point,
# so the hair is drawn in to its piece over its last 30% instead (a negative share: gather 0.65 -> 0.85 at the tip), and
# the length taper (front_locks.length_mm) makes the point.)


def _style(X, n, gr, sg, u, ur, gph, Nn=None):
    c = FREE_CURL
    Y = np.array(X, float)
    N = X.shape[1]
    t = np.arange(N) * sg
    live = np.arange(N)[None] < n[:, None]
    for g in np.unique(gr):
        m = np.where(gr == g)[0]
        w = live[m].astype(float)[..., None]
        mid = (X[m] * w).sum(0) / np.maximum(w.sum(0), 1)                       # the piece's middle line
        gat = STYLE['gather'] * SF.sm(STYLE['gather_in_mm'][0] * MM, STYLE['gather_in_mm'][1] * MM, t)
        tf = t[None] / np.maximum((n[m] - 1) * sg, 1e-9)[:, None]                 # share of each hair's length
        gat = gat[None] * (1 - STYLE['end_free_share'] * SF.sm(STYLE['end_free'][0], STYLE['end_free'][1], tf))
        G = X[m] + (mid[None] - X[m]) * gat[..., None]
        if Nn is not None:
            G = G + Nn[m][:, None, :] * (STYLE['lift_mm'] * MM * SF.sm(STYLE['lift_in_mm'][0] * MM, STYLE['lift_in_mm'][1] * MM, t))[None, :, None]
        tg = np.gradient(mid, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
        d = mid - np.c_[np.full(N, SF.AXIS[0]), np.full(N, SF.AXIS[1]), mid[:, 2]]     # out from the head's axis
        d -= (d * tg).sum(1, keepdims=True) * tg; d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        # the turn toward the face on both sides (John, 2026-12-01: "twist in the spiral, not out"). cross(tg, d) is
        # the same hand on both sides, so the right side's piece turned toward the face and the left's away from it
        f = np.cross(tg, d) * np.sign(mid[0, 0] - SF.AXIS[0] + 1e-9)
        for j, k in enumerate(m):
            r = c['r_mm'] * MM * (1 + c['r_var'] * (2 * ur[k] - 1)) * SF.sm(c['in_mm'][0] * MM, c['in_mm'][1] * MM, t)
            ph = 2 * np.pi * t / (c['pitch_mm'] * MM) + gph[k] + 2 * np.pi * c['own_phase'] * u[k]
            Y[k] = G[j] + d * r[:, None] * (1 - np.cos(ph))[:, None] + f * (r * np.sin(ph))[:, None]
        Y[m] = np.where(live[m][..., None], Y[m], X[m])
    for k in range(len(Y)):                       # (each hair keeps its length: the wave takes up drop, the ends rise.
        s = _arc(Y[k])                            # Left as drawn the styled line was longer than the hair, stretch 2.4)
        Y[k] = np.c_[[np.interp(t, s, Y[k][:, c]) for c in range(3)]].T
    return Y


def hang_free(paths, sel, surf, F, hairs, length_mm, cache=None, head_key=None, log=None, seed=11, group=None, start=None,
              style=False):
    """paths[sel] replaced by hairs of length_mm [P] hung from their roots (paths[:, 0]). Returns (paths, report)."""
    from scipy.spatial import cKDTree
    import hair_volume as HV
    log = log or (lambda m: print(m, file=sys.stderr))
    idx = np.where(sel)[0]
    sg = FREE['seg_mm'] * MM
    roots = paths[idx, 0]
    _, site = cKDTree(F['P']).query(roots)
    Nn = F['N'][site]
    T1 = _exit(roots, Nn, F['dir'][site].copy(), F['exit_deg'][site], seed)
    n = np.maximum((length_mm[idx] / FREE['seg_mm']).astype(int) + 1, 4)
    N = int(n.max())
    t = np.arange(N) * sg
    pk = SC.point_keys(roots)
    gr = np.zeros(len(idx), int) if group is None else np.asarray(group)[idx]
    X0 = _coils(roots, n, N, sg, SC.unit_hash(pk, seed + 2), 2 * np.pi * SC.unit_hash(gr, seed + 3), SC.unit_hash(pk, seed + 4), surf)
    rest = X0
    if start is not None:
        # (loose_hang.py's step 1: the hair as it hung loose among all the rest, settled again now that the rest is
        # pulled back to the tie; unstyled, so no rest shape and no hold: John 2026-12-01, "roots not pulled back first,
        # then only pull back some section")
        X0 = np.zeros((len(idx), N, 3))
        for k, i in enumerate(idx):
            q = start[i]; q = q[~np.isnan(q[:, 0])]
            sq = _arc(q)
            X0[k] = np.c_[[np.interp(t, sq, q[:, c]) for c in range(3)]].T
        rest = None
    hsdf = head_sdf(surf, cache, head_key)
    oth = np.where(~sel)[0]
    Q = paths[oth]; ok = ~np.isnan(Q[..., 0])
    seg_o = np.zeros(Q.shape[:2]); seg_o[:, 1:] = np.linalg.norm(np.nan_to_num(np.diff(Q, axis=1)), axis=2) / MM
    vol = (hairs[oth][:, None] * HR.HAIR_AREA_MM2 * seg_o)[ok]
    key = (head_key, SC.arr_key(X0, n, hairs[idx], rest, Q[ok], vol), sorted(FREE.items()), sorted(FREE_CURL.items()), HV.PACKING,
           SC.src_key(open(HR.__file__).read()))
    hold = np.full((len(idx), N), FREE_CURL['hold'])
    sty = (X0, hold) if start is None else None
    Xr, rep = SC.cached(cache, 'hangfree', key, lambda: HR.solve(
        X0, n, hsdf, sg, hairs=hairs[idx], rest=rest, under=(Q[ok], vol), styled=sty, passes=FREE['passes'], gravity=FREE['gravity'],
        bend=FREE['bend'], bend_tip=FREE['bend_tip'], clear=FREE['clear_mm'] * MM, friction=FREE['friction'],
        fill_rest=HV.PACKING, fill_voxel=FREE['fill_voxel_mm'] * MM, mm=MM, log=log), keep=4, log=log)
    if style and start is not None:
        # gathered and styled from the settled hang (John, 2026-12-01: "Gather and style now")
        X1 = _style(Xr, n, gr, sg, SC.unit_hash(pk, seed + 2), SC.unit_hash(pk, seed + 4), 2 * np.pi * SC.unit_hash(gr, seed + 3), Nn)
        hold = np.broadcast_to(FREE_CURL['hold'] + (STYLE['root_hold'] - FREE_CURL['hold'])
                               * (1 - SF.sm(STYLE['root_hold_mm'][0] * MM, STYLE['root_hold_mm'][1] * MM, t)), (len(idx), N)).copy()
        key = (key, 'style', SC.arr_key(X1), sorted(STYLE.items()))
        Xr, rep = SC.cached(cache, 'hangstyle', key, lambda: HR.solve(
            X1, n, hsdf, sg, hairs=hairs[idx], rest=X1, under=(Q[ok], vol), styled=(X1, hold), passes=FREE['passes'],
            gravity=FREE['gravity'], bend=FREE['bend'], bend_tip=FREE['bend_tip'], clear=FREE['clear_mm'] * MM,
            friction=FREE['friction'], fill_rest=HV.PACKING, fill_voxel=FREE['fill_voxel_mm'] * MM, mm=MM, log=log), keep=4, log=log)
    out = np.array(paths, float)
    M = out.shape[1]
    tips = []
    for k, i in enumerate(idx):
        c = Xr[k, :n[k]]
        s = _arc(c); u = np.linspace(0, s[-1], M)
        out[i] = np.c_[[np.interp(u, s, c[:, cc]) for cc in range(3)]].T
        tips.append(c[-1])
    tips = np.array(tips)
    d = HR._sample(hsdf, Xr.reshape(-1, 3))[0].reshape(Xr.shape[:2])
    live = np.arange(N)[None] < n[:, None]
    rep = dict(rep, hairs=int(len(idx)), length_mm_p10_50_90=[round(float(v)) for v in np.percentile(length_mm[idx], [10, 50, 90])],
               tip_z_hh_p10_50_90=[round(float(v), 3) for v in np.percentile(tips[:, 2], [10, 50, 90])],
               tip_absx_hh_p50=round(float(np.median(np.abs(tips[:, 0]))), 3), tip_y_hh_p50=round(float(np.median(tips[:, 1])), 3),
               off_skin_mm_at_5_10_20_40=[round(float(np.median(d[:, int(m / FREE['seg_mm'])] / MM)), 1) for m in (5, 10, 20, 40)],
               off_skin_mm_p50_p90=[round(float(v), 1) for v in np.percentile(d[live] / MM, [50, 90])])
    return out, rep


def gauge(paths, idx, surf, F, sdf, lam, label='', ref=None):
    """Roots against the research: the angle each root leaves the skin at (against the field's exit angle), its
    heading against the growth direction, the length over which it turns into the line (against 3 lambda), its height
    off the skin at 5, 10 and 20 mm, and nodes under the skin."""
    from scipy.spatial import cKDTree
    _, site = cKDTree(F['P']).query(paths[idx, 0])
    Nn = F['N'][site]; gd = F['dir'][site]
    ex, hd, turn, h5, h10, h20, inside = [], [], [], [], [], [], 0
    for k, i in enumerate(idx):
        p = paths[i]; p = p[~np.isnan(p[:, 0])]
        s = _arc(p) / MM
        j = int(np.searchsorted(s, 2.5))
        v = p[max(j, 1)] - p[0]; v /= max(np.linalg.norm(v), 1e-12)
        ex.append(math.degrees(math.asin(np.clip(v @ Nn[k], -1, 1))))
        vt = v - (v @ Nn[k]) * Nn[k]
        hd.append(math.degrees(math.acos(np.clip(vt @ gd[k] / max(np.linalg.norm(vt), 1e-12), -1, 1))))
        # the turn: how far from the root the hair heads more than 10 deg off the combed line (the field's line, ref)
        tg = np.gradient(p, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
        r_ = (ref if ref is not None else paths)[i]; r_ = r_[~np.isnan(r_[:, 0])]
        sr = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r_, axis=0), axis=1))] / MM
        tr = np.gradient(r_, axis=0); tr /= np.maximum(np.linalg.norm(tr, axis=1, keepdims=True), 1e-12)
        trs = np.c_[[np.interp(s, sr, tr[:, c]) for c in range(3)]].T
        trs /= np.maximum(np.linalg.norm(trs, axis=1, keepdims=True), 1e-12)
        ang = np.degrees(np.arccos(np.clip((tg * trs).sum(1), -1, 1)))
        bad = np.where((ang > 10) & (s < 60))[0]
        turn.append(s[bad[-1]] if len(bad) else 0.0)
        d = HR._sample(sdf, p[s < 25])[0] / MM
        ss = s[s < 25]
        h5.append(np.interp(5, ss, d)); h10.append(np.interp(10, ss, d)); h20.append(np.interp(20, ss, d))
        inside += int((d[1:] < 0).sum())
    ex, hd, turn = np.array(ex), np.array(hd), np.array(turn)
    # the hair's outer surface over the vertex (the photo's head_top_hair: 0.03 HH = 6.6 mm), every node of every path
    Pa = paths[idx].reshape(-1, 3); Pa = Pa[~np.isnan(Pa[:, 0])]
    Ua = Pa - SF.CENTRE; ra = np.linalg.norm(Ua, axis=1); Ua /= ra[:, None]
    top = Ua[:, 2] > math.cos(math.radians(8))
    crown = (ra[top] - surf.radius(Ua[top])) / MM
    want = F['exit_deg'][site]
    r = lambda a: [round(float(np.percentile(a, q)), 1) for q in (10, 50, 90)]
    return dict(label=label, roots=len(idx), exit_deg_p10_50_90=r(ex), exit_err_deg_median=round(float(np.median(np.abs(ex - want))), 1),
                heading_off_growth_deg_p10_50_90=r(hd), turn_mm_p10_50_90=r(turn),
                three_lambda_mm_median=round(float(3 * np.median(lam[idx])), 1),
                height_mm_at_5_10_20=[r(h5), r(h10), r(h20)], nodes_under_skin=inside,
                crown_mm_p50_p95_max=[round(float(np.percentile(crown, 50)), 1), round(float(np.percentile(crown, 95)), 1), round(float(crown.max()), 1)],
                crown_photo_mm=round(0.03 / MM, 1))
