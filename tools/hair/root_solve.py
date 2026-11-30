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


def start_shapes(paths, sel, F, lam, seed=11):
    """Each selected path's first REACH_MM as a rod at SEG_MM: the exit, then the turn into the line. Returns
    (X0 [S, N, 3], n [S], Y the line itself at the same steps [S, N, 3], T1 exit directions, info)."""
    from scipy.spatial import cKDTree
    rs = np.random.default_rng(seed)
    idx = np.where(sel)[0]
    sg = SEG_MM * MM
    N = int(REACH_MM / SEG_MM) + 1
    _, site = cKDTree(F['P']).query(paths[idx, 0])
    Nn = F['N'][site]; gd = F['dir'][site]
    a = np.radians(F['exit_deg'][site] + rs.uniform(-1, 1, len(idx)) * JITTER_DEG[0])
    b = np.radians(rs.uniform(-1, 1, len(idx)) * JITTER_DEG[1])
    gd = gd - (gd * Nn).sum(1, keepdims=True) * Nn
    gd /= np.maximum(np.linalg.norm(gd, axis=1, keepdims=True), 1e-12)
    gd = np.cos(b)[:, None] * gd + np.sin(b)[:, None] * np.cross(Nn, gd)
    T1 = np.cos(a)[:, None] * gd + np.sin(a)[:, None] * Nn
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
    key = (head_key, SC.arr_key(X0, n, hairs[idx], setw, floor, pull), round(sg, 8), sorted(SOLVE.items()),
           HV.PACKING, CLEAR_MM, SC.src_key(open(HR.__file__).read()))
    Xr, rep = SC.cached(cache, 'rootsolve', key, lambda: HR.solve(
        X0, n, hsdf, sg, hairs=hairs[idx], rest=X0, styled=(X0, setw), floor=(floor, SOLVE['floor_w']),
        passes=SOLVE['passes'], gravity=SOLVE['gravity'], bend=SOLVE['bend'], bend_tip=SOLVE['bend_tip'],
        clear=CLEAR_MM * MM, friction=SOLVE['friction'], stick=SOLVE['stick'], fill_rest=HV.PACKING,
        fill_voxel=SOLVE['fill_voxel_mm'] * MM, comb=(pull, SOLVE['pull'][0], SOLVE['passes'], SOLVE['pull'][1]),
        mm=MM, log=log), keep=8, log=log)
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
