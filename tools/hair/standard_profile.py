"""The standard hair profile: standard roots and standard lift, drawn as guide hairs (lines) on the clay head.

    python3 tools/hair/standard_profile.py HEAD.json.gz OUT [--level half_off_base|on_base|natural] [--quick]
                                           [--cache DIR] [--length-mm 300]

Every hairstyle starts from this profile (guidelines: docs/hair/standard-profile.md). Nothing is solved or rendered
as hair: the guides are the scalp field's growth, leaving each root at its exit angle and rising onto the lift curve,
so John can see the roots and the lift as lines before any style is built on them.

Stages, each cached on its own inputs (stage_cache): scalp (scalp_field.build on the head), roots (guide roots by hair
count at GUIDE_MM spacing), guides (the walk over the skin plus the lift), then the drawings and gauges (never cached,
cheap). --quick draws front, side and back only; the full set adds the 3/4 views, the top and the lift plot.

Sources (the numbers; see the guidelines for the full table):
  roots: scalp_field.py ([LS20] density, [P23]/[W25] exit angles, [W25] transition, [SDK08] whorl, [K25] skew).
  GUIDE_MM: groom.py's budget, about 32 hairs per guide at 154 hairs/cm2 -> sqrt(32/1.54) = 4.6 mm.
  Lift curve h(s) = T(1 - (1 - s/L)^2): pipeline README root_lift (loose family).
  Natural T 6.6 mm: part_lift --natural's rod solve (packing 0.165), median height at 20 mm on top.
  Natural L = 2T / tan(exit): the hair leaves at its follicle's exit angle. Check against the rod solve: 3.0/5.1/6.6 mm
    at 5/10/20 mm against 3.2/5.1/6.6.
  Base control (Zoltan base-control guide; eHair College lesson 5): off base 45 deg no lift, half off base 90 deg
    moderate (the usual default), on base 135 deg maximum. T = T_nat + k r (k 1 and 2: the brush sits on the lower
    parting, or on its own base), r = 19 mm (1.5 in round brush, BRUSH_R_MM in groom.py / bangs_flow.py).
  Styled L = sqrt(2 T r): the tightest bend L^2/2T is the brush's radius, never tighter.
  Lift zone: full above skin normal z 0.5, natural below 0.25 (DRAFT, no source: the top section a stylist lifts).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import argparse
import inspect
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import stage_cache as SC  # noqa: E402

MM = SF.MM
GUIDE_MM = 4.6                    # DERIVED: about 32 hairs per guide (groom.py) at 154 hairs/cm2
T_NAT_MM = 6.6                    # MEASURED: part_lift --natural rod solve, height at 20 mm on top
BRUSH_R_MM = 19.0                 # EXPERIMENTAL (as groom.py): a 1.5 in round brush
LEVELS = {'natural': 0, 'half_off_base': 1, 'on_base': 2}    # k in T = T_nat + k r [Zoltan, eHair]
LIFT_ZONE_NZ = (0.25, 0.5)        # DRAFT: natural below, full lift above (skin normal z)
SEG_NEAR_MM, NEAR_MM, SEG_FAR_MM = 2.5, 45.0, 5.0   # 2.5 mm steps over the set, then 5 mm
HANG_NZ = 0.0                     # the walk leaves the skin and hangs where the skin faces down: contact can only push
                                  # outward, so past the widest point (normal z < 0) gravity pulls the hair off the skin
                                  # (round 1 left at n_z 0.2, above the widest point)
HANG_BEND_MM = 15.0               # the hang's turn is smoothed over this (Gaussian sigma): a hair turns from the skin to
                                  # plumb over about its bending length, 45 mm (groom.py; GWB12 about 5 cm), not in a corner
END_Z = -0.41                     # JOHN 2026-12-12 "increase the length slightly": 11 mm below the shoulder top (part_lift NAT_END_Z -0.36, MEASURED)
CLEAR_MM = 1.0
EAR_CLEAR_MM = 3.0                # DRAFT (ponytail_flow EAR_DELTA_MM): the hair's offset over the ear
SPREAD_K = 0.7                    # DRAFT: how far packing pressure evens the hanging hair round the head (1: fully even)
ARC_SOFT_MM = 5.0                 # TOOL: the soft step in lambda's order test (mm of course)
# The standard part and comb (the natural part's rule, part_lift.natural_starts, NAT_AROUND on): each hair is pushed
# away from a centre part round the head and down, behind the crown it is combed back, and hair rooted in front of the
# ear keeps going round until it is past the face's edge, so it falls beside the face, not over it.
PART_PUSH = 1.5                   # DRAFT (part_lift NAT_LAT): the push to the side against the pull down
PART_BACK = (-0.04, 0.06)         # CREATOR: the part fades out at the top of the head, point y (groom.py PART_END_Y 0.02
                                  # -0.06 / +0.04: 'the creator's part stops at the top of the head'); behind it the hair is
                                  # brushed back. (Round 1: part_lift's (-0.1, 0.45) in U_y ran the part's sideways push on
                                  # behind the crown, and the crown hair drifted 15-30 deg off the back centre: two streaks)
BACK_PUSH = 0.6                   # DRAFT (part_lift): behind the crown, the push back
FACE_TH = 0.95                    # DRAFT (part_lift NAT_FACE_TH): rad round the head, the face's edge
FACE_SPREAD = 0.9                 # DRAFT: the band behind the face's edge the front hair fans over, rad (0.95 to 1.85:
                                  # to just behind the ear at 1.57), in root order (no crossing, as lambda)
COMB_IN_MM = 12.0                 # (unused since the turn limit; kept for old cache keys)
TURN_R_MM = 19.0                  # EXPERIMENTAL: the tightest turn the comb gives a hair off its growth direction, the round
                                  # brush's radius (BRUSH_R_MM, the lift's own bend limit)
SMOOTH_MM = 6.0                   # TOOL: path smoothing (Gaussian, mm); well under the 45 mm bending length
SMOOTH_IN_MM = 8.0                # TOOL: the smoothing grows in over this, so the root keeps its exit direction


SET_SYMMETRIC_SIDE = -1          # JOHN 2026-12-13 ("Mirror the orange side", "Update the standard with the symmetry
                                 # correction"): a centre-parted, styled section is set from the character's right half
                                 # (x < 0, orange in the low ponytail's sheets), mirrored across the midline


def symmetric_set(lines, side=SET_SYMMETRIC_SIDE):
    """The symmetry correction (docs/hair/standard-profile.md section 5): a styled section combed to a centre part,
    set from one half. The natural growth field carries the frontal skew [K25] (on the accepted rest field, mirror
    pairs on the front differ by 16 deg in heading); a set made with a brush and dryer redirects the shaft, and growth
    reasserts only with new growth (hairfinder.com, Strong root growth patterns). So the kept half's lines are
    mirrored in x onto the other half; the other half's own lines are dropped (the head is mirror-symmetric: mirrored
    roots sit 0.04 mm from the skin, as the originals do). Returns the new list, kept half first."""
    keep = [l for l in lines if np.sign(l[0, 0]) == side]
    return keep + [l * np.array([-1.0, 1.0, 1.0]) for l in keep]


def lift_curve(s_mm, T, L):
    x = np.clip(s_mm / L, 0, 1)
    return T * (1 - (1 - x) ** 2)


def level_TL(level, exit_deg):
    """T and L (mm) for a level and a root's exit angle."""
    k = LEVELS[level]
    if k == 0:
        T = T_NAT_MM
        return T, 2 * T / np.tan(np.radians(exit_deg))
    T = T_NAT_MM + k * BRUSH_R_MM
    return T, np.sqrt(2 * T * BRUSH_R_MM)


def stage_scalp(head):
    surf = SF.Surface(SF.load_head(head))
    F = SF.build(surf)
    F['area'] = SF.point_area(F)
    F.pop('landmarks'); F.pop('knots')
    return F


def stage_roots(F):
    """Guide roots evenly by hair count: dart throwing over the scalp samples, densest first, GUIDE_MM apart (scaled by
    sqrt(154/density) so a guide carries the same share of hairs everywhere)."""
    from scipy.spatial import cKDTree
    m = np.where(F['mask'] & (F['density'] > 20))[0]
    u = SC.unit_hash(SC.point_keys(F['P'][m]), 7)
    order = m[np.argsort(u)]
    rad = GUIDE_MM * MM * np.sqrt(154.0 / np.maximum(F['density'], 40))
    keep, pts = [], []
    tree = None
    for i in order:
        p = F['P'][i]
        if pts and len(pts) % 200 == 0:
            tree = cKDTree(np.array(pts))
        near = False
        if tree is not None and tree.query_ball_point(p, rad[i] * 0.9):
            near = True
        if not near:
            lp = np.array(pts[(len(pts) // 200) * 200:]) if pts else np.zeros((0, 3))
            if len(lp) and (np.linalg.norm(lp - p, axis=1) < rad[i] * 0.9).any():
                near = True
        if not near:
            keep.append(i); pts.append(p)
    keep = np.array(keep)
    return dict(idx=keep, P=F['P'][keep], N=F['N'][keep], dir=F['dir'][keep], exit=F['exit_deg'][keep],
                hairs=F['density'][keep] * 0 + 1)


def stage_guides(head, F, R, level, length_mm):
    """Each guide: leaves its root along the growth field, is combed over the skin away from the part and down
    (COMB_IN_MM hands the root's own direction over to the comb), and hangs plumb once the skin turns under; the
    path is smoothed (never tighter than a hair's own fall), then offset along the skin normal by the lift curve
    (natural blended to the level by the lift zone) and kept CLEAR_MM outside the skin."""
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    surf = SF.Surface(SF.load_head(head))
    tree = cKDTree(F['P'])
    out, meta = [], []
    for k in range(len(R['P'])):
        r, ex = R['P'][k], float(R['exit'][k])
        Tn, Ln = level_TL('natural', ex)
        Ts, Ls = level_TL(level, ex)
        w = SF.sm(LIFT_ZONE_NZ[0], LIFT_ZONE_NZ[1], np.array([R['N'][k][2]]))[0]
        side = 1.0 if r[0] >= SF.AXIS[0] else -1.0
        U = SF.unit(r - SF.CENTRE)
        wl = 1 - SF.sm(PART_BACK[0], PART_BACK[1], np.array([r[1]]))[0]     # behind the top of the head: no part, brushed back
        # where this hair may start to hang: hair rooted in front of the face's edge goes round past it, ranked by
        # how far forward it is rooted (the furthest forward lands furthest back), so the front hair fans over a band
        # behind the face's edge in root order instead of piling on one line (round 1: every front root hung at
        # exactly FACE_TH, an 11-12 mm streak behind the ear; John 2026-12-12)
        th0 = abs(float(SF.theta(r[None])[0]))
        th_t = FACE_TH + FACE_SPREAD * max(0.0, 1 - th0 / FACE_TH) if th0 < FACE_TH else FACE_TH
        q = r.copy()
        base, nrm = [q], [R['N'][k]]
        s = 0.0
        hanging = False
        dcur = None
        while s < length_mm:
            if not hanging:
                _, j = tree.query(q, k=6)
                g = F['dir'][j].mean(0)
                nq = surf.normals(U[None])[0]
                thq = SF.theta(q[None])[0]
                ra = SF.sm(0.12, 0.28, np.array([np.hypot(q[0] - SF.AXIS[0], q[1] - SF.AXIS[1])]))[0]
                tx, ty = (1 - ra) + ra * np.cos(thq), ra * np.sin(thq)
                pw = side * PART_PUSH * wl * (1 - SF.sm(th_t, th_t + 0.3, np.array([abs(thq)]))[0] * ra)
                comb = np.array([pw * tx, pw * ty + BACK_PUSH * (1 - wl), -1.0])
                comb /= np.linalg.norm(comb)
                # the comb turns the hair from its growth direction no tighter than TURN_R_MM (round 1 blended the
                # two over COMB_IN_MM: up to 90 degrees in 12 mm, 25 degrees between the first two 2.5 mm steps)
                tgt = comb - (comb @ nq) * nq
                tgt /= max(np.linalg.norm(tgt), 1e-9)
                if dcur is None:
                    dcur = g - (g @ nq) * nq
                    dcur /= max(np.linalg.norm(dcur), 1e-9)
                dcur = dcur - (dcur @ nq) * nq
                dcur /= max(np.linalg.norm(dcur), 1e-9)
                ang = np.arccos(np.clip(dcur @ tgt, -1, 1))
                if ang > 1e-6:
                    t_ = min(1.0, (1.0 / TURN_R_MM) / ang)
                    dcur = np.sin((1 - t_) * ang) / np.sin(ang) * dcur + np.sin(t_ * ang) / np.sin(ang) * tgt
                d = dcur / max(np.linalg.norm(dcur), 1e-9)
                q2 = q + d * MM
                U = SF.unit(q2 - SF.CENTRE)
                q2 = surf.point(U[None])[0]
                nq2 = surf.normals(U[None])[0]
                past_face = (q2[1] > SF.AXIS[1] and th0 >= FACE_TH) or abs(SF.theta(q2[None])[0]) > th_t
                if nq2[2] < HANG_NZ and s > 5 and past_face:
                    hanging = True
                    hn = np.array([nq2[0], nq2[1], 0.0]); hn /= max(np.linalg.norm(hn), 1e-9)
                q = q2
                base.append(q); nrm.append(nq2 if not hanging else hn)
            else:
                q = q + np.array([0, 0, -MM])
                base.append(q); nrm.append(hn)
            s += 1.0
            if q[2] < END_Z:
                break
        base, nrm = np.array(base), np.array(nrm)
        sl = np.arange(len(base)) * 1.0
        # smooth the path's course (the walk's corners and the turn into the hang); the root stays put and its first
        # millimetres keep the growth direction (the smoothing grows in over SMOOTH_IN_MM)
        bs = gaussian_filter1d(base, SMOOTH_MM, axis=0, mode='nearest')
        a = SF.sm(0.0, SMOOTH_IN_MM, sl)[:, None]
        base = (1 - a) * base + a * bs
        jh = np.where(np.r_[[False], np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1) < 0.05 * MM])[0]
        if len(jh):                                  # the turn into the hang, over the bending length
            s_h = sl[jh[0]]
            bh = gaussian_filter1d(base, HANG_BEND_MM, axis=0, mode='nearest')
            ah = (SF.sm(s_h - 3 * HANG_BEND_MM, s_h - HANG_BEND_MM, sl) * (1 - SF.sm(s_h + 3 * HANG_BEND_MM, s_h + 5 * HANG_BEND_MM, sl))
                  * SF.sm(0.0, 2 * HANG_BEND_MM, sl))[:, None]     # (the root keeps its own course: a hang that starts
                                                                          #  at the root bent it in its first 5 mm, 638 kinks)
            base = (1 - ah) * base + ah * bh
        nrm = SF.unit((1 - a) * nrm + a * gaussian_filter1d(nrm, SMOOTH_MM, axis=0, mode='nearest'))
        base = over_ear(base, sl)
        h = (1 - w) * lift_curve(sl, Tn, Ln) + w * lift_curve(sl, Ts, Ls)
        X = base + nrm * (h * MM)[:, None]
        # never inside the skin: radially out to CLEAR_MM over it (head only, above the neck)
        hd = X[:, 2] > 0.2
        dep = np.zeros(len(X)); dep[hd] = surf.depth(X[hd])
        bad = dep > -CLEAR_MM * MM
        bad[0] = False
        if bad.any():
            v = SF.unit(X[bad] - SF.CENTRE)
            X[bad] = X[bad] + v * (dep[bad] + CLEAR_MM * MM)[:, None]
        t = np.r_[np.arange(0, min(NEAR_MM, sl[-1]), SEG_NEAR_MM), np.arange(NEAR_MM, sl[-1], SEG_FAR_MM), sl[-1]]
        t = np.unique(t)
        Xs = np.c_[[np.interp(t, sl, X[:, c]) for c in range(3)]].T
        out.append(Xs)
        meta.append(dict(T=(1 - w) * Tn + w * Ts, w=w, exit=ex, s=t, h=np.interp(t, sl, h),
                         course=np.c_[[np.interp(t, sl, base[:, c]) for c in range(3)]].T,
                         course_n=SF.unit(np.c_[[np.interp(t, sl, nrm[:, c]) for c in range(3)]].T),
                         shape_s=np.interp(t, sl, lift_curve(sl, Ts, Ls)) / max(Ts, 1e-9)))
    return out, meta


EAR_MESH = None                   # set in main from the head file's 'ears' (tools/mannequin head.json.gz): the real ear meshes


def ear_depth(X):
    """Depth inside the ear (HH, > 0 inside). With the head's own ear meshes (EAR_MESH): along the nearest ear vertex's
    normal, within 15 mm of the ear; otherwise ponytail_flow's ellipsoid (the creator export has no ear mesh)."""
    X = np.atleast_2d(X)
    if EAR_MESH is None:
        import ponytail_flow as PF
        return PF.ear_depth(X)
    out = -np.ones(len(X))
    for P, N, tree in EAR_MESH:
        d, i = tree.query(X)
        dep = ((P[i] - X) * N[i]).sum(1)
        out = np.where(d < 15 * MM, np.maximum(out, dep), out)
    return out


def over_ear(base, sl):
    """The hair goes over the ear, not through it (John 2026-12-12, "ear probably": the side streak). The skin surface
    has no ear, so hair from above the ear hung plumb from z 0.71 at |x| 0.35 straight through the ear (ellipsoid out
    to |x| 0.37, ponytail_flow.ear_depth) and the drawing hid it inside the ear, leaving a bright edge behind it.
    Each node inside the ear (plus EAR_CLEAR_MM) is moved straight out from the head's axis until it clears; below
    its first contact the hair keeps at least that radius (it hangs from the ear's rim, plumb); the moved stretch is
    smoothed over the bending length and cleared again, so it drapes over the ear in a curve, not a corner."""
    from scipy.ndimage import gaussian_filter1d

    def push(B):
        B = B.copy()
        v = B[:, :2] - np.array(SF.AXIS); r = np.linalg.norm(v, axis=1); v /= np.maximum(r, 1e-9)[:, None]
        dep = ear_depth(B)
        hit = np.where(dep > -EAR_CLEAR_MM * MM)[0]
        if not len(hit):
            return B, False
        for i in hit:
            lo, hi = r[i], r[i] + 0.12
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                q = np.r_[SF.AXIS[0] + mid * v[i, 0], SF.AXIS[1] + mid * v[i, 1], B[i, 2]]
                if ear_depth(q[None])[0] > -EAR_CLEAR_MM * MM:
                    lo = mid
                else:
                    hi = mid
            r[i] = hi
        j0 = hit[0]
        r[j0:] = np.maximum.accumulate(r[j0:]) * (B[j0:, 2] < B[j0, 2] + 1e-9) + r[j0:] * (B[j0:, 2] >= B[j0, 2] + 1e-9)
        B[:, 0] = SF.AXIS[0] + r * v[:, 0]; B[:, 1] = SF.AXIS[1] + r * v[:, 1]
        return B, True

    B, moved = push(base)
    if not moved:
        return base
    for _ in range(2):
        a = SF.sm(0.0, 2 * HANG_BEND_MM, sl)[:, None]
        B = (1 - a) * B + a * gaussian_filter1d(B, HANG_BEND_MM / 2, axis=0, mode='nearest')
        B, _ = push(B)
    return B


def stage_spread(M):
    """Packing pressure on the hanging hair (John 2026-12-12, after the back streaks returned): hair is not a set of
    independent lines; where paths converge it pushes its neighbours aside until its thickness evens out (the swelling
    pressure of a fibre bundle, Goldstein, Warren & Ball 2012: Pi(R) = Pi0 (1 - R/R*)). Here: each guide's hang angle
    round the head is moved toward the angle that spaces all hanging guides evenly by hair count (SPREAD_K of the way),
    by a monotone map, so the order round the head is kept (no hair crosses another). The move grows in over the turn
    into the hang and holds below it; the radius at the new angle is the hang's own radius there (median of the
    hanging guides in that 0.1 rad bin), so the hair lands on the sheet, not inside or off it."""
    hs, ang, rad = [], [], []
    for m in M:
        c = m['course']
        t = np.diff(c, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        down = np.r_[t[:, 2] < -0.97, True]
        tail = np.flip(np.cumprod(np.flip(down))).astype(bool)
        j = int(np.argmax(tail)) if tail.any() else len(c) - 1
        hs.append(j)
        q = c[min(j + 1, len(c) - 1)]
        ang.append(np.arctan2(q[0] - SF.AXIS[0], -(q[1] - SF.AXIS[1])) % (2 * np.pi))
        rad.append(np.hypot(q[0] - SF.AXIS[0], q[1] - SF.AXIS[1]))
    ang, rad, hs = np.array(ang), np.array(rad), np.array(hs)
    o = np.argsort(ang)
    lo, hi = np.percentile(ang, 0.5), np.percentile(ang, 99.5)
    tgt = np.empty_like(ang); tgt[o] = lo + (hi - lo) * (np.arange(len(ang)) + 0.5) / len(ang)
    new = ang + SPREAD_K * (tgt - ang)
    bins = np.floor(ang / 0.1).astype(int)
    rmed = {b: np.median(rad[bins == b]) for b in np.unique(bins)}
    out = []
    for k, m in enumerate(M):
        c = m['course'].copy(); s_ = m['s']; j = hs[k]
        sh = s_[j]
        wgt = SF.sm(sh - 2 * HANG_BEND_MM, sh + HANG_BEND_MM, s_) * SF.sm(0.0, 2 * HANG_BEND_MM, s_)
        b2 = int(np.floor(new[k] / 0.1))
        r_new = rmed.get(b2, rad[k])
        a0 = np.arctan2(c[:, 0] - SF.AXIS[0], -(c[:, 1] - SF.AXIS[1]))
        r0 = np.hypot(c[:, 0] - SF.AXIS[0], c[:, 1] - SF.AXIS[1])
        da = np.angle(np.exp(1j * (new[k] - ang[k])))
        a1 = a0 + wgt * da
        r1 = r0 + wgt * (r_new - rad[k]) * (r0 > 0.5 * rad[k])
        c[:, 0] = SF.AXIS[0] + r1 * np.sin(a1); c[:, 1] = SF.AXIS[1] - r1 * np.cos(a1)
        mm = dict(m); mm['course'] = c; mm['spread_deg'] = float(np.degrees(da)); out.append(mm)
    return out


def stage_stack(head, G, M, level, hpg):
    """The guides re-laid on the stack (stack_field.py's model; John 2026-12-12, the inner layer floated):
    at every node, T = the hair passing there per mm of width x A_hair / PACKING, and lambda = the share of it rooted
    between this guide's root and here (it lies under this guide: hair enters the stack at the skin, the count is
    conserved and hairs do not pass through each other). Height = lambda x T, so the innermost hair lies on the skin
    and the hair from furthest up the flow is the outer surface. The styled lift is a raised floor: a node rides
    k r higher wherever a lifted root lies under it or is its own (its share of the lift zone w, grown in along the
    level's curve from that root), so the lift stands under the outer hair and never in the inner layer."""
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    import stack_field as SFD
    surf = SF.Surface(SF.load_head(head))
    k_lift = LEVELS[level] * BRUSH_R_MM
    C = np.concatenate([m['course'] for m in M]); gid = np.concatenate([np.full(len(m['s']), k) for k, m in enumerate(M)])
    arc = np.concatenate([m['s'] for m in M]); wsh = np.concatenate([m['w'] * m['shape_s'] for m in M])
    tree = cKDTree(C)
    T = np.zeros(len(C)); lam = np.zeros(len(C)); lift = np.zeros(len(C))
    # smooth kernels (round 1 counted guides in a disc: lambda came in steps of one guide, 321 bends under 5 mm):
    # each neighbour guide counts by a Gaussian of its nearest node's distance (R_MM), and lies under this one by a
    # sigmoid of how much shorter its course to here is (ARC_SOFT_MM); T from the same weights (effective width
    # R sqrt(pi)); the lift under a node is the lift of the hair under it, weighted the same way
    Rk = SFD.R_MM * MM
    for i, nb in enumerate(tree.query_ball_point(C, 2.5 * Rk)):
        nb = np.asarray(nb); g = gid[nb]
        d = np.linalg.norm(C[nb] - C[i], axis=1)
        o = np.lexsort((d, g)); g, d2, nbo = g[o], d[o], nb[o]
        first = np.r_[True, g[1:] != g[:-1]]
        g, d2, nbo = g[first], d2[first], nbo[first]
        wd = np.exp(-(d2 / Rk) ** 2)
        T[i] = wd.sum() * hpg / (SFD.R_MM * np.sqrt(np.pi)) * SFD.A_HAIR_MM2 / SFD.PACKING
        oth = g != gid[i]
        sig = 1 / (1 + np.exp(-(arc[i] - arc[nbo]) / ARC_SOFT_MM))
        ww = wd * sig * oth
        lam[i] = ww.sum() / max((wd * oth).sum(), 1e-9)
        lift[i] = (ww * wsh[nbo]).sum() / max(ww.sum(), 1e-9)      # the lift of the hair under it
    out, meta = [], []
    st = np.r_[0, np.cumsum([len(m['s']) for m in M])]
    for k, m in enumerate(M):
        a, b = st[k], st[k + 1]
        h_stack = gaussian_filter1d(lam[a:b] * T[a:b], 2.0, mode='nearest')
        h_under = k_lift * gaussian_filter1d(lift[a:b], 2.0, mode='nearest')    # riding on lifted hair under it
        h_own = k_lift * wsh[a:b]                                               # its own lift, on the level's curve
        h = h_stack + np.maximum(h_under, h_own)
        # a root cannot rise steeper than it leaves the skin: its exit angle, or its level's styled angle where its
        # root is lifted (round 1: temple hair over lifted roots rose 11 mm within a few mm of its own root, a loop)
        Ts, Ls = level_TL(level, m['exit'])
        ang = (1 - m['w']) * m['exit'] + m['w'] * (np.degrees(np.arctan(2 * Ts / Ls)) if LEVELS[level] else m['exit'])
        # the rise from the root is the guidelines' curve: it leaves at ang and reaches the stack's height Hs over
        # L = 2 Hs / tan(ang), tangent there (round 2 capped h at s tan(ang): a straight ramp, then flat, a corner)
        near = m['s'] <= 30.0
        Hs = max(float((h_stack + h_under)[near].max()) if near.any() else 0.0, CLEAR_MM)
        L = 2 * Hs / np.tan(np.radians(ang))
        rho = lift_curve(m['s'], 1.0, L)
        h = h_stack * rho + np.maximum(h_under * rho, h_own)
        h[0] = 0.0
        X = m['course'] + m['course_n'] * (h * MM)[:, None]
        hd = X[:, 2] > 0.2
        dep = np.zeros(len(X)); dep[hd] = surf.depth(X[hd])
        clr = CLEAR_MM * rho * MM                     # the clearance grows in along the same curve
        bad = dep > -clr; bad[0] = False
        if bad.any():
            X[bad] += SF.unit(X[bad] - SF.CENTRE) * (dep[bad] + clr[bad])[:, None]
        out.append(X)
        mm = dict(m); mm.update(h=h, lam=lam[a:b], T_here=T[a:b], lift=lift[a:b]); meta.append(mm)
    return out, meta


SOLVE_SEG_MM = 2.5                # part_lift NAT_SEG_MM: the lift rises over its first 5-10 mm, held by more than one step
SOLVE_SET_MM = (20.0, 45.0)       # Iben et al. 2019 (hang_rods, part_lift NAT_SET_MM): the set holds 20 mm, gone by 45
SOLVE_SET_W = 0.3                 # part_lift NAT_SET_W (DRAFT there): the set's pull per pass
SOLVE_PASSES = 800                # loose_hang LOOSE
SOLVE_VOXEL_MM = 1.5              # the colliders' grid. Round 1 used loose_hang's 3 mm: the ear is 2.6-6.5 mm thick
                                  # (p10-p90, measured on the Blender ear mesh) and the field, smoothed 0.7 voxel, read
                                  # 1-2 mm of extra skin and ear, so contact pushed node 2 out against the pinned node 1:
                                  # 379 bends under 5 mm at the root. A grid samples a feature only at half its size or finer


def solve_inside(surf, body, X):
    """The colliders: the head's skin, the mannequin (neck, shoulders, chest, back) and the ears' meshes."""
    import loose_hang as LH
    out = np.zeros(len(X), bool)
    hd = X[:, 2] > 0.05
    out[hd] = surf.depth(X[hd]) > 0
    out |= LH.body_inside(body, X)
    near = (np.abs(np.abs(X[:, 0]) - 0.34) < 0.15) & (X[:, 2] > 0.2) & (X[:, 2] < 0.75)
    if near.any():
        out[near] |= ear_depth(X[near]) > 0
    return out


def stage_sdf(head):
    import json as _j, gzip as _g
    import loose_hang as LH
    surf = SF.Surface(SF.load_head(head))
    body = MQ.body_table()
    return LH.RS.HR.body_field(lambda X: solve_inside(surf, body, X), (-0.75, -0.75, -0.9), (0.75, 0.8, 1.2),
                               SOLVE_VOXEL_MM * MM)


def stage_solve(head, G, M, hpg, sdf):
    """The stack-laid guides hung as rods (hang_rods.solve, John 2026-12-12 "hang solver now with new lines"): each guide
    resampled to SOLVE_SEG_MM steps, pinned at its root and leaving direction, the first 20 mm held to its laid place as
    a set (Iben et al. 2019: weight 1 to 20 mm, 0 by 45 mm, part_lift's root set) and kept at least its laid height off
    the skin there (floor), the rest free under gravity, bending, contact with the head, ears and body, and the hair's
    fill of space: where hair packs past the rest fill the nodes move down its gradient, so the guides push each other
    apart (the packing the drawn lay could only fake with stage_spread). The rest fill is the profile's PACKING in
    hang_rods' units (it counts a 70 um hair, stack_field an 80 um one): the same thickness T as the stack."""
    import loose_hang as LH
    import ponytail_flow as PF
    HR = LH.RS.HR
    import stack_field as SFD
    sg = SOLVE_SEG_MM * MM
    Xs, ns = [], []
    for g in G:
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
        t = np.arange(0, sl[-1] + 1e-9, sg)
        Xs.append(np.c_[[np.interp(t, sl, g[:, c]) for c in range(3)]].T); ns.append(len(t))
    N = max(ns); S = len(G)
    X0 = np.zeros((S, N, 3))
    for k, x in enumerate(Xs):
        X0[k, :len(x)] = x; X0[k, len(x):] = x[-1]
    n = np.array(ns)
    arc = np.arange(N)[None] * sg * np.ones((S, 1))
    wset = 1 - PF.sm(SOLVE_SET_MM[0] * MM, SOLVE_SET_MM[1] * MM, arc)
    d0 = HR._sample(sdf, X0.reshape(-1, 3))[0].reshape(S, N)
    # a set holds the hair where it was laid, and nothing is laid inside the ear: where the lay ran into a collider (the
    # roots in the fold behind the ear, round 1: the set held them 1.4 mm inside the ear against contact, 92% stretch),
    # that node is left to the solve
    wset = wset * (d0 > 0)
    Lp = LH.LOOSE
    fill = SFD.PACKING * HR.HAIR_AREA_MM2 / SFD.A_HAIR_MM2
    # rest shape = the laid lines (John 2026-12-12, round 3; Takahashi and Batty 2024, arXiv 2409.12362: the rest shape
    # is what holds a groom against gravity). Rounds 1-2 hung them with a straight rest shape: gravity folded every root
    # flat one node past the pin (430 bends under 5 mm at node 1, the top's lift 21 -> 8 mm at 40 mm)
    X, rep = HR.solve(X0, n, sdf, sg, hairs=np.full(S, hpg), rest=X0, passes=SOLVE_PASSES, gravity=Lp['gravity'], bend=Lp['bend'],
                      bend_tip=Lp['bend_tip'], clear=CLEAR_MM * MM, friction=Lp['friction'], fill_rest=fill,
                      fill_voxel=Lp['fill_voxel_mm'] * MM, mm=MM, styled=(X0, wset * SOLVE_SET_W),
                      floor=(np.maximum(d0, 0) * wset, 1.0), final_lengths=3, log=lambda m: print(m, file=sys.stderr))
    Go, Mo = [], []
    for k, m in enumerate(M):
        s_new = np.arange(n[k]) * SOLVE_SEG_MM
        mm_ = dict(m)
        for key, v in m.items():
            if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == len(m['s']) and key != 's':
                mm_[key] = np.interp(s_new, m['s'], v)
        mm_['s'] = s_new
        mm_['course'] = X0[k, :n[k]]; mm_.pop('course_n', None)
        Go.append(X[k, :n[k]].copy()); Mo.append(mm_)
    return Go, Mo, rep


def gauges(F, R, G, M, head):
    surf = SF.Surface(SF.load_head(head))
    rep = dict(guides=len(G))
    total = float((F['density'] * F['area']).sum() * (SF.HH_MM / 10) ** 2)
    rep['hairs_on_scalp'] = int(total); rep['hairs_per_guide'] = round(total / len(G), 1)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(R['P']).query(R['P'], k=2)
    rep['root_spacing_mm_median_p5_p95'] = [round(float(np.percentile(d[:, 1] / MM, p)), 2) for p in (50, 5, 95)]
    nz = R['N'][:, 2]
    regions = dict(top=nz > 0.5, side=(nz < 0.3) & (np.abs(R['P'][:, 0]) > 0.15), back=(nz < 0.5) & (R['P'][:, 1] > 0.12),
                   hairline=np.array([m['exit'] < 20 for m in M]))
    for nm, sel in regions.items():
        ii = np.where(sel)[0]
        if not len(ii):
            continue
        hs = [[float(np.interp(v, M[i]['s'], M[i]['h'])) for v in (5, 10, 20, 40)] for i in ii]
        # measured off the skin, not the curve: the guide's distance outside the skin (depth < 0 outside)
        ds = []
        for i in ii:
            Xs = G[i]; s = M[i]['s']
            dd = -surf.depth(Xs) / MM
            ds.append([float(np.interp(v, s, dd)) for v in (5, 10, 20, 40)])
        ang = []
        for i in ii:
            v = G[i][1] - G[i][0]; v /= np.linalg.norm(v)
            ang.append(np.degrees(np.arcsin(np.clip(v @ R['N'][i], -1, 1))))
        rep['region_' + nm] = dict(n=len(ii), lift_curve_mm_at_5_10_20_40=np.round(np.median(hs, 0), 1).tolist(),
                                   off_skin_mm_at_5_10_20_40=np.round(np.median(ds, 0), 1).tolist(),
                                   leave_deg_median=round(float(np.median(ang)), 1),
                                   exit_deg_median=round(float(np.median([M[i]['exit'] for i in ii])), 1))
    inside = sum(int((surf.depth(g[1:][g[1:, 2] > 0.25]) > 0).sum()) for g in G)
    rep['nodes_inside_skin'] = inside
    rep['nodes_inside_ear'] = int(sum((ear_depth(g) > 0).sum() for g in G))
    # tightest bend over the first 45 mm (radius from three points)
    rmin = []
    for g, m in zip(G, M):
        j = m['s'] <= NEAR_MM
        P = g[j]
        if len(P) < 3:
            continue
        a, b, c = P[:-2], P[1:-1], P[2:]
        ab, bc, ca = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        R_ = ab * bc * ca / np.maximum(4 * area, 1e-12) / MM
        rmin.append(float(R_.min()))
    rep['tightest_bend_mm_p5_median'] = [round(float(np.percentile(rmin, 5)), 1), round(float(np.median(rmin)), 1)]
    rep['kinks_under_5mm'] = int((np.array(rmin) < 5).sum())
    return rep


def draw(head, R, G, M, out, quick, level):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    import ponytail_flow as PF
    surf = SF.Surface(SF.load_head(head))
    Pc = SF.load_head(head)
    Pc = Pc[Pc[:, 2] > 0.05]
    views = [('front', 0, 8), ('side (her right)', -90, 8), ('back', 180, 8)]
    if not quick:
        views += [('3/4 front', -40, 15), ('3/4 back', -140, 15), ('top', 0, 80)]
    cmap = plt.get_cmap('viridis')
    fig, axs = plt.subplots(1, len(views), figsize=(5 * len(views), 5.8), dpi=120)
    for ax, (title, az, el) in zip(axs, views):
        right, up, fwd = PF.camera(az, el)
        nrm = SF.unit(Pc - SF.CENTRE)
        o = np.argsort(Pc @ fwd)
        L = SF.unit(fwd + 0.5 * up - 0.4 * right)
        sh = np.clip(0.72 + 0.28 * (nrm @ L), 0.5, 1.0)
        vis = (nrm @ fwd) > -0.15
        ax.scatter((Pc @ right)[o][vis[o]], (Pc @ up)[o][vis[o]], c=np.c_[sh, sh, sh][o][vis[o]] * [0.86, 0.84, 0.82],
                   s=14, linewidths=0, zorder=1)
        segs, cols, zs = [], [], []
        for g, m in zip(G, M):
            hid = PF.hidden(surf, g, fwd)
            x, y = g @ right, g @ up
            ok = np.where(~(hid[:-1] | hid[1:]))[0]
            if not len(ok):
                continue
            segs.extend(np.stack([np.c_[x[ok], y[ok]], np.c_[x[ok + 1], y[ok + 1]]], axis=1))
            hm = 0.5 * (m['h'][ok] + m['h'][ok + 1])
            cols.extend(cmap(np.clip(hm / 45.0, 0, 1)))
            zs.extend(0.5 * (g[ok] + g[ok + 1]) @ fwd)
        oo = np.argsort(zs)
        ax.add_collection(LineCollection([segs[j] for j in oo], colors=[cols[j] for j in oo], linewidths=0.55, zorder=3))
        rv = (R['N'] @ fwd) > 0.1
        ax.scatter(R['P'][rv] @ right, R['P'][rv] @ up, s=1.2, c='#7b1e1e', zorder=4, linewidths=0)
        ax.set_aspect('equal'); ax.set_xlim(-0.62, 0.62)
        ax.set_ylim(-0.45, 1.2) if el < 60 else ax.set_ylim(-0.75, 0.85)
        ax.axis('off'); ax.set_title(title, fontsize=12)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 45))
    fig.colorbar(sm, ax=axs, shrink=0.5, label='lift: mm off the skin')
    fig.suptitle('Standard profile, %s: %d guide hairs (roots dark red), cut at the shoulder' % (level.replace('_', ' '), len(G)), fontsize=12)
    fig.savefig(os.path.join(out, 'guides-%s.png' % level), bbox_inches='tight'); plt.close(fig)


def draw_section(head, G, M, out, level):
    """Section cuts: every guide node inside a 6 mm slab, side view (the hair's cross-section, the contour check),
    at the midline and 0.15 / 0.25 HH to her right; coloured by lift."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    Pc = SF.load_head(head)
    X = np.concatenate([g for g in G]); H = np.concatenate([m['h'] for m in M])
    fig, axs = plt.subplots(1, 3, figsize=(18, 6), dpi=120)
    for ax, xc in zip(axs, (0.0, -0.15, -0.25)):
        sk = Pc[(np.abs(Pc[:, 0] - xc) < 0.004) & (Pc[:, 2] > 0.3)]
        ax.scatter(sk[:, 1], sk[:, 2], s=2, c='#999')
        j = (np.abs(X[:, 0] - xc) < 3 * MM) & (X[:, 2] > 0.3)
        sc = ax.scatter(X[j, 1], X[j, 2], s=3, c=H[j], cmap='viridis', vmin=0, vmax=45)
        ax.set_aspect('equal'); ax.set_xlim(-0.4, 0.5); ax.set_ylim(0.3, 1.15); ax.grid(alpha=0.3)
        ax.set_title('cut at x = %+.2f HH (front to the left)' % xc)
    fig.colorbar(sc, ax=axs, shrink=0.6, label='lift: mm off the skin')
    fig.savefig(os.path.join(out, 'section-%s.png' % level), bbox_inches='tight'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('out')
    ap.add_argument('--level', default='half_off_base', choices=list(LEVELS))
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--cache', default=None)
    ap.add_argument('--length-mm', type=float, default=300.0)
    ap.add_argument('--lay', default='stack', choices=('stack', 'curve'),
                    help='stack: heights from the stack (lambda x T, the default); curve: the first fixed lift curve')
    ap.add_argument('--solve', action='store_true', help='hang the stack-laid guides with hang_rods (head, ears, body, packing)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, 'cache')
    hk = SC.arr_key(SF.load_head(a.head))
    import gzip
    global EAR_MESH
    hd_ = json.load(gzip.open(a.head))
    if 'ears' in hd_:
        from scipy.spatial import cKDTree
        EAR_MESH = []
        for e in hd_['ears']:
            P = np.array(e['p'], float).reshape(-1, 3); N = np.array(e['n'], float).reshape(-1, 3)
            EAR_MESH.append((P, N, cKDTree(P)))
        hk = (hk, SC.arr_key(*[m[0] for m in EAR_MESH]))
    F = SC.cached(cache, 'scalp', (hk, SC.file_key(SF.__file__)), lambda: stage_scalp(a.head))
    R = SC.cached(cache, 'roots', (hk, SC.arr_key(F['P'], F['density']), GUIDE_MM, SC.src_key(inspect.getsource(stage_roots))),
                  lambda: stage_roots(F))
    G, M = SC.cached(cache, 'guides', (hk, SC.arr_key(R['P']), a.level, a.length_mm, T_NAT_MM, BRUSH_R_MM, LIFT_ZONE_NZ,
                                        SEG_NEAR_MM, NEAR_MM, SEG_FAR_MM, HANG_NZ, HANG_BEND_MM, END_Z, EAR_CLEAR_MM, SC.src_key(inspect.getsource(over_ear)),
                                        SC.src_key(inspect.getsource(stage_guides)), SC.src_key(inspect.getsource(lift_curve)),
                                        SC.src_key(inspect.getsource(level_TL)), PART_PUSH, PART_BACK, BACK_PUSH, FACE_TH, FACE_SPREAD,
                                        COMB_IN_MM, TURN_R_MM, SMOOTH_MM, SMOOTH_IN_MM, CLEAR_MM),
                     lambda: stage_guides(a.head, F, R, a.level, a.length_mm))
    if a.lay == 'stack':
        tot = float((F['density'] * F['area']).sum() * (SF.HH_MM / 10) ** 2)
        hpg = tot / len(G)
        M = SC.cached(cache, 'spread', (SC.arr_key(*[m['course'] for m in M]), SPREAD_K, HANG_BEND_MM,
                                         SC.src_key(inspect.getsource(stage_spread))), lambda: stage_spread(M))
        G, M = SC.cached(cache, 'stack', (SC.arr_key(*[m['course'] for m in M]), a.level, round(hpg, 3), SC.src_key(inspect.getsource(stage_stack)), ARC_SOFT_MM,
                                          SC.file_key(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stack_field.py'))),
                         lambda: stage_stack(a.head, G, M, a.level, hpg))
    solve_rep = None
    if a.solve:
        import loose_hang as LH
        sdf = SC.cached(cache, 'sdf', (hk, SC.src_key(inspect.getsource(solve_inside)), SC.src_key(inspect.getsource(ear_depth)),
                                       EAR_CLEAR_MM, SOLVE_VOXEL_MM, SC.src_key(inspect.getsource(stage_sdf))),
                        lambda: stage_sdf(a.head))
        G0 = G
        G, M, solve_rep = SC.cached(cache, 'solve', (SC.arr_key(*G0), round(hpg, 3), SOLVE_SEG_MM, SOLVE_SET_MM, SOLVE_SET_W, SOLVE_PASSES, CLEAR_MM,
                                                     sorted(LH.LOOSE.items()), SC.src_key(inspect.getsource(stage_solve)),
                                                     SC.file_key(LH.RS.HR.__file__)),
                                    lambda: stage_solve(a.head, G0, M, hpg, sdf))
    rep = gauges(F, R, G, M, a.head)
    rep['solved'] = bool(a.solve)
    if solve_rep:
        rep['solve'] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in solve_rep.items()}
    rep['lay'] = a.lay
    rep['level'] = a.level
    rep['stages'] = SC.report()
    draw(a.head, R, G, M, a.out, a.quick, a.level)
    draw_section(a.head, G, M, a.out, a.level)
    rep['stages_with_draw'] = SC.report()
    json.dump(rep, open(os.path.join(a.out, 'profile-%s.json' % a.level), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
