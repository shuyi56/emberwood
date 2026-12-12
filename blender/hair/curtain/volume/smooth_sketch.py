"""The smooth guide set: every long guide drawn from the rules alone, with none of the inherited bends (John: "Show me
the smooth version without any of the noise and twists and bends"). A sketch of the foundation, not a groom.

    python3 blender/hair/curtain/volume/smooth_sketch.py GUIDES.npz HEADMESH BODY.npz OUT_DIR --cache DIR

Each long guide (part 1) keeps only its root and its length (the cut). Its path is rebuilt from three rules:
1. Flow over the scalp (natural distribution: combed away from the part, then gravity decides where it settles):
   the direction is the sideways pull away from the part, fading over SIDE_FADE_MM (layers.SIDE_FADE_MM), plus
   gravity, projected onto the scalp. Behind the crown the pull is away from the crown point (layers.py h44).
2. Height over the scalp: lift_field's rule (v06): the follicle exit, base-control cap, a 19 mm brush turn, onto
   T(z) - BUDGET * d0 (the lift shell less the hair rooted between the part and this root).
3. Off the head: where the scalp turns under (its normal points below LEAVE_NZ) the hair falls straight with gravity,
   pushed clear of the body.
No noise, locks, flicks, inward ends or layered-cut shapes: those come back later as the styled layer (compose.py).
"""
import json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import lift_field as LF  # noqa: E402
GD = LF.GD; LY = LF.LY; SC = GD.SC; MM = GD.MM
MMS = GD.M_PER_HH * 1000   # HH units to mm

STEP_MM = 1.0
BLEND_MM = 20.0        # leave-point blend, same span as compose.join's blend
MIN_RADIUS_MM = 19.05  # lift_field's brush radius: no turn tighter than the round brush
# Comb heading over the top, degrees from sideways toward the back, against head y (mm, face -). MEASURED on
# side_024b.jpg with a structure tensor (sigma 4 px), strands 12-24 px inside the top outline, median angle to the
# outline per band (side-photo-heading.png): front of top 65 deg across (25 back), top 28 (62 back), behind 7.5 (83
# back). Photo x mapped to head y linearly from the hairline (x 390, y -98) to the back of the head (x 130, y +102):
# EXPERIMENTAL mapping. The hairline end (15) and the nape end (90) are held flat.
HEAD_Y_MM = [-98.0, -25.0, 29.0, 83.0, 120.0]
BACK_DEG = [15.0, 25.0, 62.0, 83.0, 90.0]
# v08d (John circled a line across the back of the head): the back hair followed the skull 15 mm under its widest
# point (lift_field's LEAVE_NZ -0.25) and then hung, so every strand bent inward at the same height (hair back y 104
# at z 130-140, 101 below): a horizontal crease. A strand hanging under gravity loses its support where the surface
# stops facing up, at the widest point (normal z = 0); below that nothing pulls it in. SOURCED rule (statics).
LEAVE_NZ = 0.0
# Front and back sections split at the ear-to-ear line over the top of the ears (the standard sectioning line; the ears'
# centre here is y 12 mm, ear_v). SOURCED rule, measured position. SHOULDER_CLEAR_MM EXPERIMENTAL.
EAR_Y_MM, SHOULDER_CLEAR_MM = 12.0, 25.0
# v08f (John: "Hair hugs the scalp too much"). The outer surface over the head, by height, MEASURED on curtain.jpg
# (hairline-to-chin matched, diag_lift.photo_outline): the outline's half-width less the skull's at the same height is
# 32-34 mm from z 160 to 200, and the hair's top stands 38 mm over the skull's top; less a wig cap's 4 mm (3 to 5, the
# h-series shell note in guides.py) that is 28-34 mm. Below z 160 the outline widens with the layers' flicks (styling),
# so the side value is held. The old target (layers.shell_mm) averaged the photo's shell with the bang's 9 mm lift,
# halving it (19.5 mm at the vertex, 9-10 mm at the sides), and the budget then took up to 7 mm more off.
# The photo is a wig on a display head: its volume may run larger than real hair's. MEASURED, wig cap EXPERIMENTAL.
PHOTO_Z_MM = [100.0, 160.0, 180.0, 200.0, 215.0, 230.0]
PHOTO_T_MM = [28.0, 28.0, 28.0, 29.0, 34.0, 34.0]
DRAPE = 1.0     # on the body, the section is swept forward/back as strongly as gravity pulls it down. EXPERIMENTAL
# v12 forward arch. APEX_Y_MM: where side_024b's flow splits (forward ahead of it, back behind), about 13-20 mm ahead of
# the head's middle (MEASURED, rough: 0.89 mm/px). FWD_DEG: curtain.jpg's strands beside the part at the front of the
# top lean 48-53 deg from vertical in the front view, so 37-42 deg forward of sideways (MEASURED). ARCH_MM: the forward
# run before the turn down on side_024b, about 60 px = 50 mm (MEASURED). APEX_BLEND_MM EXPERIMENTAL.
APEX_Y_MM, FWD_DEG, ARCH_MM, APEX_BLEND_MM = -20.0, 40.0, 50.0, 20.0
# v37 (John: "why the bald spot in the middle"): the forehead stood bare between the bangs' inner edges, |x| 44-53 mm
# from z 170 to 130 (eye corner to eye corner), because the bang roots were combed 40 deg forward of SIDEWAYS from the
# part (FWD_DEG, the top's strands beside the part), so even the innermost bang hair was 40 mm out by the hairline.
# The bang is dried "toward your nose, not straight down" first (TYME), then away: its comb starts straight forward
# (90 deg from sideways) and turns out over ARCH_MM like the rest. With the cross-over cut the centre then reaches the
# nose bridge, as the guide's shortest point does (freesaloneducation.com).
BANG_TO_NOSE, BANG_NOSE_DEG = True, 65.0   # round 2: 90 hung the centre plumb as a blunt fringe; 65 is between it and the top's 40 (EXPERIMENTAL)
MID_FADE_MM = 20.0   # behind the part: width over which the sideways comb grows from 0 at the midline. EXPERIMENTAL


# v14 (John: "redo the entire field with proper S curves"; "a full field problem"). Below the head the fall follows
# curtain.jpg's own field: the median strand angle from vertical at each height above the chin, + down and out from
# the body's axis, - down and in (field_angles.py on curtain.jpg, every hair pixel below the temple outside the face,
# 0.56 mm/px, chin at CHIN_Z_MM on the creator head). MEASURED. Out from the temple to the chin, vertical at the chin,
# in below it: one S through every strand, not a bend at the tips. Gravity alone made this field plumb (v12: 0 deg).
FALL_Z_MM = [125.0, 75.0, 25.0, -25.0, -75.0, -125.0, -175.0, -230.0]
FALL_DEG_PHOTO = [17.0, 30.9, 19.9, -4.1, -7.7, -25.1, -38.7, -42.7]
# v16: the free fall's lean may only fall from the top down (a convex arch into a straight diagonal, no re-flare).
# The photo's top band (+17) is hair still lying on the temple, so above the steepest band the lean holds at its max.
FALL_MONO = True
_PK = int(np.argmax(FALL_DEG_PHOTO))
FALL_DEG = ([FALL_DEG_PHOTO[_PK]] * _PK + FALL_DEG_PHOTO[_PK:]) if FALL_MONO else FALL_DEG_PHOTO
# v19 (John: "Fan is way too much"): v18's outline was 22-40 mm wider than curtain.jpg's from 110 to 10 mm above the
# chin (half-width 146-179 vs 124-143: outline-photo-v14-v18.png). The strand texture's median lean (31 deg at 100..50)
# is not the outline's: the photo's own outline widens at 14 deg (150..100), 15 deg (100..50), 7 deg (50..0), MEASURED
# from its silhouette, both sides averaged. Above the chin the free fall takes the outline's slope (held monotone, so
# no re-flare); below it the strand field as before. v16's reading of the +17 band as temple-hugging hair was wrong.
FALL_DEG_OUTLINE = [15.0, 15.0, 7.0]
FALL_DEG = FALL_DEG_OUTLINE + FALL_DEG[3:]
CHIN_Z_MM = 8.0
LEAN_ACROSS_ONLY = True
# v26 (John: "You need a forward curve from the sides"; "read the actual guide"). Sam Villa, blow dry in 6 steps: "for
# the side area below the parietal ridge, place the brush ... about 2 to 3 inches back from the hairline. Push the brush
# forward", and to finish "push the back parietal-ridge hair forward"; long layering: each section is over-directed
# "all the way forward so that it wraps around the head shape", shortest beside the face, longer toward the back. So a
# root within FWD_BACK_MM (2 in, the guide's lower figure) behind the side hairline (y FWD_HAIRLINE_Y_MM at ear height,
# MEASURED on the roots) falls in one smooth curve forward and in, to lie over the front of the shoulder by the time it
# reaches the body's top line: the root nearest the face lands nearest the neck (FWD_X_MM[0], the neck's half-width 52
# + 8, MEASURED), the furthest back at mid-shoulder (FWD_X_MM[1], where v25's front hair landed), in root order, so the
# hair lies across the chest as a sheet (v25: a 73 x 44 mm patch of scalp landed in one 22 x 10 mm knot).
# FWD_CLEAR_MM and the landing range are EXPERIMENTAL.
FWD_CURVE = True
FWD_HAIRLINE_Y_MM, FWD_BACK_MM, FWD_FRONT_Y_MM = -18.0, 51.0, -67.0
FWD_X_MM = (60.0, 120.0)
FWD_CLEAR_MM = 2.0      # round 4: the collider's own clearance, so the hair lies on the chest and the body stops its drift in
LEAVE_TOP_NZ = 0.5
LEAVE_AT_HAIRLINE = True
HAIRLINE = None     # (lon deg, z HH), set in main from the roots      # v15: no leaving on the top of the head (above about 30 deg up from the head centre's level)


def fall_dir(q, body_y=0.0):
    """The fall field at q (HH): down, leaning out (or in) from the body's vertical axis by the photo's angle."""
    a = np.radians(np.interp(q[2] * MMS - CHIN_Z_MM, FALL_Z_MM[::-1], FALL_DEG[::-1]))
    o = np.array([q[0], q[1] - body_y, 0.0]); o /= np.linalg.norm(o) + 1e-12
    if LEAN_ACROSS_ONLY:
        # v26 (John: "Back flow looks wrong, what is this shape"): the angles are curtain.jpg's FRONT view, so they are
        # the lean across (x) only. Applied out from the axis in every direction they pushed the back out 13-20 deg from
        # the crown to ear level: 78 mm off the nape, 118 mm off the neck (diag-v25-back-profile.png). Front to back
        # the fall is plumb from the occipital (gravity; the back is dried down, nozzle to the floor: Salon Today).
        # full across the sides (scaled by the axis direction's x share it lost 7-13 mm of the photo's half-width at
        # the chin, 124 against 131-137), fading to none only at the midline, over the part's own fade width
        wx = min(abs(q[0]) * MMS / MID_FADE_MM, 1.0); wx = wx * wx * (3 - 2 * wx)
        f = np.sin(a) * np.array([np.sign(q[0]) * wx, 0.0, 0.0]) + np.cos(a) * np.array([0.0, 0.0, -1.0])
        return f / np.linalg.norm(f)
    return np.sin(a) * o + np.cos(a) * np.array([0.0, 0.0, -1.0])


# v27 (John chose "One spread curve (clothoid)"; v26's ease ran only to the shoulder's height and the shoulder did the
# rest: 39 deg of turn from the temple to the neck, then 136 deg packed below z -60, diag-v26-curve-carry.png). A curve
# whose curvature grows linearly with arc length, a clothoid, varies its curvature least for a given turn and has no
# curvature jumps (McCrae & Singh 2008, "Sketching piecewise clothoid curves"; Bertails-Descoubes 2012,
# "Super-clothoids": circular-arc pieces show "displeasing discontinuities"). The round brush wraps the section's
# length forward, most at the ends (Sam Villa, blow dry in 6 steps and long layering). So from where the hair leaves the
# head to its tip, the tangent turns forward and in by phi(s) = TURN (s / Ls)^2: straight at the leave point (curvature
# 0, so it joins the scalp's tangent leave with no corner, v15) and bending more every step to the tip.
# TURN by root, nearest the face to furthest back: FWD_TURN_DEG (EXPERIMENTAL). In toward the neck by FWD_IN_DEG
# (EXPERIMENTAL). The body: the curve is moved out of it by a displacement spread along the strand (Gaussian,
# FWD_PUSH_SIGMA_MM) a few times over, so it lies over the shoulder in a curve, never a step-by-step slide (v26's kinks).
FWD_CLOTHOID = True
FWD_TURN_DEG = (90.0, 70.0)   # round 4: the furthest-back roots at 45 did not clear the shoulder's front and the push
                               # carried them out over the arm (x 190); EXPERIMENTAL
FWD_LON_IN = 1.0    # v30: share of (90 - longitude) the bend turns in by
FWD_IN_DEG = 0.0   # round 4: the fall field already leans in below the chin (the photo's -4 to -43 deg, MEASURED);
                   # 30 more drew the two sides' tips together at the sternum (round 3)
FWD_PUSH_SIGMA_MM, FWD_PUSH_ITERS, FWD_PUSH_CLEAR_MM = 25.0, 12, 2.0


# v28 (John chose "End the curve on the chest"; "Fix bend and curve backwards the front bangs"). The forward turn grows
# as the clothoid only until the hair is clear of the body: in front of the shoulder's front face (FWD_PUSH_CLEAR_MM)
# and below its top. From there the turn returns to the fall field over CHEST_EASE_MM by a cubic Hermite in arc length
# that starts with the turn and curvature it has (G2 at the join) and ends at 0 turn with 0 curvature (G2 into the
# hang), so the hair lies down the chest instead of standing off it (v27: tips a median 23 mm, p90 82 mm off the
# chest). CHEST_EASE_MM EXPERIMENTAL.
CHEST_EASE_MM = 80.0
GRAZE_PLUMB, GRAZE_BLEND_MM = False, 40.0   # v30: off. Plumb by height turned hair that never touched the shoulder straight
# (John: "the blue falls straight because it does not graze the shoulder"); the hang (HANG_SIDES) decides contact   # v29: plumb from 40 mm above the shoulder's top line down (blend EXPERIMENTAL)
# The bang: curtain bangs are dried "toward your nose ... then away from your face" (TYME; ipsy) and the face frame
# opens "flowing away from the face" (Sam Villa, long layering). The bang's fall turns back and out by the same
# clothoid, BANG_TURN_DEG at its tip, BANG_OUT_DEG out from straight back. Both EXPERIMENTAL.
BANG_BACK = True
BANG_TURN_DEG, BANG_OUT_DEG = 60.0, 80.0   # v29 (John: "less frontal bend more to the side"): 45 -> 80, mostly sideways


def clothoid_fall(path, Ls, rk, sd, col, bang=False, sh=None, r0g=None):
    st = STEP_MM * MM
    P0 = np.asarray(path[-1], float)
    # round 2: start along the fall field, not the last scalp step. Side roots leave at the head's widest point while
    # their comb still runs sideways or back (t_z just under 0), so the last step pointed out or back horizontally and
    # the turn swung the hair out into loops (round 1). The fall's own start is what v15 joined to (round_turns in
    # the lift rounds that join to the brush radius, as before).
    T0 = fall_dir(P0, 0.0)
    sx = np.sign(P0[0]) or sd
    if bang:
        b = np.radians(BANG_OUT_DEG); F = np.array([sx * np.sin(b), np.cos(b), 0.0]); th = np.radians(BANG_TURN_DEG)
    else:
        # v30 (John: "apply the curve depending on longitude and latitude"): the bend runs forward for a root at the
        # side of the head and turns in toward the chest's middle for one nearer the face, by the root's longitude lon
        # (0 at the face's midline, 90 deg at the ear): in by 90 - lon. A root high on the head (latitude) has more
        # hair before the shoulder, and the clothoid spreads the same turn over that length. EXPERIMENTAL mapping.
        lon = np.degrees(np.arctan2(abs(r0g[0]), -r0g[1])) if r0g is not None else 90.0
        b = np.radians(np.clip(90.0 - lon, 0.0, 90.0) * FWD_LON_IN)
        F = np.array([-sx * np.sin(b), -np.cos(b), 0.0])
        th = np.radians(FWD_TURN_DEG[0] + (FWD_TURN_DEG[1] - FWD_TURN_DEG[0]) * rk)
    n = max(int(Ls / st), 2); u = (np.arange(n) + 0.5) / n
    ph = th * u * u                                      # turn so far: curvature 2 th s / Ls^2, linear in s
    ds = Ls / n; kc = None; phc = None; t0 = None; Le = CHEST_EASE_MM * MM
    # round 3: the turn is taken off the local fall field, not off the leave direction: the field's width (the
    # photo's outline: out to the chin, in below it) is kept and the forward sweep is added along the length. Round 2
    # held the leave's 15 deg lean out all the way down and the sides flared over the arms (x 190 at the shoulders).
    P = [P0]
    for k in range(n):
        q = P[-1]
        if sh is not None and t0 is None and not bang:
            sz, sf = sh
            # v29 round 2: the ease itself still carries the hair forward (about phi Le / 2 + kappa Le^2 / 12), so it
            # starts that much early and the hair arrives at the shoulder's front face, not 36 mm (median) past it
            kk = (ph[k] - ph[k - 1]) / ds if k > 0 else 0.0
            ahead = np.sin(ph[k]) * Le / 2 + kk * Le * Le / 12
            if q[2] < sz(q[0]) + GRAZE_BLEND_MM * MM and q[1] - ahead < sf(q[0]) - FWD_PUSH_CLEAR_MM * MM:
                t0 = k; phc = ph[k]; kc = (ph[k] - ph[k - 1]) / ds if k > 0 else 0.0
        if t0 is not None:
            t = min((k - t0) * ds / Le, 1.0)                 # Hermite: phi(0)=phc, phi'(0)=kc, phi(1)=0, phi'(1)=0
            ph[k] = (2 * t**3 - 3 * t**2 + 1) * phc + (t**3 - 2 * t**2 + t) * Le * kc
        g = fall_dir(q, 0.0)
        if sh is not None and not bang and GRAZE_PLUMB:
            # v29 (John: "did not consider how grazing the shoulder bends here"): below the shoulder's top the hair
            # hangs by gravity and wraps the body by contact; the photo's lean in there is the outline of hair lying
            # on the body, not a free direction (v28: 44 deg in, median 20 mm off the chest, diag-v28-shoulder-graze)
            w = float(np.clip((sh[0](q[0]) + GRAZE_BLEND_MM * MM - q[2]) / (GRAZE_BLEND_MM * MM), 0, 1)); w = w * w * (3 - 2 * w)
            g = (1 - w) * g + w * np.array([0.0, 0.0, -1.0]); g /= np.linalg.norm(g)
        Bk = F - np.dot(F, g) * g; Bk /= np.linalg.norm(Bk) + 1e-12
        P.append(q + (np.cos(ph[k]) * g + np.sin(ph[k]) * Bk) * ds)
    P = np.array(P)
    k = np.arange(-int(3 * FWD_PUSH_SIGMA_MM / STEP_MM), int(3 * FWD_PUSH_SIGMA_MM / STEP_MM) + 1)
    ker = np.exp(-0.5 * (k * STEP_MM / FWD_PUSH_SIGMA_MM) ** 2); ker /= ker.sum()
    pin = np.clip(np.arange(len(P)) * STEP_MM / (2 * FWD_PUSH_SIGMA_MM), 0, 1)   # the leave point stays put
    for _ in range(FWD_PUSH_ITERS):
        Q = col.push(P, FWD_PUSH_CLEAR_MM * MM); D = np.where(np.isfinite(Q), Q - P, 0.0)
        if np.abs(D).max() < 0.05 * MM:
            break
        Dp = np.vstack([np.repeat(D[:1], len(k) // 2, 0), D, np.repeat(D[-1:], len(k) // 2, 0)])
        Ds = np.array([np.convolve(Dp[:, c], ker, 'valid') for c in range(3)]).T
        # the spread push never undercuts the local one (the body must be left), and grows only where the body is
        Ds = np.where((np.linalg.norm(D, axis=1) > np.linalg.norm(Ds, axis=1))[:, None], D, Ds)
        P = P + Ds * pin[:, None]
    return [p for p in P]


def walk(r0, L, col, crown, sd, dist_at, tr, body_y=0.0, part_end_y=np.inf, shoulder_z=None, shoulder_front=None, shoulder_back=None, sec=None):
    """One guide from root r0 (HH), length L (HH)."""
    st = STEP_MM * MM
    q = col.surface((r0 - GD.HC)[None])[0]              # the root on the scalp
    if not np.isfinite(q).all() or np.linalg.norm(q - r0) > 5 * MM:
        q = r0.copy()
    path = [q]; s = 0.0; on = True; k_leave = None
    front = r0[1] * MMS < EAR_Y_MM
    fwd = None
    if FWD_CURVE and shoulder_z is not None and sec != SEC_BANG and r0[1] * MMS < FWD_HAIRLINE_Y_MM + FWD_BACK_MM:
        front = True
        rk = float(np.clip((r0[1] * MMS - FWD_FRONT_Y_MM) / (FWD_HAIRLINE_Y_MM + FWD_BACK_MM - FWD_FRONT_Y_MM), 0, 1))
        xt = (FWD_X_MM[0] + (FWD_X_MM[1] - FWD_X_MM[0]) * rk) * MM
        fwd = dict(xt=xt, yt=shoulder_front(xt) - FWD_CLEAR_MM * MM, zs=shoulder_z(xt), qf=None, z0=None, rk=rk, x_in=FWD_X_MM[0] * MM)
    while s < L - 1e-9 and len(path) < 4000:
        q = path[-1]
        n = (q - GD.HC); n /= np.linalg.norm(n)
        if on:
            # one continuous comb field (v08, John's crown): sideways off the part at the front, turning backward
            # over the top as side_024b shows; no switch at the crown (the old step made the pinwheel and bare ring)
            phi = np.radians(np.interp(q[1] * MMS, HEAD_Y_MM, BACK_DEG))
            wtri = tri_w(r0)
            if wtri > 0:
                # v21: only inside the bang triangle (tri_w), not in a band across the head
                # v12 (John: "the roots are curving forward and horizontal, that's what gives the arch"): a root ahead
                # of the apex is combed forward first, FWD_DEG ahead of sideways, and turns out and back over ARCH_MM
                # (dried "toward your nose, not straight down ... then away from your face", TYME; ipsy). The old
                # table's "back" at the front was the photo's strand line read with the wrong sign.
                uf = np.clip(s / (ARCH_MM * MM), 0, 1); uf = uf * uf * (3 - 2 * uf)
                f0 = -np.radians(BANG_NOSE_DEG if (sec == SEC_BANG and BANG_TO_NOSE) else FWD_DEG) * np.clip((TRI_APEX_Y_MM - r0[1] * MMS) / APEX_BLEND_MM, 0, 1) * wtri
                phi = (1 - uf) * f0 + uf * phi
            phi_b = phi
            if sec == SEC_SIDE:
                # v23 face frame: dried "away from the face to direct hair back" (Salon Today, long layered hair)
                phi = max(phi, np.radians(SIDE_BACK_DEG))
            wf = fwd_push_w(r0, sec)
            if wf > 0:
                # v33 (John: "that hair is curving back straight behind"): the roots beside the bangs left heading out and
                # 13-45 deg BACK (BACK_DEG, SIDE_BACK_DEG) while the bang roots beside them left 42 deg forward: a 59 deg
                # split that opened a bare part at the temple (246 scalp points with no hair within 6 mm). Sam Villa
                # pushes the hair forward from 2-3 in behind the hairline, so these roots leave as the bang does
                # (FWD_DEG forward of sideways) and turn out to sideways, never back, over ARCH_MM; the walk's own
                # fade then brings them down.
                uf = np.clip(s / (ARCH_MM * MM), 0, 1); uf = uf * uf * (3 - 2 * uf)
                # v40 (John: "why are they following the inner flow rather than their more natural downwards motion"):
                # started at the bang's 40 deg forward, the temple roots (|x| 40-62, y -62..-44) ran 17 mm forward between
                # z 200 and 110 (1 mm before v33) and only 27 mm out (51 before): they followed the bang's flow and
                # packed against its edge, leaving thin gaps behind. The bare temple only needed them never to go BACK,
                # so they now leave sideways (FWD_PUSH_START_DEG) and fall from there
                phi_f = (1 - uf) * -np.radians(FWD_PUSH_START_DEG) + uf * min(phi_b, 0.0)
                phi = (1 - wf) * phi + wf * phi_f
            # behind the part's end the field must be continuous across the midline, so its sideways part goes to
            # zero there (a sign flip with any sideways part left is a part: the 10-13 mm gap in crown-v08 round 1)
            ax_ = abs(q[0]) * MMS / MID_FADE_MM; b_ = np.clip((q[1] - part_end_y) * MMS / MID_FADE_MM, 0, 1)
            side = (1 - b_) * sd + b_ * np.sign(q[0] or sd) * min(ax_, 1.0) ** 2 * (3 - 2 * min(ax_, 1.0))
            away = np.cos(phi) * np.array([side, 0.0, 0.0]) + np.sin(phi) * np.array([0.0, 1.0, 0.0])
            away = away - np.dot(away, n) * n; away /= np.linalg.norm(away) + 1e-12
            down = np.array([0, 0, -1.0]) - n * (-n[2]); down /= np.linalg.norm(down) + 1e-12
            # v08f tried fading by distance from the part (a pure field): front hair rooted at the forehead then fell
            # straight over the face, and neighbour crossings rose 10% -> 25%. Reverted to the fade along the strand.
            w = np.exp(-s / (LY.SIDE_FADE_MM * MM))
            t = w * away + (1 - w) * down; t /= np.linalg.norm(t) + 1e-12
            nq = col.surface((q + t * st - GD.HC)[None])[0]
            # v15 (John: "No bends, should be smooth curve from arching to diagonal descent"): the hair leaves the head
            # where its own descent (the fall field) first points out of the scalp, at the tangent, so the arch runs on
            # into the diagonal with no turn. Held to the widest point (v14) it ran down the side of the head, then
            # turned out: an inflection between the arch and the descent.
            fd = fall_dir(q, body_y)
            past_hl = False
            if LEAVE_AT_HAIRLINE and HAIRLINE is not None and t[2] < 0:
                # v30 (John chose "Leave at the hairline"): below the hairline is skin, with no hair to lie on, so the
                # strand spans free from there (v29: bangs ran 60 mm down the forehead, leaving at z 149 against the
                # hairline's 184, and copied its profile into an S)
                lq = np.degrees(np.arctan2(q[0] - GD.HC[0], -(q[1] - GD.HC[1])))
                if abs(lq) < HAIRLINE[0][-1]:
                    past_hl = q[2] < np.interp(abs(lq), HAIRLINE[0], HAIRLINE[1])
            if (t[2] < 0 and n[2] < LEAVE_TOP_NZ and np.dot(fd, n) >= 0.0) or n[2] < LEAVE_NZ or past_hl:
                on = False; k_leave = len(path)
        else:
            # fall with gravity; where the body stops it (shoulders, back), slide down the contact slope instead of
            # being shoved sideways a step at a time (that made flat shelves on the shoulders)
            g = fall_dir(q, body_y)                # v14: the photo's S field, not gravity alone
            if fwd is not None and FWD_CLOTHOID:
                path += clothoid_fall(path, L - s, fwd['rk'], sd, col, sh=(shoulder_z, shoulder_front), r0g=r0 - GD.HC)[1:]
                break
            if sec == SEC_BANG and BANG_BACK:
                path += clothoid_fall(path, L - s, 0.0, sd, col, bang=True)[1:]
                break
            if fwd is not None and fwd['qf'] is None:
                fwd['qf'] = q.copy(); fwd['z0'] = q[2]
            if fwd is not None and fwd['z0'] > fwd['zs'] and q[2] > fwd['zs']:
                # the free fall (qf), eased over to the landing point with a smoothstep in height: no turn at either end
                qf = fwd['qf'] + fall_dir(fwd['qf'], body_y) * st; fwd['qf'] = qf
                # v26 round 3 (John: "the side field needs more curvature so you don't end up bending the hair all at
                # once"): a sine ease over the whole fall from the head to the body's top line, the gentlest turn that
                # starts and lands with no corner (peak curvature pi^2/2 of the travel over the height squared, against
                # a cubic's 6)
                e = np.clip((fwd['z0'] - qf[2]) / (fwd['z0'] - fwd['zs']), 0, 1); e = 0.5 - 0.5 * np.cos(np.pi * e)
                sx = np.sign(qf[0]) or sd
                # round 4: the forward travel tapers to none at the furthest-back root (rank squared), so the hair
                # behind the ear comes down onto the shoulder's top and lies over it, and no gap opens between the
                # forward sheet and the back (round 3: a V of bare neck 80 mm wide at z -50 in the side view)
                # across: the furthest-back root keeps the free fall's own x (the photo's outline), the root nearest
                # the face goes to the neck, the rest between in root order; forward only
                xt_ = sx * min(abs(qf[0]), fwd['x_in'] + (abs(qf[0]) - fwd['x_in']) * fwd['rk']); yt_ = min(qf[1], fwd['yt'] + (qf[1] - fwd['yt']) * fwd['rk'] ** 2)
                p = np.array([(1 - e) * qf[0] + e * xt_, (1 - e) * qf[1] + e * yt_, qf[2]])
                nq = col.push(p[None], 2 * MM)[0]
                if np.isfinite(nq).all() and np.linalg.norm(nq - q) <= 4 * st:
                    s += np.linalg.norm(nq - q); path.append(nq)
                    continue
                # the eased path met the body (the shoulder's top): the curve ends here and the hair lies on the body,
                # carried on by the contact slide below (round 4 took the unpushed point: 57 guides ran through the
                # shoulder, up to 125 mm deep)
                fwd['zs'] = np.inf
            if fwd is not None:
                # past the curve the forward hair hangs plumb (gravity). The photo's lean in below the chin is this
                # forward curve seen from the front; applied again it drew the sheet to the midline (half-width 30 mm
                # at z -210 against v24's 78, rounds 1, 3 and 5)
                g = np.array([0.0, 0.0, -1.0])
            # v08e (John: "add more hair to the front"): the front section (rooted ahead of the ear-to-ear line) is laid
            # over the front of the shoulder, the back section behind it, aimed while falling so it lands
            # SHOULDER_CLEAR_MM off the shoulder's ridge instead of wherever it first touches
            if shoulder_z is not None:
                # aim at the body's front (or back) face just under the shoulder top, never pulling a strand across
                # the body: a front strand only moves forward, a back strand only back (v08e round 1 pulled the back
                # section in toward the neck and left a hole there; front strands landed on the shoulder and slid out)
                zs, yf, yb = shoulder_z(q[0]), shoulder_front(q[0]), shoulder_back(q[0])
                yt = min(q[1], yf - SHOULDER_CLEAR_MM / MMS) if front else max(q[1], yb + SHOULDER_CLEAR_MM / MMS)
                # v08f (John: "Bad twist"): no aiming through the air. Aimed from the side of the head to the chest,
                # the front section's sheet turned 90 deg in mid-air (it faces sideways on the head and forward on the
                # chest) with nothing under it. Natural fall (gravity decides, Pivot Point's sectioning terms) until the
                # shoulder stops it, then the section is draped over the front (or back) of the shoulder, lying on it.
            p = q + g * st
            pp = col.push(p[None], 2 * MM)[0]
            dn = pp - p
            if np.isfinite(dn).all() and np.linalg.norm(dn) > 1e-3 * st:
                cn = dn / np.linalg.norm(dn)
                gd = g + (DRAPE * np.array([0.0, -1.0 if front else 1.0, 0.0]) if shoulder_z is not None else 0.0)
                tg = gd - np.dot(gd, cn) * cn
                tg = tg / np.linalg.norm(tg) if np.linalg.norm(tg) > 1e-6 else -cn * 0 + np.array([cn[0], cn[1], 0.0])
                tg /= np.linalg.norm(tg) + 1e-12
                nq = col.push((q + tg * st)[None], 2 * MM)[0]
            else:
                nq = pp
            if np.linalg.norm(nq - q) < 0.5 * st:
                # resting on the shoulder top: the hair goes over the front or the back of the shoulder (whichever
                # side of the body's mid-plane it is on), or out over its edge, never stays put
                fb = np.array([0, (-1.0 if front else 1.0) if shoulder_z is not None else (np.sign(q[1] - body_y) or 1.0), 0]); ox = q - GD.HC; ox[1:] = 0; ox /= np.linalg.norm(ox) + 1e-12
                for dv in (fb, ox, -fb):
                    c2 = col.push((q + (dv + 0.3 * g) / np.linalg.norm(dv + 0.3 * g) * st)[None], 2 * MM)[0]
                    if np.isfinite(c2).all() and np.linalg.norm(c2 - q) >= 0.5 * st:
                        nq = c2; break
        if not np.isfinite(nq).all() or np.linalg.norm(nq - q) > 4 * st:      # the radius map's dropouts at the pole
            nq = q + (t if on else np.array([0, 0, -1.0])) * st
        s += np.linalg.norm(nq - q); path.append(nq)
    return np.array(path), k_leave


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'tools', 'solvers', 'hair'))
import hang_rods as HR  # noqa: E402
HANG_SIDES = True
HANG_BANGS = True
# hang_rods' own settings for a draped section (photo_waves.ON_TOP_HANG, PR #99): 5 mm segments, gravity 0.05, bend
# 0.6 at the root to 0.1 at the tip, 2.6 mm clearance, friction 0.6, stick 0.05, fill 0.05 on a 6.5 mm grid (the
# value that gave the photo's width on the chest with the whole side hung), body field on a 4 mm grid. The set:
# a blow-dried hair holds its shape over about 45 mm (Iben et al. 2019; CLAUDE.md: 4.5 cm).
HANG = dict(seg_mm=5.0, passes=1500, gravity=0.05, bend=0.6, bend_tip=0.1, clear_mm=2.6, friction=0.6, stick=0.05,
            fill=0.05, fill_voxel_mm=6.5, voxel_mm=4.0, set_mm=45.0, hairs=80.0)


def is_fwd(r0, sec):
    return FWD_CURVE and sec != SEC_BANG and r0[1] * MMS < FWD_HAIRLINE_Y_MM + FWD_BACK_MM


# v32 (John: "Read how it's actually modeled"; chose "Brushed set, cut to the guide"). v31's set (a point on the cheek
# and a plumb drop) failed in two rounds (README v31). How a curtain bang is really made, and modelled here step by step:
#  - the SECTION is a triangle on the part, its point 2-3 in (50-75 mm) back of the hairline (freesaloneducation.com,
#    "Cutting curtain bangs"). Ours: SEC_BANG roots y -85..-43, z 184..224: 57 mm from the hairline to the apex. MEASURED.
#  - the SET is blow-dried: pulled forward toward the nose for root lift, wrapped over a 1-1.5 in round brush directed
#    away from the face, ends flicked out and back (tymestyle.com, "How to blow dry curtain bangs"). So each bang is ONE
#    curve: it leaves the hairline along its own run and turns, at no tighter than the brush's radius, away from the
#    face. BANG_BRUSH_R_MM: the 1.25 in barrel's radius, 16 mm. The curve is pure pursuit at curvature <= 1/R (a
#    bounded-curvature path, G1, no joins) toward the cut point E, then the solver relaxes it under gravity with the
#    curve as the strand's REST shape (Takahashi and Batty 2024: the rest shape holds a groom), not as held positions.
#  - the CUT is made head upright: shortest at the centre, at the bridge of the nose, longer toward the ears, at the
#    cheekbone (freesaloneducation.com). The nose bridge (sellion): the deepest point of the creator head's midline
#    profile, z 120 (MEASURED, y -95). The cheekbone: the lower orbital rim, the eye centre (z 117, MEASURED from the
#    eye meshes) less half the orbit's height (35 mm, Farkas, Anthropometry of the Head and Face): z 100. DERIVED.
#    Across the cut E runs from the eye's outer corner (|x| 43, MEASURED, eye meshes) to the face's side at the
#    cheekbone (|x| 63, MEASURED), BANG_GAP_MM off the skin (photo_waves' face-frame gap, 16 mm, MEASURED there).
#  - groomers keep the bangs their own group behind a part line (Houdini Guide Groom: Part; Ornatrix: isolate the
#    bangs and judge the side silhouette), so they are hung in their own stage, on the sides already at rest (`under`).
BANG_BRUSH_R_MM = 16.0
BANG_CUT_Z_MM = (120.0, 100.0)        # the cross-over cut's point (nose bridge, midline); the heading point (cheekbone)
BANG_CUT_X_MM = (0.0, 63.0)           # midline; the face's side at the cheekbone
# v32 round 2: round 1 ended every bang ON a line from the eye's corner to the cheekbone (tips z 104..118), which read as
# a blunt fringe across the brow with no opening at the part. The cut is a CROSS-OVER: each side is combed across to
# the middle of the forehead and cut there together (ogleschool.edu, "How to cut curtain bangs"), at the nose bridge
# (freesaloneducation.com). So a strand's LENGTH is its run from the root to that point: shortest at the part, longer
# outward, the curtain's opening. Its SET then heads it toward the cheekbone (behindthechair.com: the cheekbones are
# the curtain's guide) at no tighter than the brush's radius, and past that point it carries on out and back.
BANG_GAP_MM = 16.0
BANG_POINT_MM = 43.0   # v45n: point cut, the spread of the bang's ends on curtain.jpg (MEASURED in h75)
BANG_DEPTH_KEEP = 0.5                 # share of the bangs' front-to-back spread at the hairline kept at the cut. EXPERIMENTAL


def body_sdf(col):
    inside = lambda X: np.linalg.norm(col.push(X, 0.0) - X, axis=1) > 1e-9
    return HR.body_field(inside, (-0.95, -0.8, -1.1), (0.95, 0.85, 1.25), HANG['voxel_mm'] * MM)


def hang_rows(S, Wd):
    """Each lifted strand at the solver's step, and the node where it leaves the head."""
    seg = HANG['seg_mm'] * MM; rows, keys = [], []
    for i, ps in S.items():
        path, kl = Wd[i]
        zl = path[min(kl, len(path) - 1), 2] if kl is not None else -np.inf
        for k, P in enumerate(ps):
            l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            t = np.arange(0, l[-1] + 1e-12, seg)
            X = np.array([np.interp(t, l, P[:, c]) for c in range(3)]).T
            below = np.where(X[:, 2] < zl)[0]
            rows.append((X, below[0] if len(below) else len(X) - 1)); keys.append((i, k))
    return rows, keys


def hang_solve(rows, keys, S, sdf, under=None):
    seg = HANG['seg_mm'] * MM
    N = max(len(r[0]) for r in rows); Sn = len(rows)
    X0 = np.zeros((Sn, N, 3)); n = np.zeros(Sn, int); w = np.zeros((Sn, N))
    for j, row in enumerate(rows):
        X, kh = row[0], row[1]
        X0[j, :len(X)] = X; X0[j, len(X):] = X[-1]; n[j] = len(X)
        u = (np.arange(N) - kh) * HANG['seg_mm'] / HANG['set_mm']
        w[j] = np.clip(1 - u, 0, 1) ** 2 * (np.arange(N) < len(X))
        if len(row) > 2:                       # a longer set (styled with the bangs): held by its own weight too
            w[j, :len(row[2])] = np.maximum(w[j, :len(row[2])], row[2])
    Xs, rep = HR.solve(X0, n, sdf, seg, hairs=np.full(Sn, HANG['hairs']), rest=X0.copy(), styled=(X0.copy(), w),
                       under=under, passes=HANG['passes'], gravity=HANG['gravity'], bend=HANG['bend'],
                       bend_tip=HANG['bend_tip'], clear=HANG['clear_mm'] * MM, friction=HANG['friction'],
                       stick=HANG['stick'], fill_rest=HANG['fill'], fill_voxel=HANG['fill_voxel_mm'] * MM, mm=MM)
    out = {}
    for j, (i, k) in enumerate(keys):
        out.setdefault(i, [None] * len(S[i]))[k] = Xs[j, :n[j]]
    return out, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in rep.items() if not isinstance(v, (list, np.ndarray))}


# v36 round 2: the hair right under the bangs takes the bang's sweep (the same turn into the fall field, at the worn
# radius) down to the bang's own length past the hairline, then fades back to its own fall over the set's 45 mm. Its
# weight falls from 1 at the bang's edge to 0 at FRAME_FLOW_MM from the nearest bang root: a face-frame section about an
# inch deep around the bang (EXPERIMENTAL depth).
FRAME_FLOW_MM = 25.0
FRAME_FLOW_Z_MM = 100.0   # the bangs' tips, z p50 100 (MEASURED, v36)


def hang_sides(S, Wd, sdf, flow=None):
    rows, keys = hang_rows(S, Wd)
    if flow:
        seg = HANG['seg_mm']
        for j, ((X, kh), (i, k)) in enumerate(zip(rows, keys)):
            wr = flow.get(i, 0.0)
            if wr <= 0 or kh >= len(X) - 2:
                continue
            Xb, _ = brush_bang(X, kh, None, (len(X) - 1 - kh) * seg * MM, flair=False)
            m = min(len(Xb), len(X)); u = np.arange(m) - kh
            # round 2: by HEIGHT, not length past the leave: the hair under the bangs leaves high on the head and had
            # faded back to its own plumb fall by the time it passed under the bang ends (29 deg off the bangs' end
            # heading at z 60-110). Full down to the bangs' tips' height, fading over the set's 45 mm below it.
            zb = X[:m, 2] * MMS
            w = wr * np.clip((zb - (FRAME_FLOW_Z_MM - HANG['set_mm'])) / HANG['set_mm'], 0, 1) * (u > 0)
            w = w * w * (3 - 2 * w)
            Xn = X.copy(); Xn[:m] = (1 - w)[:, None] * X[:m] + w[:, None] * Xb[:m]
            # round 3: a lean is not a bend, so the hang's rest-shape stiffness cannot hold it: below the 45 mm set the
            # strand swung plumb again (still 29 deg off the bang ends). Dried with the bangs, this hair is SET with them:
            # it is held to its styled place by the same weight as its blend
            rows[j] = (Xn, kh, w)
    return hang_solve(rows, keys, S, sdf)


def bang_cut_point(r, sx, dy, sdf):
    """r 0: the cross-over cut's point (midline, nose bridge); r 1: the heading point beside the cheekbone. Both
    BANG_GAP_MM in front of the face."""
    x = (BANG_CUT_X_MM[0] + r * (BANG_CUT_X_MM[1] - BANG_CUT_X_MM[0])) * MM
    z = (BANG_CUT_Z_MM[0] + r * (BANG_CUT_Z_MM[1] - BANG_CUT_Z_MM[0])) * MM
    ys = np.linspace(-0.75, 0.0, 301)
    dd = HR._sample(sdf, np.c_[np.full(len(ys), sx * x), ys, np.full(len(ys), z)])[0]
    hit = np.where(dd <= (HANG['clear_mm'] + BANG_GAP_MM) * MM)[0]
    y = ys[hit[0]] if len(hit) else -0.4
    return np.array([sx * x, y + dy, z])


# v34 (John: "Add the flair and comb the front bangs").
# COMB: a comb lays the bang along the skin; only the root stands up (the lift stage's standoff at the hairline). Past
# the hairline the strand is steered to hold the standoff it left with, d0, instead of running on along its leaving
# tangent and standing out as a visor (v33: 13 mm median, 23 mm p90 off the face below the hairline). The pull toward
# d0 is a share of the pursuit's turn (BANG_COMB_GAIN per mm of excess over BANG_COMB_MM), so the curvature bound
# 1/BANG_BRUSH_R_MM still holds. Gain and range EXPERIMENTAL.
# FLAIR: the brush flicks the ends "outward and back", released "before a full curl forms" (tymestyle.com). The end
# turns toward out-and-back, level, at the brush's curvature: a quarter turn of the 16 mm brush is pi/2 * 16 = 25 mm
# (BANG_FLAIR_MM, DERIVED); the turn angle a quarter (less than a full curl) is EXPERIMENTAL. Gravity then relaxes it
# in the hang, as the set relaxes once released.
BANG_COMB_MM, BANG_COMB_GAIN = 30.0, 0.08
# v38 (John: "more curves and attraction towards the bangs in the center"): the comb gave up past BANG_COMB_MM, so the
# bangs at the part's front left the hairline 40-50 mm proud of the forehead (ends at y -146, the nose tip is at -115)
# and stood in front of the rest as single straight lines. A comb draws every hair down to the section: it now pulls
# whatever the excess (still at most one step of turn at the worn radius). BANG_COMB_MM is kept for the record only.
# v34 round 3: held at its hairline standoff the outer bang still stood 25 mm off the forehead (the lift stage's volume
# for the crown). Combed, a bang lies as thick as its hair: one side's bang is 97 guides x HANG['hairs'] 80 hairs x
# 0.0038 mm2 (70 um, Robbins) = 30 mm2 of hair, at the solver's rest fill 0.05 that is 600 mm2 across the ~90 mm of
# forehead one side covers: BANG_THICK_MM 6.6 (DERIVED). Each depth layer lies at its share of that (UNDER_F) over the
# clearance, reached from its hairline standoff over BANG_LIFT_MM, the root lift (EXPERIMENTAL).
BANG_THICK_MM, BANG_LIFT_MM = 6.6, 15.0
BANG_FLAIR_MM = 25.0
# v35 (John: "Bad curve too much bend it should be subtle read more"). The brush's 16 mm radius is the curl while the
# hair is ON the brush; once released and hung, a set relaxes. Diaz and Wong 1983 (J. Soc. Cosmet. Chem. 34, "Set
# relaxation of human hair"): heat-set curls on a 1.5 cm roller, hung free, follow Y = A T^B with A = 26 %, B = -0.349
# at 65 % RH (T in hours): 26 % of the set is left after an hour. Taking the curvature left as the set's share
# (first-order: a hanging curl's length recovery read as curvature, DERIVED), the worn bend is 16 / 0.26 = 62 mm in
# radius, and the 25 mm flick turns 25 / 62 rad = 23 deg, not a quarter curl.
BANG_SET_RETENTION = 0.26
BANG_WORN_R_MM = BANG_BRUSH_R_MM / BANG_SET_RETENTION
BANG_FLAIR_DEG = float(np.degrees(BANG_FLAIR_MM / BANG_WORN_R_MM))
BANG_OPEN_CUT, BANG_OPEN_Z_MM, BANG_OPEN_X_MM = False, (184.0, 120.0), 43.0   # v37: off, it cut out the middle the guide fills
BANG_HEAD_FALL = True
BANG_PART_SPLIT = True
BANG_ROOT_BEND = True
BANG_OWN_LIFT = False   # v42: back to v38's lift, pointed up and out (BANG_RISE_UP)
BANG_RISE_UP = True
BANG_LIFT_BY_DEPTH = False   # v41: tried, front arch 31 -> 36 deg only and a 13 mm root bend; off
# v36: the comb lays the bang on the FOREHEAD only, above the eye meshes' top (z 129, MEASURED); below it the bang falls
# free on the fall field (combed on down the face's side it was held in against the field's lean out)
BANG_COMB_Z_MM = 129.0
BANG_COMB_FRONT_DEG = 45.0   # skin facing within this of the front counts as forehead (EXPERIMENTAL)
BANG_SOLVE = False   # v34 round 2: styled bangs are not solved (CLAUDE.md, hair grooms)


def brush_bang(X, kh, E, L, step=1.0, sdf=None, share=1.0, flair=True):
    """The bang's one curve, L long from the leave node: along its own run, combed to its standoff, turning at most
    1/BANG_BRUSH_R_MM toward E, once past E straight on along its heading, and the last BANG_FLAIR_MM flicked out and
    back."""
    p = X[kh].copy(); T = X[kh] - X[max(kh - 2, 0)]; T /= np.linalg.norm(T) + 1e-12
    h = step * MM; kmax = h / (BANG_WORN_R_MM * MM); pts = []; past = False
    nst = int(max(L, 0) / h); nfl = int(BANG_FLAIR_MM * MM / h); sx = np.sign(p[0]) or 1.0
    sxr = np.sign(X[0, 0]) or 1.0                  # the root's side of the part
    Fd = np.array([sx, 1.0, 0.0]) / np.sqrt(2.0); fl0 = None
    d0 = HR._sample(sdf, p[None])[0][0] if sdf is not None else None
    for k in range(nst):
        if flair and k >= nst - nfl:
            # the flair: toward out-and-back, at most BANG_FLAIR_DEG from the heading it had when the flick began
            if fl0 is None: fl0 = T.copy()
            D = Fd if np.degrees(np.arccos(np.clip(fl0 @ T, -1, 1))) < BANG_FLAIR_DEG else T
        else:
            if BANG_HEAD_FALL:
                # v36 (John: "Hair right below the bangs should also flow with the bangs"): the bang turns into the
                # SIDE's fall field (fall_dir: curtain.jpg's lean by height), not toward a point. Steered at the
                # cheekbone point E the outer bangs, already past it, turned IN 5.7 mm between z 170 and 110 while the
                # hair under them went out 3-12 mm: two flows, a hook into the cheek and the ends gathered. One field
                # for both, so the bang hands its heading on to the hair below it.
                D = fall_dir(p, 0.0)
                if BANG_PART_SPLIT:
                    # v38 (John: "more curves and attraction towards the bangs in the center"): fall_dir's lean fades
                    # to none within MID_FADE_MM of the midline (for the back, where no part splits the hair), so the
                    # bangs nearest the part got no turn out and hung straight down as loose single strands. In
                    # front the part splits the bangs, and each side is dried away from the face, so each bang
                    # takes its own side's full lean at that height and curves out to join its curtain
                    a_ = np.radians(np.interp(p[2] * MMS - CHIN_Z_MM, FALL_Z_MM[::-1], FALL_DEG[::-1]))
                    D = np.array([sxr * np.sin(a_), 0.0, -np.cos(a_)])
            else:
                D = E - p; dist = np.linalg.norm(D)
                past = past or dist < 4 * h or (D @ T) < 0
                D = T if past else D / dist
            if sdf is not None and p[2] * MMS > BANG_COMB_Z_MM:
                dd, gr = HR._sample(sdf, p[None]); dd = dd[0]; g = gr[0] / (np.linalg.norm(gr[0]) + 1e-12)
                dt = (HANG['clear_mm'] + BANG_THICK_MM * share) * MM
                dt = dt + (d0 - dt) * np.exp(-k * h / (BANG_LIFT_MM * MM))
                ex = (dd - dt) / MM
                # round 2: the forehead is where the skin faces front; at the temple (normal turned sideways) the comb
                # followed the hollow in and held the bang to the face's side at |x| 60-63 all the way down
                if ex > 0 and -g[1] > np.cos(np.radians(BANG_COMB_FRONT_DEG)):   # v38: no upper range (see BANG_COMB_MM)
                    D = D - g * min(ex * BANG_COMB_GAIN, 1.0); D /= np.linalg.norm(D) + 1e-12
        a = np.arccos(np.clip(T @ D, -1, 1))
        # v38 round 3: the bangs at the part leave the hairline standing straight out (the part's 72 deg root, PART_DEG)
        # and at the worn 62 mm radius the comb could not bring them down within their length (ends 40-50 mm proud of
        # the forehead). The root bend is the base-control lift rolled under on the brush and set dry ON base, so over
        # the root lift's length (BANG_LIFT_MM) it keeps the brush's own radius; the worn radius applies below that
        km = h / (BANG_BRUSH_R_MM * MM) if (BANG_ROOT_BEND and k * h < BANG_LIFT_MM * MM) else kmax
        if a > 1e-6:
            ax = np.cross(T, D); ax /= np.linalg.norm(ax) + 1e-12; th = min(a, km)
            T = T * np.cos(th) + np.cross(ax, T) * np.sin(th) + ax * (ax @ T) * (1 - np.cos(th))
        p = p + T * h; pts.append(p.copy())
    C = np.r_[X[:kh + 1], np.array(pts).reshape(-1, 3)]
    seg = HANG['seg_mm'] * MM
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    t = np.r_[np.arange(0, l[kh], seg), np.arange(l[kh], l[-1] + 1e-12, seg)]
    t = np.unique(np.round(t, 9))
    Xn = np.array([np.interp(t, l, C[:, c]) for c in range(3)]).T
    return Xn, int(np.searchsorted(t, l[kh] - 1e-9))


def hang_bangs(S, Wd, sdf, under):
    rows, keys = hang_rows(S, Wd)
    bx = {i: abs(Wd[i][0][0][0]) for i in S}; xs_ = np.array(sorted(bx.values()))
    ly = np.array([X[kh, 1] for X, kh in rows]); ly0 = np.median(ly)
    out = []
    for (X, kh), (i, k) in zip(rows, keys):
        sx = np.sign(X[0, 0]) or 1.0
        E = bang_cut_point(1.0, sx, BANG_DEPTH_KEEP * (X[kh, 1] - ly0), sdf)
        C = bang_cut_point(0.0, sx, 0.0, sdf)
        L = np.linalg.norm(C - X[kh])           # the cross-over cut: the length past the leave node, combed to C
        if BANG_POINT_MM > 0:
            # v45n (John, on guidelines-v45m: the bangs "form a line and not smooth curves"): the cross-over cut alone
            # put every bang tip on one straight line (|x| 60-120 mm, z 110-60, spread off the line under 2 mm), read
            # as a hard edge. Point cutting breaks a blunt line into a soft, uneven one (cosmetology: point cutting
            # texturizes the ends). Each strand's length moves by -1/2..+1/2 of BANG_POINT_MM, drawn from its root, so
            # the mean length is kept: 43 mm, the spread of the bang's ends on curtain.jpg (h75: 90 px at 0.475 mm/px)
            import hashlib
            ur = np.random.default_rng(int.from_bytes(hashlib.md5(np.round(np.asarray(X[0]) * 1e6).astype(np.int64).tobytes()).digest()[:4], 'little'))
            L = max(L + (ur.random() - 0.5) * BANG_POINT_MM * MM, 0.3 * L)
        out.append(brush_bang(X, kh, E, L, sdf=sdf, share=UNDER_F[k]))
    if BANG_SOLVE:
        return hang_solve(out, keys, S, sdf, under=under)
    # v34 round 2: the combed and flicked bang is NOT solved. Round 1 hung it and the solve undid both: the ends went
    # plumb (flair 0 deg) and the strands stood 19 mm off the forehead (the rest curve held them at 1.5-2.5 mm).
    # CLAUDE.md, hair grooms: styled hair (bangs) "is not solved: a lone hair holds a shape over only 4.5 cm, so a solve
    # lets styled hair fall straight". Only contact is kept: a node nearer the skin than the clearance is put out along
    # the body field's gradient.
    res = {}
    for (Xn, _), (i, k) in zip(out, keys):
        d_, g_ = HR._sample(sdf, Xn); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
        Xn = Xn + g_ * np.maximum(HANG['clear_mm'] * MM - d_, 0.0)[:, None]
        if BANG_OPEN_CUT:
            # v35 (John: "Also probably cut the center strays"): the curtain's opening is an inverted V from the part
            # at the hairline (z 184, MEASURED: the lowest front root) to the eye's outer corner at the nose bridge's
            # height (|x| 43 at z 120, MEASURED, as for the cut); the cut is "shortest in the center" along that
            # diagonal (freesaloneducation.com), so a strand is cut where it first crosses into the V
            zz, xx = Xn[:, 2] * MMS, np.abs(Xn[:, 0]) * MMS
            # round 2: an arch, not a straight V (the V left the curtain's thin inner edge at |x| 25-45 over the brow):
            # the opening widens fast below the part, as the square root of the drop (EXPERIMENTAL shape)
            inv = (zz < BANG_OPEN_Z_MM[0]) & (xx < BANG_OPEN_X_MM * np.sqrt(np.clip((BANG_OPEN_Z_MM[0] - zz) / (BANG_OPEN_Z_MM[0] - BANG_OPEN_Z_MM[1]), 0, None)))
            if inv.any():
                Xn = Xn[:max(int(np.argmax(inv)), 3)]
        res.setdefault(i, [None] * len(S[i]))[k] = Xn
    return res, dict(solved=False, strands=len(out))


def finish_frame(S, sdf):
    """Point-cut and flick each face-frame lock's end (FRAME_FINISH), seeded by its root so both runs and both sides
    keep their own ends."""
    import hashlib
    out = {}; trims = []; angs = []
    for i, ps in S.items():
        r0 = ps[0][0]
        ur = np.random.default_rng(int.from_bytes(hashlib.md5(np.round(np.asarray(r0) * 1e6).astype(np.int64).tobytes()).digest()[4:8], 'little'))
        tr_ = ur.random() * FRAME_POINT_MM * MM
        ga = np.radians(BANG_FLAIR_DEG * (FRAME_FLICK_SPREAD[0] + (FRAME_FLICK_SPREAD[1] - FRAME_FLICK_SPREAD[0]) * ur.random()))
        res = []
        for P in ps:
            l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            L = l[-1] - tr_
            if L < 3 * BANG_FLAIR_MM * MM:
                res.append(P); continue
            keep = l <= L - BANG_FLAIR_MM * MM
            Q = P[keep]; T = Q[-1] - Q[-2]; T /= np.linalg.norm(T) + 1e-12
            sx = np.sign(Q[-1, 0]) or 1.0; Fd = np.array([sx, 1.0, 0.0]) / np.sqrt(2.0)
            h = MM; kmax = h / (BANG_WORN_R_MM * MM); T0 = T.copy(); p = Q[-1].copy(); pts = []
            for _ in range(int(BANG_FLAIR_MM)):
                a = np.arccos(np.clip(T @ Fd, -1, 1))
                if np.arccos(np.clip(T0 @ T, -1, 1)) < ga and a > 1e-6:
                    ax = np.cross(T, Fd); ax /= np.linalg.norm(ax) + 1e-12; th = min(a, kmax)
                    T = T * np.cos(th) + np.cross(ax, T) * np.sin(th) + ax * (ax @ T) * (1 - np.cos(th))
                p = p + T * h; pts.append(p.copy())
            Xn = np.r_[Q, np.array(pts)]
            d_, g_ = HR._sample(sdf, Xn); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
            res.append(Xn + g_ * np.maximum(HANG['clear_mm'] * MM - d_, 0.0)[:, None])
        out[i] = res; trims.append(tr_ * MMS); angs.append(np.degrees(ga))
    return out, dict(locks=len(out), trim_mm=[round(float(np.min(trims)), 1), round(float(np.max(trims)), 1)],
                     flick_deg=[round(float(np.min(angs)), 1), round(float(np.max(angs)), 1)])


def under_trace(S, sdf):
    """The layer right under the bangs on John's traces (UNDER_TRACE): from UNDER_LEAD_MM above a trace's top, each
    lock pursues its trace (z -> |x|), turning at most at the worn radius, to the trace's end; kept off the skin."""
    import hashlib
    out = {}; dev = []
    h = MM; kmax = h / (BANG_WORN_R_MM * MM)
    # the right side's inner half (nearest the face at the bang ends) takes the inner trace
    def xat(P, z):
        k = np.where(P[:, 2] * MMS < z)[0]; return abs(P[k[0], 0]) * MMS if len(k) else np.inf
    right = sorted([i for i in S if S[i][0][0, 0] > 0], key=lambda i: xat(S[i][0], 130.0))
    inner = set(right[:len(right) // 2])
    def yat(P, z):
        k = np.where(P[:, 2] * MMS < z)[0]; return P[k[0], 1] * MMS if len(k) else np.inf
    for i, ps in S.items():
        sx = np.sign(ps[0][0, 0]) or 1.0
        if yat(ps[0], 130.0) > -30.0:
            # round 4: a lock that hangs behind the ear (y > -30 at z 130) is not under the bangs: left as hung
            out[i] = ps; continue
        tr_ = np.array(UNDER_TRACE_L if sx < 0 else (UNDER_TRACE_RI if i in inner else UNDER_TRACE_RO), float)
        zt, xt = tr_[::-1, 0], tr_[::-1, 1] * UNDER_X_SCALE
        # round 3: a smooth curve through his points (natural cubic spline in z): read straight between them the lock
        # broke at every digitised point (bend radius 1.5-5 mm at z -7, -21, -80)
        from scipy.interpolate import CubicSpline
        xs_ = CubicSpline(zt, xt, bc_type='natural')
        ur = np.random.default_rng(int.from_bytes(hashlib.md5(np.round(np.asarray(ps[0][0]) * 1e6).astype(np.int64).tobytes()).digest()[8:12], 'little'))
        off = UNDER_FAN_MM * (2 * ur.random() - 1)
        res = []
        for P in ps:
            # round 2: laid ON the trace, not pursued. Pursued at the worn radius the lock lagged the trace by 30-40 mm
            # of height (widest at z -50 against the trace's -7, the left tips at |x| 81 against 36). A comb lays the
            # lock along the drawn line; above the trace's top it eases in from its own hung path over UNDER_LEAD_MM.
            ztop = zt[-1]; zs = P[:, 2] * MMS
            hi = np.where(zs < ztop + UNDER_LEAD_MM)[0]
            if len(hi) == 0 or hi[0] < 2:
                res.append(P); continue
            Q = P[:hi[0]]; pts = []
            zq = np.arange(zs[hi[0]], zt[0] - 1e-6, -0.5)
            ordz = np.argsort(zs[hi[0]:])
            for z in zq:
                # the hung path's own place at z (its last point below its tip)
                if z >= zs[hi[0]:].min():
                    hx = np.interp(z, zs[hi[0]:][ordz], P[hi[0]:, 0][ordz]); hy = np.interp(z, zs[hi[0]:][ordz], P[hi[0]:, 1][ordz])
                else:
                    hx, hy = P[-1, 0], P[-1, 1]
                tx = sx * (float(xs_(min(z, ztop))) + off) * MM
                w = float(np.clip((ztop + UNDER_LEAD_MM - z) / UNDER_LEAD_MM, 0, 1)); w = w * w * (3 - 2 * w)
                p = np.array([(1 - w) * hx + w * tx, hy, z * MM])
                d1, g1 = HR._sample(sdf, p[None])
                if d1[0] < HANG['clear_mm'] * MM:
                    p = p + g1[0] / (np.linalg.norm(g1[0]) + 1e-12) * (HANG['clear_mm'] * MM - d1[0])
                pts.append(p)
            Xn = np.r_[Q, np.array(pts).reshape(-1, 3)]
            # the skin push (the trace's |x| 57 at z 79 lies on this head's cheek, 63 wide) leaves corners: relax the
            # redrawn part (Laplacian, the hung part and the tip held), pushing off the skin after each pass
            k0 = len(Q) - 1
            for _ in range(UNDER_RELAX):
                Xn[k0 + 1:-1] = 0.5 * Xn[k0 + 1:-1] + 0.25 * (Xn[k0:-2] + Xn[k0 + 2:])
                d_, g_ = HR._sample(sdf, Xn[k0:]); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
                Xn[k0:] = Xn[k0:] + g_ * np.maximum(HANG['clear_mm'] * MM - d_, 0.0)[:, None]
            res.append(Xn)
            zz = Xn[:, 2] * MMS; m = (zz < zt[-1]) & (zz > zt[0])
            if m.any():
                dev.append(np.abs(np.abs(Xn[m, 0]) * MMS - (xs_(zz[m]) + off)).max())
        out[i] = res
    return out, dict(locks=len(out), inner_right=len(inner), trace_dev_mm=[round(float(v), 1) for v in np.percentile(dev, [50, 90, 100])] if dev else [])


def under_bang(S, sdf):
    """The layer right under the bangs (UNDER_BANG): the hung lock lengthened along the fall field to UNDER_TURN_MM,
    then turned in at the worn radius toward UNDER_IN_DEG, combed onto the chest, to UNDER_TIP_MM."""
    out = {}; tips = []
    h = MM; kmax = h / (BANG_WORN_R_MM * MM); ai = np.radians(UNDER_IN_DEG)
    for i, ps in S.items():
        res = []
        for k, P in enumerate(ps):
            p = P[-1].copy(); T = P[-1] - P[-2]; T /= np.linalg.norm(T) + 1e-12
            sx = np.sign(p[0]) or 1.0; pts = []
            dt = (HANG['clear_mm'] + BANG_THICK_MM * UNDER_F[k]) * MM
            for _ in range(800):
                turn = p[2] * MMS < UNDER_TURN_MM
                D = np.array([-sx * np.sin(ai), 0.0, -np.cos(ai)]) if turn else fall_dir(p, 0.0)
                dd, gr = HR._sample(sdf, p[None]); dd = dd[0]; g = gr[0] / (np.linalg.norm(gr[0]) + 1e-12)
                ex = (dd - dt) / MM
                if turn and ex > 0:
                    D = D - g * min(ex * BANG_COMB_GAIN, 1.0); D /= np.linalg.norm(D) + 1e-12
                a = np.arccos(np.clip(T @ D, -1, 1))
                if a > 1e-6:
                    ax = np.cross(T, D); ax /= np.linalg.norm(ax) + 1e-12; th = min(a, kmax)
                    T = T * np.cos(th) + np.cross(ax, T) * np.sin(th) + ax * (ax @ T) * (1 - np.cos(th))
                p = p + T * h
                d1, g1 = HR._sample(sdf, p[None])
                if d1[0] < HANG['clear_mm'] * MM:
                    p = p + g1[0] / (np.linalg.norm(g1[0]) + 1e-12) * (HANG['clear_mm'] * MM - d1[0])
                pts.append(p.copy())
                if p[2] * MMS < UNDER_TIP_MM:
                    break
            Xn = np.r_[P, np.array(pts).reshape(-1, 3)]
            res.append(Xn); tips.append(Xn[-1] * MMS)
        out[i] = res
    tips = np.array(tips)
    return out, dict(locks=len(out), tip_abs_x_mm=[round(float(v), 1) for v in np.percentile(np.abs(tips[:, 0]), [10, 50, 90])],
                     tip_z_mm=[round(float(v), 1) for v in np.percentile(tips[:, 2], [10, 50, 90])])


def curl_set(S, sdf, bangs, env=None):
    """The layer right under the bangs, curled with an iron (UNDER_CURL): each lock is its own section, wound flat on
    the barrel away from the face, released and worn: a helix of the barrel's worn radius stretched to its steepest
    (radius = pitch / 2 pi = R_worn / 2), its ends left out. v45b: it lies under a bang end and carries on that bang's
    curve: it joins the bang's path above the bang's end, takes the bang's place and heading there, and the curl's
    phase starts where its slope is the bang's. Seeded per root: barrel, which bang end, tip height.
    bangs: {depth layer: [bang strands]} after the bang hang. env: (heights, angles, radius [height, angle], axis y),
    the outer hair's outline round the head's axis (v45c: the curl stays CURL_INSIDE_MM inside it)."""
    import hashlib
    out = {}; info = []; scales = []
    ends = {}
    for k, Bs in bangs.items():
        for sxx in (-1.0, 1.0):
            L = []
            for B in Bs:
                if np.sign(B[-1, 0]) != sxx or len(B) < 10:
                    continue
                T = B[-1] - B[-8]; T /= np.linalg.norm(T) + 1e-12
                L.append((abs(B[-1, 0]), B, T))
            L.sort(key=lambda e: e[0]); ends[(k, sxx)] = L
    for i, ps in S.items():
        r0 = ps[0][0]
        if _z_first(ps[0], 130.0, 1) > -30.0:
            out[i] = ps; continue                      # behind the ear (y > -30 at z 130): not under the bangs
        ur = np.random.default_rng(int.from_bytes(hashlib.md5(np.round(np.asarray(r0) * 1e6).astype(np.int64).tobytes()).digest()[12:16], 'little'))
        bd = CURL_BARREL_IN[0] + (CURL_BARREL_IN[1] - CURL_BARREL_IN[0]) * ur.random()
        Rw = bd * 25.4 / 2 / BANG_SET_RETENTION          # the worn radius of curvature (the bangs' rule)
        a = Rw / 2.0; lam = 2 * np.pi * a                # steepest helix of that curvature: a = c = Rw / 2
        q = CURL_BANG_Q[0] + (CURL_BANG_Q[1] - CURL_BANG_Q[0]) * ur.random()
        th_end = np.radians(CURL_END_DEG[0] + (CURL_END_DEG[1] - CURL_END_DEG[0]) * ur.random())
        sx = np.sign(r0[0]) or 1.0
        res = []
        for k, P in enumerate(ps):
            L = ends.get((k, sx)) or ends.get((0, sx))
            _, Bp, T = L[min(int(q * len(L)), len(L) - 1)]
            Bm = Bp * MMS; E = Bm[-1]; zb = E[2]
            zs = P[:, 2] * MMS
            kl = np.where(zs < zb + CURL_LEAD_MM)[0]
            if len(kl) == 0 or zs[min(3, len(zs) - 1)] < zb:
                res.append(P); continue
            kl = max(int(kl[0]), 3); Q = P[:kl]     # a root lower than the lead's top: joins from just below the root
            # where the bang heads at its end: its outward slope is the curl's, dx/dz = sin(theta) at a = c
            sl = float(np.clip(sx * T[0] / max(-T[2], 1e-3), -0.95, 0.95)); th0 = np.arcsin(sl)
            # v45b round 2 (John: "only one noticeable bend ... the subtler bend at the shoulder should be gone, get that
            # full oval silhouette"): one bulge, from the bang's end round to the tip turned back in, no hang below it.
            # The cut is where the curl has turned to th_end (CURL_END_DEG), the ends wound in, not left out.
            zt = zb - (th_end - th0) / (2 * np.pi) * lam
            ax_x = E[0] + sx * a * np.cos(th0)
            ax_y = E[1] + CURL_BEHIND_MM + CURL_DEPTH * a * np.sin(th0)
            # above the bang's end: from the hung path onto the bang's own path (its falling part), held behind it
            top = int(np.argmax(Bm[:, 2])); Bd = Bm[top:]; o = np.argsort(Bd[:, 2])
            zz1 = np.arange(zs[kl], zb, -CURL_STEP_MM)
            o2 = np.argsort(zs[kl:]); hz = zs[kl:][o2]
            hx = np.interp(zz1, hz, P[kl:, 0][o2] * MMS); hy = np.interp(zz1, hz, P[kl:, 1][o2] * MMS)
            bx = np.interp(zz1, Bd[o, 2], Bd[o, 0]); by = np.interp(zz1, Bd[o, 2], Bd[o, 1]) + CURL_BEHIND_MM
            w = np.clip((zs[kl] - zz1) / max(zs[kl] - zb, 1e-6), 0, 1); w = w * w * (3 - 2 * w)
            C1 = np.c_[(1 - w) * hx + w * bx, (1 - w) * hy + w * by, zz1]
            # below it: the curl, its phase starting at the bang's slope
            zz = np.arange(zb, zt - 1e-6, -CURL_STEP_MM); d = zb - zz
            th = th0 + 2 * np.pi / lam * d
            x = ax_x - sx * a * np.cos(th)               # theta 0: toward the face; pi: away
            y = ax_y - CURL_DEPTH * a * np.sin(th)       # pi/2: in front, on its way out (wound away from the face)
            # round 2: the bang ends heading back; the curl's depth swing starts heading forward (a 6 mm bend at the
            # join). Its depth is eased in from the bang's own heading over a quarter turn
            yl = E[1] + CURL_BEHIND_MM + (T[1] / max(-T[2], 1e-3)) * d
            gy = np.clip(d / (lam / 4), 0, 1); gy = gy * gy * (3 - 2 * gy)
            y = yl + gy * (y - yl)
            if env is not None:
                # v45c (John: "Fan out too wide"; "Bounded by the green"): the oval stood 10-25 mm outside the outer
                # hair's outline (the green, mid-scalp roots) at the chin. The outline is taken all round, per height
                # and angle about the head's axis (round 1 bounded only |x|: the curl's depth swing still stood out in
                # the 3/4 view). The curl's swing away from the bang end (sideways and in depth) is scaled down until
                # every point lies CURL_INSIDE_MM inside it, the scale eased in over a quarter turn so the join keeps
                # the bang's slope
                ez, ea, er, cy, cov = env
                ge = np.clip(d / (lam / 4), 0, 1); ge = ge * ge * (3 - 2 * ge)
                def fits(sc_):
                    f = 1 + (sc_ - 1) * ge
                    xx_, yy_ = E[0] + f * (x - E[0]), yl + f * (y - yl)
                    ph = np.arctan2(yy_ - cy, xx_)
                    zi = np.clip(np.searchsorted(ez, zz), 0, len(ez) - 1); ai = np.clip(np.searchsorted(ea, ph), 0, len(ea) - 1)
                    # only where outer hair stands (cov): in front of the face there is none to bound by
                    # (a bang end already past that line, at the front corner, bounds its own curl at its own radius)
                    lim = np.maximum(er[zi, ai] - CURL_INSIDE_MM, np.hypot(E[0], E[1] + CURL_BEHIND_MM - cy))
                    return np.all((np.hypot(xx_, yy_ - cy) <= lim) | ~cov[zi, ai])
                sc = 1.0
                while sc > 0.2 and not fits(sc):
                    sc -= 0.02
                f = 1 + (sc - 1) * ge
                x = E[0] + f * (x - E[0]); y = yl + f * (y - yl)
                scales.append(sc)
            # v45d (John: "Subtle adjustments to the chest for a more inward bend"): below its widest point the curl
            # returns only to about the bang end's |x| (tips 77-79 out). John's left line ends CURL_CHEST_IN_MM further
            # in than it starts (inner points 64 at z 79 and 40 at z -93, x 63/56: MEASURED); the lower half of the
            # oval is drawn in by that much, growing from nothing at the widest point (theta pi) to all of it at the tip
            uc = np.clip((th - np.pi) / max(th_end - np.pi, 1e-6), 0, 1); uc = uc * uc * (3 - 2 * uc)
            x = x - sx * CURL_CHEST_IN_MM * uc
            C = np.r_[C1, np.c_[x, y, zz]] * MM
            Xn = np.r_[Q, C]
            k0 = len(Q) - 1
            # off the skin (cheek, jaw, shoulder): pointwise pushes left corners (bend radius 5-8 mm at the jaw and
            # the shoulder). The push is spread along the lock (Gaussian, CURL_PUSH_SIGMA_MM, as FWD_PUSH_SIGMA_MM for
            # the forward fall), so the curl rides over the body in a curve; the top end held
            sg = CURL_PUSH_SIGMA_MM / CURL_STEP_MM; kx = np.arange(-int(3 * sg), int(3 * sg) + 1)
            ker = np.exp(-0.5 * (kx / sg) ** 2); ker /= ker.max()
            for _ in range(CURL_RELAX):
                d_, g_ = HR._sample(sdf, Xn[k0:]); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
                pu = g_ * np.maximum(HANG['clear_mm'] * MM - d_, 0.0)[:, None]
                if not pu.any():
                    break
                # edge-padded, so the tip resting on the shoulder is carried over it whole (unpadded, the last 5-15 mm
                # hooked up at 6-12 mm radius)
                pp = np.pad(pu, ((len(kx) // 2, len(kx) // 2), (0, 0)), mode='edge')
                sp = np.array([np.convolve(pp[:, c], ker, mode='valid') for c in range(3)]).T
                sp[:int(sg)] *= np.linspace(0, 1, len(sp[:int(sg)]))[:, None]
                Xn[k0:] = Xn[k0:] + 0.5 * sp / max(1.0, float(np.linalg.norm(sp, axis=1).max() / (np.linalg.norm(pu, axis=1).max() + 1e-12)))
            d_, g_ = HR._sample(sdf, Xn); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
            Xn = Xn + g_ * np.maximum(HANG['clear_mm'] * MM - d_, 0.0)[:, None]
            res.append(Xn); info.append((bd, Rw, a, lam, zb, zt, np.degrees(th0)))
        out[i] = res
    I = np.array(info)
    return out, dict(locks=len(out), strands=len(I), barrel_in=[round(float(I[:, 0].min()), 2), round(float(I[:, 0].max()), 2)],
                     worn_r_mm=[round(float(I[:, 1].min()), 1), round(float(I[:, 1].max()), 1)],
                     curl_a_mm=[round(float(I[:, 2].min()), 1), round(float(I[:, 2].max()), 1)],
                     wave_mm=[round(float(I[:, 3].min())), round(float(I[:, 3].max()))],
                     bang_end_z_mm=[round(float(v)) for v in np.percentile(I[:, 4], [10, 50, 90])],
                     start_phase_deg=[round(float(v)) for v in np.percentile(I[:, 6], [10, 50, 90])],
                     tip_z_mm=[round(float(v)) for v in np.percentile(I[:, 5], [10, 50, 90])],
                     swing_scale=[round(float(v), 2) for v in np.percentile(scales, [10, 50, 90])] if scales else None)


def _z_first(P, z, c):
    k = np.where(P[:, 2] * MMS < z)[0]
    return P[k[0], c] * MMS if len(k) else np.inf


def curl_travel(curls):
    """The curl layer's inward travel from its widest point, by height, per side (as chest_follow measures it), carried
    on below the curls' median tip at its last slope, eased out over CHEST_EXTEND_MM. Returns {side: (zg, travel)}."""
    D = {}
    for sxx in (-1.0, 1.0):
        zg = np.arange(-320.0, 120.0, 2.5); tr = []; tips = []
        for ps in curls.values():
            for P in ps:
                Pm = P * MMS
                if np.sign(Pm[0, 0]) != sxx:
                    continue
                m_ = Pm[:, 2] < 110.0
                if m_.sum() < 10:
                    continue
                Q = Pm[m_]; iw = int(np.argmax(np.abs(Q[:, 0]))); o = np.argsort(Q[:, 2])
                ax = np.interp(zg, Q[o, 2], np.abs(Q[o, 0]), left=np.nan, right=np.nan)
                t = np.abs(Q[iw, 0]) - ax; t[zg > Q[iw, 2]] = 0.0
                tr.append(t); tips.append(Q[:, 2].min())
        Dm = np.nanmedian(np.array(tr), 0); zt_ = float(np.median(tips))
        ok_ = np.isfinite(Dm) & (zg >= zt_); Dm = np.interp(zg, zg[ok_], Dm[ok_])
        sl = (np.interp(zt_, zg, Dm) - np.interp(zt_ + 20.0, zg, Dm)) / 20.0
        sd = np.clip(zt_ - zg, 0, None); L_ = CHEST_EXTEND_MM
        ext = np.interp(zt_, zg, Dm) + max(sl, 0.0) * np.where(sd < L_, sd - sd * sd / (2 * L_), L_ / 2)
        D[sxx] = (zg, np.where(zg < zt_, ext, Dm))
    return D


def tier_follow(S, curls, sdf, roots):
    """v45q (John: "repeat the pattern so farther layers hide the wisp", "that means the blue and marine and green all
    follow the same idea"): the curl locks (blue roots) swept in across the neck alone, so they read as wisps; every
    other hair was held 60 mm or more off the middle by chest_follow's neck limit. The rows behind them, by root depth
    (the guide sheet's colours: marine roots y TIER_Y_MM[0]..[1], green [1]..[2]), now take the same sweep: each strand,
    from the curls' widest height down, is drawn in to (its |x| there) less the curls' inward travel at that height,
    as the blue locks are. Only ever in (soft, 8 mm); a soft floor LINE_FLOOR_MM off the middle; only hair in front of
    the shoulder's middle (y < CHEST_FRONT_Y_MM, eased over 30 mm). The rows keep their own depth, so each lies behind
    the one in front of it and fills the gaps between the wisps."""
    D = curl_travel(curls)
    # round 2: drawn in whole, the outer (coloured) layer of the marine and green rows narrowed the chest's front hair
    # from |x| p50 106 to 71 at z -150, inside John's green outline. The outer layer now follows only where it lies
    # near the curl locks (Gaussian of its distance to them, TIER_NEAR_MM), the layers behind it (the farther layers,
    # grey) fully: they lie behind the wisps and fill them in
    pts = {sxx: np.concatenate([P * MMS for ps in curls.values() for P in ps if np.sign(P[0, 0]) == sxx]) for sxx in (-1.0, 1.0)}
    trees = {sxx: cKDTree(pts[sxx]) for sxx in pts}
    zw = {sxx: float(D[sxx][0][np.where(D[sxx][1] > 0.5)[0].max()]) for sxx in D}   # where the travel starts: the widest
    out = {}; moved = []
    for i, ps in S.items():
        ry = roots[i][1] * MMS
        if not (TIER_Y_MM[0] <= ry < TIER_Y_MM[2]):
            out[i] = ps; continue
        res = []
        for k, P in enumerate(ps):
            Pm = P * MMS; sx = np.sign(Pm[0, 0]) or 1.0; zg, tr = D[sx]
            jr = np.where(Pm[:, 2] < zw[sx] + 2.5)[0]
            if len(jr) < 4:
                res.append(P); continue
            a = abs(Pm[jr[0], 0])
            tgt = a - np.interp(Pm[:, 2], zg, tr)
            dx = 8.0 * np.logaddexp(0.0, (np.abs(Pm[:, 0]) - tgt) / 8.0); dx -= dx[jr[0]]; dx[:jr[0]] = 0.0
            dx = np.maximum.accumulate(np.maximum(dx, 0.0))
            dx = dx * np.clip((CHEST_FRONT_Y_MM - Pm[:, 1]) / 30.0, 0, 1)
            if k == 0 and not TIER_OUTER:
                res.append(P); continue
            if k == 0:
                wn = np.exp(-0.5 * (trees[sx].query(Pm)[0] / TIER_NEAR_MM) ** 2)
                dx = dx * np.maximum.accumulate(np.where(np.arange(len(wn)) >= jr[0], wn, 0.0))
            cap = np.maximum(np.abs(Pm[:, 0]) - LINE_FLOOR_MM, 1.0); dx = cap * np.tanh(dx / cap)
            seg = np.linalg.norm(np.diff(Pm, axis=0), axis=1).mean() + 1e-9
            sg = 20.0 / seg; kx = np.arange(-int(3 * sg), int(3 * sg) + 1); ker = np.exp(-0.5 * (kx / sg) ** 2); ker /= ker.sum()
            dx = np.convolve(np.pad(dx, len(kx) // 2, mode='edge'), ker, mode='valid')
            Xn = P.copy(); Xn[:, 0] -= sx * dx * MM
            k0 = int(jr[0]); sgp = CURL_PUSH_SIGMA_MM / seg; kp = np.arange(-int(3 * sgp), int(3 * sgp) + 1)
            kep = np.exp(-0.5 * (kp / sgp) ** 2); kep /= kep.max()
            for _ in range(CURL_RELAX):
                d_, g_ = HR._sample(sdf, Xn[k0:]); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
                pu = g_ * np.maximum(HANG['clear_mm'] * MM - d_, 0.0)[:, None]
                if not pu.any():
                    break
                pp = np.pad(pu, ((len(kp) // 2, len(kp) // 2), (0, 0)), mode='edge')
                sp = np.array([np.convolve(pp[:, c], kep, mode='valid') for c in range(3)]).T
                nh = max(int(sgp), 1); sp[:nh] *= np.linspace(0, 1, len(sp[:nh]))[:, None]
                Xn[k0:] = Xn[k0:] + 0.5 * sp / max(1.0, float(np.linalg.norm(sp, axis=1).max() / (np.linalg.norm(pu, axis=1).max() + 1e-12)))
            d_, g_ = HR._sample(sdf, Xn); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
            Xn = Xn + g_ * np.maximum(HANG['clear_mm'] * MM - d_, 0.0)[:, None]
            res.append(Xn); moved.append(dx.max())
        out[i] = res
    return out, dict(strands=len(moved), shift_mm=[round(float(v), 1) for v in np.percentile(moved, [10, 50, 90, 100])] if moved else [],
                     widest_z={str(int(k)): v for k, v in zw.items()})


def front_nudge(S, sdf):
    """v45r (John, a loop drawn round the coloured front lock on the chest, |x| 82-127 from z -25 to -255:
    "this entire section needs to be slightly more up and in"): the outer layer of the guides whose strand lies in that
    section (in front of the chest, y < -30, |x| at z -150 inside NUDGE_X_MM) is moved in by NUDGE_IN_MM, eased in over
    the shoulder (smoothstep from z -20 to -100, where the lock leaves the collar), and its end raised by cutting
    NUDGE_UP_MM off its tip. Both mirrored."""
    out = {}; n = 0
    for i, ps in S.items():
        P = ps[0]; Pm = P * MMS
        j = np.where(Pm[:, 2] < -150.0)[0]
        if not len(j) or Pm[j[0], 1] > -30.0 or not (NUDGE_X_MM[0] <= abs(Pm[j[0], 0]) <= NUDGE_X_MM[1]):
            out[i] = ps; continue
        sx = np.sign(Pm[0, 0]) or 1.0
        e = np.clip((-20.0 - Pm[:, 2]) / 80.0, 0, 1); e = e * e * (3 - 2 * e)
        Qm = Pm.copy(); Qm[:, 0] -= sx * NUDGE_IN_MM * e
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Qm, axis=0), axis=1))]
        keep = sl <= sl[-1] - NUDGE_UP_MM
        if NUDGE_UP_MM > 0 and keep.sum() > 4:
            k_ = int(keep.sum()); f = (sl[-1] - NUDGE_UP_MM - sl[k_ - 1]) / max(sl[k_] - sl[k_ - 1], 1e-9)
            Qm = np.r_[Qm[:k_], (Qm[k_ - 1] + f * (Qm[k_] - Qm[k_ - 1]))[None]]
        Q = Qm * MM
        d_, g_ = HR._sample(sdf, Q); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
        Q = Q + g_ * np.maximum(HANG['clear_mm'] * MM - d_, 0.0)[:, None]
        out[i] = [Q] + list(ps[1:]); n += 1
    return out, dict(locks=n)


def chest_z(ax):
    """v46i: the chest's end line in the front view (mm), z at |x| = ax: curtain.jpg's outer edge (CHEST_LINE_MM)
    with its x scaled by CHEST_LINE_SCALE to our panel's width."""
    xs, zs = np.array(CHEST_LINE_MM).T * np.array([[CHEST_LINE_SCALE], [1.0]])
    o = np.argsort(xs)
    return np.interp(ax, xs[o], zs[o])


def crescent(Pm, sx):
    """v46i: the end rolled in toward the middle (a round brush's bevel): over the last CRESCENT_MM of arc the heading
    turns in the front view toward -sx, the turn growing as (t / L)^2 to CRESCENT_DEG at the tip (interpolated by the
    tip's height over CRESCENT_Z_MM). Pm in mm; returns the new points."""
    sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pm, axis=0), axis=1))]
    j0 = int(np.searchsorted(sl, sl[-1] - CRESCENT_MM))
    if len(Pm) - j0 < 4:
        return Pm
    th_end = np.radians(np.interp(Pm[-1, 2], CRESCENT_Z_MM[::-1], CRESCENT_DEG[::-1]))
    D = np.diff(Pm[j0:], axis=0); t = (sl[j0 + 1:] - sl[j0]) / CRESCENT_MM
    th = th_end * np.clip(t, 0, 1) ** 2 * (-sx)   # positive turns +x (toward the middle on her right, sx -1)
    c, s_ = np.cos(th), np.sin(th)
    # turn in the x-z plane: a downward step (dx, dz<0) turned by th about y
    Dx = c * D[:, 0] - s_ * D[:, 2]; Dz = s_ * D[:, 0] + c * D[:, 2]
    T_ = np.c_[Dx, D[:, 1], Dz]
    return np.r_[Pm[:j0 + 1], Pm[j0] + np.cumsum(T_, axis=0)]


def front_cut(S, roots, sdf=None):
    """v46 (John chose "Rebuild from one cut line"; the line shown on cutline-proposal.png). A layered cut takes each
    section forward to the face: the shortest point between the cheekbone and the jaw, the length growing along one
    diagonal down and back to the perimeter (Sam Villa, "Long Layering and Face Framing"; Red Seal 5.3: long layers at
    135-180 deg, the top only slightly shorter than the bottom, a defined bottom line). Measured on curtain.jpg (hair top
    to chin 461 px = 253 mm on the model, 0.55 mm/px): the flick, z 26-55 (mean 40), and the hem, z -248..-253 (-251);
    the tiers between (-55, -109, -177) lie on or near the line. Each strand that falls in front (y < -20 at z -50) is
    cut where it first passes below CUT_LINE(root depth): FRONT_CUT_Z_MM[0] for a root at FRONT_CUT_Y_MM[0] (the front
    hairline) to FRONT_CUT_Z_MM[1] at FRONT_CUT_Y_MM[1] (by the ear), held beyond. A guide's under layer k is cut
    k x FRONT_CUT_UNDER_MM lower, so each end rests on longer hair; each end is point cut within +-FRAME_POINT_MM / 2,
    drawn from its root. Hair can only be cut, not grown: a strand already ending above its line is left."""
    import hashlib
    (y0, y1), (z0, z1) = FRONT_CUT_Y_MM, FRONT_CUT_Z_MM
    out = {}; cut = 0; short = 0; rem = []; grown = []; ncres = []

    def _push(Q):
        for _ in range(20):
            d_, g_ = HR._sample(sdf, Q); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
            pu = np.maximum(HANG['clear_mm'] * MM - d_, 0.0)
            if not pu.any():
                break
            Q = Q + g_ * pu[:, None]
        return Q

    def _roll(Q, Pm):
        # the crescent, pushed off the body, then the rolled part smoothed (a push on the bust's curve left 1-2 mm kinks)
        Qm = crescent(Q * MMS, np.sign(Pm[0, 0]) or 1.0)
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Qm, axis=0), axis=1))]
        j0 = int(np.searchsorted(sl, sl[-1] - CRESCENT_MM - SPLICE_SMOOTH_MM))
        for _ in range(3):
            Qm = smooth_tail(_push(Qm * MM) * MMS, j0)
            # the rolled end bridges a hollow (between the breasts at |x| < 30, z -240: the push followed it in and
            # left 1 mm bends): from j0 on the end never goes back toward the body, only forward where the body pushes it
            Qm[j0:, 1] = np.minimum.accumulate(Qm[j0:, 1])
        return _push(Qm * MM)
    T = {-1.0: [], 1.0: []}   # the front-falling outer strands, uncut: the paths grown hair carries on along
    for ps in S.values():
        Pm = ps[0] * MMS; j = np.where(Pm[:, 2] < -50.0)[0]
        if len(j) and Pm[j[0], 1] < -20.0 and Pm[:, 2].min() < z1:
            # v46d: without its last GROW_TRIM_MM (the tip's flick: copied, it hooked the grown hair at the hem, bend
            # 1.5-2.6 mm at z -245..-251), then on straight along its last 20 mm, so a path never ends above the hem
            sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pm, axis=0), axis=1))]
            Qt = Pm[sl <= sl[-1] - GROW_TRIM_MM]
            if len(Qt) < 10:
                continue
            j2 = np.where(np.r_[0, np.cumsum(np.linalg.norm(np.diff(Qt, axis=0), axis=1))[::-1]][::-1] <= 20.0)[0]
            dv = Qt[-1] - Qt[j2[0] if len(j2) else -5]; dv = dv / max(-dv[2], 1e-3)   # per mm of drop
            dz = np.arange(1.0, max(Qt[-1, 2] - z1 + 80.0, 2.0), 1.0)
            Qt = np.r_[Qt, Qt[-1] + dz[:, None] * dv[None] * np.array([1, 1, 1])]
            o = np.argsort(Qt[:, 2]); T[np.sign(Pm[0, 0]) or 1.0].append((0.0, Qt[o, 2], Qt[o, 0], Qt[o, 1]))
    for i, ps in S.items():
        ry = roots[i][1] * MMS
        zl = z0 + (z1 - z0) * float(np.clip((ry - y0) / (y1 - y0), 0, 1))
        res = []
        for k, P in enumerate(ps):
            Pm = P * MMS; j5 = np.where(Pm[:, 2] < -50.0)[0]
            if not len(j5) or Pm[j5[0], 1] > -20.0:
                res.append(P); continue
            ur = np.random.default_rng(int.from_bytes(hashlib.md5(np.round(np.asarray(P[0]) * 1e6).astype(np.int64).tobytes()).digest()[:4], 'little') + 7 * k)
            off = - k * FRONT_CUT_UNDER_MM + FRAME_POINT_MM * (ur.random() - 0.5)
            zc = zl + off
            chest = CHEST_LINE and zl < CHEST_FROM_Z_MM
            if chest:
                # v46i: hair that lands on the chest is cut where it crosses the end line in the front view, not by its
                # root: so the outer hair is shorter and the longest lies to the middle (curtain.jpg, Sam Villa's V cut)
                # the photo's outline is the longest hair, the grey's: the line is the deepest layer's, each layer above
                # FRONT_CUT_UNDER_MM shorter
                off = off + (len(ps) - 1) * FRONT_CUT_UNDER_MM
                if CRESCENT:
                    # the line is where the end shows, after the roll: cut longer by the height the roll takes up,
                    # int_0^L (1 - cos(th (s/L)^2)) ds at the end's turn there
                    th_ = np.radians(np.interp(chest_z(abs(Pm[-1, 0])), CRESCENT_Z_MM[::-1], CRESCENT_DEG[::-1]))
                    u_ = np.linspace(0, 1, 41)
                    off = off - CRESCENT_MM * np.trapezoid(1 - np.cos(th_ * u_ ** 2), u_)
                zc = chest_z(abs(Pm[-1, 0])) + off
                j = np.where(Pm[:, 2] < chest_z(np.abs(Pm[:, 0])) + off)[0]
            else:
                j = np.where(Pm[:, 2] < zc)[0]
            if not len(j) and FRONT_CUT_GROW and T[np.sign(Pm[0, 0]) or 1.0]:
                # v46c: a cut starts from uncut hair, so a strand that ends above its line (cut short by an earlier
                # stage, or the photo tiers of h83) is first grown on down to it: it carries on along the path of a
                # front-falling strand of its side (nearest in |x| at its tip), moved to start at its tip, then is cut
                sx = np.sign(Pm[0, 0]) or 1.0
                if chest:
                    # v46i: the strand's own end turn is left out before it grows (as the paths' are, GROW_TRIM_MM): grown
                    # on from a flicked tip, the new length started by going back up (a hairpin, bend 1 mm at z -240)
                    slp = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pm, axis=0), axis=1))]
                    kp = slp <= slp[-1] - GROW_TRIM_MM
                    if kp.sum() >= 10:
                        Pm = Pm[kp]
                    Pm = Pm[:int(np.argmin(Pm[:, 2])) + 1]
                zt_ = Pm[-1, 2]
                cands = [t for t in T[sx] if t[1].min() < zc and t[1].max() > zt_]
                if cands:
                    _, tz, tx, ty = min(cands, key=lambda t: abs(abs(np.interp(zt_, t[1], t[2])) - abs(Pm[-1, 0])))
                    zz = np.arange(zt_ - 1.0, zc - 1.0, -1.0)
                    ex = Pm[-1, 0] + sx * (np.abs(np.interp(zz, tz, tx)) - abs(np.interp(zt_, tz, tx)))
                    ey = Pm[-1, 1] + (np.interp(zz, tz, ty) - np.interp(zt_, tz, ty))
                    # v46d: leave the tip on the strand's own heading (per mm of drop, over its last 10 mm; the strand's
                    # own end turn left out), easing into the path's over GROW_EASE_MM: copied straight, the join kinked
                    js = np.where(np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pm, axis=0), axis=1))[::-1]][::-1] <= 10.0)[0]
                    dv = Pm[-1] - Pm[js[0] if len(js) and js[0] < len(Pm) - 1 else -3]; dv = dv / max(-dv[2], 0.3)
                    tv = np.array([sx * (abs(np.interp(zt_ - 1.0, tz, tx)) - abs(np.interp(zt_, tz, tx))), np.interp(zt_ - 1.0, tz, ty) - np.interp(zt_, tz, ty)])
                    dd = np.clip(dv[:2] - tv, -1.5, 1.5); sd_ = zt_ - zz; E_ = GROW_EASE_MM
                    ex = ex + dd[0] * E_ * (1 - np.exp(-sd_ / E_)); ey = ey + dd[1] * E_ * (1 - np.exp(-sd_ / E_))
                    Q = smooth_tail(np.r_[Pm, np.c_[ex, ey, zz]], len(Pm) - 1) * MM
                    for _ in range(20):
                        d_, g_ = HR._sample(sdf, Q); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
                        pu = np.maximum(HANG['clear_mm'] * MM - d_, 0.0)
                        if not pu.any():
                            break
                        Q = Q + g_ * pu[:, None]
                    if chest:
                        Qm = Q * MMS; jx = np.where(Qm[:, 2] < chest_z(np.abs(Qm[:, 0])) + off)[0]
                        if len(jx):
                            Q = Q[:max(jx[0], 4) + 1]
                        if CRESCENT:
                            Q = _roll(Q, Pm); ncres.append(1)
                        else:
                            Q = _push(Q)
                    res.append(Q); grown.append(zt_ - zc); continue
            if not len(j):
                res.append(P); short += 1; continue
            j = int(max(j[0], 4)); f = (Pm[j - 1, 2] - zc) / max(Pm[j - 1, 2] - Pm[j, 2], 1e-9); f = float(np.clip(f, 0, 1))
            Q = np.r_[P[:j], (P[j - 1] + f * (P[j] - P[j - 1]))[None]]
            if chest and CRESCENT:
                Q = _roll(Q, Pm); ncres.append(1)
            rem.append(Pm[-1, 2] - zc); res.append(Q); cut += 1
        out[i] = res
    return out, dict(cut=cut, crescents=len(ncres), left_short=short, grown=len(grown), grown_mm=[round(float(v)) for v in np.percentile(grown, [10, 50, 90])] if grown else [], removed_mm=[round(float(-v)) for v in np.percentile(rem, [10, 50, 90])] if rem else [])


def smooth_tail(Q, j0):
    """v46f: a spliced or grown part (from index j0 on) smoothed sideways and in depth along its length (Gaussian,
    SPLICE_SMOOTH_MM of arc), its start held, so it carries no wiggle from the path it copied. Q in mm."""
    if len(Q) - j0 < 6:
        return Q
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1).mean() + 1e-9
    sg = SPLICE_SMOOTH_MM / seg; kx = np.arange(-int(3 * sg), int(3 * sg) + 1); ker = np.exp(-0.5 * (kx / sg) ** 2); ker /= ker.sum()
    T_ = Q[j0:].copy()
    for c in (0, 1):
        sm = np.convolve(np.pad(T_[:, c], len(kx) // 2, mode='edge'), ker, mode='valid')
        h = np.clip(np.arange(len(T_)) / max(sg, 1.0), 0, 1)
        T_[:, c] = (1 - h) * T_[:, c] + h * sm
    return np.r_[Q[:j0], T_]


def forward_over(S, sdf, roots):
    """v46b (John: "yes", to bringing hair rooted further back forward onto the chest). In a layered cut the hair
    behind the face frame is overdirected forward to the face before it is cut (Sam Villa; Red Seal 5.3: forward
    over-direction for face framing) and worn forward over the shoulder, so the hair on the chest is rooted back toward
    the ear and is long enough to reach the hem; the hair at the front hairline frames the face. Ours fell beside and
    behind the shoulder: of 126 guides rooted y -25..+10, 67 hang side or back (y > -20 at z -50). Those (roots
    FWD_OVER_Y_MM) are drawn forward: from z FWD_OVER_Z_MM[0] to [1] each strand blends (smoothstep, by height) into
    the path of a front-falling strand of its side, picked among the FWD_OVER_PICK nearest in |x| at the top height,
    set FWD_OVER_BEHIND_MM behind it (toward the body: one bang thickness, so the hair from further back lies under
    the hair in front of it), and follows it down; never longer than its own length. Then off the body as elsewhere."""
    import hashlib
    z0, z1 = FWD_OVER_Z_MM
    T = {-1.0: [], 1.0: []}
    for i, ps in S.items():
        ry = roots[i][1] * MMS
        if ry >= FWD_OVER_Y_MM[0]:
            continue
        for k, P in enumerate(ps[:1]):   # v46f: the outer layer only (the grey carries line_follow's turns: wiggles)
            Pm = P * MMS; j = np.where(Pm[:, 2] < -50.0)[0]
            if not len(j) or Pm[j[0], 1] > -20.0 or Pm[:, 2].min() > z1 - 60.0 or Pm[:, 2].max() < z0:
                continue
            o = np.argsort(Pm[:, 2]); jt = np.where(Pm[:, 2] < z0)[0][0]
            T[np.sign(Pm[0, 0]) or 1.0].append((abs(Pm[jt, 0]), Pm[o, 2], Pm[o, 0], Pm[o, 1]))
    RK = {-1.0: [], 1.0: []}   # the moved strands' |x| at the top height, sorted, per side
    for i, ps in S.items():
        if FWD_OVER_Y_MM[0] <= roots[i][1] * MMS < FWD_OVER_Y_MM[1]:
            for P in ps:
                Pm = P * MMS; jt = np.where(Pm[:, 2] < z0)[0]
                if len(jt):
                    RK[np.sign(Pm[0, 0]) or 1.0].append(abs(Pm[jt[0], 0]))
    RK = {k_: np.sort(v) for k_, v in RK.items()}
    out = {}; n = 0
    for i, ps in S.items():
        ry = roots[i][1] * MMS
        if not (FWD_OVER_Y_MM[0] <= ry < FWD_OVER_Y_MM[1]):
            out[i] = ps; continue
        P0 = ps[0] * MMS; j = np.where(P0[:, 2] < -50.0)[0]
        if not len(j) or P0[j[0], 1] < -20.0:
            out[i] = ps; continue
        res = []
        for k, P in enumerate(ps):
            Pm = P * MMS; sx = np.sign(Pm[0, 0]) or 1.0; jt = np.where(Pm[:, 2] < z0)[0]
            if not len(jt) or not T[sx]:
                res.append(P); continue
            jt = int(jt[0]); ax_ = abs(Pm[jt, 0])
            ur = np.random.default_rng(int.from_bytes(hashlib.md5(np.round(np.asarray(P[0]) * 1e6).astype(np.int64).tobytes()).digest()[:4], 'little') + 11 * k)
            # v46f (John: "fronts are messy now": 15% of front strands reversed sideways 3+ times, v45r 2%): the pick
            # keeps the order across the front: the strand's |x| rank among the moved strands maps to the same rank
            # among the templates, so neighbours stay neighbours and none cross (the random pick of v46b crossed them)
            q = float(np.searchsorted(RK[sx], ax_)) / max(len(RK[sx]) - 1, 1)
            TS = sorted(T[sx], key=lambda t: t[0])
            _, tz, tx, ty = TS[int(round(np.clip(q, 0, 1) * (len(TS) - 1)))]
            L0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pm, axis=0), axis=1))][-1]
            # below the top height: march down in z, blending own (held at its z-top point, then its own path) into the
            # template's path; own path is read by height while it lasts, the template after
            o = np.argsort(Pm[:, 2]); zz = np.arange(Pm[jt, 2], tz.min(), -1.0)
            ox = np.interp(zz, Pm[o, 2], Pm[o, 0]); oy = np.interp(zz, Pm[o, 2], Pm[o, 1])
            w = np.clip((z0 - zz) / (z0 - z1), 0, 1); w = w * w * (3 - 2 * w)
            nx = (1 - w) * ox + w * sx * np.abs(np.interp(zz, tz, tx)); ny = (1 - w) * oy + w * (np.interp(zz, tz, ty) + FWD_OVER_BEHIND_MM * (1 + k))
            Q = np.r_[Pm[:jt], np.c_[nx, ny, zz]]
            Q = smooth_tail(Q, jt)
            sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
            Q = Q[sl <= L0]
            if len(Q) < 5:
                res.append(P); continue
            Xn = Q * MM
            for _ in range(20):
                d_, g_ = HR._sample(sdf, Xn); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
                pu = np.maximum(HANG['clear_mm'] * MM - d_, 0.0)
                if not pu.any():
                    break
                Xn = Xn + g_ * pu[:, None]
            res.append(Xn); n += 1
        out[i] = res
    return out, dict(strands=n, templates={str(int(k)): len(v) for k, v in T.items()})


def comb_front(S, sdf):
    """v46f round 2 (John: "fronts are messy now"). Measured: 16% of the front strands turn sideways 3 or more times
    below the jaw (v45r 2%), nearly all under layers rooted y -30..+15, at z -160..-80: three stages that each move
    that hair in by their own profile (tier_follow, line_follow, forward_over) stack into an in-out-in. The finish a
    stylist gives a cut, a comb-through, lays every strand straight along its fall: each front strand below the jaw
    (z < COMB_Z_MM) is smoothed sideways and in depth (Gaussian, COMB_SIGMA_MM of arc, started gently at COMB_Z_MM),
    then held off the body."""
    out = {}; n = 0
    for i, ps in S.items():
        res = []
        for P in ps:
            Pm = P * MMS; j = np.where(Pm[:, 2] < COMB_Z_MM)[0]; j5 = np.where(Pm[:, 2] < -50.0)[0]
            if len(j) < 8 or not len(j5) or Pm[j5[0], 1] > -20.0:
                res.append(P); continue
            seg = np.linalg.norm(np.diff(Pm, axis=0), axis=1).mean() + 1e-9
            sg = COMB_SIGMA_MM / seg; kx = np.arange(-int(3 * sg), int(3 * sg) + 1); ker = np.exp(-0.5 * (kx / sg) ** 2); ker /= ker.sum()
            T_ = Pm.copy()
            for c in (0, 1):
                sm = np.convolve(np.pad(Pm[:, c], len(kx) // 2, mode='edge'), ker, mode='valid')
                h = np.clip((np.arange(len(Pm)) - j[0]) / max(sg, 1.0), 0, 1)
                T_[:, c] = (1 - h) * Pm[:, c] + h * sm
            Xn = T_ * MM
            for _ in range(20):
                d_, g_ = HR._sample(sdf, Xn); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
                pu = np.maximum(HANG['clear_mm'] * MM - d_, 0.0)
                if not pu.any():
                    break
                Xn = Xn + g_ * pu[:, None]
            res.append(Xn); n += 1
        out[i] = res
    return out, dict(strands=n)


def chest_follow(S, curls, sdf):
    """v45e-g: the hair on the chest beside and below the curled layer takes that layer's inward turn, carried on below
    the curls' tips (CHEST_EXTEND_MM), so the turn continues into it. A guide's under layers (grey in the guide sheet)
    take its outer layer's shift, by height, at CHEST_FOLLOW_LAYER times. curls: {guide: [strands]} from curl_set."""
    D = {}
    for sxx in (-1.0, 1.0):
        # the curl layer's inward travel from its widest point, by height: |x| at the widest less |x| at z (median)
        zg = np.arange(-320.0, 120.0, 2.5); tr = []; tips = []
        for ps in curls.values():
            for P in ps:
                Pm = P * MMS
                if np.sign(Pm[0, 0]) != sxx:
                    continue
                m_ = Pm[:, 2] < 110.0
                if m_.sum() < 10:
                    continue
                Q = Pm[m_]; iw = int(np.argmax(np.abs(Q[:, 0]))); o = np.argsort(Q[:, 2])
                ax = np.interp(zg, Q[o, 2], np.abs(Q[o, 0]), left=np.nan, right=np.nan)
                t = np.abs(Q[iw, 0]) - ax; t[zg > Q[iw, 2]] = 0.0
                tr.append(t); tips.append(Q[:, 2].min())
        Dm = np.nanmedian(np.array(tr), 0); zt_ = float(np.median(tips))
        # v45g (John: "Grey should follow the blue locks same curves but extended"): below the curls' median tip the
        # turn carries on at the slope it had over its last 20 mm, that slope easing to nothing over CHEST_EXTEND_MM
        ok_ = np.isfinite(Dm) & (zg >= zt_); Dm = np.interp(zg, zg[ok_], Dm[ok_])
        sl = (np.interp(zt_, zg, Dm) - np.interp(zt_ + 20.0, zg, Dm)) / 20.0
        sd = np.clip(zt_ - zg, 0, None); L_ = CHEST_EXTEND_MM
        ext = np.interp(zt_, zg, Dm) + max(sl, 0.0) * np.where(sd < L_, sd - sd * sd / (2 * L_), L_ / 2)
        D[sxx] = (zg, np.where(zg < zt_, ext, Dm))
    pts = {sxx: np.concatenate([P * MMS for ps in curls.values() for P in ps if np.sign(P[0, 0]) == sxx]) for sxx in (-1.0, 1.0)}
    trees = {sxx: cKDTree(pts[sxx]) for sxx in pts}
    out = {}; moved = []
    for i, ps in S.items():
        P0 = ps[0] * MMS; sx = np.sign(P0[0, 0]) or 1.0
        zg, tr = D[sx]
        dist = trees[sx].query(P0)[0]
        # nearness to the curled layer at each point of the guide's outer strand (round 1 took the strand's closest
        # approach and moved whole strands: the outer side hair came in 23-28 mm and bared the hair behind it),
        # smoothed along the strand (Gaussian, CHEST_FOLLOW_SIGMA_MM of length) so it bends, not steps
        w = CHEST_FOLLOW * np.exp(-0.5 * (dist / CHEST_FOLLOW_SIGMA_MM) ** 2)
        # v45g round 2: only the hair lying in front of the body, the chest's (y < CHEST_FRONT_Y_MM, eased over 30 mm):
        # moved in, the side hair beside the curls bared the back hair behind it in the front view
        w = w * np.clip((CHEST_FRONT_Y_MM - P0[:, 1]) / 30.0, 0, 1)
        if w.max() < 0.02 and (CHEST_FOLLOW * np.exp(-0.5 * (dist / CHEST_UNDER_SIGMA_MM) ** 2) * np.clip((CHEST_UNDER_FRONT_Y_MM - P0[:, 1]) / 30.0, 0, 1)).max() < 0.02:
            out[i] = ps; continue
        seg = np.linalg.norm(np.diff(P0, axis=0), axis=1).mean() + 1e-9
        sg = CHEST_FOLLOW_SIGMA_MM / seg; kx = np.arange(-int(3 * sg), int(3 * sg) + 1); ker = np.exp(-0.5 * (kx / sg) ** 2); ker /= ker.sum()
        w = np.convolve(np.pad(w, len(kx) // 2, mode='edge'), ker, mode='valid')
        # round 3 (John: "Curves should preserve that V shape of the locks"): weighted by nearness, the shift faded
        # below the curls and the hair went back out (front hair |x| p50 94 at z -40, 111 at z -120): in and out
        # again, not the V. Once in, a strand stays in to its tip: the shift only grows down the strand
        w = np.maximum.accumulate(w)
        wu = CHEST_FOLLOW * np.exp(-0.5 * (dist / CHEST_UNDER_SIGMA_MM) ** 2) * np.clip((CHEST_UNDER_FRONT_Y_MM - P0[:, 1]) / 30.0, 0, 1)
        wu = np.maximum.accumulate(np.convolve(np.pad(wu, len(kx) // 2, mode='edge'), ker, mode='valid'))
        z0 = P0[:, 2]; o0 = np.argsort(z0)
        res = []
        for k, P in enumerate(ps):
            Pm = P * MMS
            wk = np.interp(Pm[:, 2], z0[o0], (w if k == 0 else wu)[o0]) * CHEST_FOLLOW_LAYER[min(k, len(CHEST_FOLLOW_LAYER) - 1)]
            dx = np.maximum.accumulate(wk * np.interp(Pm[:, 2], zg, tr))
            # never in past the neck's side (52 mm, + 8 clear: FWD_X_MM's inner end), so the front hair does not gather
            # to one line at the middle
            # v45l: a soft limit (c tanh(dx / c)), smoothed along the strand: the hard min bent the grey at the collar
            # (radius 6-9 mm at z -30..0, |x| 70-80, where v45c was straight), where the limit cut in
            cap = np.maximum(0.5 * (np.abs(Pm[:, 0]) - 60.0), 1.0)
            cap = np.convolve(np.pad(cap, len(kx) // 2, mode='edge'), ker, mode='valid')
            dx = cap * np.tanh(dx / cap)
            dx = np.convolve(np.pad(dx, len(kx) // 2, mode='edge'), ker, mode='valid')
            Xn = P.copy(); Xn[:, 0] += -sx * dx * MM
            d_, g_ = HR._sample(sdf, Xn); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
            Xn = Xn + g_ * np.maximum(HANG['clear_mm'] * MM - d_, 0.0)[:, None]
            res.append(Xn); moved.append(dx.max())
        out[i] = res
    return out, dict(strands=len(moved), max_shift_mm=[round(float(v), 1) for v in np.percentile(moved, [50, 90, 100])] if moved else [],
                     curl_turn_in_mm={str(int(k)): [round(float(np.interp(z, D[k][0], D[k][1])), 1) for z in (0, -40, -80, -120, -200)] for k in D})


def layer_cut(S, sdf=None):
    """v45h: a front guide's under layers are cut shorter than its outer layer, LAYER_CUT_STEP_MM more per layer down,
    less a point cut of 0..FRAME_POINT_MM seeded per strand, so the ends step like layers."""
    import hashlib
    out = {}; cut = []; turns = []; insets = []
    for i, ps in S.items():
        zt0 = ps[0][-1, 2] * MMS
        if ps[0][-1, 1] * MMS > LAYER_CUT_FRONT_Y_MM:
            out[i] = ps; continue
        res = [ps[0]]
        for k, P in enumerate(ps[1:], 1):
            ur = np.random.default_rng(int.from_bytes(hashlib.md5(np.round(np.asarray(P[0]) * 1e6).astype(np.int64).tobytes()).digest()[:4], 'little') + k)
            zc = zt0 + k * LAYER_CUT_STEP_MM + FRAME_POINT_MM * ur.random() + GREY_UP_MM   # v45r: the grey ends higher
            if FRONT_CUT:
                zc = -np.inf   # v46: lengths come from the one cut line (front_cut), not from a step under the outer layer
            zs = P[:, 2] * MMS; j = np.where(zs < zc)[0]
            if len(j) == 0 or j[0] < 4:
                res.append(P); continue
            j = int(j[0]); f = (zs[j - 1] - zc) / max(zs[j - 1] - zs[j], 1e-9)
            Q = np.r_[P[:j], (P[j - 1] + f * (P[j] - P[j - 1]))[None]]; cut.append(zc - zs[-1])
            if LAYER_INSET_X and LAYER_INSIDE_MM is not None:
                # v45j (John: "It should fall slightly inside blue"): v45i's grey lay a median 11 (layer 1) and 23 mm
                # (layer 2) inside the blue over it, up to 40. Each under layer is moved, as a whole below the shoulder
                # (eased in from z 40 to -20), so its median lies k x LAYER_INSIDE_MM inside the outer layer (one bang
                # thickness per layer, BANG_THICK_MM)
                P0m = ps[0] * MMS; o0 = np.argsort(P0m[:, 2]); Qm = Q * MMS
                m_ = Qm[:, 2] < -20.0
                if m_.sum() > 4:
                    sx_ = np.sign(Qm[0, 0]) or 1.0
                    ins = np.median(np.abs(Qm[m_, 0]) - np.interp(Qm[m_, 2], P0m[o0, 2], np.abs(P0m[o0, 0])))
                    # v45k: only ever in (John: "Let more grey fall inwards"); moved out, side grey stood 20 mm past the blue
                    c_ = min(-k * LAYER_INSIDE_MM - ins, 0.0)
                    e_ = np.clip((40.0 - Qm[:, 2]) / 60.0, 0, 1); e_ = e_ * e_ * (3 - 2 * e_)
                    Qm[:, 0] += sx_ * c_ * e_; Q = Qm * MM; insets.append(ins)
            if LAYER_UNDER_DEPTH:
                # v45l (John: "Gray can go underneath blue on the collar so you can smoother continuity"): the grey keeps
                # its own smooth inward fall and passes UNDER the blue where they meet, instead of being shifted
                # sideways to stay beside it (v45j's inset, a 60 mm ease that bent it at the collar). Wherever it lies
                # within LAYER_UNDER_NEAR_MM of the blue sideways, it is put k x LAYER_INSIDE_MM behind it (toward the
                # body: +y), the push smoothed along the strand
                P0m = ps[0] * MMS; o0 = np.argsort(P0m[:, 2]); Qm = Q * MMS
                xb = np.interp(Qm[:, 2], P0m[o0, 2], P0m[o0, 0]); yb = np.interp(Qm[:, 2], P0m[o0, 2], P0m[o0, 1])
                near = np.clip(1.0 - np.abs(Qm[:, 0] - xb) / LAYER_UNDER_NEAR_MM, 0, 1) * (Qm[:, 2] < P0m[:, 2].max())
                need = np.maximum(yb + k * LAYER_INSIDE_MM - Qm[:, 1], 0.0) * near
                sgk = 20.0 / (np.linalg.norm(np.diff(Qm, axis=0), axis=1).mean() + 1e-9); kx_ = np.arange(-int(3 * sgk), int(3 * sgk) + 1)
                ke_ = np.exp(-0.5 * (kx_ / sgk) ** 2)
                need = np.convolve(np.pad(need, len(kx_) // 2, mode='edge'), ke_ / ke_.max(), mode='valid')
                Qm[:, 1] += np.minimum(need, k * LAYER_INSIDE_MM + 10.0); Q = Qm * MM
            if LAYER_END_TURN:
                # v45i (John: "let the grey ends follow the inward curve of blue"): the cut end turns in as the blue curls'
                # tips do: on the curls' worn radius (the 1.25-1.5 in barrel at the bangs' set, 61-73 mm), to the angle
                # the curl's tip heads in at its cut (theta_end 320-350 deg: asin of 0.17-0.64, 10-40 deg), seeded
                R_ = (CURL_BARREL_IN[0] + (CURL_BARREL_IN[1] - CURL_BARREL_IN[0]) * ur.random()) * 25.4 / 2 / BANG_SET_RETENTION
                te = np.radians(CURL_END_DEG[0] + (CURL_END_DEG[1] - CURL_END_DEG[0]) * ur.random())
                al = abs(np.arcsin(np.sin(te)))
                Qm = Q * MMS; sl_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Qm, axis=0), axis=1))]
                s0 = sl_[-1] - R_ * al; sx_ = np.sign(Qm[0, 0]) or 1.0
                u_ = np.clip(sl_ - s0, 0, None) / R_
                Qm[:, 0] -= sx_ * R_ * (1 - np.cos(np.minimum(u_, al)))
                Q = Qm * MM
                if sdf is not None:
                    d_, g_ = HR._sample(sdf, Q); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
                    Q = Q + g_ * np.maximum(HANG['clear_mm'] * MM - d_, 0.0)[:, None]
                turns.append(np.degrees(al))
            res.append(Q)
        out[i] = res
    return out, dict(strands_cut=len(cut), removed_mm=[round(float(v)) for v in np.percentile(cut, [10, 50, 90])] if cut else [],
                     end_turn_deg=[round(float(v)) for v in np.percentile(turns, [10, 50, 90])] if turns else [],
                     inset_before_mm=[round(float(v), 1) for v in np.percentile(insets, [10, 50, 90])] if insets else [])


def line_follow(S, sdf, line):
    """v45m (John, on guidelines-v45l: a line drawn beside the neck and in over the collar, "Follow the lines" / "of the
    blue there"): the grey under layers in front of the chest take the path of the drawn line, the path the blue strands
    there take: down beside the neck, then in over the collar. Each strand keeps its place in the fan: its distance from
    the floor (LINE_FLOOR_MM off the middle) is scaled by the line's at each height, so a strand on the line follows it,
    one inside follows a narrower copy, and none cross. Below the line's end the turn eases to straight down over
    LINE_EASE_MM. Only ever in; mirrored to the other side. line: (x_mm, z_mm) from john_line_v45l.json."""
    lx, lz = np.asarray(line[0], float), np.asarray(line[1], float); o = np.argsort(lz); lx, lz = lx[o], lz[o]
    lz = lz + GREY_UP_MM   # v45r (John: "this entire section needs to be slightly more up and in"): the turn starts higher
    zg = np.arange(-330.0, 120.0, 1.0); Lx = np.interp(zg, lz, lx)
    sl = (lx[min(6, len(lx) - 1)] - lx[0]) / max(lz[min(6, len(lx) - 1)] - lz[0], 1e-9)   # dx/dz at the line's end
    sd = np.clip(lz[0] - zg, 0, None); E = LINE_EASE_MM
    Lx = np.where(zg < lz[0], lx[0] - sl * np.where(sd < E, sd - sd * sd / (2 * E), E / 2), Lx)
    Lref = float(np.interp(LINE_REF_Z_MM + GREY_UP_MM, lz, lx)); F = LINE_FLOOR_MM
    r = np.clip((Lx - F) / (Lref - F), 0.02, 1.0); r[zg >= LINE_REF_Z_MM] = 1.0
    Dl = np.where(zg < LINE_REF_Z_MM + GREY_UP_MM, np.maximum(Lref - Lx, 0.0), 0.0)
    # v45r: and in by GREY_IN_MM more, in proportion to the line's own travel (none where the line is still plumb)
    Dl = Dl + GREY_IN_MM * Dl / max(Dl.max(), 1e-9)   # the line's inward travel below the reference
    if LINE_MODE == 'shift':
        # v45n (John: "revert changes to the gray keep that trapezoidal shape but let it curve inwards"): v45m's scaled
        # copies drew the band to a V at the middle. Instead the whole band moves in by one shift per height, so its
        # width and outline (the trapezoid) are kept: the shift is what the band's median strand needs, on top of its
        # own inward travel, to take the line's path
        trv = {-1.0: [], 1.0: []}
        for ps in S.values():
            for P in ps[1:]:
                Pm = P * MMS; jr = np.where(Pm[:, 2] < LINE_REF_Z_MM)[0]
                if len(jr) < 4 or Pm[jr[0], 1] > CHEST_UNDER_FRONT_Y_MM - 15.0 or not (F + 5.0 < abs(Pm[jr[0], 0]) <= LINE_BAND_MM):
                    continue
                o_ = np.argsort(Pm[:, 2]); ax_ = np.interp(zg, Pm[o_, 2], np.abs(Pm[o_, 0]), left=np.nan, right=np.nan)
                trv[np.sign(Pm[jr[0], 0]) or 1.0].append(abs(Pm[jr[0], 0]) - ax_)
        ADD = {}
        for sxx, tl in trv.items():
            T = np.nanmedian(np.array(tl), 0) if tl else np.zeros_like(zg)
            ok_ = np.isfinite(T); T = np.interp(zg, zg[ok_], T[ok_]) if ok_.any() else np.zeros_like(zg)
            T = np.where(zg < LINE_REF_Z_MM, T, 0.0)
            ad = np.maximum(Dl - T, 0.0); ad = np.maximum.accumulate(ad[::-1])[::-1]   # once in, stays in down the strand
            ker_ = np.exp(-0.5 * (np.arange(-60, 61) / 20.0) ** 2); ker_ /= ker_.sum()
            ADD[sxx] = np.convolve(np.pad(ad, 60, mode='edge'), ker_, mode='valid')
    out = {}; moved = []
    for i, ps in S.items():
        res = [ps[0]]
        for k, P in enumerate(ps[1:], 1):
            Pm = P * MMS
            jr = np.where(Pm[:, 2] < LINE_REF_Z_MM)[0]
            if len(jr) < 4:
                res.append(P); continue
            sx = np.sign(Pm[jr[0], 0]) or 1.0; a = abs(Pm[jr[0], 0]); yr = Pm[jr[0], 1]
            # the band the line stands for: full up to LINE_BAND_MM out, fading beyond (sigma 15 mm); only the hair in
            # front of the shoulder's middle (y < CHEST_UNDER_FRONT_Y_MM, eased over 30 mm), as in chest_follow
            w = (1.0 if a <= LINE_BAND_MM else np.exp(-0.5 * ((a - LINE_BAND_MM) / 15.0) ** 2)) * np.clip((CHEST_UNDER_FRONT_Y_MM - yr) / 30.0, 0, 1)
            if w < 0.02 or a < F + 5.0:
                res.append(P); continue
            if LINE_MODE == 'shift':
                dx = w * np.interp(Pm[:, 2], zg, ADD[sx]); dx[:jr[0]] = 0.0
                # never in past the floor: a soft limit (c tanh(dx / c), c = |x| - floor) touches only the band's inner edge
                cap = np.maximum(np.abs(Pm[:, 0]) - F, 1.0); dx = cap * np.tanh(dx / cap)
            else:
                tgt = F + (a - F) * np.interp(Pm[:, 2], zg, r)
            # a soft max (softplus, 8 mm wide), not a hard one: the hard max cornered each strand where the target
            # crossed its own path (grey bends under 12 mm went 33 -> 85 at z -120..-80 in round 1)
                dx = w * 8.0 * np.logaddexp(0.0, (np.abs(Pm[:, 0]) - tgt) / 8.0); dx -= dx[jr[0]]; dx[:jr[0]] = 0.0; dx = np.maximum(dx, 0.0)
                dx = np.maximum.accumulate(dx)
            seg = np.linalg.norm(np.diff(Pm, axis=0), axis=1).mean() + 1e-9
            sg = 20.0 / seg; kx = np.arange(-int(3 * sg), int(3 * sg) + 1); ker = np.exp(-0.5 * (kx / sg) ** 2); ker /= ker.sum()
            dx = np.convolve(np.pad(dx, len(kx) // 2, mode='edge'), ker, mode='valid')
            Xn = P.copy(); Xn[:, 0] -= sx * dx * MM
            # off the chest and collarbone with the push spread along the strand, as curl_set does (Gaussian,
            # CURL_PUSH_SIGMA_MM, edge-padded, CURL_RELAX rounds), the part above the reference height held: a pointwise
            # push creased the grey over the collarbone (bend radius under 12 mm at z -120..-80)
            k0 = int(jr[0]); sgp = CURL_PUSH_SIGMA_MM / seg; kp = np.arange(-int(3 * sgp), int(3 * sgp) + 1)
            kep = np.exp(-0.5 * (kp / sgp) ** 2); kep /= kep.max()
            for _ in range(CURL_RELAX):
                d_, g_ = HR._sample(sdf, Xn[k0:]); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
                # v45p (John: "very slightly more hold"): the grey stands GREY_HOLD_MM further off the chest than the
                # clearance, eased in over the set length (HANG set_mm, 45 mm) below the reference height, as a lock
                # held by its set rests on a thin cushion instead of lying flat on the skin
                hz = np.clip(np.r_[0, np.cumsum(np.linalg.norm(np.diff(Xn[k0:], axis=0), axis=1))] * MMS / HANG['set_mm'], 0, 1)
                pu = g_ * np.maximum((HANG['clear_mm'] + GREY_HOLD_MM * hz) * MM - d_, 0.0)[:, None]
                if not pu.any():
                    break
                pp = np.pad(pu, ((len(kp) // 2, len(kp) // 2), (0, 0)), mode='edge')
                sp = np.array([np.convolve(pp[:, c], kep, mode='valid') for c in range(3)]).T
                nh = max(int(sgp), 1); sp[:nh] *= np.linspace(0, 1, len(sp[:nh]))[:, None]
                Xn[k0:] = Xn[k0:] + 0.5 * sp / max(1.0, float(np.linalg.norm(sp, axis=1).max() / (np.linalg.norm(pu, axis=1).max() + 1e-12)))
            d_, g_ = HR._sample(sdf, Xn); g_ = g_ / (np.linalg.norm(g_, axis=1, keepdims=True) + 1e-12)
            Xn = Xn + g_ * np.maximum(HANG['clear_mm'] * MM - d_, 0.0)[:, None]
            res.append(Xn); moved.append(dx.max())
        out[i] = res
    return out, dict(strands=len(moved), shift_mm=[round(float(v), 1) for v in np.percentile(moved, [10, 50, 90, 100])] if moved else [],
                     ratio={str(z): round(float(np.interp(z, zg, r)), 2) for z in (-40, -80, -120, -160, -200)})


_JOB = None
def _run_job(i):
    return _JOB(i)


def lift(S, k_leave, r0, L, dist_at, tr, part_end_y, sec):
    """v25: the second stage of a guide: its height over the walk (stack, base control, brush arc) and its under
    layers. Split from the walk so a change here does not redo the comb (John: "did you cache properly")."""
    # height over the scalp while on the head (lift_field's v06 target), then held as the hair falls
    s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]
    d0 = dist_at(S[:1])[0]
    T = np.interp(S[:, 2] * MMS, PHOTO_Z_MM, PHOTO_T_MM) * MM      # v08f: the photo's own thickness, not halved
    if sec == SEC_BANG and BANG_OWN_LIFT:
        # v39 (John: "the bend is the problem ... the forward curve is the problem"; repeat rule, section cuts in
        # diag-v38-forward-curve.png): the bangs rose 30 mm (p90 41) off the scalp in a 16-18 mm hook 10-30 mm from the
        # root, the top's thickness (curtain.jpg's 28-34 mm) rounded over the 19 mm brush. A combed bang is its own
        # hair's thickness, BANG_THICK_MM 6.6 (DERIVED, see v34), so it lies along the scalp's own curve to the hairline
        T0 = T
        T = np.full(len(S), BANG_THICK_MM * MM)
        if BANG_LIFT_BY_DEPTH:
            # v41 (John: "how do the bangs more curves now its so linear now"): with every bang at 6.6 mm the front view
            # lost its arch (heading range 146 -> 31 deg, bow 0.17 -> 0.08). The arch was the lift of the hair rooted
            # back in the triangle rising over the hair in front of it; the side-view hook was the lift of the FRONT
            # roots, whose scalp faces forward. A stack does both: hair rooted further back lies higher (Lee & Ko 2001,
            # Yuksel 2009, as v09), so the lift grows from the bang's own thickness at the hairline row to the top's
            # thickness at the triangle's apex (the section is "lifted at the roots", TYME), still over the worn radius
            back = float(np.clip((r0[1] * MMS - TRI_CORNER_Y_MM) / (TRI_APEX_Y_MM - TRI_CORNER_Y_MM), 0, 1))
            T = T + (T0 - T) * back
    # v09 (John chose "Rebuild as stacked layers"): the hair is a stack, not one shell. At a point a distance D = d0 + s
    # from the part (along the comb), the hairs passing it are rooted 0..D from the part; the one from the part lies on
    # top (at the photo's outline T), the one rooted here lies on the scalp, and those between are layered in order of
    # root (hair rooted higher lies over hair rooted lower: grooms are built in layers from the nape up, every curve at
    # a different distance from the scalp, Mike Cauchi 2016; layer order as Lee & Ko 2001, Yuksel 2009). So each hair's
    # height is T * s / (d0 + s): it starts at its own root, rises over the roots below it and nears the outline only as
    # the hair under it thickens. Replaces T - BUDGET * d0, which put every hair at the outline with air under it.
    if STACK_RAMP:
        ht = np.maximum(T * s_ / np.maximum(d0 + s_, 1e-9), 0.0)
    else:    # v10: the guides are each lock's outer layer, on the outline; build.py's depth_fill fills under them
        ht = np.maximum(T - LF.BUDGET_MM_PER_MM * d0, 1.0 * MM)
        # v18 (John chose "Lay band hair low (stacked)"): the crown band where the comb turns from forward to back
        # (y -28..10 mm, 66 of 453 top-scalp points with no hair within 8 mm in v14-v17) was a hollow: every root rose
        # to the outline 26-33 mm up and nothing lay under it. There the hair is stacked as v09 (hair rooted lower lies
        # lower: Lee & Ko 2001, Yuksel 2009), height T s / (d0 + s), blended in over CROWN_EDGE_MM. Bounds MEASURED
        # from the bald band; the blend width EXPERIMENTAL.
        yb = r0[1] * MMS
        wb = np.clip(min(yb - CROWN_BAND_MM[0], CROWN_BAND_MM[1] - yb) / CROWN_EDGE_MM + 0.5, 0, 1)
        wb = wb * wb * (3 - 2 * wb) * float(r0[2] * MMS > tr * MMS)
        if wb > 0 and CROWN_STACK:
            hs = np.maximum(T * s_ / np.maximum(d0 + s_, 1e-9), 1.0 * MM)
            ht = (1 - wb) * ht + wb * hs
    nz = (S - GD.HC)[:, 2] / np.linalg.norm(S - GD.HC, axis=1)
    k_off = min(k_leave, len(S) - 1) if k_leave is not None else len(S) - 1      # v15: where the walk left the head
    ht[k_off:] = ht[k_off]
    u = np.clip(d0 / (LF.PART_ZONE_MM * MM), 0, 1); u = u * u * (3 - 2 * u)
    if r0[1] > part_end_y:          # behind the part's end: not a part root, so no part-zone cap
        u = 1.0
    N = (S - GD.HC) / np.linalg.norm(S - GD.HC, axis=1)[:, None]
    # below the leave point the offset is horizontal (out from the body's axis), so the fall stays vertical
    Nh = N.copy(); Nh[:, 2] = 0; Nh /= np.linalg.norm(Nh, axis=1)[:, None] + 1e-12
    # blended over BLEND_MM either side of the leave point: a hard switch from the scalp normal to the horizontal
    # moved the curve by h*|N - Nh| in one step (a 150-170 degree reversal on every guide)
    # v15: past the leave point the offset is the leave point's own normal, held: the fall is the traced descent moved
    # out by the lock's height, so its shape (and its tangent at the join) is the field's. The old turn of the offset
    # from the scalp normal to the horizontal over BLEND_MM bent every guide at the leave point.
    off = N.copy(); off[k_off:] = N[k_off]
    if sec == SEC_BANG and BANG_RISE_UP:
        # v42 (John chose "Rise up and out, not forward"): v38's lift (the top's thickness over the 19 mm brush) gave the
        # front view its arch (heading range 146 deg) but, at the front rows where the scalp faces forward, it rose
        # along that forward normal into the side-view hook (30 mm, p90 41, off the forehead). The rise keeps its
        # height and its brush arc but drops the normal's forward part: up and out from the part only
        off = off.copy(); off[:, 1] = np.maximum(off[:, 1], 0.0)
        off /= np.linalg.norm(off, axis=1)[:, None] + 1e-12
    # v08g (John: "Root curves looks wrong"): the root is the styled shape, not a steering trace. Base control sets the
    # angle the root is dried at (on-base 135 deg, half-off-base 90, off-base 45: Milady / Pivot Point roller and
    # blow-dry placement), and the hair then rounds over the brush (radius BRUSH_R_MM, a 1.5 in round brush) onto the
    # lift: a straight rise at the base angle, one circular arc, then the lift. Convex all the way, no S.
    # On-base with this brush rises R (1 - cos 135) = 32.5 mm, the photo's 28-34 mm lift. Where the arc alone would
    # overshoot the lift the base angle is lowered to arccos(1 - H / R).
    reg = base_angle(r0, tr, u, sec)
    Rb = LF.BRUSH_R_MM * MM
    if sec == SEC_BANG and BANG_OWN_LIFT:
        # v39 round 2: with the bang's own 6.6 mm the hook stayed (tightest radius 15-19 mm, 16 mm from the root): it is
        # this arc, the 19 mm brush. Worn, a set keeps 26 % of its curl (Diaz and Wong 1983, as v35), so the root rounds
        # over the bang brush's worn radius, 62 mm: the rise angle falls to arccos(1 - 6.6 / 62) = 27 deg
        Rb = BANG_WORN_R_MM * MM
    # v09b: one profile for every hair, the stack capped by its root's brush arc: min(T s / (d0 + s), arc(s)). The
    # arc (base angle, then radius BRUSH_R_MM to the outline) only binds near the part, where the stack would jump to
    # the outline at once. v09's two branches left a gap in the stack between the hairs within ~10 mm of the part
    # (all at the outline) and the next.
    H = float(T[0]); a = np.radians(min(reg, 89.0))
    if Rb * (1 - np.cos(a)) > H:
        a = np.arccos(np.clip(1 - H / Rb, -1, 1))
    rise = max(0.0, (H - Rb * (1 - np.cos(a))) / max(np.sin(a), 1e-6))
    t1 = np.arange(0, rise, STEP_MM * MM); ph = np.arange(a, 0, -STEP_MM * MM / Rb)
    X = np.r_[t1 * np.cos(a), rise * np.cos(a) + Rb * (np.sin(a) - np.sin(ph))]
    Y = np.r_[t1 * np.sin(a), rise * np.sin(a) + Rb * (np.cos(ph) - np.cos(a))]
    arc = np.interp(s_, X, Y, right=np.inf) if len(X) > 1 else np.full(len(s_), np.inf)
    hh = np.minimum(ht, arc)
    # v24 (John chose "Both: lengths and under layer"; read the updo): the updo's volume is a separate under layer under
    # the combed cap and guides spread through the volume ("full of hair, not a skin of locks", blender/hair/updo). So
    # each guide is drawn at UNDER_F of its height too: the same comb, lower in the stack, its own guide group in build.py.
    out = []
    # v26: an under layer is not a sheet. v24's fixed 0.67 and 0.33 made three shells 6 and 11 mm apart at the cheek with
    # nothing between (diag-v25-clump-sources.png); the updo's under layer is its own guides through the whole depth
    # (4-5 times its cap's count at a cut). Each under guide takes its own depth within UNDER_SPREAD of its layer's
    # centre, drawn from its root (so it is the same on every run); the strata overlap, so no depth is empty.
    import hashlib
    ur = np.random.default_rng(int.from_bytes(hashlib.md5(np.round(np.asarray(r0) * 1e6).astype(np.int64).tobytes()).digest()[:4], 'little'))
    for k, f in enumerate(UNDER_F):
        if k > 0:
            f = float(np.clip(f + UNDER_SPREAD * (2 * ur.random() - 1), 0.05, 1.0))
        P = S + off * (f * hh)[:, None]
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        out.append(round_turns(P[l <= L + 1e-9]))
    return out


PART_DEG = 72.0
CROWN_BAND_MM = (-28.0, 10.0)   # v18: the measured bald band (root y, mm)
CROWN_EDGE_MM = 10.0
# v20 (John: "Diagnose this ridge and fix", the crown circled in the side view): v18's stack laid the band's hair low
# and the hair either side of the apex runs away from it (forward ahead, back behind), so nothing tall crossed y -20:
# the guides' top there fell to 218-227 mm at |x| 20-40 (250-258 at y -40 and 0), a trough across the top, 10-17 mm
# deep in the render's side outline. The band's hollow in v16 was a guides-only reading: build.py's depth_fill
# (Yuksel 2009, filling each lock from the outline to the scalp) fills under the outline hair at render. So the band
# keeps the outline height (stack off); v18's root respacing, the real hole, stays.
CROWN_STACK = False
STACK_RAMP = False      # v09 ramp (tried: layered, but the back came out 11-17 mm thick); off in v10


# v21 (John chose "Triangle bang section"; "it's where you divide the bangs and from the back"). The forward arch went to
# every root ahead of y -20 across the whole head: a band, so the flow flipped forward-to-back within 5 mm along an
# ear-to-ear line and the top thinned to 15-25 mm there (27-37 either side): the ridge (ridge-cuts-v20.png). A curtain
# bang is sectioned as a triangle: its point "where your head begins to slope forward to your forehead", its base no
# wider than the brows, to the outer corners of the eyes (Curl Centric, "How to cut curtain bangs"). MEASURED on the
# creator head: the midline top is flat to y -40 (225 mm) and drops 32 deg from y -40 to -45, so the apex is y -40;
# the eye meshes' outer edge is |x| 43 mm, where the hairline root is at y -67. Outside the triangle the comb is the
# side and top field (sideways off the part, back over the top): no line across the head. Edge width EXPERIMENTAL.
TRI_APEX_Y_MM, TRI_HALF_W_MM, TRI_CORNER_Y_MM, TRI_EDGE_MM = -40.0, 43.0, -67.0, 8.0


# v33: the forward push's band by root depth. Sam Villa (blow dry in 6 steps): the brush goes in "2 to 3 inches back
# from the hairline" and pushes forward. The front hairline is at y -98 (HEAD_Y_MM[0]), so the push is full to 2 in
# (51 mm: y -47) and fades out by 3 in (76 mm: y -22). DERIVED.
FWD_PUSH = True
FWD_PUSH_Y_MM = (-47.0, -22.0)
FWD_PUSH_START_DEG = 0.0   # v40: sideways, not the bang's FWD_DEG forward


def fwd_push_w(r0, sec):
    if not FWD_PUSH or sec == SEC_BANG:
        return 0.0
    e = float(np.clip((FWD_PUSH_Y_MM[1] - r0[1] * MMS) / (FWD_PUSH_Y_MM[1] - FWD_PUSH_Y_MM[0]), 0, 1))
    return e * e * (3 - 2 * e)


def tri_w(r0):
    """Weight (0..1) of a root's membership in the bang triangle (plan view, soft edge TRI_EDGE_MM)."""
    x, y = abs(r0[0]) * MMS, r0[1] * MMS
    depth = (TRI_APEX_Y_MM - y) / (TRI_APEX_Y_MM - TRI_CORNER_Y_MM)        # 0 at the apex, 1 at the corners' level
    half = TRI_HALF_W_MM * np.clip(depth, 0, 1)
    e = min(half - x, (TRI_APEX_Y_MM - y)) / TRI_EDGE_MM + 0.5
    e = float(np.clip(e, 0, 1)); return e * e * (3 - 2 * e)


# v23 (John chose "Build by these sections"; sections/section_map.py). Base control by section (Milady / Pivot Point
# roller and blow-dry placement: on-base for the most volume on top, half off where the hair should move away, off-base
# where it lies flat): bang half off (ABP bouncy blowout's fringe), top on base (dried roots first for lift: Salon
# Today), crown half off (combed back over the round), face frame half off (dried away from the face), back and nape off
# base (dried down, nozzle to the floor: Salon Today). The crown's half-off and SIDE_BACK_DEG are EXPERIMENTAL.
SEC_BANG, SEC_TOP, SEC_CROWN, SEC_SIDE, SEC_BACK, SEC_NAPE = range(6)
SEC_BASE_DEG = {SEC_BANG: 90.0, SEC_TOP: 135.0, SEC_CROWN: 90.0, SEC_SIDE: 90.0, SEC_BACK: 45.0, SEC_NAPE: 45.0}
SIDE_BACK_DEG = 45.0
UNDER_F = (1.0, 0.67, 0.33)   # v24: the outer guide and two under layers, evenly through the depth (the updo's sunflower
                              # spreads its guides evenly through the section). EXPERIMENTAL count
UNDER_SPREAD = 0.25           # v26: each under guide's own depth, +/- this about its layer's centre. EXPERIMENTAL
Z_FRAME_MM, Z_PERIM_MM, FRAME_DEPTH_MM, LONG_MM = 55.0, -220.0, 10.0, 600.0
# v43: the V face frame (main). Z_FRAME_MM 55 -> 50: layered2.png's shortest face-frame tier ends 0.24 of the
# hairline-to-chin unit above the chin (refmeasure, layered2.measure.json), 50 mm on this head (MEASURED). The photo's
# tiers below it sit at -84, -182 and -262 (perimeter); Z_PERIM_MM stays at the model's -220 (gap: 42 mm shorter).
FRAME_V_CUT = False   # v43 reverted (John: "revert I mean the bangs")
# round 3: the face-frame band itself, FACE_FRAME_MM (v23): every front root lies within 34 mm of the front hairline
# (p50 11.8, MEASURED), so round 2's 50 mm (two inch-wide sections) cut all 356 above z -182. Over the 20 mm band the
# line reaches the perimeter at the band's back edge, where the sections behind keep their length (EXPERIMENTAL, as
# FACE_FRAME_MM)
FRAME_V_DEPTH_MM = 20.0
Z_FRAME_MM = 55.0   # v43 reverted; layered2 measures 50
# v43 FINISH, the asymmetry (John chose it in the finish, centre part kept). Point cutting takes small notches out of
# the ends; notching goes "1/2 inch to 1 inch from the tips" and point cutting is shallower (open-exam-prep, cosmetology
# 5.3), so each face-frame lock loses 0..FRAME_POINT_MM, its own share drawn from its root: 13 mm, notching's shallow
# end (DERIVED as an upper bound). layered2's tiers differ side to side by 5-9 mm (MEASURED), inside that range. Each
# lock's end then takes the bangs' blow-dried flick out and back (BANG_FLAIR_MM at the worn radius), its angle scaled
# by its own 0.5..1.5 (EXPERIMENTAL spread), and is not solved (styled, under 45 mm: CLAUDE.md, hair grooms).
FRAME_FINISH = False   # v43 reverted
# v44 (John: "make the layer right below the bangs longer and curve inwards like the picture", the light blue locks
# of front34L). These are the face frame's shortest row (dh < FRAME_DEPTH_MM, cut at Z_FRAME_MM 55), hanging straight
# at |x| 83-106 (MEASURED, v42). On layered2 (refmeasure, unit hairline-chin = 176 mm) the layer under the bangs runs
# from the bang ends down the face's side and wraps in along the jaw: its inner edge at |x| 59 at z 50 and |x| 42 at
# the neck, ending 20 mm below the chin, z -12 (MEASURED). So from the bangs' cut height (z 120, the nose bridge,
# BANG_CUT_Z_MM) the lock is redrawn: heading down and in at UNDER_IN_DEG, 15 deg (atan(17/62), MEASURED), combed to
# lie on the face at its thickness share (the bangs' comb, BANG_COMB_GAIN), turning at most at the worn radius, down to
# UNDER_TIP_MM. Styled, so not solved (CLAUDE.md). The jaw itself curves it in: the comb follows the skin.
UNDER_BANG = True
# round 3 (John: "bad curves starts too early it needs to fanout and curve inwards at the shoulders"): the jaw wrap
# was the wrong tier. Re-measured on layered2 (refmeasure turn2/tier2): this layer leaves the curtain's mass and turns
# in at z -39 (right) and -74 (left), leaning in 29 and 35 deg, its tips at z -88 and -106 (MEASURED). So the hung lock
# is kept as it falls and fans out with the curtain (the fall field, fall_dir) and is lengthened along it to
# UNDER_TURN_MM, the photo's mean turn height, where it turns in at the worn radius to UNDER_IN_DEG, combed onto the
# chest, to UNDER_TIP_MM. The left/right difference is the photo's asymmetry; the means are used here.
UNDER_TURN_MM, UNDER_TIP_MM, UNDER_IN_DEG = -56.0, -97.0, 32.0
# round 4 (John drew the locks on layered2, "build those inner layer curving locks now", "the hair right below the
# bangs"): his traces, digitised off diag-v44b's mm axis (1.4 px/mm; (z, |x|) in mm, MEASURED from his drawing). Each
# lock leaves the face's side under the bang ends, fans out to its widest at the chin and curves back in at the
# shoulders. The image's left is the model's -x. On the right he drew two: the S (outer) and an inner lock that hugs
# the face down to the neck. The two sides differ as he drew them: that is the asymmetry.
UNDER_TRACE = True
UNDER_TRACE_L = [(79, 57), (64, 64), (50, 73), (36, 86), (21, 94), (7, 100), (-7, 103), (-21, 96), (-36, 87), (-57, 77), (-75, 63), (-86, 49), (-93, 36)]
UNDER_TRACE_RO = [(104, 51), (86, 59), (64, 66), (50, 76), (36, 91), (21, 107), (7, 116), (-7, 118), (-21, 114), (-36, 102), (-50, 86), (-64, 73)]
UNDER_TRACE_RI = [(104, 51), (86, 59), (64, 66), (50, 61), (29, 61), (14, 57), (0, 50), (-16, 43)]
UNDER_LEAD_MM = 100.0    # the redraw starts this far above the trace's top so the lock can come in to it (EXPERIMENTAL;
                         # round 4: 60 swung the locks in by 38 mm and out again above the trace, an S at the temple)
# round 4: widths in the face's unit. The traces' heights are in the hairline-chin unit, but layered2's mannequin face is
# narrower: 56 mm half-width at the cheek against this head's 63 (MEASURED), so the trace's top (|x| 57) lay on the
# cheek and the skin push bent the locks there. |x| is scaled by the face widths' ratio.
UNDER_X_SCALE = 63.0 / 56.0
UNDER_LOOK_MM = 15.0     # pursuit lookahead along the trace (EXPERIMENTAL)
UNDER_RELAX = 200       # smoothing passes on the redrawn part (0.5 mm nodes: about 10 mm of reach; EXPERIMENTAL)
UNDER_FAN_MM = 6.0       # each lock's own offset across the layer, +/- (EXPERIMENTAL), seeded by its root
# v45 (John: "Use a proper curling tool to make the curves more natural"; "My lines are for reference they are not the
# only ones"). v44c laid the locks on his three lines with a spline: every lock the same flat S in the front plane. A
# curl is made with an iron, one section at a time, and the S is what a worn curl looks like from the front:
#  - THE IRON: a 1 to 1.25 in barrel (Sam Villa, "How to curl your hair, 6 different ways": the flat wrap on a 1 in iron;
#    tymestyle.com: 1.25 in for face-framing and bangs), seeded per lock (each section is curled on its own).
#  - THE WRAP: flat wrap, sections 1.5-2 in, wound AWAY from the face, the last 2 in of the ends left out of the iron
#    (Sam Villa, flat wrap). Wound away from the face, the curl's front swings outward: toward the face at the top,
#    in front on the way out, widest out, behind on the way back in.
#  - THE SET: the curvature kept after release is the bangs' BANG_SET_RETENTION (0.26 after an hour, the bangs' worn
#    radius rule): worn radius of curvature 49-62 mm for the 1-1.25 in barrel (DERIVED).
#  - THE HANG: a hanging curl is stretched by its weight to the steepest helix of that curvature, radius a = pitch / 2 pi
#    = R_worn / 2 (a helix's curvature is a / (a^2 + c^2), largest drop per turn at a = c). Checked against John's
#    lines: his left S has a front amplitude of about 28 mm over a 172 mm wave (MEASURED off UNDER_TRACE_L, x 63/56),
#    a = 28, c = 27: the 45 deg helix, radius of curvature 55 mm. So the wave is 154-195 mm, the swing +/- 24-31 mm.
#    A rod solve with that set (tools/solvers/hair/tail_lock_rods.py, Kirchhoff, Lb 45 mm) let the curl fall straight
#    (front swing under 2 mm, round 0): styled hair is not solved (CLAUDE.md, hair grooms).
#  - THE AXIS: the curl hangs about the lock's own hung path; its depth is CURL_DEPTH of its width (the creator's
#    wavy mass, 0.034 HH out to 0.040 sideways).
#  - Seeded per lock: barrel, clamp height, tip height (point cutting). John's lines are the check, not the target.
UNDER_CURL = True
CURL_BARREL_IN = (1.25, 1.5)   # round 2: 1.5 in is the barrel for loose waves on long hair (paulmitchell.com, Curling irons 101)
# v45b (John: "Curve has to align with bangs"): v45 started each curl at z 120 swinging IN toward the face, while the bangs
# end at z 81-109, |x| 67-105, heading OUT 18 deg (MEASURED, v45 guides): the layer turned against them. Now each lock
# takes a bang end (CURL_BANG_Q: the outer half of that side's bang ends by |x|, seeded), joins that bang's path over
# CURL_LEAD_MM above its end, held CURL_BEHIND_MM behind it (under the bang: the bang's thickness, BANG_THICK_MM), and
# below the end curls on from the bang's place and slope.
CURL_BANG_Q = (0.0, 0.5)     # EXPERIMENTAL: round 2, the outer half put the widest point 133-144 out (lines 116-133)
CURL_LEAD_MM = 90.0          # EXPERIMENTAL (round 2: 60 bent the join onto the bang at 13 mm radius)
CURL_BEHIND_MM = BANG_THICK_MM
CURL_END_DEG = (320.0, 350.0)     # round 2: the tip still turning in (EXPERIMENTAL); lands z -45..-75 (John's lines end -64 / -93)
CURL_DEPTH = 0.034 / 0.040        # the creator's wavy mass, out over sideways (SOURCED, creator)
CURL_STEP_MM, CURL_RELAX = 0.5, 60
CURL_PUSH_SIGMA_MM = 12.0   # spread of a skin push along the lock (EXPERIMENTAL)
CURL_CHEST_IN_MM = 24.0   # v45d: John's left line, bottom inner point inside the top one (MEASURED)
# v45e (John: "Subtle adjustments to the chest for a more inward bend that follows the curves of the locks"; "I mean
# the curve of the lock we just built"; "We want continuity of that inward bend"): the front hair on the chest takes
# CHEST_FOLLOW of the curled layer's inward travel from its widest point (measured on the curls, by height, held below
# their tips), weighted by how near it passes the curls (Gaussian, CHEST_FOLLOW_SIGMA_MM). Both EXPERIMENTAL ("subtle").
CHEST_FOLLOW, CHEST_FOLLOW_SIGMA_MM = 0.5, 25.0
# v45g (John: "is mainly the flat lines on the gray"; "Grey should follow the blue locks same curves but extended"):
# the under layers take the curls' own turn in full (2 x the outer layer's half share), and the turn runs on below the
# curls' tips over CHEST_EXTEND_MM. EXPERIMENTAL.
CHEST_FOLLOW_LAYER = (1.0, 2.0, 2.0)
CHEST_EXTEND_MM = 80.0
CHEST_FRONT_Y_MM = -30.0   # in front of the shoulder's middle (EXPERIMENTAL)
# v45k (John: "Let more grey fall inwards"): the under layers' share reaches further: nearness sigma 25 -> 40 mm and
# the front gate -30 -> -5 (the shoulder's top), for layers 1-2 only; the outer layer keeps v45g's gate. EXPERIMENTAL.
CHEST_UNDER_SIGMA_MM, CHEST_UNDER_FRONT_Y_MM = 40.0, -5.0
# v45h (John: "Cut grey ends for that layer effect should be shorter than blue"): on the front guides (outer tip in front
# of y LAYER_CUT_FRONT_Y_MM) each under layer ends LAYER_CUT_STEP_MM above the one over it, less a seeded point cut
# (0..FRAME_POINT_MM). The step is half layered2's tier spacing (-182 to -262: 80 mm, MEASURED), so the two under
# layers fill one tier. John's direct instruction; note that a long layered cut usually has its shorter layers on top
# and the under hair at the perimeter (Sam Villa, long layering), the other way round.
LAYER_CUT = True
LAYER_CUT_STEP_MM = 40.0
LAYER_CUT_FRONT_Y_MM = -5.0   # v45k: was -30 (more of the grey cut and turned in)
LAYER_END_TURN = True   # v45i: the cut grey ends turn in like the blue curls' tips
LAYER_INSIDE_MM = BANG_THICK_MM   # v45j: each under layer this much further inside the outer one
LAYER_INSET_X = False   # v45l: off; the grey goes under the blue instead (LAYER_UNDER_DEPTH)
LAYER_UNDER_DEPTH, LAYER_UNDER_NEAR_MM = True, 12.0
GREY_UP_MM, GREY_IN_MM = 0.0, 0.0   # v45r: tried on the grey by mistake (John meant the coloured front lock); off
FWD_OVER = True   # v46b: hair rooted behind the face frame worn forward over the shoulder
FWD_OVER_Y_MM = (-25.0, 10.0)   # roots from behind the face frame to the ear (MEASURED: 67 of 126 fell side or back)
FWD_OVER_Z_MM = (70.0, -40.0)   # v46e (John: "its the green", sideL: draped diagonally over the shoulder top): forward from the ear lobe (z 70) to above the shoulder top (z -63 at |x| 60, -85..-101 at 80-120, MEASURED); was 20..-60
FWD_OVER_PICK, FWD_OVER_BEHIND_MM = 6, BANG_THICK_MM
SPLICE_SMOOTH_MM = 15.0   # v46f: about a brush radius (BANG_BRUSH_R_MM 16): no bend tighter is kept at a splice
COMB_FRONT, COMB_Z_MM, COMB_SIGMA_MM = True, 0.0, 25.0   # v46f: comb-through below the jaw (sigma EXPERIMENTAL: the wiggles' half-wavelength, 40 mm)
FRONT_CUT = True   # v46: one layered-cut line for the front
FRONT_CUT_Y_MM, FRONT_CUT_Z_MM = (-75.0, 10.0), (40.0, -251.0)   # root depth: front hairline .. by the ear; curtain.jpg flick .. hem (MEASURED)
GROW_TRIM_MM, GROW_EASE_MM = 40.0, 20.0   # v46d: a template's flick left out (FRAME/BANG flick 25 mm + margin); the join eased over about a brush radius
FRONT_CUT_GROW = True   # v46c: hair shorter than its line is grown to it first (a cut starts from uncut hair)
FRONT_CUT_UNDER_MM = 12.0   # each under layer this much longer (EXPERIMENTAL, inside the 10-15 shown)
# v46i (John: "work on the trapezoidal cuts", "read how you get crescents"). curtain.jpg's chest ends (0.55 mm/px, chin
# z 7.8): the outer edge |x| 145 at z -150 to 55 at the hem -252, concave (MEASURED, rows every 15 mm); our panel is
# 127 wide at -150 where the photo is 145, so the line's x is scaled 0.876 (volume and length kept, John). Hair whose
# root line is below CHEST_FROM_Z_MM is cut on this line where it lands. The crescent: a concave short-to-long line
# (hairfinder "Basic Concave Layer") and the ends rolled in on a round brush (Estetica, butterfly layers); measured on
# curtain.jpg by structure tensor 10-25 mm above the line: ends turned in 21 deg at z -150..-180, 34 at -195..-210, 62
# at -225..-240, about 5 deg 40 mm up (so the turn grows as t^2 over 40 mm).
CHEST_LINE = True
CHEST_LINE_MM = [(145, -150), (142, -165), (140, -180), (130, -195), (121, -210), (104, -225), (91, -240), (55, -252), (25, -242), (0, -235), (400, -150)]   # inside the hem point the photo's inner edge stands at |x| 25 to z -240 (MEASURED), so the line rises there
CHEST_LINE_SCALE = 127.0 / 145.0
CHEST_FROM_Z_MM = -100.0   # the root lines that reach the chest (tier1 -109 and below); above stays the face frame's
CRESCENT = True
CRESCENT_MM = 40.0
CRESCENT_Z_MM, CRESCENT_DEG = (-165.0, -202.0, -232.0), (21.0, 34.0, 62.0)
NUDGE_X_MM, NUDGE_IN_MM, NUDGE_UP_MM = (80.0, 128.0), 10.0, 0.0   # v46: the 12 mm cut is now the cut line's job;   # v45s (20, 25) reverted to v45r at John's request. v45r: John's loop; 'slightly' (EXPERIMENTAL, about one and a half bang thicknesses)
GREY_HOLD_MM = 4.0   # v45p: "very slightly more hold": a little over half a hair layer's thickness (BANG_THICK_MM 6.6) off the chest (EXPERIMENTAL)
TIER_FOLLOW = True   # v45q: the marine and green rows repeat the curl locks' sweep
TIER_OUTER = False   # round 3: the outer layer stays (round 2 still narrowed the chest front 106 -> 78); the farther layers follow
TIER_NEAR_MM = 15.0   # round 2: the outer layer follows within about this of the curl locks (EXPERIMENTAL)
TIER_Y_MM = (-55.0, -35.0, -10.0)   # root depth bands: marine, green (guide sheet colours, turbo((y + 100) / 210))
LINE_MODE = 'shift'   # v45n: 'shift' moves the band in whole (keeps its trapezoid); 'scale' is v45m's fan
LINE_FOLLOW = True   # v45m: the grey follows John's drawn line (john_line_v45l.json), mirrored
LINE_REF_Z_MM = -10.0   # where the drawn line leaves the neck's side (|x| 87-89 from z 78 down to here)
LINE_FLOOR_MM = 20.0   # the fan's inner limit off the middle (the blue front locks' tips reach 10)
LINE_BAND_MM = 95.0   # the band of grey the line stands for: |x| at LINE_REF_Z_MM up to here
LINE_EASE_MM = 20.0   # below the line's end the turn eases to straight down over this length (EXPERIMENTAL)   # near: about two hair-layer thicknesses sideways (EXPERIMENTAL)
CURL_INSIDE_MM = BANG_THICK_MM   # v45c: the layer lies under the outer hair by one bang thickness (6.6 mm, DERIVED)
FRAME_POINT_MM = 13.0
FRAME_FLICK_SPREAD = (0.5, 1.5)
FACE_FRAME_MM = 20.0    # v23: a front root within this of the front hairline is face frame (EXPERIMENTAL)


def base_angle(r0, tr, u, sec=None):
    """Base-control angle by region (deg): the top and crown are set on-base (maximum volume, where a roller set
    puts its largest rollers on-base: Milady), the sides half-off-base, the hairline and nape off-base. Hair within the
    part's zone is held half-off so it does not cross the part. Region bounds EXPERIMENTAL."""
    z = r0[2] * MMS; trz = tr * MMS
    if u < 1.0:
        # v08h (John chose it): 72 deg, from curtain.jpg's notch: 9-13 mm high 3 mm from the part, atan(11 / 3). At 90
        # the part roots stood straight up (25 mm at 2 mm out) and cut a 29 mm slot with a lobe either side.
        return PART_DEG
    if sec is not None:
        return SEC_BASE_DEG[int(sec)]
    if tri_w(r0) >= 0.5:
        return 90.0     # v12: ahead of the apex the hair is dried forward over the brush, half off base (ABP bouncy
                        # blowout: the fringe "half off the base"), not over-directed back against its fall
    if z > trz + 25:
        return 135.0
    if z > trz - 40:
        return 90.0
    return 45.0


def round_turns(P):
    """Resample to even 1 mm steps and round every corner to at least the brush radius (lift_field: 19.05 mm),
    by Gaussian passes with the root pinned, until no step turns more than the radius allows."""
    st = STEP_MM * MM
    for _ in range(400):
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        n = max(int(l[-1] / st) + 1, 3); t = np.linspace(0, l[-1], n)
        P = np.stack([np.interp(t, l, P[:, c]) for c in range(3)], 1)
        e = np.diff(P, axis=0); e /= np.linalg.norm(e, axis=1)[:, None] + 1e-12
        turn = np.arccos(np.clip((e[1:] * e[:-1]).sum(1), -1, 1))
        if turn.max() <= st / (MIN_RADIUS_MM * MM):
            break
        Q = P.copy(); Q[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]; Q[-1] = P[-1]
        bad = np.zeros(len(P), bool); bad[1:-1] = turn > st / (MIN_RADIUS_MM * MM)
        bad = np.convolve(bad, np.ones(9), 'same') > 0; bad[0] = False
        P = np.where(bad[:, None], Q, P)
    return P


def respace_roots(R, long, side, V, y0, col, inner=20.0, outer=30.0, iters=40):
    """Even out the long-guide roots behind the part's end within `inner` mm of the midline (Lloyd relaxation),
    holding the roots `inner`..`outer` mm out fixed. Returns new roots (HH) and sides (sign of x)."""
    R = R.copy(); side = side.copy(); x = R[:, 0] * MMS
    reg = long & (R[:, 1] > y0) & (np.abs(x) < outer)
    mov = reg & (np.abs(x) < inner); idx = np.where(reg)[0]; mv = mov[idx]
    zmin = R[reg, 2].min()
    rad = np.linalg.norm(V - GD.HC, axis=1) * MMS        # the mesh carries helper vertices at the head centre
    S = V[(V[:, 1] > y0) & (np.abs(V[:, 0]) * MMS < outer) & (V[:, 2] >= zmin) & (rad > 50)]
    P = R[idx].copy()
    # h83 stacked many part roots on the same points (a duplicate's Voronoi cell is empty, so Lloyd never moves it):
    # start the moving roots from an even farthest-point layout, then hand each guide the nearest new spot
    fixed = P[~mv]; pick = []; dmin = np.full(len(S), np.inf)
    if len(fixed):
        dmin = cKDTree(fixed).query(S)[0]
    for _ in range(mv.sum()):
        j = int(np.argmax(dmin)); pick.append(j); dmin = np.minimum(dmin, np.linalg.norm(S - S[j], axis=1))
    from scipy.optimize import linear_sum_assignment
    old = P[mv]; new = S[pick]
    ri, ci = linear_sum_assignment(np.linalg.norm(old[:, None] - new[None], axis=2))
    tmp = old.copy(); tmp[ri] = new[ci]; P[mv] = tmp
    for _ in range(iters):
        own = cKDTree(P).query(S)[1]
        for k in np.where(mv)[0]:
            c = S[own == k]
            if len(c):
                P[k] = c.mean(0)
    Q = col.surface((P[mv] - GD.HC)); ok = np.isfinite(Q).all(1) & (np.linalg.norm(Q - GD.HC, axis=1) * MMS > 50)
    P[np.where(mv)[0][ok]] = Q[ok]     # the radius map drops out near the pole: keep the vertex centroid there
    R[idx] = P; side[idx[mv]] = np.where(P[mv, 0] >= 0, 1, -1)
    return R, side


CROWN_ROOT_BOX_MM = dict(y=(-45.0, 25.0), x=(15.0, 70.0), ring=10.0)   # v18: the root hole's box, MEASURED (see below)


def respace_box(R, mov_ok, V, col, box, tr, iters=40):
    """v18: even out the roots inside a box on the top of the head (Lloyd relaxation over the scalp vertices), the
    roots within `ring` mm outside the box held fixed. h83 left a hole behind the apex (y -27..13, |x| 21..63 mm: 130 of
    1020 top-scalp points had no root within 9 mm, against 3.6 mm median spacing), under the bald band."""
    R = R.copy(); X = R * MMS; Vm = V * MMS; rg = box['ring']
    def inbox(P, g=0.0):
        return ((P[:, 1] > box['y'][0] - g) & (P[:, 1] < box['y'][1] + g) & (np.abs(P[:, 0]) > box['x'][0] - g)
                & (np.abs(P[:, 0]) < box['x'][1] + g) & (P[:, 2] > tr * MMS))
    mov = mov_ok & inbox(X); fix = inbox(X, rg) & ~mov
    rad = np.linalg.norm(V - GD.HC, axis=1) * MMS
    S = V[inbox(Vm) & (rad > 50)]
    P = np.r_[R[mov], R[fix]]; nm = int(mov.sum())
    for _ in range(iters):
        own = cKDTree(P).query(S)[1]
        for k in range(nm):
            c = S[own == k]
            if len(c):
                P[k] = c.mean(0)
    Q = col.surface(P[:nm] - GD.HC); ok = np.isfinite(Q).all(1)
    P[:nm][ok] = Q[ok]
    R[np.where(mov)[0]] = P[:nm]
    return R, mov


TM = {}


def main():
    import argparse
    ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ('guides', 'headmesh', 'body', 'out')]; ap.add_argument('--cache', required=True)
    a = ap.parse_args(); t0 = time.time()
    parts = SC.cached(a.cache, 'head', ['v1', os.path.getsize(a.headmesh), os.path.getmtime(a.headmesh)], lambda: GD.load_head(a.headmesh))
    V, F = parts[0][0], parts[0][1]; tr = GD.measure_head(parts[0])['trichion']
    B = np.load(a.body); bv = B['body_v'] / GD.M_PER_HH
    col = SC.cached(a.cache, 'collider', [SC.fn_key(GD.head_map), SC.fn_key(GD.body_map), SC.arr_key(parts[0][0], bv)],
                    lambda: GD.Collider(GD.head_map(parts), GD.body_map(bv)))
    Sp, sp_mm = LY.part_row(col, tr, 1)
    crown = np.array([np.interp(LY.crown_s(Sp, sp_mm), sp_mm, Sp[:, c]) for c in range(3)])
    # v08: the part ends where the comb turns past 45 deg backward (side_024b's heading table: y ~ +4 mm, at the top of
    # the head), not at the whorl; behind it the hair is combed back over the midline and no part rules apply
    part_end = np.array([0.0, np.interp(45.0, BACK_DEG, HEAD_Y_MM) / MMS, 0.0])
    src = LF.part_vertices(V, tr, part_end)
    dist = SC.cached(a.cache, 'part_dist', [SC.fn_key(LF.mesh_geodesic), SC.fn_key(LF.part_vertices), SC.arr_key(V, src)],
                     lambda: LF.mesh_geodesic(V, F, src))
    bx = np.abs(bv[:, 0]); xs = np.arange(0, 0.9, 0.01)
    tops = np.array([bv[np.abs(bx - x) < 0.01, 2].max() if (np.abs(bx - x) < 0.01).any() else np.nan for x in xs])
    ok_ = np.isfinite(tops); shoulder_z = lambda x: float(np.interp(abs(x), xs[ok_], tops[ok_]))   # the body's top line
    def face_y(fn):                   # the body's front (min y) / back (max y) within 60 mm under its top line
        v = np.array([fn(bv[(np.abs(bx - x) < 0.01) & (bv[:, 2] > t - 60 / MMS), 1]) if ok else np.nan for x, t, ok in zip(xs, tops, ok_)])
        k = np.isfinite(v); return lambda x: float(np.interp(abs(x), xs[k], v[k]))
    shoulder_front, shoulder_back = face_y(np.min), face_y(np.max)
    body_y = float(np.median(bv[:, 1]))   # the body's mid-plane (front/back split over the shoulder)
    tree = cKDTree(V); dist_at = lambda P: dist[tree.query(P)[1]]
    d = dict(np.load(a.guides)); G = d['guides'] / GD.M_PER_HH; R = d['roots'] / GD.M_PER_HH
    import inspect
    key = [SC.src_key(inspect.getsource(sys.modules[__name__])), SC.src_key(inspect.getsource(LF)), SC.src_key(inspect.getsource(LY)),
           SC.arr_key(np.nan_to_num(G))]   # lift_field's and layers' constants are inputs too

    # v08b (John: "one big gap in the blue"): behind the part's end the h83 part row still packed its roots on the
    # midline (210 roots within 5 mm of it, 28 in the 5 to 10 mm bands beside it): a dense stripe with thin troughs
    # either side. Respace them (Lloyd relaxation over the scalp vertices) between fixed neighbours 20-30 mm out.
    R, d['side'] = respace_roots(R, d['part'] == 1, d['side'], V, part_end[1], col)
    # v18 (John: "what is that bald section at the middle"): the h83 roots also left a hole behind the apex, beside the
    # respaced midline strip; respace the long guides there too, sides kept (sign of x does not change inside the box)
    R, _ = respace_box(R, d['part'] == 1, V, col, CROWN_ROOT_BOX_MM, tr)
    d['roots'] = R * GD.M_PER_HH
    key.append(SC.arr_key(R))
    # v23: each root's section (sections/section_map.py), the face frame widened to the front hairline's band
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sections'))
    import section_map as SM
    Rm = R * MMS
    SEC = SM.sections(Rm, lambda r: tri_w(r / MMS))
    fr = (Rm[:, 1] < SM.EAR_Y_MM) & (SEC != SEC_BANG)
    az = np.degrees(np.arctan2(Rm[:, 0], -Rm[:, 1])); hl = []
    for b in np.unique(np.round(az[fr] / 5)):
        k = np.where(fr & (np.round(az / 5) == b))[0]; hl.append(k[np.argmin(Rm[k, 2])])
    dh, _ = cKDTree(Rm[hl]).query(Rm)
    SEC[fr & (dh < FACE_FRAME_MM)] = SEC_SIDE
    d['section'] = SEC

    # v24: front lengths as a face frame is cut. h83's front lengths ran the wrong way (median tip z -51 for roots at the
    # hairline, +32 at 10-20 mm back, +47 at 20-40 mm back: shoulder-diag-v23.png), so only a thin row of long hair crossed
    # the shoulder (3,080 rendered points at z -50..-75 in front of the body against 6,000 above). The face frame's
    # shortest piece is the small one beside the face, "between the cheekbone and the jawline", and the pieces behind it
    # are over-directed forward to it, so they grow to the full length (Sam Villa, long layering and face framing).
    # Z_FRAME_MM: halfway between the eye meshes' lower edge (z 105) and the chin (z 8), DERIVED. Z_PERIM_MM: the front
    # perimeter, the long front guides' tips (p10 -233) and the render's front points (about -200), MEASURED.
    # FRAME_DEPTH_MM EXPERIMENTAL.
    front_nb = (Rm[:, 1] < SM.EAR_Y_MM) & (SEC != SEC_BANG)
    ztip = np.where(front_nb, Z_FRAME_MM + (Z_PERIM_MM - Z_FRAME_MM) * np.clip(dh / FRAME_DEPTH_MM, 0, 1), np.nan)
    if FRAME_V_CUT:
        # v43 (John chose "V face frame, asymmetry in finish"): the face frame is cut on one straight line from its
        # shortest point to the perimeter (Sam Villa, V-shaped face framing layers: "connect the V's shortest point to
        # the longest point on the perimeter with a straight cut"), worked in mini guides front to back: the face-frame
        # piece "between the cheekbone and jawline", and "the section behind the face frame is cut to about the base of
        # the neck" (Sam Villa, long layering and face framing); the sections behind those keep the perimeter. So the tip
        # height falls linearly with the root's distance behind the front hairline over two narrow sections,
        # FRAME_V_DEPTH_MM. Round 1 ran the line over the root's depth to the ear line (95 mm) and cut 246 of the 356
        # front guides above z -61, so the curtain lost its mass over the chest that layered2 keeps. Round 2 (50 mm)
        # cut them all above z -182.
        ztip = np.where(front_nb, Z_FRAME_MM + (Z_PERIM_MM - Z_FRAME_MM) * np.clip(dh / FRAME_V_DEPTH_MM, 0, 1), np.nan)
        key.append(['v43', FRAME_V_DEPTH_MM])
    key.append(['v24', Z_FRAME_MM, Z_PERIM_MM, FRAME_DEPTH_MM, list(UNDER_F)])

    # v25 (John: "did you cache properly for the future"): three stages, each keyed on its own inputs.
    #   walk   per guide: the comb on the scalp and the fall, keyed on the guide's root, walk length, section and side
    #          and on this file's source without lift() and main(). Kept in one dict on disk; only missing guides walk.
    #   lift   all guides: heights, base control, brush arc, under layers; keyed on the walks and lift()'s source.
    #   cut    the face-frame lengths: a cheap trim of the lifted guides, keyed on its constants.
    srcmod = inspect.getsource(sys.modules[__name__])
    nomain = srcmod.replace(inspect.getsource(main), '')
    # the walk does not read the lift's or the cut's constants: their lines are left out of its key
    walk_src = '\n'.join(l for l in nomain.replace(inspect.getsource(lift), '').split('\n')
                          if not l.startswith(('UNDER_F', 'UNDER_SPREAD', 'Z_FRAME_MM', 'CROWN_', 'STACK_RAMP', 'PART_DEG')))
    wkey = SC.src_key(walk_src) + SC.src_key(inspect.getsource(LF)) + SC.src_key(inspect.getsource(LY))
    todo = [i for i in range(len(G)) if d['part'][i] in (0, 1)]       # v08c: the bang roots get plain hair too
    # v30: the front hairline by longitude (|lon| < 100 deg, ahead of the ear): the lowest root in each 5 deg band,
    # both sides folded, a 3-band running max so one low root does not pull a band down. MEASURED from the roots.
    global HAIRLINE
    lonr = np.degrees(np.arctan2(np.abs(R[:, 0] - GD.HC[0]), -(R[:, 1] - GD.HC[1])))
    edges = np.arange(0, 105, 5.0); hz = []
    for lo_ in edges[:-1]:
        m_ = (lonr >= lo_) & (lonr < lo_ + 5)
        hz.append(R[m_, 2].min() if m_.any() else np.nan)
    hz = np.array(hz); hok = np.isfinite(hz); hz = np.interp(np.arange(len(hz)), np.where(hok)[0], hz[hok])   # (not ok_: the shoulder lambdas close over that name)
    hz = np.array([hz[max(k - 1, 0):k + 2].max() for k in range(len(hz))])
    HAIRLINE = (edges[:-1] + 2.5, hz)
    Ld = {}
    for i in todo:
        g = G[i][~np.isnan(G[i][:, 0])]
        Ld[i] = max(np.linalg.norm(np.diff(g, axis=0), axis=1).sum(), LONG_MM * MM if np.isfinite(ztip[i]) else 0.0)
    gk = {i: SC.arr_key(np.r_[R[i], Ld[i], SEC[i], d['side'][i]]) for i in todo}
    wfile = os.path.join(a.cache, 'walks-%s.pkl' % wkey[:16]); W = {}
    if os.path.exists(wfile):
        import pickle; W = pickle.load(open(wfile, 'rb'))
    miss = [i for i in todo if gk[i] not in W]; t1 = time.time()
    # v26: guides are independent, so the walk and the lift run on every core (fork: the workers share this state)
    import multiprocessing as mp
    global _JOB
    _JOB = lambda i: walk(R[i], Ld[i], col, crown, d['side'][i], dist_at, tr, body_y, part_end[1], shoulder_z, shoulder_front, shoulder_back, SEC[i])
    if miss:
        with mp.get_context('fork').Pool(os.cpu_count()) as pool:
            for i, w in zip(miss, pool.map(_run_job, miss, chunksize=8)):
                W[gk[i]] = w
    if miss:
        import pickle; os.makedirs(a.cache, exist_ok=True)
        pickle.dump(W, open(wfile + '.tmp', 'wb'), protocol=4); os.replace(wfile + '.tmp', wfile)
    TM['walk'] = '%d of %d guides walked in %.0f s' % (len(miss), len(todo), time.time() - t1)
    def lift_all():
        global _JOB
        _JOB = lambda i: lift(*W[gk[i]], R[i], Ld[i], dist_at, tr, part_end[1], SEC[i])
        with mp.get_context('fork').Pool(os.cpu_count()) as pool:
            return dict(zip(todo, pool.map(_run_job, todo, chunksize=8)))
    t1 = time.time()
    # the lift reads module constants (stack, base control, brush): keyed on the whole file but main()
    LIFT = SC.cached(a.cache, 'lift', [SC.src_key(nomain), sorted(gk.values()), SC.arr_key(R)],
                     lambda: lift_all())
    TM['lift'] = '%.0f s' % (time.time() - t1)

    def cut_all():
        out = {}
        for i in todo:
            ps = LIFT[i]
            if np.isfinite(ztip[i]):
                cut = [np.argmax(p[:, 2] * MMS < ztip[i]) if (p[:, 2] * MMS < ztip[i]).any() else len(p) for p in ps]
                ps = [p[:max(c, 3)] for p, c in zip(ps, cut)]
            out[i] = ps
        return out
    S = cut_all()
    if HANG_SIDES:
        # v30 (John chose "Hang with hang_rods"): the forward-set side guides, every depth layer of them in one solve so
        # the layers stack by their own thickness, are hung on the body under gravity with friction; the drawn clothoid
        # is each strand's rest shape and its SET (held to the leave point, fading over HANG_SET_MM after it). Where it
        # grazes the shoulder and how it lies on the chest are the rest state (tools/solvers/README.md, hang rods).
        t1 = time.time()
        # round 2: the bangs too. Left out (round 1) they kept their drawn sideways sweep from the hairline at full
        # length and stood out at ear level as wings (62 outer guides past |x| 150); hung, their weight brings the free
        # length down from the 45 mm set, as a bang falls once the brush lets go
        # v32: sides and bangs are separate stages, each keyed on its own inputs (the strands it hangs, its functions
        # and constants, the solver), so a bang change does not re-hang the 600 side guides
        fw = [i for i in todo if is_fwd(R[i], SEC[i])]
        sdf = SC.cached(a.cache, 'body_sdf', [SC.fn_key(body_sdf), HANG['voxel_mm'], SC.arr_key(parts[0][0], bv)], lambda: body_sdf(col))
        hr_key = SC.src_key(open(HR.__file__).read())
        skey = [SC.arr_key(*[c for i in fw for c in S[i]]), SC.arr_key(*[np.r_[W[gk[i]][0][min(W[gk[i]][1] or 0, len(W[gk[i]][0]) - 1)], W[gk[i]][1] is None] for i in fw]),
                SC.fn_key(hang_sides), SC.fn_key(hang_rows), SC.fn_key(hang_solve), HANG, hr_key]
        bri = np.array([R[i] for i in todo if SEC[i] == SEC_BANG]) * MMS
        fdist = cKDTree(bri).query(np.array([R[i] for i in fw]) * MMS)[0] if len(bri) else np.full(len(fw), np.inf)
        flow = {i: float(np.clip(1 - dd_ / FRAME_FLOW_MM, 0, 1)) for i, dd_ in zip(fw, fdist)}
        skey += [SC.fn_key(brush_bang), sorted(flow.items())]
        HG_ = SC.cached(a.cache, 'hang_sides', skey, lambda: hang_sides({i: S[i] for i in fw}, {i: W[gk[i]] for i in fw}, sdf, flow))
        for i, ps in HG_[0].items():
            S[i] = ps
        TM['hang_sides'] = '%d guides x %d layers in %.0f s: %s' % (len(fw), len(UNDER_F), time.time() - t1, HG_[1])
        if HANG_BANGS:
            t1 = time.time(); bg = [i for i in todo if SEC[i] == SEC_BANG]
            sv = HANG['hairs'] * HR.HAIR_AREA_MM2 * HANG['seg_mm']
            und = np.concatenate([c for i in fw for c in S[i]])
            bkey = [skey, SC.arr_key(*[c for i in bg for c in S[i]]), SC.fn_key(hang_bangs), SC.fn_key(brush_bang), SC.fn_key(bang_cut_point), hr_key, BANG_POINT_MM]
            BG_ = SC.cached(a.cache, 'hang_bangs', bkey, lambda: hang_bangs({i: S[i] for i in bg}, {i: W[gk[i]] for i in bg}, sdf, (und, np.full(len(und), sv))))
            for i, ps in BG_[0].items():
                S[i] = ps
            TM['hang_bangs'] = '%d guides x %d layers in %.0f s: %s' % (len(bg), len(UNDER_F), time.time() - t1, BG_[1])
        if FRAME_FINISH:
            # v43: a cheap stage of its own, keyed on the hung strands, its function and constants
            t1 = time.time(); ff = [i for i in fw if np.isfinite(ztip[i])]
            fkey = [SC.arr_key(*[c for i in ff for c in S[i]]), SC.fn_key(finish_frame), FRAME_POINT_MM, list(FRAME_FLICK_SPREAD), BANG_FLAIR_MM, BANG_WORN_R_MM, BANG_FLAIR_DEG]
            FF_ = SC.cached(a.cache, 'finish_frame', fkey, lambda: finish_frame({i: S[i] for i in ff}, sdf))
            for i, ps in FF_[0].items():
                S[i] = ps
            TM['finish_frame'] = '%.1f s: %s' % (time.time() - t1, FF_[1])
        if UNDER_BANG:
            # v44: its own cheap stage after the hang (the hang keeps its cache), keyed on the hung strands it redraws
            t1 = time.time()
            # round 2: only the locks the hang left shorter than the layer (tip above UNDER_TIP_MM): round 1 took every
            # root within FRAME_DEPTH_MM of the hairline (122) and cut the longer ones in that ramp back to z -12
            ub = [i for i in fw if np.isfinite(ztip[i]) and dh[i] < FRAME_DEPTH_MM and R[i][1] * MMS < -30.0
                  and S[i][0][-1, 2] * MMS > UNDER_TIP_MM]
            ukey = [SC.arr_key(*[c for i in ub for c in S[i]]), SC.fn_key(under_bang), UNDER_TURN_MM, UNDER_TIP_MM, UNDER_IN_DEG, BANG_COMB_GAIN, BANG_WORN_R_MM, BANG_THICK_MM, list(UNDER_F)]
            if UNDER_CURL:
                # v45c: the outer hair's outline (John's "green": the outer layer of every guide that is neither a bang
                # nor in this layer), per side, |x| p99 in 5 mm height bands, smoothed over 25 mm
                skip = set(ub) | set(bg)
                pts = np.concatenate([S[i][0] for i in S if i not in skip]) * MMS
                m_ = np.abs(pts[:, 2] - 150.0) < 5.0          # the head's axis: the middle of the hair's depth at z 150
                cy = float(0.5 * (pts[m_, 1].min() + pts[m_, 1].max()))
                ez = np.arange(-150.0, 200.0, 5.0); ea = np.radians(np.arange(-180.0, 181.0, 10.0))
                ph = np.arctan2(pts[:, 1] - cy, pts[:, 0]); rr = np.hypot(pts[:, 0], pts[:, 1] - cy)
                er = np.zeros((len(ez), len(ea)))
                for j, z_ in enumerate(ez):
                    m_ = np.abs(pts[:, 2] - z_) < 5.0
                    for q_, a_ in enumerate(ea):
                        mm_ = m_ & (np.abs(np.angle(np.exp(1j * (ph - a_)))) < np.radians(10.0))
                        er[j, q_] = np.percentile(rr[mm_], 99) if mm_.sum() > 10 else np.nan
                cov = np.isfinite(er)
                for q_ in range(len(ea)):               # gaps in a column: the nearest height that has hair
                    ok_ = np.isfinite(er[:, q_]); er[:, q_] = np.interp(ez, ez[ok_], er[ok_, q_]) if ok_.any() else 0.0
                env = (ez, ea, er, cy, cov)
                ukey += [SC.arr_key(er), cy, CURL_INSIDE_MM, CURL_CHEST_IN_MM]
                ukey += [SC.fn_key(curl_set), SC.fn_key(_z_first), SC.arr_key(*[c for i in bg for c in S[i]]), CURL_BARREL_IN, CURL_BANG_Q, CURL_LEAD_MM, CURL_BEHIND_MM, CURL_END_DEG, CURL_DEPTH, CURL_STEP_MM, CURL_RELAX, CURL_PUSH_SIGMA_MM, BANG_SET_RETENTION]
                UB_ = SC.cached(a.cache, 'curl_set', ukey, lambda: curl_set({i: S[i] for i in ub}, sdf, {k: [S[i][k] for i in bg] for k in range(len(UNDER_F))}, env))
            elif UNDER_TRACE:
                ukey += [SC.fn_key(under_trace), UNDER_TRACE_L, UNDER_TRACE_RO, UNDER_TRACE_RI, UNDER_LEAD_MM, UNDER_LOOK_MM, UNDER_FAN_MM, UNDER_RELAX, UNDER_X_SCALE]
                UB_ = SC.cached(a.cache, 'under_trace', ukey, lambda: under_trace({i: S[i] for i in ub}, sdf))
            else:
                UB_ = SC.cached(a.cache, 'under_bang', ukey, lambda: under_bang({i: S[i] for i in ub}, sdf))
            for i, ps in UB_[0].items():
                S[i] = ps
            TM['under_bang'] = '%.1f s: %s' % (time.time() - t1, UB_[1])
            if UNDER_CURL and CHEST_FOLLOW > 0:
                t1 = time.time()
                curled = {i: S[i] for i in ub}
                cf = [i for i in fw if i not in curled and SEC[i] != SEC_BANG]
                ckey = [SC.arr_key(*[c for i in cf for c in S[i]]), SC.arr_key(*[c for i in ub for c in S[i]]), SC.fn_key(chest_follow), CHEST_FOLLOW, CHEST_FOLLOW_SIGMA_MM, CHEST_FOLLOW_LAYER, CHEST_EXTEND_MM, CHEST_FRONT_Y_MM, CHEST_UNDER_SIGMA_MM, CHEST_UNDER_FRONT_Y_MM]
                CF_ = SC.cached(a.cache, 'chest_follow', ckey, lambda: chest_follow({i: S[i] for i in cf}, curled, sdf))
                for i, ps in CF_[0].items():
                    S[i] = ps
                TM['chest_follow'] = '%.1f s: %s' % (time.time() - t1, CF_[1])
                if TIER_FOLLOW:
                    t1 = time.time()
                    tf = [i for i in fw if i not in curled and SEC[i] != SEC_BANG]
                    tkey = [SC.arr_key(*[c for i in tf for c in S[i]]), SC.arr_key(*[c for i in ub for c in S[i]]), SC.arr_key(np.array([R[i] for i in tf])), SC.fn_key(tier_follow), SC.fn_key(curl_travel), TIER_Y_MM, TIER_NEAR_MM, TIER_OUTER, CHEST_EXTEND_MM, CHEST_FRONT_Y_MM, LINE_FLOOR_MM, CURL_PUSH_SIGMA_MM, CURL_RELAX]
                    TF_ = SC.cached(a.cache, 'tier_follow', tkey, lambda: tier_follow({i: S[i] for i in tf}, curled, sdf, R))
                    for i, ps in TF_[0].items():
                        S[i] = ps
                    TM['tier_follow'] = '%.1f s: %s' % (time.time() - t1, TF_[1])
            if LAYER_CUT:
                t1 = time.time()
                lc = [i for i in fw if i not in ub and SEC[i] != SEC_BANG]
                lkey = [SC.arr_key(*[c for i in lc for c in S[i]]), SC.fn_key(layer_cut), LAYER_CUT_STEP_MM, LAYER_CUT_FRONT_Y_MM, FRAME_POINT_MM, LAYER_END_TURN, CURL_BARREL_IN, CURL_END_DEG, BANG_SET_RETENTION, LAYER_INSIDE_MM, LAYER_INSET_X, LAYER_UNDER_DEPTH, LAYER_UNDER_NEAR_MM, GREY_UP_MM, FRONT_CUT]
                LC_ = SC.cached(a.cache, 'layer_cut', lkey, lambda: layer_cut({i: S[i] for i in lc}, sdf))
                for i, ps in LC_[0].items():
                    S[i] = ps
                TM['layer_cut'] = '%.1f s: %s' % (time.time() - t1, LC_[1])
            if LINE_FOLLOW:
                t1 = time.time()
                ln = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'john_line_v45l.json')))
                lf = [i for i in fw if i not in ub and SEC[i] != SEC_BANG]
                fkey = [SC.arr_key(*[c for i in lf for c in S[i]]), SC.fn_key(line_follow), ln['x_mm'], ln['z_mm'], LINE_REF_Z_MM, LINE_FLOOR_MM, LINE_BAND_MM, LINE_EASE_MM, CHEST_UNDER_FRONT_Y_MM, CURL_PUSH_SIGMA_MM, CURL_RELAX, LINE_MODE, GREY_HOLD_MM, GREY_UP_MM, GREY_IN_MM, HANG['set_mm']]
                LF_ = SC.cached(a.cache, 'line_follow', fkey, lambda: line_follow({i: S[i] for i in lf}, sdf, (ln['x_mm'], ln['z_mm'])))
                for i, ps in LF_[0].items():
                    S[i] = ps
                TM['line_follow'] = '%.1f s: %s' % (time.time() - t1, LF_[1])
            if NUDGE_IN_MM or NUDGE_UP_MM:
                t1 = time.time()
                nf = [i for i in fw if i not in ub and SEC[i] != SEC_BANG]
                nkey = [SC.arr_key(*[c for i in nf for c in S[i]]), SC.fn_key(front_nudge), list(NUDGE_X_MM), NUDGE_IN_MM, NUDGE_UP_MM]
                NF_ = SC.cached(a.cache, 'front_nudge', nkey, lambda: front_nudge({i: S[i] for i in nf}, sdf))
                for i, ps in NF_[0].items():
                    S[i] = ps
                TM['front_nudge'] = '%.1f s: %s' % (time.time() - t1, NF_[1])
            if FWD_OVER:
                t1 = time.time()
                fo = [i for i in fw if i not in ub and SEC[i] != SEC_BANG]
                okey = [SC.arr_key(*[c for i in fo for c in S[i]]), SC.arr_key(np.array([R[i] for i in fo])), SC.fn_key(forward_over), SC.fn_key(smooth_tail), SPLICE_SMOOTH_MM, FWD_OVER_Y_MM, FWD_OVER_Z_MM, FWD_OVER_PICK, FWD_OVER_BEHIND_MM]
                FO_ = SC.cached(a.cache, 'forward_over', okey, lambda: forward_over({i: S[i] for i in fo}, sdf, R))
                for i, ps in FO_[0].items():
                    S[i] = ps
                TM['forward_over'] = '%.1f s: %s' % (time.time() - t1, FO_[1])
            if COMB_FRONT:
                t1 = time.time()
                cb = [i for i in fw if i not in ub and SEC[i] != SEC_BANG]
                bkey2 = [SC.arr_key(*[c for i in cb for c in S[i]]), SC.fn_key(comb_front), COMB_Z_MM, COMB_SIGMA_MM]
                CB_ = SC.cached(a.cache, 'comb_front', bkey2, lambda: comb_front({i: S[i] for i in cb}, sdf))
                for i, ps in CB_[0].items():
                    S[i] = ps
                TM['comb_front'] = '%.1f s: %s' % (time.time() - t1, CB_[1])
            if FRONT_CUT:
                t1 = time.time()
                fc = [i for i in fw if i not in ub and SEC[i] != SEC_BANG]
                ckey2 = [SC.arr_key(*[c for i in fc for c in S[i]]), SC.arr_key(np.array([R[i] for i in fc])), SC.fn_key(front_cut), SC.fn_key(smooth_tail), SPLICE_SMOOTH_MM, FRONT_CUT_GROW, GROW_TRIM_MM, GROW_EASE_MM, FRONT_CUT_Y_MM, FRONT_CUT_Z_MM, FRONT_CUT_UNDER_MM, FRAME_POINT_MM, SC.fn_key(chest_z), SC.fn_key(crescent), CHEST_LINE, CHEST_LINE_MM, CHEST_LINE_SCALE, CHEST_FROM_Z_MM, CRESCENT, CRESCENT_MM, CRESCENT_Z_MM, CRESCENT_DEG]
                FC_ = SC.cached(a.cache, 'front_cut', ckey2, lambda: front_cut({i: S[i] for i in fc}, R, sdf))
                for i, ps in FC_[0].items():
                    S[i] = ps
                TM['front_cut'] = '%.1f s: %s' % (time.time() - t1, FC_[1])
    nl = len(UNDER_F); m = max(len(c) for v in S.values() for c in v)
    A = np.full((nl * len(G), m, 3), np.nan)
    for i in range(len(G)):
        for k in range(nl):
            c = S[i][k] if i in S else G[i][~np.isnan(G[i][:, 0])]
            A[k * len(G) + i, :len(c)] = c
    d['guides'] = A * GD.M_PER_HH
    d['src'] = np.tile(np.arange(len(G)), nl); d['depth_layer'] = np.repeat(np.arange(nl), len(G))
    for kk in ('part', 'side', 'roots', 'section'):
        d[kk] = np.concatenate([d[kk]] * nl)
    os.makedirs(a.out, exist_ok=True); np.savez_compressed(os.path.join(a.out, 'guides.npz'), **d)
    print(json.dumps(dict(guides=len(S), seconds=round(time.time() - t0, 1), stages=TM)))


if __name__ == '__main__':
    main()
