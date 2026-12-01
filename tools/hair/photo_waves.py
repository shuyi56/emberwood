"""Long layered waves with a centre part and a curtain fringe, grown from scratch from a reference photo's measurements
(John 2026-11-28: "Abandon this style and redo from scratch from reference photo"; the photo is
hair-rebuild/wavy-photo/reference.jpg). No guide of an older groom and no creator strand is read: every fibre is
combed here from its own root.

The photo, measured by hand on a 20 px grid (head height 240 px, skull top to chin; z in head heights above the chin,
x from the part). MEASURED, one photo, front view only, the head a little turned:
  part            on the midline, from the front hairline to the crown
  fringe          a curtain: thin, open at the part, its inner ends at the brow (z 0.54 at |x| 0.12), lengthening
                  outward to the cheekbone (z 0.40 at |x| 0.30), where it runs into the face-framing layers
  face framing    shorter pieces beside the face, ending between the chin and the collarbone (z 0.08 to -0.25)
  lengths         ends at z -0.76, layered (the top layers shorter), the front lengths in front of the shoulders
                  with their inner edge 0.2 from the midline on the chest
  volume          hair's half-width 0.41 at the top of the forehead, 0.45 at the eyes (the skull's is about 0.34),
                  0.54 at the mouth, 0.63 at the shoulders; 0.04 above the skull at the top
  wave            straight to the cheek (z about 0.38), then loose S waves about 0.33 long and 0.04 high, in ribbons
                  0.10 to 0.16 wide (22 to 35 mm: a stylist's 1 to 1.5 in section), the ends flicked and parted

How a fibre is combed (a head line; the lengths are then hung and waved by wavy_flow.hang_locks):
  - it starts at its root and runs over the scalp along gravity projected on the skin, pushed away from the part where
    the skin is flat (the top), and stands off the skin by a lift that grows along it (hair lies on the hair under
    it): this is the volume above;
  - where the skin turns under (below the skull's widest height) it leaves the head and hangs;
  - the fringe section (a triangle behind the front hairline, deepest at the part) is combed down and out over the
    forehead and cut on the curtain line; the hair just behind the hairline at the temples is cut as face framing.

    build(F, surf, n) -> paths (list of (k, 3) at SEG mm), hairs per fibre, lock key, kind (0 length, 1 fringe, 2 framing)
"""
import math
import os
import sys
import numpy as np
from scipy.spatial import cKDTree

import scalp_field as SF

MM = SF.MM
SEG_MM = 2.5
N_HAIRS = 90000.0           # DRAFT: hairs on the scalp (the older grooms' budget; a scalp carries about 100,000, Robbins)
RELEASE_Z = SF.CENTRE[2]    # the skin turns under below the skull's centre height: the hair leaves the head there
PART_PUSH = 0.45            # DRAFT: the push away from the part against gravity along the skin (1: equal)
FRINGE_ARCH_MM = (22.0, 8.0, 1.5)   # (the flick was 7.0: 7 mm out over the last 15 mm of each hair, a 25 degree kick; with the ends point
                            # cut, every tip kicked at its own height and they stood out as a brush, DRAWN 2026-11-30)
                            # DRAFT: the arch's height off the root, how far it comes in again over the forehead, and the
                            # flick at the end (a 35 mm brush's radius is 17.5)
FRINGE_PUSH = (0.45, 2.20)  # the same for the fringe, at the hairline and from the brow down (overridden by FRINGE_CURL while BANG_FLOW is on)
                            # the part to the brow at |x| 0.12 and on out to the cheekbone at 0.30 (MEASURED)
VOLUME_MM = 30.0            # DRAFT: a hanging lock keeps its stand-off from the skin and body up to this (hair lies on the
                            # hair under it); wavy_flow.hang_locks' `volume`
LIFT_MM = (1.0, 28.0)       # MEASURED (photo): hair stands 9 mm off the skull at the top and about 24 mm at the eyes
LIFT_PER_MM = 0.12          # DRAFT: lift gained per mm combed
FRINGE_ARCH_DEPTH = 0.18    # DRAFT (HH): the root's depth behind the hairline at which a bang hair takes the whole arch
FRINGE_LIFT_MM = 12.0       # DRAFT: the fringe stands off the forehead (ghd: 'lift at the base'; the photo shows its shadow
                            # under it). At 5 mm it lay on the skin
# Sectioning (hairfinder, the seven-section parting: top, two sides, two crown, two nape, parted along the parietal ridge
# and from ear to ear; Red Seal study guide 6.4: sides 'from the top of the ear forward to the face frame', top 'from
# the parietal ridge up to the front hairline', a pivot section at the crown with 'a radial or pivoting parting', nape
# 'below the occipital bone'). Direction: a long layered cut's sides are over-directed 'slightly backward' (NY study
# guide 8.5), each bevel brought 'around the head shape' (Sam Villa), the face frame 'flowing away from the face'.
# No source says the side hair is combed straight down; straight down is only the uncut 'natural fall'.
TOP_LIFT_MM, ROOT_RISE_MM = 27.0, 14.0   # the hair's height over the skull at the top, and the length from the root over
                            # which it rises to it. John 2026-11-28: "raise the hair more it's still too flat it should have
                            # more arching at the roots". This overrides the measurement (9 mm, 0.04 HH, read off the photo's
                            # top outline); the rise is longer (30 to 42 mm) so the taller arch bends no tighter
# THE ARCH (John 2026-11-28, the crown circled in the side view: "get the proper arch research how to do it properly in
# procedural hair"). What the sources do:
#   lift is a ROTATION AT THE ROOT, not a stand-off: Houdini's Lift Guides "applies a rotation, similar to the Set
#     Direction tool" and its brush has "a target Angle for the lift" (SideFX docs, Guide Process: Lift; Guide Groom)
#   the hair is a VOLUME of layers stacked on the scalp, each strand traced through corresponding points of every layer
#     and joined with "C1 Catmull-Rom splines"; the artist shapes only "the external surface of the mesh volume"
#     (Yuksel, Schaefer, Keyser 2009, Hair Meshes)
#   the stylist's root lift: "overdirect each section to a 90-degree angle", dried over "a large round brush"
#     (Behind the Chair, 9 blowout tips); "lift sections of hair upwards as you dry" (Hershesons)
# So a hair leaves its root AT AN ANGLE and turns over at one constant bend onto the hair's outer surface, landing
# tangent to it: height T * (1 - (1 - s/L)^2) over the run L. Leaving angle atan(2T/L) = 47 degrees, bend radius
# L^2/(2T) = 56 mm (a large round brush and the hair's own spring). Before, the rise was a smoothstep: flat on the skin
# at the root, then a steep ramp, then flat again, three times the bend, so the top read as spikes, not arches.
ENV_Z = (1.00, 0.75)        # the surface eases from the top's height to the side's over this height, ending at the head's widest (at 0.62:
                            # round 4's outline had two lobes on top and pinched in at the ears)
OUTLINE_Z, OUTLINE_MAX_MM = 0.75, 12.0   # the side outline is held out from the head's widest (z 0.75) down, by at most this
PART_DIP, PART_WIDE_MM = 1.0, 45.0   # DRAFT: the outer surface's height at the part (a share), and where it is full
ENV_MM = (24.0, 30.0)       # John 2026-12-01, the steep raised roots (raised_roots.WAVY_LIFT, 22 mm off the skin by 40 mm): MEASURED on his photo, about 20 mm over the top and 30 at the temple. Was (17, 15):
ENV_MM_WAS = (17.0, 15.0)   # the hair's outer surface over the skull: at the top and by the temple (John 2026-11-28: "raise the
                            # hair more", front and back alike; the photo's own top outline reads 9 mm, overridden). By the
                            # temple 12 (it was 23): "sides are too thick and not smooth curves" (John 2026-11-28)
SWEEP_IN_MM = 70.0          # DRAFT: the back sweep grows in over this length from the root
FLARE = (0.055, 0.08)        # MEASURED (the photo's half-widths 0.45 at the eyes, 0.54 at the mouth, 0.63 at the shoulders,
                            # and John's line stepping out at eye level): the fall stands out this much (HH) below the
                            # temple, and this much again by the shoulder; the outer layer most
SIDE_FLOW = dict(w=1.0, min=0.45, max=1.2, fwd=3.0, back=0.12, front=-0.10, in_mm=50.0, twist=1.0)   # DRAFT: how far the sides' comb takes the bangs' flow, the back sweep kept, the slope's cap
SHAPE_OUT = ((0.56, 0.50, 0.20, -0.15, -0.40, -0.80, -1.20),      # MEASURED on the photo against the field (HH by height z):
             (0.00, 0.03, 0.09, 0.15, 0.14, 0.09, 0.05))          # how much farther out the photo's outline stands
# MEASURED on the photo, 2026-11-30 (John: "the forehead should have a bell shape", "the bang needs to flow from the roots"):
# the heading is the slope of the bare forehead's edge under the bangs (FRINGE_BELL), which is the innermost bang hair:
# closed to z 0.83, out 30 degrees over the upper forehead (the bell's shoulder), 28 to 30 down it, 44 to 50 from the
# brow to the cheekbone (its rim). It OVERRIDES the traced lines below at two places: on top of the head (40 degrees
# out from the root: hair rooted 60 mm back on the part had moved 0.09 HH aside by the hairline and the forehead
# stood open to the top, MEASURED, where the photo is closed) and at the ends (78 to 86, level: the ends ran out
# sideways at the brow as wings, where the photo's ends come down the cheekbone, FRINGE_END_DIR).
FRINGE_CURL = ((0.97, 0.88, 0.83, 0.79, 0.72, 0.65, 0.59, 0.53, 0.50),
               (4.0, 8.0, 30.0, 32.0, 34.0, 40.0, 54.0, 62.0, 62.0))   # (John 2026-11-30 "lift them up more", "they end into
                                                                       # the side": from the brow down they head 6 to 12 degrees
                                                                       # further out. Was 28, 30, 44, 50, 50 from z 0.72)
_FRINGE_CURL_WAS = ((0.97, 0.88, 0.80, 0.66, 0.60, 0.56, 0.53, 0.50),    # TRACED on John's two drawn fringe lines (2026-11-29, the mean of the
               (40.0, 30.0, 14.0, 14.0, 30.0, 55.0, 78.0, 86.0))     # two sides, from the part): height z (HH), and the heading there,
                                                                     # degrees out from straight down: out at the part (the bell's
                                                                     # shoulder), steep down the forehead to the brow, then a quick
                                                                     # turn out, flat at the ends
FRINGE_END = (0.44, 0.42, -0.04)  # TRACED: where the fringe ends: a floor height, the distance from the middle (the temple), and how
                                  # far back round the head it may run (y)
BACK_SWEEP = 0.9            # DRAFT: the pull back along the skin against gravity, at the face frame
FALL_CARRY = 0.12           # DRAFT (HH): below the head the hair keeps turning the way it left for about this drop
FRINGE_HANG_Z = 0.46        # was 0.66: from there the bangs dropped plumb, so none reached the cheekbone and all ended in one
                            # blunt line at the brow, SEEN 2026-11-30; the photo's ends lie on the temple down to the cheekbone
_FRINGE_HANG_Z_WAS = 0.66        # DRAFT: below the forehead's bulge the fringe hangs free of the skin
FRINGE_RAD = 0.70           # DRAFT: the fringe section's half-angle round the head
FRINGE_DEPTH = 0.30         # DRAFT (HH): the bang section's depth behind the hairline at the part, falling to 0 at FRINGE_RAD. 66 mm (John 2026-11-28: "begin the bangs farther back"; at 22 mm the bang was a thin strip at the hairline, at 44 mm it still started in front of the lift)
FRAME_RAD, FRAME_DEPTH = 1.45, 0.20     # DRAFT: face framing: in front of the ears, this far behind the hairline
LAYER_END = (0.02, -0.30)   # MEASURED on John's drawing over the photo (2026-11-29): the first layer hooks in at the jaw, the
                            # second ends at the shoulder line (z from the chin, HH)
LAYER_PHASE = (0.6, 0.8)    # John 2026-11-30 "this one is too tight" (the lock beside the jaw): each layer's wave phase (rad).
                            # At (0.6, 2.4) the second layer waved half a wave off the first, the two crossed below the jaw
                            # and read as one tight twisted rope; nearly in step they read as one loose lock
LAYER_HOOK = (12.0, 0.35)    # DRAFT: mm a layer's end turns in, and the share of its fall it turns over
FRAME_WAVE = (0.7, 1.3)     # the face frame's swing and wavelength against WAVE's: the photo's face-framing pieces sweep
                            # loosely past the jaw, looser than the fall below (at 1.0, 1.0 they made a tight S at the jaw)
LAYER_RAG, LAYER_BLEND, LAYER_NEXT = 0.06, 0.10, -0.50   # DRAFT: a tier's ragged ends, and the grade behind the tiers into the lengths
FRAME_END = (-0.25, 0.08)   # MEASURED: where the face-framing pieces end
HEM_Z = -0.76               # MEASURED: the ends
TOP_SHORTER, GRADE, RAGGED = 0.22, 0.25, 0.08   # DRAFT (HH): the top layer ends this much higher (layers), the pieces by the
                            # face up to this much higher again (Sam Villa: 'short in the front and long in the back'), and
                            # each hair up to this much short of its layer's line
TAKE = 1.3                  # CALIBRATED (first solve): the waves and the lie on the shoulder take up a quarter of the
                            # hanging length: ends cut for z -0.76 hung at -0.38 to -0.47; at 1.5 the locks splayed over the shoulders
FRINGE_FEATHER = 0.05       # DRAFT (HH): the fringe's ends are point cut over this much, not a ruled line
LOCKS_PER_SIDE = 50         # a lock is a stylist's section, 22 to 35 mm of the perimeter (MEASURED ribbon width)
WAVE = dict(start_z=0.56, full_z=0.42, lam_hh=0.43, amp_hh=0.045)    # TRACED on the photo's two big locks (bulges 100 px apart
                            # at 234 px a head: 0.43 HH; swing 13 px: 0.055 HH peak, 0.045 kept). Before: 0.33, 0.04


BANG_CURTAIN_CUT = True      # the bangs end on the photo's curtain line (brow at |x| 0.17, cheekbone at 0.27). With only the traced
                            # floor and temple (FRINGE_END) they ran on round the temple to |x| 0.42, where the skin faces
                            # sideways and a heading held in the front view turns the tips forward: DRAWN 2026-11-30, hooked
                            # tips, a brush of ends at the brow in the side view
BANG_FROM_ROOTS = False     # True: the bang section is face-frame hair, swept and hung with it (tried 2026-11-30: swept, it
                            # ran past its cut line to the cheeks; hung from the forehead, it stood out as a brim in the side view)
# (John 2026-11-30: "the bang needs to flow from the roots to get it correct, stop doing it separately". The bangs are
# short: they lie on the forehead from root to tip, so their shape IS the comb's flow from their own roots (forward over the
# hairline, opening outward as they come down, FRINGE_PUSH), ended on the curtain line, and stood up at the root by the
# same root solve as every other hair. No sheet between pinned ends (FRINGE_SOLVE off), no lift patch (BANG_OVER off).)


def curtain_z(ax):
    """The fringe's cut line: where a fringe hair at |x| ends (MEASURED: brow at 0.12, cheekbone at 0.30)."""
    # (John 2026-11-30, on r110's bangs: "nearly perfect, you just need to lift them up more", "they end into the side, not
    # over". The cut ran down to z 0.47 at |x| 0.27, so the outer bangs lay over the eye's outer corner and the cheek. It is
    # lifted 0.05 and its floor to 0.52: the bangs cross above the eye's corner (z 0.53 at |x| 0.2) and end at the temple,
    # in the side hair. Was 0.59 - (ax - 0.17) / 0.10 * 0.12, clipped 0.47 to 0.62)
    return np.clip(0.64 - (ax - 0.17) / 0.10 * 0.12, 0.52, 0.67)       # (re-MEASURED on the face crop: the inner ends at the
                                                                       #  brow's outer half, |x| 0.17, z 0.59; the outer at the
                                                                       #  temple, |x| 0.27, z 0.47, outside the eye's corner)


def wave(th, rng=None):
    """wavy_flow's wave by angle: (wavelength HH, phase, section). One phase per side (a brushed-out set is one wave
    pattern), the two sides mirrored; the caller jitters it per lock."""
    th = np.atleast_1d(th)
    jit = np.random.default_rng(4).normal(0.0, 0.5, len(th))             # DRAFT: a lock's own phase, about a twelfth of a wave
    return np.full(len(th), WAVE['lam_hh']), np.where(th > 0, 0.6, 0.0) + jit, np.zeros(len(th), int)


def build(F, surf, n=24000, seed=11, log=print):
    rng = np.random.default_rng(seed)
    per = SF.point_area(F)
    p = F['density'] * per
    p = p / p.sum()
    idx = rng.choice(len(p), size=n, p=p)
    root = F['P'][idx] + (rng.random((n, 3)) - 0.5) * 0.004
    hairs = np.full(n, N_HAIRS / n)
    th = SF.theta(root)
    # the front hairline: the lowest scalp point in each slice of angle, in front of the ears
    scalp = F['P'][F['density'] > 0]
    ths = SF.theta(scalp)
    edge = []
    for a in np.linspace(-1.9, 1.9, 96):
        m = np.abs(ths - a) < 0.03
        if m.any():
            edge.append(scalp[m][np.argmin(scalp[m][:, 2])])
    d_hl = cKDTree(np.array(edge)).query(root)[0]
    kind = np.zeros(n, int)
    fr = (np.abs(th) < FRINGE_RAD) & (d_hl < FRINGE_DEPTH * (1 - (np.abs(th) / FRINGE_RAD) ** 2))
    # (John 2026-11-30: "the bang needs to flow from the roots to get it correct, stop doing it separately". The bang
    # section was its own kind: combed apart, then laid by its own sheet solver between pinned ends, then lifted over the
    # side hair by a patch. Its hairs are now face-frame hair like their neighbours: combed, root-solved, swept and hung
    # by the same steps, and only CUT as bangs (on the curtain line, in field2's hang).)
    kind[fr] = 2 if BANG_FROM_ROOTS else 1
    kind[(kind == 0) & (np.abs(th) < FRAME_RAD) & (d_hl < FRAME_DEPTH)] = 2
    high = root[:, 2] > np.median(root[(kind == 0) & (root[:, 2] > RELEASE_Z), 2])     # the top layer: rooted above the under layer
    z_end = HEM_Z + TOP_SHORTER * high + RAGGED * rng.random(n)
    # (John 2026-11-29: "read up more on layering", with the photo's layers drawn: a bulge to the jaw that hooks in, a
    # second to the shoulder. A layered cut is over-directed forward: "the hair pulled from gets longer", so the lengths
    # grow going back from the face. The face frame starts "between the cheekbone and the jawline" and the section
    # behind it is cut "to about the length of the base of the neck" (Sam Villa, long layering and face framing); the
    # centre back keeps the perimeter. So the ends are tiers by the root's distance behind the front hairline, each
    # tier ragged by LAYER_RAG, and the hair behind the tiers grades into the full length over LAYER_BLEND.)
    m2 = kind == 2
    tier = np.minimum((d_hl[m2] / FRAME_DEPTH * len(LAYER_END)).astype(int), len(LAYER_END) - 1)
    z_end[m2] = np.array(LAYER_END)[tier] + LAYER_RAG * (rng.random(m2.sum()) - 0.5)
    m0 = (kind == 0) & (np.abs(th) < FRAME_RAD) & (d_hl < FRAME_DEPTH + LAYER_BLEND)
    w_ = SF.sm(FRAME_DEPTH, FRAME_DEPTH + LAYER_BLEND, d_hl[m0])
    z_end[m0] = LAYER_NEXT + (z_end[m0] - LAYER_NEXT) * w_
    z_end = RELEASE_Z - (RELEASE_Z - z_end) * TAKE
    feather = FRINGE_FEATHER * rng.random(n)
    z_end[kind == 1] = -9.0                                            # (cut on the curtain line below)
    layer = np.where(high, 0.6, 0.2) + 0.4 * rng.random(n)             # (where in the hair's thickness the fibre lies)
    hand = np.full(n, -1)                                              # (the node where a fibre leaves the head)
    lift_cap = np.where(kind == 1, FRINGE_LIFT_MM, LIFT_MM[1]) * layer + LIFT_MM[0]
    side = np.where(root[:, 0] >= 0, 1.0, -1.0)
    hl_z = float(root[kind == 1, 2].min()) if (kind == 1).any() else 0.8
    crown_y = SF.CENTRE[1] + 0.10                                      # DRAFT: the part ends at the crown
    pos = root.copy()
    live = np.ones(n, bool); free = np.zeros(n, bool)
    out = [[r] for r in root]
    step = SEG_MM * MM
    g = np.array([0.0, 0.0, -1.0])
    for it in range(int(3.4 / step)):
        s_mm = it * SEG_MM
        I = np.where(live)[0]
        if not len(I):
            break
        P = pos[I]
        q = P - SF.CENTRE
        r = np.linalg.norm(q, axis=1)
        U = q / r[:, None]
        on = ~free[I]
        new = P + step * g                                              # hanging: straight down
        if on.any():
            J = I[on]; Uo = U[on]
            # along the skin: gravity, and the push away from the part (sideways in front of the crown, outward from
            # the crown behind it), both laid on the skin (the radius from the skull's centre stands for its normal)
            b = np.zeros((len(J), 3)); b[:, 0] = side[J]
            behind = pos[J, 1] > crown_y
            rb = pos[J][:, :2] - np.array([0.0, crown_y]); rb /= np.maximum(np.linalg.norm(rb, axis=1, keepdims=True), 1e-9)
            b[behind, 0] = rb[behind, 0]; b[behind, 1] = rb[behind, 1]
            # (the bang section's own comb, by its ROOTS (fr), whatever kind it is: forward over the hairline, opening
            # outward as it comes down the forehead. It is part of the one flow: the same lines go on into the sweep
            # and the hang. John 2026-11-30: "the forehead should have a bell shape"; flowing as plain face frame the
            # section was swept back from the part and the forehead stood open to the hairline, 0.06 HH, MEASURED.)
            bm_ = fr[J] if BANG_FROM_ROOTS else (kind[J] == 1)
            push = np.where(bm_, FRINGE_PUSH[0] + (FRINGE_PUSH[1] - FRINGE_PUSH[0]) * SF.sm(0.80, 0.56, pos[J, 2]), PART_PUSH)
            d = g[None] + push[:, None] * b
            d[bm_, 1] -= 1.0                                   # (the fringe is combed forward over the hairline)
            # the top and the sides are directed diagonally back, away from the face (John 2026-11-28: "research how to
            # section properly, it shouldn't be straight here"; sections and directions in the note above BACK_SWEEP):
            # most at the face frame, none at the ear-to-ear parting, where the crown's pivot takes over
            wf = SF.sm(SF.AXIS[1] + 0.04, -0.24, pos[J, 1]) * ~bm_ * ~behind
            d[:, 1] += BACK_SWEEP * wf * SF.sm(0.0, SWEEP_IN_MM, s_mm)       # ("more curved from top": the line leaves the
                                                                        #  part square to it and bows back as it runs)
            # (John 2026-11-29, flow lines drawn on the photo from the part over the sides of the head: "try flow lines on
            # the sides, they follow the same flow as the bangs". In front of the ears the comb's heading in the front view
            # is the bangs' own: the slope of the traced outer bang line at that height (TRACE_OUT), steep by the part and
            # turning out toward the temple, laid on the skin. The back sweep there is kept at SIDE_FLOW['back'] of
            # itself, so the side hair runs beside the bangs instead of crossing under them.)
            if SIDE_FLOW['w'] > 0:
                tz = np.array([t_[1] for t_ in TRACE_OUT]); tx = np.array([t_[0] for t_ in TRACE_OUT])
                zm = 0.5 * (tz[1:] + tz[:-1]); sl = (tx[1:] - tx[:-1]) / (tz[:-1] - tz[1:])
                slope = np.minimum(np.interp(pos[J, 2], zm[::-1], sl[::-1]), SIDE_FLOW['max'])
                # (the heading is set in the FRONT view, as the bangs' is, and its depth solved so the step stays on the
                # skin: over the top of the head a line can only come down in the front view by running forward, so the
                # sides come forward over the temple beside the bangs. A plain projection sent them sideways off the
                # part and straight down the side of the head: an inverted U in the front view, drawn in round 23's
                # first overlay.)
                slope = np.maximum(slope, SIDE_FLOW['min'])
                uy = np.minimum(Uo[:, 1], -0.08)
                dy = np.clip(-(side[J] * slope * Uo[:, 0] - Uo[:, 2]) / uy, -SIDE_FLOW['fwd'], 0.3)
                df = np.c_[side[J] * slope, dy, -np.ones(len(J))]
                df /= np.linalg.norm(df, axis=1, keepdims=True)
                dn_ = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
                # (John 2026-11-29, on the head's flow diagram: "the bangs not be separate, they come from the blue lines
                # twisting". One flow: a line leaves the part square to it, as all the top does, and TWISTS forward into
                # the bangs' heading as it runs (over 'in_mm' of its length), the more the farther forward it is rooted
                # ('back' to 'front', the root's depth on the head). Before, the twist went by where the line was, not
                # where it was rooted, and was full only at the hairline, so the sides beside the bangs ran off sideways
                # and the bangs were a section of their own.)
                wtw = SF.sm(SIDE_FLOW['back'], SIDE_FLOW['front'], root[J, 1]) * SF.sm(0.0, SIDE_FLOW['in_mm'], s_mm) * (kind[J] != 1) * ~behind
                wq = (SIDE_FLOW['w'] * wf)[:, None]
                d = dn_ * (1 - wq) + df * wq
                # (the twist itself is a turn of the heading on the skin toward the face: the forward direction laid on
                # the skin, added at 'twist' times the heading. The front-view heading above cannot do it on the side of
                # the head, where the skin faces sideways and no depth solves it: tried first, 770 of 16,000 lines moved.)
                # THE FRINGE (John 2026-11-29, two lines drawn on the photo from the part down the forehead and out to
                # the temple: "no, orange lines begin at roots, set proper curl to get the fringes"). The fringe is not a
                # sheet solved apart: it is these same lines, from their roots, with a curl set on them. The curl is the
                # turn of the heading in the front view by height, read off the drawn line (FRINGE_CURL: degrees from
                # straight down at each height): steep down the forehead from the part, then turning out, flat at the
                # ends. The depth is solved on the skin, as for the sides.
                k1 = kind[J] == 1
                if BANG_FLOW and k1.any():
                    ang = np.radians(np.interp(pos[J, 2][k1], FRINGE_CURL[0][::-1], FRINGE_CURL[1][::-1]))
                    sx = side[J][k1] * np.sin(ang); szz = -np.cos(ang)
                    Uk = Uo[k1]; uyk = np.minimum(Uk[:, 1], -0.08)
                    dyk = np.clip(-(sx * Uk[:, 0] + szz * Uk[:, 2]) / uyk, -3.0, 0.6)
                    dk = np.c_[sx, dyk, szz]
                    d[k1] = dk / np.linalg.norm(dk, axis=1, keepdims=True)
                fw = np.zeros_like(d); fw[:, 1] = -1.0
                fw = fw - (fw * Uo).sum(1, keepdims=True) * Uo
                d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9) + SIDE_FLOW['twist'] * wtw[:, None] * fw
            d = d - (d * Uo).sum(1, keepdims=True) * Uo
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            Q = pos[J] + step * d
            qq = Q - SF.CENTRE
            Un = qq / np.linalg.norm(qq, axis=1, keepdims=True)
            s_mm = (it + 1) * SEG_MM                                     # (the new node's own length: the first step rises too)
            lift = np.minimum(LIFT_MM[0] + LIFT_PER_MM * s_mm * layer[J], lift_cap[J]) * MM
            # (John 2026-11-28, lines drawn on the photo: "hair from roots shouldn't lie flat on the scalp also should be
            # more curved from top". The stand-off rises from the root as an arc over ROOT_RISE_MM, the lift a round
            # brush gives at the base, to the photo's height: TOP_LIFT_MM over the top, LIFT_MM[1] by the temple. Before,
            # it grew LIFT_PER_MM per mm combed, so the first 50 mm lay on the skin.)
            # ONE outer surface over the whole head (John 2026-11-28: "why is the light blue lifted so much more than dark
            # blue": the lift was a base and two patches, front +12 mm and back +8 mm, and the section over the ear sat in the
            # gap between them). Its height depends on the height on the head alone: ENV_MM[0] over the top, ENV_MM[1] by the
            # temple, the same in front, over the ears and behind. A hair's layer sets how deep under it the hair lies.
            capz = (ENV_MM[0] + (ENV_MM[1] - ENV_MM[0]) * SF.sm(*ENV_Z, Q[:, 2])) * (0.45 + 0.55 * layer[J])
            # (John 2026-11-29, circling the top of the head from the front and from behind: "fix these ridges". The
            # outer surface stood at its full height right up to the part, where the hair starts on the skin: two humps
            # and a cleft 17 mm deep within 12 mm of the part (measured, tools/gauges/hair/part_profile.py; a shorter
            # root rise barely changed it, 36 to 14 to 7 mm, because a hair cannot rise faster than straight up).
            # The surface now comes down toward the part by itself: PART_DIP of its height at the part, full height
            # PART_WIDE_MM to the side, one shallow saddle and no step.)
            capz = capz * (PART_DIP + (1 - PART_DIP) * SF.sm(0.0, PART_WIDE_MM, np.abs(Q[:, 0]) / MM))
            # (one smooth outline down the sides: below the head's widest the skull narrows to the ear, and the hair
            # laid on it at a set height followed it in, so the outline pinched at ear height (round 4: 4.6 mm in from
            # z 0.75 to 0.55). The hair over the sides is lifted by that narrowing, so the outline falls straight.)
            Hq = Q[:, 2] < OUTLINE_Z
            if Hq.any():
                th_ = SF.theta(Q[Hq])
                ref = np.c_[SF.AXIS[0] + np.sin(th_), SF.AXIS[1] - np.cos(th_), np.full(Hq.sum(), OUTLINE_Z)] - SF.CENTRE
                ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
                pr = SF.CENTRE + ref * surf.radius(ref)[:, None]
                ps = SF.CENTRE + Un[Hq] * surf.radius(Un[Hq])[:, None]
                rc = lambda X: np.hypot(X[:, 0] - SF.AXIS[0], X[:, 1] - SF.AXIS[1])
                horiz = np.maximum(np.hypot(Un[Hq, 0], Un[Hq, 1]), 0.5)
                fill = np.clip(rc(pr) - rc(ps), 0, OUTLINE_MAX_MM * MM) / horiz * np.abs(np.sin(th_))
                capz = capz.copy(); capz[Hq] = capz[Hq] + fill / MM * SF.sm(OUTLINE_Z, OUTLINE_Z - 0.03, Q[Hq, 2])
            lift = (LIFT_MM[0] + capz * (1 - (1 - min(s_mm / ROOT_RISE_MM, 1.0)) ** 2)) * MM
            # the fringe bends in two planes (John 2026-11-28: "bangs should also be 3d twisting along 2 planes like the
            # picture"). Out of the forehead: an arch up off the root over the hairline (ghd: "lift at the base", on a
            # 35 mm brush), in again over the forehead, and the end flicked out ("flick the brush away from the face").
            # Round the head: down first, then out to the temple (the push below). The two together are a twisting S.
            fz = Q[:, 2] - (curtain_z(np.abs(Q[:, 0])) + feather[J])
            # (the arch is a long hair's: one rooted at the hairline has 35 to 55 mm to its cut, rose the whole 22 mm
            # over its first 25 and ended there, standing straight out from the forehead. DRAWN 2026-11-30: the tuft on the
            # forehead in the side view. The arch grows with the root's depth behind the hairline, none at the hairline.)
            arch_ = FRINGE_ARCH_MM[0] * SF.sm(0.0, FRINGE_ARCH_DEPTH, d_hl[J])
            lf = (1.0 + arch_ * SF.sm(0.0, 25.0, s_mm) - np.minimum(FRINGE_ARCH_MM[1], arch_) * SF.sm(30.0, 75.0, s_mm)
                  + FRINGE_ARCH_MM[2] * SF.sm(0.07, 0.0, fz)) * (0.8 + 0.4 * layer[J]) * MM
            if BANG_FLOW:                                                # (the fringe's roots stand as every other root does;
                wsc = SF.sm(hl_z - 0.10, hl_z, Q[:, 2])                  #  past the hairline it comes down onto the forehead)
                lf = lift * wsc + lf * (1 - wsc)
            lift = np.where(kind[J] == 1, lf, lift)
            Qs = SF.CENTRE + Un * (surf.radius(Un) + lift)[:, None]
            # (below the forehead the fringe hangs as a curtain over the brow and the eye's corner: it does not follow
            # the skin into the socket, it only stays clear of it)
            hangs = (kind[J] == 1) & (pos[J, 2] < FRINGE_HANG_Z)
            r_was = np.linalg.norm(pos[J] - SF.CENTRE, axis=1)
            Qh = SF.CENTRE + Un * np.maximum(r_was - 0.2 * step, surf.radius(Un) + lift)[:, None]
            Q = np.where(hangs[:, None], Qh, Qs)
            new[on] = Q
            rel = J[(Q[:, 2] < RELEASE_Z) & (kind[J] != 1)]                 # (the fringe lies on the forehead to its cut)
            free[rel] = True
            for i in rel:
                hand[i] = len(out[i])
            lg = rel[kind[rel] == 0]                                        # (graded shorter toward the face)
            z_end[lg] += GRADE * TAKE * SF.sm(1.4, 0.5, np.abs(SF.theta(pos[lg])))
        pos[I] = new
        for i, x in zip(I, new):
            out[i].append(x)
        ax = np.abs(new[:, 0])
        if BANG_FLOW:                                                    # (the curl's own end: the temple, point cut)
            done = (new[:, 2] <= z_end[I]) | ((kind[I] == 1) & ((new[:, 2] <= FRINGE_END[0] + feather[I]) | (ax >= FRINGE_END[1] - feather[I]) | (new[:, 1] >= FRINGE_END[2])
                                                              | (BANG_CURTAIN_CUT & (new[:, 2] <= curtain_z(ax) + feather[I]))))
        else:
            done = (new[:, 2] <= z_end[I]) | ((kind[I] == 1) & (new[:, 2] <= curtain_z(ax) + feather[I]))
        live[I[done]] = False
    paths = [np.array(o) for o in out]
    # the locks: the fibres that hang past the wave's start, gathered by where they pass it, each side on its own
    lockkey = np.full(n, -1)
    H = np.full((n, 3), np.nan)
    for i, pth in enumerate(paths):
        j = np.where(pth[:, 2] < WAVE['start_z'])[0]
        if len(j) and (len(pth) - j[0]) * SEG_MM > 40.0:
            H[i] = pth[j[0]]
    from scipy.cluster.vq import kmeans2
    nk = 0
    for sg in (1, -1):
        m = np.where(~np.isnan(H[:, 0]) & (np.sign(H[:, 0]) == sg))[0]
        _, lab = kmeans2(H[m], LOCKS_PER_SIDE, seed=3 + sg, minit='++')
        lockkey[m] = nk + lab; nk += LOCKS_PER_SIDE
    log('photo waves: fibres %d (fringe %d, framing %d), hanging %d in %d locks; lengths mm median %.0f'
        % (n, (kind == 1).sum(), (kind == 2).sum(), (lockkey >= 0).sum(), nk, np.median([len(p_) for p_ in paths]) * SEG_MM))
    return paths, hairs, lockkey, kind, dict(hand=hand, high=high, edge=np.array(edge), root=root, layer=layer, z_end=z_end, bang=fr)


def aim(coll):
    """Where a front lock is headed (wavy_flow.hang_locks' `creator` hook as a function of the lock's root and angle):
    in front of the shoulder onto the chest, the locks nearest the face innermost (MEASURED: inner edge 0.2 from the
    midline, outer 0.6, at z -0.15), 8 mm clear of the body. Locks behind the ears hang as they fall."""
    def f(root, th):
        if abs(th) > 1.75:
            return None
        x = np.sign(th) * (0.22 + 0.36 * abs(th) / 1.75)
        z = -0.15
        y = -0.8
        for _ in range(200):                                            # (in from the front until 8 mm off the body)
            d, _n = coll(np.array([[x, y, z]]) / MM, np.array([8.0]))
            if d[0] > 0:
                break
            y += 0.005
        return np.array([x, y - 0.005, z]), None
    return f


# ---------------------------------------------------------------------------------------------------------------
# The flow field (John 2026-11-28: "the hair should be 3d it should bend and twist so it falls on the front while
# framing the sides and providing depth ... look at the pony tail code for how to do proper locks for falling hair ...
# first show me the flow field before anything"). The ponytail's recipe (ponytail_flow.py, bangs_creator_asset.py
# tail_locks, solvers/hair/tail_lock_rods.py) carried over to loose hair:
#   ponytail: one basin, every root funnels over the scalp to ONE outlet (the tie), is handed over onto the bundle,
#             and below it the hair is 36 thick locks, each its own 3D rod, a ribbon that rolls and opens.
#   here:     the scalp is parted into SECTIONS as a stylist takes them (rows from the bottom up, each row in sections
#             25 to 38 mm wide, the upper row's sections laid over the joints of the lower row's: bricklay). Each
#             section is a basin with its own outlet on the line where the hair leaves the head, and below its outlet
#             it is one thick lock: a 3D rod with its own curl, its own turn, kept a lock's thickness off its neighbours.
# Sources: Sam Villa (sections 1 to 1.5 in; "short in the front and long in the back"; the face frame "flowing away
# from the face"), Red Seal study guide (bricklay), ghd (a curtain fringe: lift at the root on a 35 mm round brush,
# "flick the brush away from the face"; the pieces beside it curled "away from the face"), Wella (the next section
# curled the other way: "continue this alternating pattern"; the tong held vertical, starting below the root),
# 80.lv Brown 2025 (layers with space left between them "so shadows create depth"), Miller et al. 2014 PRL 112 068103
# (a naturally curved hair under its weight: planar below w/(B k^3) = 0.239... at this curl, 0.15, it is a 3D helix).
SECTORS = 9                 # sections a side in a row: 31 mm of the perimeter each (SOURCED: 25 to 38 mm)
GATHER = 0.75               # DRAFT: a section's hair at its outlet takes this share of the section's own width
OUT_LIFT_MM = {0: 5.0, 1: 17.0, 2: 9.0, 3: 6.0}   # DRAFT: an outlet's stand-off by row: under, top (it lies on the under
                            # row: the space between the layers), face framing, fringe
CURL_ON_MM = (20.0, 110.0)  # MEASURED: straight to the cheek, the full wave by the jaw
FRINGE_K = (1 / 70.0, 1 / 35.0)   # per mm, root to tip. The tip's is a 35 mm brush's twice over (SOURCED ghd; the set relaxes: DRAFT)
PACKING = 0.1               # the ponytail's TAIL_LOCK_PACKING
LAYER_NAME = {0: 'under row', 1: 'top row', 2: 'face framing', 3: 'fringe'}


def field(F, surf, n=24000, seed=11, log=print):
    """Sections, outlets and the lines over the scalp. Returns a dict: root, hairs, kind, basin (per fibre, -1: none),
    line (list of (k, 3): root to outlet over the skin), hang_mm (the hair's length below its outlet), u (its place
    across the outlet, mm), and per basin: side, layer, sector, centre, th (angle), half_mm (the outlet's half-width)."""
    paths, hairs, _, kind, x = build(F, surf, n, seed, log=lambda t: None)
    root, hand, high = x['root'], x['hand'].copy(), x['high']
    # the fringe leaves the head at the hairline
    eth = SF.theta(x['edge']); o = np.argsort(eth)
    for i in np.where(kind == 1)[0]:
        p = paths[i]
        below = np.where(p[:, 2] < np.interp(SF.theta(p), eth[o], x['edge'][o, 2]) - 0.01)[0]
        hand[i] = below[0] if len(below) else -1
    ok = np.array([hand[i] >= 0 and (len(paths[i]) - hand[i]) * SEG_MM > 30.0 for i in range(n)])
    rel = np.array([paths[i][min(hand[i], len(paths[i]) - 1)] if ok[i] else root[i] for i in range(n)])
    th = SF.theta(rel)
    side = np.where(th >= 0, 1, 0)
    layer = np.where(kind == 1, 3, np.where(kind == 2, 2, np.where(high, 1, 0)))
    u = np.abs(th) / (np.pi / SECTORS)
    sec = np.clip(np.where(layer == 1, np.floor(u + 0.5), np.floor(u)), 0, SECTORS).astype(int)   # (the top row bricklaid)
    for lay in (2, 3):                                                   # (two pieces a side: inner and outer)
        for sd in (0, 1):
            m = ok & (layer == lay) & (side == sd)
            if m.any():
                sec[m] = (np.abs(th[m]) > np.median(np.abs(th[m]))).astype(int)
    key = np.where(ok, side * 1000 + layer * 100 + sec, -1)
    keys = np.unique(key[key >= 0])
    basin = np.full(n, -1)
    B = dict(side=[], layer=[], sector=[], centre=[], th=[], half_mm=[], hairs=[])
    tgt = rel.copy()
    upos = np.zeros(n)
    for b, k in enumerate(keys):
        m = np.where(key == k)[0]
        basin[m] = b
        thc = float(np.median(th[m]))
        lay = int(layer[m[0]])
        # each hair's place on the outlet: its own angle drawn in to the section's middle (rank kept), its own height
        tt = thc + GATHER * (th[m] - thc)
        r = np.hypot(rel[m, 0] - SF.AXIS[0], rel[m, 1] - SF.AXIS[1])
        q = np.c_[SF.AXIS[0] + r * np.sin(tt), SF.AXIS[1] - r * np.cos(tt), rel[m, 2]]
        U = q - SF.CENTRE; U /= np.linalg.norm(U, axis=1, keepdims=True)
        depth = OUT_LIFT_MM[lay] + 3.0 * (np.random.default_rng(int(k)).random(len(m)) - 0.5)
        tgt[m] = SF.CENTRE + U * (surf.radius(U) + depth * MM)[:, None]
        rm = float(np.median(r))
        upos[m] = (tt - thc) * rm / MM
        B['side'].append(int(side[m[0]])); B['layer'].append(lay); B['sector'].append(int(sec[m[0]]))
        B['centre'].append(tgt[m].mean(0)); B['th'].append(thc)
        B['half_mm'].append(float(np.percentile(np.abs(upos[m]), 90))); B['hairs'].append(float(hairs[m].sum()))
    # the lines over the scalp: the shortest way over the skull from the root to its place on the outlet (the
    # ponytail's funnel: arcs to one outlet do not cross), lifting to the outlet's stand-off
    lines, hang = [], np.zeros(n)
    for i in range(n):
        if basin[i] < 0:
            lines.append(paths[i]); continue
        U0 = root[i] - SF.CENTRE; r0 = np.linalg.norm(U0); U0 /= r0
        U1 = tgt[i] - SF.CENTRE; r1 = np.linalg.norm(U1); U1 /= r1
        om = math.acos(float(np.clip(U0 @ U1, -1, 1)))
        k = max(2, int(om * 0.5 * (r0 + r1) / (SEG_MM * MM)) + 1)
        t = np.linspace(0, 1, k)
        if om < 1e-4:
            Us = np.repeat(U0[None], k, 0)
        else:
            Us = (np.sin((1 - t) * om)[:, None] * U0 + np.sin(t * om)[:, None] * U1) / math.sin(om)
        e = t * t * (3 - 2 * t)
        skin = surf.radius(Us)
        rr = np.maximum(skin + 1.0 * MM, r0 + (r1 - r0) * e)             # (never under the skin on the way)
        lines.append(SF.CENTRE + Us * rr[:, None])
        hang[i] = (len(paths[i]) - hand[i]) * SEG_MM
    for k_ in B:
        B[k_] = np.array(B[k_])
    log('field: %d fibres, %d sections (%s); hairs per section median %.0f; outlet half-width median %.0f mm'
        % (n, len(keys), ', '.join('%s %d' % (LAYER_NAME[l], (B['layer'] == l).sum()) for l in range(4)),
           np.median(B['hairs']), np.median(B['half_mm'])))
    return dict(root=root, hairs=hairs, kind=kind, basin=basin, line=lines, hang_mm=hang, u=upos, tgt=tgt, B=B)


def locks(Fd, coll, log=print, seed=9, gain=1.0):
    """Each section's lock below its outlet as a 3D rod (tail_lock_rods.solve): its launch, its natural curl (a helix
    for the lengths, turning the other way in the next section; a C away from the face for the fringe), gravity,
    contact with the other locks and with the head and body. Returns the rods (x HH, R, s mm), each lock's ribbon turn
    psi(s) and the report."""
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solvers', 'hair'))
    import tail_lock_rods as TR
    rng = np.random.default_rng(seed)
    B = Fd['B']; nl = len(B['th'])
    side = np.where(B['side'] > 0, 1.0, -1.0)
    roots = B['centre'].copy()
    length = np.array([np.percentile(Fd['hang_mm'][Fd['basin'] == k], 98) for k in range(nl)])
    nh = B['hairs']
    aimf = aim(coll)
    tang = np.zeros((nl, 3)); d1 = np.zeros((nl, 3))
    out_h = np.c_[roots[:, 0] - SF.AXIS[0], roots[:, 1] - SF.AXIS[1], np.zeros(nl)]
    out_h /= np.linalg.norm(out_h, axis=1, keepdims=True)
    for k in range(nl):
        if B['layer'][k] == 3:        # the fringe: lifted forward off the hairline, then down and out
            tv = np.array([0.45 * side[k], -0.6, -0.65]); ref = np.array([0.0, 0.0, 1.0])
        else:
            tv = np.array([0.0, 0.0, -1.0]) + 0.15 * out_h[k]
            a_ = aimf(roots[k], B['th'][k]) if abs(B['th'][k]) < 1.2 else None
            if a_ is not None:        # in front of the ears: headed for the chest in front of the shoulder
                to = a_[0] - roots[k]
                tv = 0.5 * tv / np.linalg.norm(tv) + 0.5 * to / np.linalg.norm(to)
            ref = out_h[k]
        tang[k] = tv / np.linalg.norm(tv)
        d = ref - (ref @ tang[k]) * tang[k]
        d1[k] = d / np.linalg.norm(d)
    d2 = np.cross(tang, d1)
    frames = np.stack([d1, d2, tang], 2)
    lock_r = np.sqrt(nh * 0.035 ** 2 / PACKING)
    A = WAVE['amp_hh'] / MM; c = WAVE['lam_hh'] / MM / (2 * np.pi)
    fringe = B['layer'] == 3
    hand = np.where(B['sector'] % 2 == 0, 1.0, -1.0) * side * np.where(B['layer'] == 1, -1.0, 1.0)   # (SOURCED Wella: alternating;
    tau = np.where(fringe, 0.0, hand / math.sqrt(A * A + c * c))                                     #  mirrored left and right)
    psi0 = np.pi / 2 + np.where(fringe, 0.0, 0.4 * rng.standard_normal(nl))    # (the first bend is out from the head)
    phi = np.where(fringe, np.where(side > 0, 0.0, np.pi), psi0)
    Lb3 = TR.EI_HAIR / TR.W_HAIR

    def rest(s):
        grow = SF.sm(CURL_ON_MM[0], CURL_ON_MM[1], s)
        h = np.maximum(length[:, None] - s, 0.0)
        pre = 1.0 + h / (Lb3 * (2 * np.pi / (WAVE['lam_hh'] / MM)) ** 2)   # (wavy_flow's preload against the weight below)
        kh = gain * A / (A * A + c * c) * grow * pre
        kf = FRINGE_K[0] + (FRINGE_K[1] - FRINGE_K[0]) * np.clip(s / length[:, None], 0, 1)
        return np.where(fringe[:, None], kf, kh), tau, phi
    out = TR.solve(roots / MM, frames, length, nh, lock_r, head=coll, seed=seed, rest=rest, log=lambda t: log('  rods: ' + t))
    rep = dict(out['report'], lock_radius_mm_median=round(float(np.median(lock_r)), 1), length_mm_median=round(float(np.median(length))))
    log('locks %s' % rep)
    return dict(X=out['x'] * MM, R=out['R'], s=out['s'], tau=tau, psi0=psi0, length=length, lock_r=lock_r, report=rep)


COLS = {0: [(47, 111, 179), (29, 74, 128), (111, 163, 216)], 1: [(44, 156, 90), (122, 79, 201), (20, 120, 110)],
        2: [(194, 51, 122), (150, 30, 90)], 3: [(217, 138, 31), (180, 100, 10)]}


def draw(Fd, rods, head_pts, depth, path, views=((0, 4, 'front'), (40, 6, 'three quarter'), (90, 4, 'side'), (180, 4, 'back'), (0, 80, 'top')),
         every=6, px=330):
    """The field as lines over a clay head (the ponytail's sheet): each section's lines over the scalp in its colour,
    its outlet in red, and its lock below the outlet as a ribbon (its middle line and its two edges, so the turn shows)."""
    from PIL import Image, ImageDraw
    W, H = int(1.9 * px), int(2.5 * px)
    im = Image.new('RGB', (W * len(views), H + 40), (250, 249, 247))
    dr = ImageDraw.Draw(im)
    B = Fd['B']
    pc = head_pts[head_pts[:, 2] > -0.9]
    for v, (az, el, name) in enumerate(views):
        a, e = math.radians(az), math.radians(el)
        fwd = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
        right = np.cross([0, 0, 1.0], fwd); right /= np.linalg.norm(right)
        up = np.cross(fwd, right)

        def P(X):
            return np.c_[v * W + W / 2 + (X @ right) * px, 40 + H * 0.36 - (X @ up - 0.5) * px]

        def hid(X):
            t = np.linspace(0.015, 1.3, 24)[None, :, None]
            Q = (X[:, None] + fwd[None, None] * t).reshape(-1, 3)
            return (depth(Q) > 0.003).reshape(len(X), -1).any(1)
        nrm = pc - SF.CENTRE; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        sh = np.clip(0.74 + 0.26 * (nrm @ (fwd + 0.5 * up - 0.4 * right) / 1.2), 0.5, 1.0)
        vis = ~hid(pc + nrm * 0.004)
        for (x, y), s_ in zip(P(pc)[vis], sh[vis]):
            g = int(225 * s_); dr.ellipse((x - 2.5, y - 2.5, x + 2.5, y + 2.5), fill=(g, int(g * 0.98), int(g * 0.95)))
        items = []

        def add(X, col, w):
            h = hid(X); q = P(X); z = X @ fwd
            for j in range(len(X) - 1):
                if not (h[j] or h[j + 1]):
                    items.append((0.5 * (z[j] + z[j + 1]), tuple(q[j]), tuple(q[j + 1]), col, w))
        for i in range(0, len(Fd['line']), every):
            b = Fd['basin'][i]
            if b < 0:
                add(Fd['line'][i][::2], (150, 150, 150), 1); continue
            cs = COLS[int(B['layer'][b])]
            add(Fd['line'][i][::2] if len(Fd['line'][i]) > 4 else Fd['line'][i], cs[int(B['sector'][b]) % len(cs)], 1)
        for k in range(len(B['th'])):
            cs = COLS[int(B['layer'][k])]; col = cs[int(B['sector'][k]) % len(cs)]
            X, R, s = rods['X'][k], rods['R'][k], rods['s'][k]
            M = R.shape[0]
            last = int(min(M, math.ceil(rods['length'][k] / max(s[1], 1e-6))))
            psi = rods['psi0'][k] + rods['tau'][k] * s[:M]
            ew = np.cos(psi)[:, None] * R[:, :, 0] + np.sin(psi)[:, None] * R[:, :, 1]
            hw = B['half_mm'][k] * MM * (1 - 0.5 * (s[:M] / max(s[M], 1.0)) ** 2)[:, None]     # (drawing in to a point)
            add(X[:last + 1], col, 3)
            add((X[:M] + ew * hw)[:last], col, 1); add((X[:M] - ew * hw)[:last], col, 1)
            for j in range(0, last, 4):                                     # (rungs: the ribbon's width, turning)
                add(np.stack([X[j] - ew[j] * hw[j], X[j] + ew[j] * hw[j]]), col, 1)
            o = Fd['tgt'][Fd['basin'] == k]
            o = o[np.argsort(Fd['u'][Fd['basin'] == k])][::max(1, len(o) // 12)]
            add(o, (224, 32, 32), 3)
        for z, p0, p1, col, w in sorted(items, key=lambda t: t[0]):
            dr.line([p0, p1], fill=col, width=w)
        dr.text((v * W + 12, 12), name, fill=(0, 0, 0))
    im.save(path)


# ---------------------------------------------------------------------------------------------------------------
# Field v2 (John 2026-11-28 on v1: "read the recipe and do it again the hair is falling all over the place"). The
# recipe (docs/hair/ponytail-recipe.md): one sink per basin, strands keep rank, no line turns back, the fall is ONE
# shape with the S wave "laid on the middle line" so that it "moves every strand alike"; locks come later, inside it.
# v1 gave each of 36 sections its own free rod. Here the hair below the head is two falls a side, built so the rules
# hold by construction:
#   front fall  hair that leaves the head in front of FALL_SPLIT: it frames the face to the jaw, closes over the side
#               of the neck and lies on the chest in front of the shoulder (MEASURED: inner edge 0.2, outer 0.6)
#   back fall   the rest: over the back of the shoulder and down the back
# A line is (angle round the body, height): its angle moves from where it leaves the head to its place in the fall by
# a map that is monotonic in the angle (rank kept), its radius is the tent from the head to the body and then the body
# itself plus its depth in the stack, and the S wave is one pattern a side whose phase changes slowly round the head.
FALL_SPLIT = 2.20           # DRAFT: |theta| where the hair parts over the shoulder: well behind the ear, so that some of
                            # the back hair runs diagonally forward over the shoulder (John 2026-11-28; at 1.75 only the
                            # hair in front of the ear came forward, 38% of it)
FRONT_BAND = (0.55, 1.30)   # MEASURED: the front fall on the chest (x 0.2 to 0.6 from the midline at the collarbone)
BACK_BAND = (1.75, np.pi)   # John 2026-11-29: "these gaps need to be filled from the back", "the back flow ends right above the
                            # chest": the back fall comes round over the shoulders' tops, so from the front it stands behind the
                            # neck out to the side hair; its part over the shoulder is cut at SIDE_CUT_Z. Was (2.30, pi): down the
                            # back inside the shoulder blades, which left the space between neck and sides empty
FALL_THIN = (0.62, 0.70)    # John 2026-11-29: "hair is too thick". The innermost layer's share of the flare and of SHAPE_OUT (the outermost
                            # takes all): at (0.35, 0.45) the side fall was 62 mm through at the chin's height
INNER_LOCKS = dict(turn_z=(0.56, -0.25), loose=0.5, span=0.45, band=(0.22, 0.78))   # span DRAFT: how far behind the split the hair that comes forward is taken from
                            # (radians round the head); band MEASURED on the photo: the inner locks lie 0.25 HH from the middle
                            # beside the neck, 0.20 at the collarbone and 0.10 at their ends on the chest (z -0.74)
INNER_CLOSE = (0.5, 0.20)   # DRAFT: the falls on either side of the inner locks close over them: each takes this share of the
                            # span they left, over this height (HH) below the head. Without it the side view showed the neck in
                            # a wedge from the ear down, between the front fall and the back fall (round 52)
ON_TOP = dict(on=True, root_z=0.62, gap_mm=3.0, in_z=(0.50, 0.25), solve=True, columns=16, rows=48, across=1.0, order='back_first')   # John 2026-11-29: the back's forward slices come from above the
ON_TOP_HANG = dict(len_mm=380.0, seg_mm=5.0, every=8, passes=3000, gravity=0.05, bend=0.6, bend_tip=0.1, clear_mm=2.6, friction=0.6,
                   fill=0.05, fill_voxel_mm=6.5, voxel_mm=4.0, comb_dir=(0.0, -1.0, -0.5), comb=(0.6, 1200, 0.5), fan=(-0.15, 0.0), stick=0.05, cut_z=-0.76, hand=(0.28, -0.55, -0.45), sides=True, side_fan=(0.0, 0.0), free_y=-0.15, sweep=dict(frame=dict(y=-0.28, keep=0.25, drop=0.15, gap_mm=16.0), fall=dict(y=0.03, keep=0.25, drop=0.15), gap_mm=3.0, end_h=0.6, from_mm=35.0, turn=1.6, turn_a=1.2, by='angle'), layers=0.5, bang_z=None)
                            # the forward back section HUNG (solvers/hair/hang_rods.py). len_mm: its length below where it leaves
                            # the head (MEASURED on the photo: the chest locks end 0.74 head heights below the chin, z about
                            # -0.82; hung at 380 mm, then cut in one line at cut_z, the hem's own HEM_Z); fan: the comb's sideways draw, inner to outer; comb: its lower half drawn
                            # forward and down (comb_dir) by 0.6 steps a pass for 1200 passes, then let go; fill: the share of
                            # space loose styled hair takes (DRAFT); friction DRAFT
                            # occipital (root height, HH; the skull's centre is 0.56) and rest this far outside the front fall,
                            # eased in as they come round the shoulder (from in_z[0] to in_z[1])
FRONT_CUT_Z = -0.42         # John 2026-11-29: "make the sides longer", "cross the sides with the back locks": the front fall and the
                            # face frame end at the collarbone, over the back locks where those come across the shoulder. Was -0.12
                            # ("cut the sides so back can fall down properly", at the jaw: the back locks passed only under the
                            # sides' back edge), -0.45 ("cut blue to shoulder height"), before that -0.52
BACK_CUT_Z = -0.61          # MEASURED on the photo: the hair's ends on the chest (490 px: z -0.61)
SIDE_CUT_Z = -0.45          # the shoulder's height on the mannequin: where the side hair is cut
SIDE_CUT_A = (0.80, 1.20, 2.40, 2.75)   # DRAFT: the falls' places (angle round the body) cut to it: rising in over the front
                            # fall's outer part, full over the shoulder, out again behind it (the middle front and back long)
FAIR_MM = 25.0              # DRAFT: the course is faired over this length (half a bending length)
GATHER_Z = (0.50, -0.50)    # the falls start for their places at the cheek and ear and are there at the collarbone (John
                            # 2026-11-28: "twist more at the cheeks and ear section so it's less of a sharp turn in the chin
                            # and neck area"; from 0.30 the hair dropped straight past the ear and cut forward under the jaw)
FACE_KEEP = 1.15            # MEASURED (the photo's face crop): beside the face the hair's front edge is at the face's own
                            # outline, back by the ear (an earring shows): no hair lies on the cheek. The angle round the
                            # head of the cheekbone's back edge, just in front of the ear (the ear's middle is at 1.57)
FACE_KEEP_Z = (0.56, 0.20)  # the front edge swings back to it between the temple and the cheekbone (ghd, Sam Villa: the
                            # pieces by the face are dried and cut 'flowing away from the face')
STACK_MM = (1.5, 10.0)      # DRAFT: the fall's thickness: the innermost hair's stand-off and the outermost's
WAVE_ROOT_MM = (50.0, 130.0)  # the wave grows in along the hair from this far off its root to this far. RESEARCHED 2026-11-29 (John: "do
                            # it properly"): on 2B wavy hair "the roots are relatively straight, with a loose, defined S-shaped wave
                            # pattern starting above the mid-lengths and getting progressively stronger toward the ends" (Davines),
                            # "a few inches from roots", "slight body" at the roots (hair.com). Was (15, 60): a wave from 15 mm
                            # wiggled every hair on the scalp and John called it worse
WAVE_HEAD = (0.0, 1.0, 0.2)  # on the head: the wave's share ACROSS (none: a hair on the scalp does not swing side to side, it
                            # squiggled and bared the scalp), its share as LIFT off the scalp (the body at the crest), and the
                            # least radius a swing round the head is reckoned at
WAVE_OUT_Z = 0.57           # MEASURED on the photo 2026-11-29: the outline's first full bulge is at the temple, z 0.57 (was 0.46). John 2026-11-29: "begin the curve of the sides earlier, first curve begins around the temples". The
                            # height at which the sides' wave is first fully out (it was at the release, z 0.56, where the wave
                            # has no size yet, so the first curve seen was a whole wave lower, at the chin); it grows in from
                            # the release (WAVE start_z) to full by the cheekbone (full_z)
NAPE_HUG = (0.95, 0.55, 1.6, 0.8, 0.18)   # John 2026-12-01 (yes, close the hollow at the nape): the share of the gap
                            # over the neck closed for the innermost and the outermost layer, from the angle round the
                            # body (rad) over this range, and over this drop (HH) below where the hair leaves the head.
                            # STYLE. () to turn it off
BODY_AT_Z = -0.40           # where the tent from the head lands: the mannequin's shoulder (its neck is bare from the chin
                            # to z -0.3; the Warden's collar put the 'shoulder' at -0.15)


BANG_END = ((0.11, 0.60), (0.30, 0.44))   # where the bang's inner hair ends: |x| 0.11 over the brow's inner end (the first render
                            # at 0.17 left the middle of the forehead bare against the photo's narrow arch), and the outer
                            # MEASURED (face crop): where the bang's inner hair ends (|x|, z: the brow's outer
                            # half) and its outer hair (the temple, outside the eye's corner)
BANG_S = (0.06, 0.45, 0.05) # DRAFT: the S's handles: out from the root square to the part (HH), up from the end (a share of
                            # the hair's drop) and in from the end (HH): out, round and down, then out again
TRACE_IN = ((0.085, 0.757), (0.13, 0.612), (0.20, 0.50), (0.30, 0.42), (0.41, 0.385))   # (John's drawn line, 2026-11-29: 'the lines you drew are correct') # (John's line, 2026-11-29) # TRACED on the photo (|x| HH, z HH,
                            # the bang's inner edge from the hairline down to the brow's inner end; photo px (x - 262) / 232,
                            # (348 - y) / 232, both sides averaged)
TRACE_OUT = ((0.27, 0.72), (0.30, 0.62), (0.35, 0.52), (0.41, 0.455), (0.46, 0.43))   # (the old V's outer edge, bent out at the end) # the outer edge: out over the temple and down to the outer end
BANG_INNER = (0.4, 0.25)    # DRAFT: the innermost hair's first handle: this share of the sideways reach, and this share of its
                            # drop downward (the outermost: all sideways, none down)
BANG_SPAN = ((0.0, 0.45), (0.3, 0.95), (0.6, 1.0))   # where along the hair the arch rises, dips and flicks. GAUGED
                            # (flow_smooth, set hair, 35 mm brush): a 12 mm arch risen over the first quarter bent at 8.8 mm
                            # with 12% of the nodes under 17.5 mm; over the first half, 0.8% (and BANG_S[0] 0.10 to 0.06)


BANG_FLOW = True               # John 2026-11-28 'redraft bangs go back to flow': the fringe is the comb's own flow from its
                               # roots (lifted with the rest), not the traced sheet (bang_sheet, kept: BANG_FLOW = False)
BANG_BACK = 0.20            # HH
BANG_BEND = (0.035, 0.06, 0.25)   # DRAFT (HH out, HH up, the outermost lock's share)
BANG_RIBS, BANG_RIB_MM, BANG_FLICK_MM = 4, 4.0, 4.0   # DRAFT: locks across one side's bang, their depth, the ends' lift off the cheek
BANG_TAPER, BANG_RAG = 0.10, 0.22   # the lower edge's fall-off toward the sheet's two edges, and the ragged end (shares of the length)
BANG_FAIR = 3.0                # nodes (of k) the bang is faired over. GAUGED: rooted 66 mm back, unfaired, 2.2% of nodes
                               # bent tighter than the 35 mm brush (at the root and at the brow); faired over 3, 0.3%


BANG_3D = True              # John 2026-11-29: "get the bangs correct by using 3d flow solver where it's being pulled by the side
                            # along multiple axis". False: the two traced edges blended in the front view (TRACE_IN, TRACE_OUT)
BANG_AXES = dict(side0=0.10, side0u=0.55, side1=3.2, up=0.95, field=0.3, to=0.8, along=0.2)   # DRAFT: the pulls on a bang hair, as weights against gravity's 1:
                            # forward off the crown (dying over the first third), to the side (side0 from the root, growing
                            # by side1 toward the tip), and up at the tip (gravity cancelled by this share)
BANG_HOLD = (0.30, 0.55)    # DRAFT: the share of a bang hair's length held on the head, and where it is fully free
BANG_OVER_MM = 20.0
BANG_FULL, BANG_THICK_MM, BANG_ENV = 0.55, 6.0, 0.45   # DRAFT
BANG_DROP = (0.0, 0.12)      # DRAFT (HH): the bang leaves the outer surface from the hairline to this far below it
BANG_END_AT = 0.86           # the locks' tips: this share along the traced lines (past it the tips stood out beyond the side hair as spikes, 2026-11-29)
BANG_TRACED_FLOW = True      # the 3D flow steered along the traced lines in the front view (False: by BANG_AXES' weights)
BANG_CURL = (2.5, 60.0, 0.8)   # DRAFT: a lock's wave (mm), its wavelength (mm), and each hair's own wave (mm)
BANG_LAYER = (1.0, 1.0, 1.0, 1.0)   # DRAFT: each lock's length as a share of the flow's, from the part outward
BANG_LAYER_MM = 3.0                    # DRAFT: each lock lies this far over the next one out
BANG_LEN = (0.80, 0.66)     # DRAFT (HH): a bang hair's length, nearest the part and outermost (from the traced lines)


def _bang_march(root, surf, u, uc, sgn, k, side=None, front=None):
    """The bang as a flow in 3D. Every hair is marched from its root over the head: at each step its heading is the
    sum of the pulls on it (gravity down; forward, off the crown; to the side, growing along the hair, as a round brush
    draws a curtain bang away from the part; up at the tip, where the blow-dry turns the end), with the part normal to
    the head taken out so that the hair slides over the skin, and the step is then put back on the skin. The locks
    nearest the part are pulled most (BANG_BEND[2] the outermost's share). The sheet's stand-off, fairing and cut
    are bang_sheet's. Returns (m, k, 3)."""
    m = len(root)
    # (John 2026-11-29: "carve a few locks from the flow and force the ends to meet tips and layer bangs like the
    # picture". The flow is cut into BANG_RIBS locks by the roots' order; every hair of a lock has the lock's length
    # (its middle hair's), times the lock's layer (BANG_LAYER, the lock nearest the part shortest), so the locks end
    # one below the other; and over its last half each lock closes onto its mean line, fully, so its ends meet.)
    lk = np.minimum((u * BANG_RIBS).astype(int), BANG_RIBS - 1)
    lay = np.interp(lk / max(BANG_RIBS - 1, 1), np.linspace(0, 1, len(BANG_LAYER)), BANG_LAYER)
    ds = ((BANG_LEN[0] + (BANG_LEN[1] - BANG_LEN[0]) * uc) * lay / (k - 1))[:, None]
    inner = 1 - (1 - BANG_BEND[2]) * uc
    P = np.zeros((m, k, 3)); p = root.astype(float).copy(); P[:, 0] = p
    lkh = np.arange(m)
    for j in range(1, k):
        t = (j - 0.5) / (k - 1)
        q = p - SF.CENTRE; n = q / np.linalg.norm(q, axis=1, keepdims=True)
        # the pulls seen from the front: gravity down (let go at the tip by 'up') and the pull to the side, which
        # grows along the hair. The hair lies on the head, so its heading front to back is whatever keeps it on the
        # skin: over the crown that is forward, on the forehead down, at the temple back.
        down = 1 - BANG_AXES['up'] * inner * SF.sm(0.72, 1.0, t) ** 2
        # (John 2026-11-29: "research how to get the bell shape forehead, right now it's a triangle". The cut: a
        # triangle section, "the middle is the shortest, and either end is longer resembling an umbrella effect" (Sam
        # Villa, twist cut fringe); the dry: a small round brush, "twist your wrist and curl the ends" (same), "that
        # perfect sweeping motion on the ends" (Brad Mondo, Stylist). So the hair at the part is short, comes down the
        # forehead nearly straight and turns out only in its curled end, at the brow: the bare forehead between the
        # two sides is narrow above and flares at the brow, a bell. A steady pull to the side from the root gave
        # straight diagonals: a triangle. side0: the pull on the forehead, small at the part and growing outward
        # (side0u); side1: the curl of the end, over the last 40%.)
        sx = sgn * ((BANG_AXES['side0'] + BANG_AXES['side0u'] * uc) * SF.sm(0.0, 0.2, t)
                    + BANG_AXES['side1'] * inner * SF.sm(0.58, 0.97, t) ** 1.3)
        ny = np.where(np.abs(n[:, 1]) < 0.15, -0.15, n[:, 1])
        d = np.c_[sx, np.clip(-(sx * n[:, 0] - down * n[:, 2]) / ny, -3.0, 3.0), -down]
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        step = ds
        if front is not None:
            # (John 2026-11-29, of round 12's traced sheet: "you got it right here". Seen from the front the flow
            # is steered along the traced lines (TRACE_IN, TRACE_OUT, blended across the sheet): each step advances by
            # the traced line's own step in x and z, and its depth is still solved on the head. The pulls above are
            # then the traced field's, not weights.)
            fx = sgn * (front[lkh, j, 0] - front[lkh, j - 1, 0]); fz = front[lkh, j, 1] - front[lkh, j - 1, 1]
            fl = np.hypot(fx, fz)
            d = np.c_[fx, np.clip(-(fx * n[:, 0] + fz * n[:, 2]) / ny, -3.0 * fl, 3.0 * fl), fz]
            step = np.linalg.norm(d, axis=1, keepdims=True)
            d /= np.maximum(step, 1e-9)
        if side is not None:
            # (the side field: the hair beside the bang where it leaves the head at the temple. Toward its end the
            # bang is drawn to that hair (BANG_AXES['to']) and along its heading (BANG_AXES['along']), in all three
            # axes, so the ends turn into the side hair's flow.)
            g = BANG_AXES['field'] * SF.sm(0.5, 1.0, t)
            dist, ix = side[0].query(p, k=12)
            to = side[1][ix].mean(1) - p
            to /= np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1e-6)
            al = side[2][ix].mean(1); al /= np.maximum(np.linalg.norm(al, axis=1, keepdims=True), 1e-6)
            al[:, 2] *= down[:, None][:, 0]                                # (the tip's lift is kept)
            d = d + g * (BANG_AXES['to'] * to + BANG_AXES['along'] * al)
        d = d - (d * n).sum(1, keepdims=True) * n
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        p = p + d * step
        q = p - SF.CENTRE; r = np.linalg.norm(q, axis=1, keepdims=True); U = q / r
        # (toward its end the bang rides over the side hair, BANG_OVER_MM off the skin: on the bare skin it could not
        # reach the photo's width, the head being narrower than the hair)
        p = SF.CENTRE + U * (surf.radius(U)[:, None] + (1.0 + BANG_OVER_MM * SF.sm(0.45, 0.9, t)) * MM)
        P[:, j] = p
    # (John 2026-11-29: "you need natural hair curl as well". Hair is not drawn with a ruler: each lock carries its own
    # slow wave across its length (BANG_CURL: mm, wavelength mm) and each hair a smaller one of its own, from the root
    # out. Radius of the lock's wave: wavelength^2 / (4 pi^2 amplitude), kept over the 17.5 mm of a set fringe.)
    rc = np.random.default_rng(17)
    seg = np.diff(P, axis=1); sarc = np.c_[np.zeros(m), np.cumsum(np.linalg.norm(seg, axis=2), axis=1)] / MM
    tan = np.gradient(P, axis=1); tan /= np.maximum(np.linalg.norm(tan, axis=2, keepdims=True), 1e-9)
    nrm = P - SF.CENTRE; nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    lat = np.cross(tan, nrm); lat /= np.maximum(np.linalg.norm(lat, axis=2, keepdims=True), 1e-9)
    tt_ = np.linspace(0, 1, k)[None, :]
    phl = rc.uniform(0, 2 * np.pi, BANG_RIBS)[lk][:, None]; lml = (BANG_CURL[1] * rc.uniform(0.85, 1.15, BANG_RIBS))[lk][:, None]
    wv = BANG_CURL[0] * np.sin(2 * np.pi * sarc / lml + phl) * SF.sm(0.1, 0.4, tt_)
    wv = wv + BANG_CURL[2] * np.sin(2 * np.pi * sarc / (0.6 * lml) + rc.uniform(0, 2 * np.pi, (m, 1))) * SF.sm(0.05, 0.3, tt_)
    P = P + lat * (wv * MM)[..., None]
    # (each lock draws to a tip: its hairs move onto the lock's mean line over the last 45%)
    # (John 2026-11-29: "keep the ends same, increase thickness overall of each lock": the lock keeps its full width to
    # BANG_FULL of its length and closes to the same tip from there)
    w = (BANG_TIP * SF.sm(BANG_FULL, BANG_END_AT, np.linspace(0, 1, k)))[None, :, None]
    for j in range(BANG_RIBS):
        mm = lk == j
        if mm.sum() > 1:
            P[mm] = P[mm] + (P[mm].mean(0, keepdims=True) - P[mm]) * w
    return P


def bang_sheet(root, surf, seed=3, k=44, side=None):
    """One side's bang as ONE smooth surface (John 2026-11-28: "build the bangs as one smooth shape that produces that s
    curve in the picture"). The surface is S(u, t): u across it (0 the hair nearest the part, 1 the outermost, by the
    roots' order, so the order is kept) and t along the hair. Seen from the front every hair is a cubic that leaves its
    root heading down, runs out to the side and arrives at its end heading down again: an S. Its ends lie on the measured
    line from the brow to the temple. Out of the face it follows the skin at a stand-off that is the same smooth
    function of t for every hair: the arch off the root, in over the forehead, the flick at the end (FRINGE_ARCH_MM).
    root (m, 3), all on one side. Returns a list of (k, 3)."""
    rng = np.random.default_rng(seed)
    m = len(root)
    sgn = 1.0 if np.median(root[:, 0]) >= 0 else -1.0
    u = np.argsort(np.argsort(np.abs(root[:, 0]))) / max(m - 1, 1)
    t = np.linspace(0, 1, k)[None, :]
    # (John 2026-11-28: "trace the smooth curve compared to our trapezoidal". The bang's inner edge and its outer edge are
    # traced on the photo (TRACE_IN, TRACE_OUT: the bare forehead is an arch, narrow and rounded at the hairline and
    # then straight down, not the V the cubic gave) and every hair is the blend of the two curves by its place across
    # the sheet, held at its own root and eased onto the blend over the first 40% of its length. The ends then lie on
    # the line between the two traced ends, the photo's lower edge, which is nearly straight.)
    from scipy.interpolate import CubicSpline

    def curve(pts, tt_):
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        return CubicSpline(d / d[-1], pts, bc_type='natural')(tt_)
    a_ = np.abs(root[:, 0]); r_in = root[np.argmin(a_)]; r_out = root[np.argmax(a_)]
    cin = curve(np.r_[[[abs(r_in[0]), r_in[2]]], np.array(TRACE_IN)], t[0])
    cout = curve(np.r_[[[abs(r_out[0]), r_out[2]]], np.array(TRACE_OUT)], t[0])
    # (each of the BANG_RIBS locks draws to a tip: its hairs move onto the lock's centre line over the last 45%)
    vr = (u * BANG_RIBS) % 1.0 - 0.5
    uc = np.clip((np.floor(u * BANG_RIBS) + 0.5) / BANG_RIBS, 0, 1)
    u2 = (u[:, None] + (uc - u)[:, None] * BANG_TIP * SF.sm(0.55, 1.0, t[0])[None, :])[..., None]
    B = (1 - u2) * cin[None] + u2 * cout[None]
    # (John 2026-11-29: "inside locks bend more than outside ones". Each lock's end turns out and up by BANG_BEND
    # (HH), in full for the lock nearest the part and falling to BANG_BEND[2] of it for the outermost.)
    bend = ((1 - (1 - BANG_BEND[2]) * uc)[:, None] * SF.sm(0.55, 1.0, t[0])[None, :] ** 2)
    B = B + bend[..., None] * np.array([BANG_BEND[0], BANG_BEND[1]])[None, None, :]
    B = B + (np.c_[np.abs(root[:, 0]), root[:, 2]] - B[:, 0])[:, None, :] * (1 - SF.sm(0.0, 0.4, t[0]))[None, :, None]
    X = sgn * B[..., 0]; Z = B[..., 1]
    # the skin in front at each (x, z): bisection on y
    lo = np.full(X.shape, -0.75); hi = np.full(X.shape, SF.CENTRE[1])
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        q = np.stack([X, mid, Z], -1).reshape(-1, 3) - SF.CENTRE
        r = np.linalg.norm(q, axis=1)
        inside = (r < surf.radius(q / r[:, None])).reshape(X.shape)
        hi = np.where(inside, mid, hi); lo = np.where(inside, lo, mid)
    # (where a traced line runs out past the head's outline there is no skin in front of it and the search fell back
    # to the head's centre: the ends wrapped round to the ear and showed from behind. Seen 2026-11-29 in the side and
    # back views. The sheet stays in front of the temple: no farther back than BANG_BACK in front of the centre.)
    P = np.stack([X, np.minimum(0.5 * (lo + hi), SF.CENTRE[1] - BANG_BACK), Z], -1)
    if BANG_3D:
        B0 = (1 - u)[:, None, None] * cin[None] + u[:, None, None] * cout[None]
        B0 = B0 + (np.c_[np.abs(root[:, 0]), root[:, 2]] - B0[:, 0])[:, None, :] * (1 - SF.sm(0.0, 0.4, t[0]))[None, :, None]
        P = _bang_march(root, surf, u, uc, sgn, k, side, front=B0 if BANG_TRACED_FLOW else None)
        P = np.array([_stand_at_part(p_) for p_ in P])                  # (stood up at the part, as the hair beside it)
    # (the stand-off is measured from a skin eased along the hair, so the sheet bridges the brow and does not dip)
    from scipy.ndimage import gaussian_filter1d
    q = P - SF.CENTRE
    from scipy.ndimage import maximum_filter1d
    r = gaussian_filter1d(maximum_filter1d(np.linalg.norm(q, axis=2), 9, axis=1, mode='nearest'), 4.0, axis=1, mode='nearest')
    U = q / np.linalg.norm(q, axis=2, keepdims=True)
    tt = t[0]
    # (John 2026-11-28: "bangs need to begin from roots and be lifted as well". The bang is part of the same hair: it
    # leaves its root on the same arc as the hair behind it, at an angle and over at one bend, up to FRINGE_ARCH_MM[0]
    # under the outer surface, and from there comes down over the forehead to FRINGE_ARCH_MM[1] off the brow.)
    rise = 1 - (1 - np.clip(tt / BANG_SPAN[0][1], 0, 1)) ** 2
    down = SF.sm(*BANG_SPAN[1], tt)
    lift = (1.0 + FRINGE_ARCH_MM[0] * rise * (1 - down) + FRINGE_ARCH_MM[1] * down)[None, :] * MM
    if BANG_3D:
        # (John 2026-11-29: "fix the crown, the root lift does not agree with the bangs' root lift, it causes ridges on
        # the head". The bang rose to 22 mm over the first 45% of its length, about 80 mm; the hair beside it rises to
        # the one outer surface (ENV_MM by height) over ROOT_RISE_MM, 36 mm: two surfaces side by side with a step
        # between. The bang now leaves its root on the same arc to the same surface (at BANG_ENV of its height, the
        # middle of the layers beside it), and comes down from it to the forehead as before.)
        s_mm = np.c_[np.zeros(m), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), axis=1)] / MM
        capz = (ENV_MM[0] + (ENV_MM[1] - ENV_MM[0]) * SF.sm(*ENV_Z, P[..., 2])) * BANG_ENV
        capz = capz * (PART_DIP + (1 - PART_DIP) * SF.sm(0.0, PART_WIDE_MM, np.abs(P[..., 0]) / MM))
        scalp_lift = (LIFT_MM[0] + capz * (1 - (1 - np.minimum(s_mm / ROOT_RISE_MM, 1.0)) ** 2)) * MM
        lift = np.full((m, k), FRINGE_ARCH_MM[1] * MM)
    lift = lift + (FRINGE_ARCH_MM[2] * SF.sm(*BANG_SPAN[2], tt))[None, :] * (1 - 0.85 * u)[:, None] * MM
    lift = lift - (0.6 * FRINGE_ARCH_MM[1] * SF.sm(0.5, 1.0, tt))[None, :] * u[:, None] * MM
    lift = lift + ((BANG_THICK_MM if BANG_3D else 3.0) * rng.random(m))[:, None] * MM * (SF.sm(0.0, 0.3, tt) * (1 - SF.sm(0.6, 1.0, tt) * (1.0 if BANG_3D else 0.0)))[None, :]     # (its thickness: 3 mm, closing at a 3D lock's tip)
    if BANG_3D:                                                          # (the layers: each lock over the next one out)
        lk_ = np.minimum((u * BANG_RIBS).astype(int), BANG_RIBS - 1)
        lift = lift + (BANG_LAYER_MM * (BANG_RIBS - 1 - lk_))[:, None] * MM * SF.sm(0.2, 0.5, tt)[None, :]
    # (John 2026-11-29: "the lines you drew are correct but the render is flat ... the inflection near the ends and
    # it's bending up". Seen from the front the lines were right, but the sheet lay at one stand-off, a plate: now it is
    # ribbed across into BANG_RIBS locks (each a lit crest and a dark crease, BANG_RIB_MM deep, growing from the root),
    # and past the inflection the ends lift off the cheek by BANG_FLICK_MM, the outward bend carried into depth.)
    rib = 0.5 - 0.5 * np.cos(2 * np.pi * BANG_RIBS * u)
    lift = lift + (BANG_RIB_MM * rib)[:, None] * MM * SF.sm(0.05, 0.45, tt)[None, :]
    lift = lift + (BANG_FLICK_MM * SF.sm(0.62, 1.0, tt) ** 2)[None, :] * MM
    if BANG_3D:
        # (John 2026-11-29, circling where the bang meets the side hair: "get the joint correct". The bang came down
        # off the outer surface by its length, from 30% along, while still over the scalp, so along the joint it lay
        # under the hair beside it: 9.5 mm at the median (tools/gauges/hair/crown_step.py), a crease with a shadow in
        # it. It now stays on the outer surface, at the depth of its place in the hair (BANG_ENV to 1 of the height,
        # as the layers beside it), for as long as it is over the scalp, and comes down to the forehead only past the
        # hairline: over BANG_DROP below the lowest root at its distance from the part.)
        ax_ = np.abs(root[:, 0]); o_ = np.argsort(ax_)
        nb = max(4, m // 25)
        hx = np.array([ax_[o_[i:i + nb]].mean() for i in range(0, m - nb + 1, nb)])
        hz = np.array([root[o_[i:i + nb], 2].min() for i in range(0, m - nb + 1, nb)])
        hl = np.interp(np.abs(P[..., 0]), hx, hz)
        dn2 = np.maximum.accumulate(SF.sm(hl + BANG_DROP[0], hl - BANG_DROP[1], P[..., 2]), axis=1)
        dep = BANG_ENV + (1 - BANG_ENV) * rng.random(m)[:, None]
        lift = scalp_lift * dep / BANG_ENV * (1 - dn2) + lift * dn2
    P = SF.CENTRE + U * (r + lift)[:, :, None]
    # (faired along the hair over BANG_FAIR nodes, the root held, as the falls are: a bang rooted far back runs over the
    # top of the head, where the front projection's cubic and the stand-off's turns meet in corners tighter than the
    # brush. Then kept a millimetre off the skin.)
    if BANG_FAIR > 0:
        Ps = gaussian_filter1d(P, BANG_FAIR, axis=1, mode='nearest')
        hold = np.exp(-np.arange(k) / max(BANG_FAIR, 1.0))[None, :, None]
        P = Ps + (P[:, :1] - Ps[:, :1]) * hold
        q = P - SF.CENTRE; rr = np.linalg.norm(q, axis=2)
        Uq = q / rr[:, :, None]
        sk = surf.radius(Uq.reshape(-1, 3)).reshape(rr.shape) + 1.0 * MM
        P = SF.CENTRE + Uq * np.maximum(rr, sk)[:, :, None]
        if BANG_3D:
            # (John 2026-11-29: "the bangs should begin with the same roots as everywhere else". The fairing along
            # the hair had flattened the root's arc: the bang reached 10 mm over the skull 20 mm from its root, the hair
            # beside it 15 mm (measured). Over the scalp the bang's height is put back to the falls' own law after
            # the fairing: the same arc off the root (ROOT_RISE_MM) to the same surface (ENV_MM), at the same spread of
            # depths under it (0.45 to 1, as build's layers).)
            P = SF.CENTRE + Uq * (np.maximum(rr, sk) * dn2 + (sk - 1.0 * MM + lift) * (1 - dn2))[:, :, None]
    # (John 2026-11-28: "edges are not curved, the ends should taper off". The lower edge is a curve, longest in the
    # middle of the sheet and shorter toward both edges (BANG_TAPER), the ends cut ragged so they thin out.)
    cut = (k * (1 - BANG_TAPER * (2 * u - 1) ** 2 - BANG_RAG * np.abs(2 * vr) * (0.6 + 0.4 * rng.random(m)))).astype(int)
    if BANG_3D:                                                          # (a lock's hairs end together, at its tip)
        cut = (np.full(m, k) * BANG_END_AT).astype(int) + 1 - (2 * rng.random(m)).astype(int)
    return [P[i, :max(cut[i], 4)] for i in range(m)]


def body_radius(depth, nth=128, zs=None):
    """The head's and body's radius from the vertical axis by angle and height (the outermost solid along each ray),
    eased round the body so that hair bridges hollows. Returns (th, z, R)."""
    from scipy.ndimage import maximum_filter1d, gaussian_filter
    zs = np.arange(0.62, -1.0, -0.02) if zs is None else zs
    th = np.linspace(-np.pi, np.pi, nth, endpoint=False)
    rr = np.arange(0.95, 0.02, -0.005)
    T, Z, Rr = np.meshgrid(th, zs, rr, indexing='ij')
    X = np.stack([SF.AXIS[0] + Rr * np.sin(T), SF.AXIS[1] - Rr * np.cos(T), Z], -1).reshape(-1, 3)
    ins = (depth(X) > 0).reshape(T.shape)
    first = np.argmax(ins, axis=2)
    R = np.where(ins.any(2), rr[first], 0.05)
    R = maximum_filter1d(R, 5, axis=0, mode='wrap')
    R = gaussian_filter(R, (2.0, 1.0), mode=('wrap', 'nearest'))
    return th, zs, R


def _join(p, j, half=14, sig=4.0):
    """The line faired where it leaves the head (node j): the nodes within `half` of it are drawn to their smoothed
    places, most at j, none at the window's ends, so the scalp line runs into the fall with no corner."""
    from scipy.ndimage import gaussian_filter1d
    a, b = max(j - half, 1), min(j + half, len(p) - 1)
    if b - a < 4:
        return p
    sm_ = gaussian_filter1d(p, sig, axis=0, mode='nearest')
    w = np.clip(1 - np.abs(np.arange(a, b) - j) / half, 0, 1)[:, None]
    q = p.copy(); q[a:b] = p[a:b] + w * w * (3 - 2 * w) * (sm_[a:b] - p[a:b])
    return q


HEAD_FAIR = 2.5             # nodes (2.5 mm each) the comb on the head is faired over


def _fair_head(p, surf):
    from scipy.ndimage import gaussian_filter1d
    if len(p) < 5:
        return p
    # (the root is pinned and nothing else: a hold that fades over a few nodes keeps the corner at the root, where the
    # first step runs along the skin and the lift then turns it out. The line is reflected through the root before
    # filtering, so the faired line still starts at it with the direction of the lines after it.)
    ext = np.r_[2 * p[0] - p[1:8][::-1], p]
    q = gaussian_filter1d(ext, HEAD_FAIR, axis=0, mode='nearest')[7:]
    q = q + (p[0] - q[0]) * np.exp(-np.arange(len(p)) / 1.0)[:, None]
    d = q - SF.CENTRE; r = np.linalg.norm(d, axis=1); U = d / r[:, None]
    floor = surf.radius(U) + LIFT_MM[0] * MM * (np.arange(len(p)) > 0)
    return SF.CENTRE + U * np.maximum(r, floor)[:, None]


ROOT_ARC_MM = 22.0          # DRAFT: the run along the skin over which a root stands and turns over ("the first inch of each section")
# THE ROOT, redrafted (John 2026-11-29: "read how to do roots properly, right now it looks flat"; "redraft from roots").
# What the sources say:
#   the section is held square to the head: "Overdirect each section to a 90-degree angle" (Behind the Chair, 3
#     volumizing blowout tips); "hold the hair straight up from the scalp or straight-out from the sides" (Dummies,
#     controlling the volume of your hair); "Lift up and slightly forward at the root", the brush "under the root for
#     lift", over "the first inch of each section" (ROZ, how to do a blowout)
#   flat is the opposite hold: "For a smoother, flatter top, blow-drying the hair in the exact direction of the style"
#     (Dummies). That was this solver: every root set off along the skin in its comb direction and gained height as it
#     ran, leaving at 47 to 68 degrees and already travelling
#   the tools: lift is "a target Angle" at the root (Houdini Guide Groom, Lift); where the brush falls short, a root
#     segment is put in along "the closest normal of the skin" (SideFX forum, separate root lift)
# So a root LEAVES ALONG THE SKIN'S NORMAL, 90 degrees, with no travel, and turns over through a quarter turn onto the
# hair's outer surface: run u = a (1 - cos f), height h = T sin f, f from 0 to a quarter turn, a = ROOT_ARC_MM along the
# skin and T the surface's height where the hair arrives. The comb's course over the skin is kept; only the first a mm
# of each line is rebuilt, on the same nodes.


def _root_arc(p, surf, hand_i):
    if hand_i < 0:
        hand_i = len(p) - 1
    if len(p) < 8 or hand_i < 6:
        return p
    d = p - SF.CENTRE; r = np.linalg.norm(d, axis=1); U = d / r[:, None]
    sk = surf.radius(U)
    foot = SF.CENTRE + U * sk[:, None]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(foot, axis=0), axis=1))] / MM
    lim = min(hand_i, len(p) - 1)
    J = int(np.searchsorted(s[:lim + 1], ROOT_ARC_MM))
    if J < 4 or J > lim:
        return p
    a = s[J]; T = r[J] - sk[J]; h0 = r[0] - sk[0]
    f = np.linspace(0, 0.5 * np.pi, J + 1)
    u = a * (1 - np.cos(f))
    Un = np.c_[[np.interp(u, s[:J + 1], U[:J + 1, c]) for c in range(3)]].T
    Un /= np.linalg.norm(Un, axis=1, keepdims=True)
    q = p.copy()
    q[:J + 1] = SF.CENTRE + Un * (surf.radius(Un) + h0 + (T - h0) * np.sin(f))[:, None]
    return q


FRINGE_SOLVE = False          # the fringe by the endpoint solver (below); False: the comb's own lines with FRINGE_CURL
FRINGE_ENDS = ((0.24, 0.53), (0.34, 0.41))   # MEASURED on the photo (2026-11-29, John: "it should end at the cheeks like in the picture"; was ((0.20, 0.53), (0.44, 0.47)), out past the face): where the fringe's ends lie, from the
                             # innermost hair's (distance from the middle, height z) to the outermost's: along the brow to the temple
FRINGE_END_DIR = (50.0, 72.0)   # MEASURED on the photo, innermost to outermost; was 4.0, level, which ran every end along the end edge into one cusp.         # degrees below level that an end arrives, heading out (the drawn lines' flat tails)
FRINGE_M = (95.0, 1.0)       # RETIRED with the sheet solver: the pinned step at each edge is the column's own spacing
FRINGE_WAIST = (0.13, 0.27, 0.62, 0.55, 0.03)  # TRACED on John's drawn lines: the waist's distance from the middle (innermost hair,
                             # outermost), its height z; DRAFT: its place along the line (a share) and how hard the line is drawn to it
FRINGE_FLICK_MM, FRINGE_FLICK_DEG = 3.0, 8.0    # DRAFT: the ends stand this far off the face and leave it at this angle
FRINGE_ON_HEAD, FRINGE_BACK = 0.27, 0.6   # DRAFT (HH; a slope)
FRINGE_CLEAR_MM = (2.0, 6.0)  # the fringe's stand-off from the skin: the innermost layer's, and what the outermost adds


FRINGE_FROM_BLUE = True      # the sheet's origin is the front fall's lines nearest the forehead (John 2026-11-29), not the fringe's own roots


FRINGE_ORIGIN_BACK = 0.5     # DRAFT: a step back along the part counts this much of a step away from it
FRINGE_BELL = ((0.004, 0.830), (0.025, 0.790), (0.045, 0.750), (0.084, 0.698), (0.108, 0.646), (0.140, 0.593), (0.185, 0.550))
FRINGE_BELL_W = 0.06
FRINGE_CUT = 0.85            # the bangs are cut at this share of the sheet (John 2026-11-30, "the tufts below the roots"): the
                             # sheet's last 15% bunches onto its pinned end edge and turns back toward the ear, DRAWN; every
                             # tip there pointed its own way, and those were the tufts. The same lesson as BANG_END_AT (2026-11-29)
BANG_OVER = dict(on=False, gap_mm=2.0, reach_mm=6.0, fair=3.0)   # DRAFT: the bangs lie this far over the hair under them (see field2)         # DRAFT: the weight each bell point holds the sheet with
# MEASURED on the photo (2026-11-30, John: "the forehead should have a bell shape"): the bare forehead's half-width at each
# height under the bangs, (half-width, z) in HH, from the photo scaled by the pupils (80 px apart = 0.28 HH, pupil row = z
# 0.532). The bangs close over the middle down to z 0.83, open as a rounded top, run nearly straight down past the inner
# brows (0.11 to 0.14 between z 0.65 and 0.59) and flare out to the cheekbones: a bell. Before, the sheet was held only at
# the apex and the waist, and its inner edge ran as a pointed arch: 0.01 wide at z 0.75 (photo 0.045), 0.19 at z 0.59 (photo
# 0.14), MEASURED by the solid-hair gauge. The innermost column runs through these points; the outer columns keep their
# place between them and the outer curve (FRINGE_APEX, FRINGE_WAIST, FRINGE_ENDS' outermost values).
FRINGE_APEX = (0.0, 0.15, 0.875, 0.25, 0.1)   # MEASURED on the photo: the two sides meet at the middle of the hairline (z 0.875)
                             # (innermost, outermost, height z); DRAFT: its share along the line, the weight


def _blue_origin(paths, hand, kind, sd, m, surf):
    """The m lines of the front fall (blue in the flow diagram) whose roots lie nearest the forehead on side sd: their roots
    and the direction each leaves in (root to its 5th node, over the skin)."""
    cand = [i for i in range(len(paths)) if kind[i] == 0 and hand[i] >= 0 and paths[i][0, 0] * sd > 0
            and abs(SF.theta(paths[i][:1])[0]) < FALL_SPLIT]
    # (nearest the forehead ALONG THE PART: the furthest forward alone sat 17 to 25 mm either side of it, so the two sides
    # began apart and the opening's top was square; the photo's sides begin together at the part. John 2026-11-29)
    yf = min(paths[i][0, 1] for i in cand if abs(paths[i][0, 0]) < 0.03)
    cand = sorted(cand, key=lambda i: abs(paths[i][0, 0]) + FRINGE_ORIGIN_BACK * max(paths[i][0, 1] - yf, 0.0))[:m]
    R = np.array([paths[i][0] for i in cand])
    T = np.array([paths[i][min(5, len(paths[i]) - 1)] - paths[i][0] for i in cand])
    return R, T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)


# (fringe was (22.0, 75.0): the last 22 mm of every bang turned 75 degrees out and up, which stood the tips out level from
# the forehead and the temples. DRAWN 2026-11-30: these were "the tufts below the roots" John asked about, and the tuft
# on the forehead in the side view. The photo's bang ends lift only slightly off the cheekbone: 18 degrees.)
# (John 2026-11-30: "your new bangs are worse". With the flick cut to 18 degrees out of the face the bangs lay down as one
# smooth curtain over the eyes' outer corners, with no ends of their own. MEASURED on the photo: each bang runs down
# beside the eye and its last 25 to 30 mm sweeps out across the cheekbone toward the ear, about 50 degrees, in the plane
# of the face, not out of it. fringe_side: that sweep, across the face.)
FRINGE_SIDE_FLICK = (30.0, 0.0)    # OFF: at 40 (and 50) the ends poked level out of the side hair at the eye's corner as
                                   # spikes, RENDERED 2026-11-30 r112: the bangs run under the face frame, so their ends have
                                   # nowhere to sweep
TIP_FLICK = dict(fringe=(22.0, 18.0), fall=(45.0, 110.0), side=(25.0, 40.0))   # side: John 2026-11-29 cut the sides at the jaw, and the fall's 110 deg flick stood their ends out level as wings. DRAFT (John 2026-11-29: "add a final upward bend to the bangs and the
                             # sides and back"): the length of the tip that bends (mm) and how far it turns (degrees), out from the
                             # head and up. The fall's tip, hanging straight down, ends 20 degrees above level


def _tip_flick(l, mm, deg, side=False):
    """The line's last mm bent out from the head and upward by deg in all, at one even curvature (a radius of mm / the
    angle): each segment of the tip is turned about the axis square to the tip's own direction and the outward level
    direction there, and the tip is laid out again from where the bend begins."""
    if len(l) < 6 or deg <= 0:
        return l
    seg = np.diff(l, axis=0); ln = np.linalg.norm(seg, axis=1)
    back = (np.cumsum(ln[::-1])[::-1] - ln) / MM                         # (each segment's start, measured back from the tip)
    j0 = int(np.argmax(back + ln / MM <= mm)) if (back + ln / MM <= mm).any() else len(seg)
    if len(seg) - j0 < 3:
        return l
    d0 = seg[j0] / max(ln[j0], 1e-12)
    w = np.r_[l[-1, :2] - SF.AXIS[:2], 0.0]; w /= max(np.linalg.norm(w), 1e-9)
    if side:                                       # (toward the side of the face, across it, not out from it)
        w = np.array([np.sign(l[-1, 0] - SF.AXIS[0]) or 1.0, 0.0, 0.0])
    ax = np.cross(d0, w); na = np.linalg.norm(ax)
    if na < 1e-6:
        return l
    ax /= na
    th = np.radians(deg) * (np.arange(1, len(seg) - j0 + 1) / (len(seg) - j0))
    out = l.copy(); q = l[j0].copy()
    for k_, t_ in enumerate(th):
        v = seg[j0 + k_]
        v = v * np.cos(t_) + np.cross(ax, v) * np.sin(t_) + ax * (ax @ v) * (1 - np.cos(t_))
        q = q + v; out[j0 + k_ + 1] = q
    return out


def _solver_src():
    d_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solvers', 'hair')
    return open(os.path.join(d_, 'endpoint_flow.py')).read() + open(os.path.join(d_, 'sheet_flow.py')).read()


def _on_front(xs, zs, surf, clr):
    """The point on the head's front under (x, z), stood clr off the skin: found walking back from in front of the face."""
    n = len(xs); clr = np.broadcast_to(clr, (n,))
    ys = np.linspace(-0.55, 0.06, 62)
    G = np.stack([np.c_[xs, np.full(n, y_), zs] for y_ in ys], 1)
    dG = G - SF.CENTRE; rG = np.linalg.norm(dG, axis=2); UG = dG / rG[..., None]
    f = rG - (surf.radius(UG.reshape(-1, 3)).reshape(n, -1) + clr[:, None])
    hit = f <= 0
    j = np.where(hit.any(1), hit.argmax(1), f.argmin(1))
    j0 = np.maximum(j - 1, 0); ar = np.arange(n)
    w_ = np.where(hit.any(1) & (j > 0), f[ar, j0] / np.maximum(f[ar, j0] - f[ar, j], 1e-9), 0.0)
    return np.c_[xs, ys[j0] + (ys[j] - ys[j0]) * w_, zs]


FRINGE_SHEET = dict(columns=20, across=1.0, root_fade=0.5, layer_in=0.15)   # DRAFT: the sheet's columns, the weight of bending across the
                             # hairs, the share of the length over which a hair's own root joins the sheet, and where its layer's depth is full


def fringe_flow(root, layer, surf, sd, seed=3, log=print, origin=None):
    """One side's fringe as ONE SURFACE in 3D (John 2026-11-29: "you need a 3d solver, treat bangs as surfaces"), with its
    hairs as lines on it. The surface's root edge is the fringe's roots gathered by their order from the part outward
    (each column the mean root of its share, leaving along the skin's normal); its end edge is FRINGE_ENDS, stood
    FRINGE_FLICK_MM off the face; its waist is FRINGE_WAIST. solvers/hair/sheet_flow.py finds the surface of least
    bending along and across, kept off the skin. A hair is the sheet's line at its own place across it, joined from its
    own root over the first FRINGE_SHEET['root_fade'] of its length and set in depth by its layer.
    Before: each hair solved alone (endpoint_flow), which left neighbours free to wobble apart."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solvers', 'hair'))
    import sheet_flow as SH
    rng = np.random.default_rng(seed + int(sd > 0))
    n = len(root); P = FRINGE_SHEET; Nu = P['columns']; N = 48
    t = np.argsort(np.argsort(np.abs(root[:, 0]))) / max(n - 1, 1)
    tc = (np.arange(Nu) + 0.5) / Nu
    if origin is not None:
        # John 2026-11-29: "use the closest blue lines to the forehead as the origin of the solver": the sheet starts where
        # the front fall's lines nearest the forehead start, leaving as they leave; each fringe hair takes the root of the
        # origin line of its own rank across
        oroot, otan = origin
        oo = np.argsort(np.abs(oroot[:, 0])); oroot, otan = oroot[oo], otan[oo]
        j = np.minimum((t * len(oroot)).astype(int), len(oroot) - 1)
        root = oroot[j]
    col = np.minimum((t * Nu).astype(int), Nu - 1)
    R0 = np.array([root[col == c].mean(0) if (col == c).any() else root.mean(0) for c in range(Nu)])
    U0 = R0 - SF.CENTRE; U0 /= np.linalg.norm(U0, axis=1, keepdims=True)
    R0 = SF.CENTRE + U0 * (surf.radius(U0) + LIFT_MM[0] * MM)[:, None]       # (the column's root, on the skin)
    if origin is not None:
        jc = np.minimum((tc * len(oroot)).astype(int), len(oroot) - 1)
        T0 = np.array([otan[col_j].mean(0) for col_j in np.array_split(np.arange(len(oroot)), Nu)])
        T0 /= np.linalg.norm(T0, axis=1, keepdims=True)
        R0 = np.array([oroot[col_j].mean(0) for col_j in np.array_split(np.arange(len(oroot)), Nu)])
        U0 = T0
    clr = np.full(Nu, (FRINGE_CLEAR_MM[0] + 0.5 * FRINGE_CLEAR_MM[1]) * MM)   # (the sheet is the fringe's middle layer)
    (xa, za), (xb, zb) = FRINGE_ENDS
    xe = sd * (xa + (xb - xa) * tc); ze = za + (zb - za) * tc
    xs = np.minimum(np.abs(xe), FRINGE_ON_HEAD) * sd
    P1 = _on_front(xs, ze, surf, clr)
    P1 = np.c_[xe, P1[:, 1] + FRINGE_BACK * (np.abs(xe) - np.abs(xs)), ze]
    U1 = P1 - SF.CENTRE; U1 /= np.linalg.norm(U1, axis=1, keepdims=True)
    a = np.radians(np.interp(tc, [0, 1], np.broadcast_to(FRINGE_END_DIR, (2,))))   # (one angle, or innermost to outermost)
    T1 = np.c_[sd * np.cos(a), np.zeros(Nu), -np.sin(a)]
    T1 = T1 - (T1 * U1).sum(1, keepdims=True) * U1; T1 /= np.linalg.norm(T1, axis=1, keepdims=True)
    P1 = P1 + U1 * (FRINGE_FLICK_MM * MM)
    T1 = T1 + U1 * np.tan(np.radians(FRINGE_FLICK_DEG)); T1 /= np.linalg.norm(T1, axis=1, keepdims=True)
    xw = sd * (FRINGE_WAIST[0] + (FRINGE_WAIST[1] - FRINGE_WAIST[0]) * tc)
    Wp = _on_front(xw, np.full(Nu, FRINGE_WAIST[2]), surf, clr)
    xa_ = sd * (FRINGE_APEX[0] + (FRINGE_APEX[1] - FRINGE_APEX[0]) * tc)
    Ap = _on_front(xa_, np.full(Nu, FRINGE_APEX[2]), surf, clr)
    cl = np.repeat(clr, N)

    def gap(X):
        d = X - SF.CENTRE; r = np.linalg.norm(d, axis=1); Ud = d / r[:, None]
        return r - (surf.radius(Ud) + cl), Ud
    via = [(FRINGE_APEX[3], Ap, FRINGE_APEX[4])]
    if FRINGE_BELL:
        # (the bell: each traced point at its share along the innermost hair's way from the apex to its end, by arc length)
        pin = np.array([[FRINGE_APEX[0], FRINGE_APEX[2]]] + [[w_, z_] for w_, z_ in FRINGE_BELL] + [[xa, za]])
        sa = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pin, axis=0), axis=1))]; sh_ = FRINGE_APEX[3] + (1 - FRINGE_APEX[3]) * sa / sa[-1]
        # (the outer curve at the same shares: apex, waist, end, outermost values)
        ok_s = [FRINGE_APEX[3], FRINGE_WAIST[3], 1.0]
        ox = np.interp(sh_, ok_s, [FRINGE_APEX[1], FRINGE_WAIST[1], xb]); oz = np.interp(sh_, ok_s, [FRINGE_APEX[2], FRINGE_WAIST[2], zb])
        for k_ in range(1, len(pin) - 1):
            xk = sd * (pin[k_, 0] + (ox[k_] - pin[k_, 0]) * tc); zk = pin[k_, 1] + (oz[k_] - pin[k_, 1]) * tc
            via.append((sh_[k_], _on_front(xk, zk, surf, clr), FRINGE_BELL_W))
    else:
        via.append((FRINGE_WAIST[3], Wp, FRINGE_WAIST[4]))
    sheet, rep_ = SH.solve(R0, U0, P1, T1, gap, Nv=N, across=P['across'], via=tuple(via), log=log)
    # the hairs: lines on the sheet
    tj = np.clip(t + 0.02 * rng.normal(size=n), 0, 1)
    X = SH.lines(sheet, (tj * Nu - 0.5) / (Nu - 1))
    v = np.linspace(0, 1, N)[None, :, None]
    X = X + (root - X[:, 0])[:, None, :] * (1 - SF.sm(0.0, P['root_fade'], v)) ** 2          # (from its own root)
    d = X - SF.CENTRE; r = np.linalg.norm(d, axis=2, keepdims=True); Ud = d / r
    dep = ((layer - 0.5) * FRINGE_CLEAR_MM[1] * MM)[:, None, None] * SF.sm(0.0, P['layer_in'], v)
    X = SF.CENTRE + Ud * (r + dep)
    out = []
    for i in range(n):                                                  # (point cut: the ends ragged by a few nodes)
        out.append(X[i, :int(round(N * FRINGE_CUT)) - int(rng.integers(0, 4))])
    rep_['hairs'] = n
    return out, rep_


LEAD_DEBUG = {}


def _cached(cache, name, key, make, log=print, keep=2):
    """make() once per key: the result is pickled under cache/name-<key>.pkl. cache None: no caching. keep: how many
    versions of the stage stay on disk (the solves keep 8, so going between a coarse test and the final settings, or
    back to an earlier constant, rebuilds nothing)."""
    import hashlib, pickle, time
    if cache is None:
        return make()
    os.makedirs(cache, exist_ok=True)
    f = os.path.join(cache, '%s-%s.pkl' % (name, hashlib.md5(repr(key).encode()).hexdigest()[:16]))
    if os.path.exists(f):
        os.utime(f)                               # (used now: the versions in use are the ones kept)
        return pickle.load(open(f, 'rb'))
    # (keep the newest `keep` of a stage: every edit to a constant the stage reads makes a new key, and a comb is 58 MB)
    old = sorted([g for g in os.listdir(cache) if g.startswith(name + '-') and g.endswith('.pkl')],
                 key=lambda g: os.path.getmtime(os.path.join(cache, g)))
    for g in old[:max(len(old) - (keep - 1), 0)]:
        os.remove(os.path.join(cache, g))
    t = time.time(); v = make()
    pickle.dump(v, open(f + '.tmp', 'wb'), protocol=4); os.replace(f + '.tmp', f)
    log('cache: built %s in %.0f s' % (name, time.time() - t))
    return v


PART_STAND = (0.0, 14.0, 60.0)    # OFF since the root arc (2026-11-29): pulling a root 18 mm sideways over its first 14 mm laid it
                                  # down to 41 degrees off the skin and kinked it seen from above; a root that leaves along the normal
                                  # closes the cleft by itself. Was (18.0, 14.0, 60.0)
_PART_STAND_WAS = (18.0, 14.0, 60.0)   # DRAFT (mm): how far the hair by the part stands in toward it, the length over which it
                                  # stands up, and the length by which it has leaned back out


def _stand_at_part(p):
    """The roots by the part stand up before they lean out (the blow-dry's lift at the base: the section is
    overdirected, dried standing, and falls back over). Each line on top of the head is held in toward the part over
    its first PART_STAND[1] mm and let out again by PART_STAND[2], never across the part. Without it the outer surface
    was two humps with a cleft between them 17 mm deep (a hair that leaves the part sideways is 14 mm away from it by
    the time it has risen); lowering the surface toward the part (PART_DIP) only made the cleft a wide valley, seen
    2026-11-29."""
    if len(p) < 3 or p[0, 2] < 0.78:
        return p
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM
    b = SF.sm(0.0, PART_STAND[1], s) * SF.sm(PART_STAND[2], PART_STAND[1], s) * SF.sm(0.78, 0.88, p[0, 2])
    sg = 1.0 if p[min(len(p) - 1, 8), 0] >= 0 else -1.0
    xa = np.abs(p[:, 0])
    q = p.copy()
    q[:, 0] = sg * np.maximum(xa - PART_STAND[0] * MM * b, np.minimum(xa, 0.5 * MM))
    return q


def _src_key(src):
    """A source text as a cache key: its syntax tree without comments, docstrings and layout, so that an edit to a
    comment or a docstring rebuilds nothing. (The solves were keyed on the solver file's whole text: every note added
    to hang_rods.py rebuilt the 9 minute hang and the 5 minute roots.)"""
    import ast, textwrap
    t = ast.parse(textwrap.dedent(src))
    for nd in ast.walk(t):
        b = getattr(nd, 'body', None)
        if isinstance(b, list) and b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], 'value', None), ast.Constant) \
                and isinstance(b[0].value.value, str):
            nd.body = b[1:] or [ast.Pass()]
    return ast.dump(t)


def _arr_key(*arrays):
    """The arrays a solve is given, as a cache key: a stage keyed on what it is GIVEN is rebuilt only when that changes,
    not when a constant only a later step reads does."""
    import hashlib
    h = hashlib.md5()
    for a in arrays:
        a = np.asarray(a); h.update(repr((a.shape, a.dtype.kind)).encode())
        h.update((np.round(a, 5) if a.dtype.kind == 'f' else a).tobytes())
    return h.hexdigest()


def _code_key(*fns):
    """What a function's result depends on in this module: its own source and the module constants it names."""
    import inspect
    g = globals(); out = []
    for fn in fns:
        out.append(_src_key(inspect.getsource(fn)))
        out += [(k, repr(g[k])) for k in sorted(set(fn.__code__.co_names)) if k.isupper() and k in g]
    return out


HEAD_CLUMP = dict(on=False, n=140, gather=0.55, in_mm=(6.0, 30.0), out_mm=60.0, lift_mm=4.0, groove_mm=2.5)   # DRAFT
# (John 2026-11-29, the top of the head circled beside the photo: "too rounded and smooth, compare with the photo". The
# photo's top is combed hair in locks: each lock a lit band with a dark parting beside it, a few lifted over their
# neighbours. Here every combed line kept its own place, so the top was one even dome of parallel lines. Now the lines on
# the head gather into HEAD_CLUMP['n'] locks by their roots: each drawn toward its lock's centre line by 'gather' (in
# from the root over in_mm, so the roots and the hairline stay where they are, and out again over the last out_mm before
# the hair leaves the head, so the falls start where they did), each lock lifted by its own share of lift_mm, and the
# hairs at a lock's edge laid groove_mm lower, which leaves the parting between locks.)


def _head_clumps(paths, hand, kind, root, surf):
    from scipy.cluster.vq import kmeans2
    P = HEAD_CLUMP
    rng = np.random.default_rng(17)
    idx = np.where((kind != 1) & (hand > 3))[0]
    if not P['on'] or len(idx) < P['n'] * 4:                              # (off while the roots are redrafted: it kinked them seen from above)
        return paths
    _, lab = kmeans2(root[idx], P['n'], seed=5, minit='++')
    out = list(paths)
    lift = rng.uniform(-0.5, 1.0, P['n'])
    for c in range(P['n']):
        mem = idx[lab == c]
        if len(mem) < 3:
            continue
        L = max(hand[i] for i in mem) + 1
        M = np.zeros((L, 3)); W = np.zeros(L)
        for i in mem:
            h = min(hand[i] + 1, len(paths[i]))
            M[:h] += paths[i][:h]; W[:h] += 1
        M /= np.maximum(W, 1)[:, None]
        spread = np.array([np.linalg.norm(paths[i][min(hand[i], len(paths[i]) - 1) // 2] - M[min(hand[i], len(paths[i]) - 1) // 2]) for i in mem])
        edge = spread / max(spread.max(), 1e-9)
        for e_, i in zip(edge, mem):
            h = min(hand[i] + 1, len(paths[i]))
            p = paths[i].copy()
            s_mm = np.arange(h) * SEG_MM
            w = SF.sm(P['in_mm'][0], P['in_mm'][1], s_mm) * SF.sm(s_mm[-1], s_mm[-1] - P['out_mm'], s_mm)
            q = p[:h] + (M[:h] - p[:h]) * (P['gather'] * w)[:, None]
            U = q - SF.CENTRE; r = np.linalg.norm(U, axis=1); U /= r[:, None]
            r0 = np.linalg.norm(p[:h] - SF.CENTRE, axis=1)
            dr = (lift[c] * P['lift_mm'] - P['groove_mm'] * e_ ** 2) * MM * w
            r_new = np.maximum(r0 + dr, surf.radius(U) + 0.8 * MM)
            p[:h] = SF.CENTRE + U * r_new[:, None]
            out[i] = p
    return out


def field2(F, surf, depth, n=24000, seed=11, log=print, cache=None, head_key=None):
    """cache: a directory. The comb over the head (build) and the body's radius table are saved there and reused
    while the head (head_key), n, seed, and the code and constants they depend on are unchanged, so a change to the
    falls, the bangs' sheet, the cut or the locks does not re-comb the head."""
    """Returns dict(line: list of (k, 3), basin: per line (0 fringe, 1 face framing, 2 front fall, 3 back fall, -1 lies
    on the head), hairs, root, sec (the line's section, for colour), release (per line: node where it leaves the head),
    gauges)."""
    from scipy.interpolate import RegularGridInterpolator
    paths, hairs, _, kind, x = _cached(cache, 'comb', (head_key, n, seed, _code_key(build, curtain_z)),
                                       lambda: build(F, surf, n, seed, log=lambda t: None), log)
    hand, layer, z_end = x['hand'], x['layer'], x['z_end']
    bt, bz, bR = _cached(cache, 'bodyradius', (head_key, _code_key(body_radius)), lambda: body_radius(depth), log)
    Rb = RegularGridInterpolator((np.r_[bt, np.pi], bz[::-1]), np.c_[bR.T, bR[0]].T[:, ::-1], bounds_error=False, fill_value=None)
    hang = np.where((hand >= 0) & (kind != 1))[0]
    rel = np.array([paths[i][min(hand[i], len(paths[i]) - 1)] for i in hang])
    th0 = SF.theta(rel); a0 = np.abs(th0); sg = np.where(th0 >= 0, 1.0, -1.0)
    r0 = np.hypot(rel[:, 0] - SF.AXIS[0], rel[:, 1] - SF.AXIS[1])
    lo = float(np.percentile(a0, 1))
    front = a0 < FALL_SPLIT
    # each line's place in its fall: linear in its angle, so the order round the head is the order in the fall
    a1 = BACK_BAND[0] + (BACK_BAND[1] - BACK_BAND[0]) * (a0 - FALL_SPLIT) / (np.pi - FALL_SPLIT)
    # (the front fall fills its band by the hairs' order, not by their angle: the lengths, swept back on the head, all
    # leave it behind the temple, and placed by angle they left the band's inner part to the short face-framing
    # pieces alone: an inner edge 0.42 from the midline at the collarbone against the photo's 0.2)
    kh = kind[hang]
    for s_ in (1.0, -1.0):
        for kk, band in ((0, FRONT_BAND), (2, (FRONT_BAND[0], FRONT_BAND[0] + 0.25))):
            m = np.where(front & (sg == s_) & (kh == kk))[0]
            if len(m) > 1:
                a1[m] = band[0] + (band[1] - band[0]) * np.argsort(np.argsort(a0[m])) / (len(m) - 1)
    # the inner locks (John 2026-11-29: "green is not flat, it twists and bends towards the front in the borders of the blue,
    # look at the picture's inner locks"): the back fall's hair next to the front fall does not go down the back. It comes
    # round the side of the neck and forward onto the chest inside the front fall, keeping its order.
    inner = np.zeros(len(hang), bool)
    for s_ in (1.0, -1.0):
        # (sectioned as a stylist does, John 2026-11-29: "read how to section properly the hair from the back to get that
        # layered look where hair from the back rests on the front". The back quadrant is cut in vertical slices pulled
        # forward round the head, the slices nearest the ear the most (Sam Villa, "Long Layering and Face Framing"), and
        # hair that grows higher lies outside the hair below it (Wikipedia, "Layered hair"). So only the upper back,
        # rooted above ON_TOP['root_z'] (the occipital), comes forward, and it lies ON the front fall; the occipital and
        # nape stay down the back, underneath.)
        rz_ = np.array([paths[i][0][2] for i in hang])
        m = np.where(~front & (sg == s_) & (a0 < FALL_SPLIT + INNER_LOCKS['span']) & (rz_ > ON_TOP['root_z']))[0]
        if len(m) > 1:
            inner[m] = True
            a1[m] = INNER_LOCKS['band'][0] + (INNER_LOCKS['band'][1] - INNER_LOCKS['band'][0]) * np.argsort(np.argsort(a0[m])) / (len(m) - 1)
        # (and the back fall behind them closes up over the whole of its band: no hole where they left)
        m = np.where(~front & (sg == s_) & ~inner)[0]
        if len(m) > 1:
            lo_ = a0[m].min()
            a1[m] = BACK_BAND[0] + (BACK_BAND[1] - BACK_BAND[0]) * (a0[m] - lo_) / max(np.pi - lo_, 1e-6)
    d = np.clip((layer[hang] - 0.2) / 0.8, 0, 1)
    stack = (STACK_MM[0] + (STACK_MM[1] - STACK_MM[0]) * d) * MM
    land = Rb(np.c_[np.clip(sg * a1, -np.pi, np.pi), np.full(len(hang), BODY_AT_Z)]) + stack
    lam = WAVE['lam_hh']
    phase = 0.5 * np.sin(2 * a0) + np.where(sg > 0, 0.6, 0.0)           # (one pattern a side, drifting round the head)
    from scipy.ndimage import gaussian_filter1d
    # (the comb on the head is faired before anything is hung from it: each step is pushed back out to the skin plus
    # its lift, and the skin's small bumps turned the line by over 20 degrees a node on 8,000 of 7,500 lines' heads,
    # never gauged because the smoothness gauge starts at the release. Faired over HEAD_FAIR nodes, root held, kept at
    # least its first stand-off off the skin.)
    paths = [_stand_at_part(_root_arc(_fair_head(p, surf), surf, hand[i]) if (kind[i] != 1 or BANG_FLOW) else _fair_head(p, surf)) for i, p in enumerate(paths)]
    paths = _head_clumps(paths, hand, kind, x['root'], surf)
    lines = [p for p in paths]
    base = {}
    basin = np.where(kind == 1, 0, -1)
    for sd in (1.0, -1.0):                                              # (each side's bang: one smooth sheet)
        fm = np.where((kind == 1) & (x['root'][:, 0] * sd > 0))[0]
        if len(fm) > 3 and FRINGE_SOLVE:
            org = _blue_origin(paths, hand, kind, sd, len(fm), surf) if FRINGE_FROM_BLUE else None
            fl, frep = _cached(cache, 'fringe%+d' % sd, (head_key, n, seed, _code_key(build, curtain_z, fringe_flow), repr((FRINGE_BELL, FRINGE_BELL_W, FRINGE_ENDS, FRINGE_END_DIR, FRINGE_M, FRINGE_CLEAR_MM, FRINGE_ON_HEAD, FRINGE_BACK, FRINGE_WAIST, FRINGE_FLICK_MM, FRINGE_FLICK_DEG, sorted(FRINGE_SHEET.items()), FRINGE_FROM_BLUE, FRINGE_APEX, FRINGE_ORIGIN_BACK, _code_key(_blue_origin))) + _solver_src()),
                               lambda: fringe_flow(x['root'][fm], x['layer'][fm], surf, sd, log=log, origin=org), log)
            for i, l in zip(fm, fl):
                lines[i] = l
        elif len(fm) > 3 and not BANG_FLOW:
            # the side field for this side's bang: the combed lines of the hair beside it (face framing and front fall)
            from scipy.spatial import cKDTree
            sm_ = [paths[i][:max(hand[i], 2) + 1] for i in np.where((kind != 1) & (x['root'][:, 0] * sd > 0) & (hand >= 0))[0]
                   if abs(SF.theta(paths[i][:1])[0]) < FALL_SPLIT]
            sp = np.concatenate([p_[2 * len(p_) // 3:] for p_ in sm_]); st = np.concatenate([np.gradient(p_, axis=0)[2 * len(p_) // 3:] for p_ in sm_])
            st /= np.maximum(np.linalg.norm(st, axis=1, keepdims=True), 1e-9)
            for i, l in zip(fm, bang_sheet(x['root'][fm], surf, seed=3, side=(cKDTree(sp), sp, st))):
                # (stood up at the part like the hair beside it, then faired again: the bang's nodes are 4 mm apart and
                # the stand alone bent 6% of them tighter than the brush)
                lines[i] = _root_arc(l, surf, -1)                        # (the bangs' roots on the same law as every other root)
    sec = np.zeros(n, int)
    step = SEG_MM * MM
    for q, i in enumerate(hang):
        ze = RELEASE_Z - (RELEASE_Z - z_end[i]) / TAKE
        # (the hair that falls over the shoulders is cut at the shoulder, graded into the long front and back: John
        # 2026-11-28, "cut sides to shoulder length")
        ws = SF.sm(SIDE_CUT_A[0], SIDE_CUT_A[1], a1[q]) * SF.sm(SIDE_CUT_A[3], SIDE_CUT_A[2], a1[q])
        # (the back fall that comes round over the shoulder runs on to the chest: John 2026-11-29, "make it end later at the
        # chest like the picture"; the front fall's side pieces keep the shoulder cut)
        cut_z = SIDE_CUT_Z if a0[q] < FALL_SPLIT else BACK_CUT_Z
        ze = ze + ws * (max(ze, cut_z + RAGGED * ((i * 0.6180339) % 1.0)) - ze)       # (point cut: ragged by RAGGED)
        if front[q] and kind[i] in (0, 2):                               # (John 2026-11-29: "trim the blue, too long"; the face frame too)
            ze = max(ze, FRONT_CUT_Z + RAGGED * ((i * 0.6180339) % 1.0))
        if not front[q]:                                                 # (John 2026-11-29: "make them end at the chest": all the back
            ze = max(ze, BACK_CUT_Z + RAGGED * ((i * 0.6180339) % 1.0))   # fall, the inner locks with it)
        z = np.arange(rel[q, 2], ze, -step)   # (cut by height here: no length is taken up)
        if len(z) < 3:
            continue
        g = SF.sm(GATHER_Z[0], GATHER_Z[1], z)
        if inner[q]:
            # (John 2026-11-29: "how does hair from the back really twist forward, the curve you drew does not seem
            # realistic". A hanging hair cannot turn in the air: it turns where something holds it. The inner locks make
            # their whole turn lying on the neck, between leaving the head and the jaw's height, then drop plumb.)
            g = SF.sm(INNER_LOCKS['turn_z'][0], INNER_LOCKS['turn_z'][1], z)
        # (the hair leaves the head still turning back: that turn dies away over FALL_CARRY, so the course off the head
        # carries on the course on it: no straight drop under a swept side)
        pj = paths[i][max(hand[i] - 7, 0):hand[i] + 1]
        w0 = 0.0
        if len(pj) > 3 and pj[0, 2] - pj[-1, 2] > 1e-3:
            w0 = float(np.clip((abs(SF.theta(pj[-1:])[0]) - abs(SF.theta(pj[:1])[0])) / (pj[0, 2] - pj[-1, 2]), 0.0, 2.0))
        carry = w0 * FALL_CARRY * (1 - np.exp(-(rel[q, 2] - z) / FALL_CARRY))
        ah = a0[q]
        if front[q]:                                                     # (beside the face: the whole front fall drawn back
            keep = lo + (max(FACE_KEEP, lo) - lo) * SF.sm(FACE_KEEP_Z[0], FACE_KEEP_Z[1], z)   # behind the cheek, order kept)
            top_ = FALL_SPLIT + INNER_CLOSE[0] * INNER_LOCKS['span'] * SF.sm(0.0, INNER_CLOSE[1], rel[q, 2] - z)
            ah = keep + (a0[q] - lo) * (top_ - keep) / (FALL_SPLIT - lo)
        elif not inner[q]:                                               # (and the back fall comes forward to meet it)
            lo_b = FALL_SPLIT + INNER_LOCKS['span']; mid_ = FALL_SPLIT + INNER_CLOSE[0] * INNER_LOCKS['span']
            ah = ah + (mid_ + (a0[q] - lo_b) * (np.pi - mid_) / (np.pi - lo_b) - ah) * SF.sm(0.0, INNER_CLOSE[1], rel[q, 2] - z)
        ah = ah + (0.0 if inner[q] else 1.0) * carry * np.clip((np.pi - ah) / 0.5, 0, 1)
        a = ah + (a1[q] - ah) * g
        t = np.clip((rel[q, 2] - z) / max(rel[q, 2] - BODY_AT_Z, 1e-6), 0, 1)
        tent = r0[q] + (land[q] - r0[q]) * t
        flare = (FLARE[0] * SF.sm(RELEASE_Z, RELEASE_Z - 0.16, z) + FLARE[1] * SF.sm(0.25, -0.15, z)) * (FALL_THIN[0] + (1 - FALL_THIN[0]) * d[q]) \
            * (1 - 0.6 * SF.sm(-0.2, -0.6, z)) * np.clip(np.sin(a), 0, 1) ** 2       # (at the sides: not on the chest, not down the back)
        # (John 2026-11-29: "go back to the flow solver, the overall shape is still wrong". The whole field drawn over the
        # photo (tools/hair/overlays/field_overlay.py) showed the outline: the photo's hair is 0.49 HH from its middle at
        # the temple, 0.61 at the chin and 0.65 at the chest; the field's was 0.42, 0.55 and 0.54, a straight column where
        # the photo opens into a bell. SHAPE_OUT is that difference by height, added at the sides, most on the outer
        # layer so the fall gains body, not a hollow.)
        flare = flare + np.interp(z, SHAPE_OUT[0][::-1], SHAPE_OUT[1][::-1]) * (FALL_THIN[1] + (1 - FALL_THIN[1]) * d[q]) * np.clip(np.sin(a), 0, 1) ** 2
        floor = Rb(np.c_[sg[q] * a, z]) + stack[q]
        over0 = max(float(floor[0] - r0[q]), 0.0)                        # (the floor meets the head where the hair leaves it)
        fl0 = floor - over0 * np.exp(-np.arange(len(z)) / (FAIR_MM / SEG_MM))
        out_ = tent + flare
        if not front[q] and NAPE_HUG:
            # (behind the neck the tent from the occiput to the upper back bridged a hollow 26 to 62 mm deep over the
            # nape: the 3/4 view looked past the side hair into it, John 2026-12-01 "what causes this". The back fall
            # closes in onto the neck below the skull, the under layers most, as hair lies on the hair beneath it)
            wb = np.clip((a - NAPE_HUG[2]) / NAPE_HUG[3], 0, 1)
            k = SF.sm(rel[q, 2], rel[q, 2] - NAPE_HUG[4], z) * wb * (NAPE_HUG[0] + (NAPE_HUG[1] - NAPE_HUG[0]) * d[q])
            out_ = out_ - np.maximum(out_ - fl0, 0.0) * k
        if inner[q] and not ON_TOP['on']:                                # (on the neck while it turns; out to the fall's course below)
            out_ = fl0 + (out_ - fl0) * (INNER_LOCKS['loose'] + (1 - INNER_LOCKS['loose']) * SF.sm(INNER_LOCKS['turn_z'][1] + 0.25, INNER_LOCKS['turn_z'][1] - 0.25, z))
        R = np.maximum(fl0, out_)
        # one eased course (John 2026-11-28: "needs to be smoother"): the eases above meet in corners (behind the cheek,
        # at the collarbone), so the course is faired over FAIR_MM along the hair, held at the head end, and kept off
        # the body. gauges/hair/flow_smooth.py reads the bend radius of this course against a hair's bending length.
        nf = FAIR_MM / SEG_MM
        fade = np.exp(-np.arange(len(z)) / nf)
        for _ in range(2):
            a_s = gaussian_filter1d(a, nf, mode='nearest'); a = a_s + (a[0] - a_s[0]) * fade
            R_s = gaussian_filter1d(R, nf, mode='nearest'); R_s = R_s + (R[0] - R_s[0]) * fade
            R = np.maximum(R_s, gaussian_filter1d(Rb(np.c_[sg[q] * a, z]), nf, mode='nearest') + stack[q] - over0 * fade)
        base[i] = _join(np.r_[paths[i][:hand[i]], np.c_[SF.AXIS[0] + R * np.sin(sg[q] * a), SF.AXIS[1] - R * np.cos(sg[q] * a), z]], hand[i])
        # (John 2026-11-29: "get wavy hair correct, the root looks like straight hair". The wave grew in by HEIGHT, from
        # the release to the cheekbone, so every hair lay ruled straight over the whole head and waved only below it.
        # Wavy hair waves from a short way off its ROOT: the wave now grows in along the hair, over WAVE_ROOT_MM from
        # its root, on the head as in the fall. MEASURED on the photo: the outline is at its first full bulge at the
        # temple, z 0.57, and pinched in at the eye, z 0.41.)
        hd_ = paths[i][:hand[i]]
        s_hd = np.r_[0, np.cumsum(np.linalg.norm(np.diff(hd_, axis=0), axis=1))] if len(hd_) > 1 else np.zeros(len(hd_))
        s_fl = (s_hd[-1] if len(s_hd) else 0.0) + np.arange(len(z)) * SEG_MM * MM
        Wv = SF.sm(WAVE_ROOT_MM[0] * MM, WAVE_ROOT_MM[1] * MM, s_fl) * WAVE['amp_hh']
        psi = 2 * np.pi * (WAVE_OUT_Z - z) / lam + phase[q]               # (by height, not by each hair's own start:
                                                                          #  neighbours swing together)
        a = a + Wv * np.sin(psi) / np.maximum(R - stack[q] + np.mean(STACK_MM) * MM, 0.05) * SF.sm(np.pi, np.pi - 0.35, a)   # (the S across the fall; none at the
                                                                          #  back's middle, where the two sides meet)
        R = R + 0.5 * Wv * np.cos(psi)                                    # (and half as much out of it, a quarter wave on:
        th = sg[q] * a                                                    #  the ribbon turns as it swings)
        low = np.c_[SF.AXIS[0] + R * np.sin(th), SF.AXIS[1] - R * np.cos(th), z]
        if len(hd_) > 3 and max(WAVE_HEAD[:2]) > 0:
            # (the same wave on the head: the hair swings round the head by it, and stands off the scalp by half of it
            # at each crest, so the top reads as waved hair with lift, not as a ruled cap)
            Wh = SF.sm(WAVE_ROOT_MM[0] * MM, WAVE_ROOT_MM[1] * MM, s_hd) * WAVE['amp_hh']
            ph_ = 2 * np.pi * (WAVE_OUT_Z - hd_[:, 2]) / lam + phase[q]
            dx_, dy_ = hd_[:, 0] - SF.AXIS[0], hd_[:, 1] - SF.AXIS[1]; Rh = np.hypot(dx_, dy_)
            ah = np.arctan2(dx_ * sg[q], -dy_)
            ah = ah + WAVE_HEAD[0] * Wh * np.sin(ph_) / np.maximum(Rh, WAVE_HEAD[2]) * SF.sm(np.pi, np.pi - 0.35, np.abs(ah))
            nrm_ = hd_ - np.asarray(SF.CENTRE); nrm_ = nrm_ / np.maximum(np.linalg.norm(nrm_, axis=1, keepdims=True), 1e-9)
            hd_ = np.c_[SF.AXIS[0] + Rh * np.sin(ah) * sg[q], SF.AXIS[1] - Rh * np.cos(ah), hd_[:, 2]] \
                + nrm_ * (WAVE_HEAD[1] * 0.5 * Wh * (1 + np.cos(ph_)))[:, None]
        lines[i] = _join(np.r_[hd_, low], hand[i])
        basin[i] = 1 if kind[i] == 2 else (2 if front[q] else 3)
        sec[i] = int(a0[q] / (np.pi / SECTORS))
    # the back's forward slices rest ON the front fall: each node, once it has come round the shoulder, stands at least
    # ON_TOP['gap_mm'] outside the outermost front-fall hair at its angle and height (a table of the front fall's outer
    # radius by angle and height), eased in over ON_TOP['in_z'] and faired along the hair
    head_pre = {}                 # (each hung line's path on the head before it is faired into its fall: the root solve's start)
    if ON_TOP['on'] and inner.any():
        from scipy.ndimage import gaussian_filter1d as _g1
        nb_a, nb_z = 48, 60
        A_ = np.linspace(0, np.pi, nb_a + 1); Z_ = np.linspace(-0.9, 0.6, nb_z + 1)
        Rmax = np.full((2, nb_a, nb_z), np.nan)
        for q, i in enumerate(hang):
            if not front[q] or basin[i] != 2:
                continue
            l = lines[i][hand[i]:]
            th_ = SF.theta(l); rr_ = np.hypot(l[:, 0] - SF.AXIS[0], l[:, 1] - SF.AXIS[1])
            ia = np.clip(np.digitize(np.abs(th_), A_) - 1, 0, nb_a - 1); iz = np.clip(np.digitize(l[:, 2], Z_) - 1, 0, nb_z - 1)
            k_ = int(sg[q] < 0)
            for u_, v_, r_ in zip(ia, iz, rr_):
                if not (Rmax[k_, u_, v_] >= r_):
                    Rmax[k_, u_, v_] = r_
        if ON_TOP.get('order') == 'back_first':
            Rmax[:] = np.nan                                             # (the back section lies on the body: no front floor)
        lifted = 0
        if ON_TOP.get('solve'):
            # (John 2026-11-29: "scrap everything, research how to do it properly". The section's way to the chest was a
            # sheet drawn through set points on the cheek, the neck and the collarbone. Hair has no path: it has a root,
            # a length, a stiffness and a weight. The section is now HUNG (solvers/hair/hang_rods.py): each strand a rod
            # from where it leaves the head, combed forward over the shoulder and let go, at rest under gravity on the
            # body with friction and among its own hair. Where it lies on the neck, the shoulder and the chest is the
            # rest state's. Hung alone it falls straight behind the shoulder: bringing it forward is the styling.)
            _os = __import__("os"); __import__("sys").path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "solvers", "hair")); import hang_rods as HR
            HG = ON_TOP_HANG
            sdf = _cached(cache, 'bodysdf', (head_key, HG['voxel_mm'], _src_key(open(HR.__file__).read().split('def _sample')[0])),
                          lambda: HR.body_field(lambda X_: depth(X_) > 0, (-0.95, -0.8, -1.1), (0.95, 0.85, 0.8), HG['voxel_mm'] * MM), log)
            # (John 2026-11-29: "first is using the new solver over the full side to get proper long hair that goes
            # forward". The face frame and the front fall are hung with the back's forward section in ONE solve: the
            # same rods, the same body, one hair density, so the layers stack by their own thickness and no rule sets
            # which lies over which. grp: 0 the back's forward section, 1 the front fall (long, cut with it at cut_z),
            # 2 the face frame (its own length).)
            side_q = lambda q: bool(HG.get('sides')) and bool(front[q]) and basin[hang[q]] in (1, 2)
            qs = [q for q in range(len(hang)) if inner[q] or side_q(q)]
            grp = np.array([0 if inner[q] else (2 if basin[hang[q]] == 1 else 1) for q in qs])
            sgm = HG['seg_mm'] * MM
            Nn = int(HG['len_mm'] / HG['seg_mm']) + 2
            X0 = np.zeros((len(qs), Nn, 3)); nn = np.zeros(len(qs), int); cdir = np.zeros((len(qs), 3)); free_ = np.zeros(len(qs), bool)
            for j, q in enumerate(qs):
                l = lines[hang[q]]; h_ = hand[hang[q]]; P_ = l[h_]
                T_ = l[h_] - l[max(h_ - 3, 0)]; T_ = T_ / max(np.linalg.norm(T_), 1e-12)
                own = np.linalg.norm(np.diff(l[h_:], axis=0), axis=1).sum()
                SW = (HG.get('sweep') or {}).get('frame' if grp[j] == 2 else 'fall') if grp[j] else None
                if BANG_FROM_ROOTS and x['bang'][hang[q]]:
                    # (the bangs are not swept back: the sweep laid them on the head down to the cheekbone, below their
                    # own cut line, so no cut could shorten them and they hung over the eyes to the cheeks, SEEN. They
                    # leave the forehead where their comb ends and hang from there to the curtain line.)
                    SW = None
                if SW and P_[1] < SW['y']:
                    # (John 2026-11-30: "get the hair out of the face". Hung from where it leaves the head at the
                    # forehead's corner, the front hair fell plumb in front of the cheek and stood 35 to 50 mm off the
                    # chest (MEASURED: its inner edge 0.22 head heights from the middle, the photo's face open to 0.32).
                    # In the photo it is SET: swept from the part across the forehead's corner to the face's edge at
                    # eye level. A set holds over about 45 mm of a hair (CLAUDE.md), so this much is laid, not solved:
                    # a curve on the head from where the hair left it to beside the cheekbone, SW['drop'] lower and
                    # back to SW['y'] (the hairs keep SW['keep'] of their spread in depth), and it hangs from there.
                    # John, the same day: "hair still too close, you should be able to see a tiny bit of ear". The long
                    # side hair (the front fall) goes on back over the top of the ear and hangs from behind it, as hair
                    # tucked behind the ear does: the ear holds it, so its way on the head is not bound by the 45 mm.
                    # MEASURED on the photo: the hair covers the top of the ear and the lobe shows below it. The face
                    # frame keeps the short sweep to the cheekbone: it is the bangs. (First laid level round the head to
                    # y 0.14: every hair ran at one height and the head had a rim at the brow like a bowl cut, and the
                    # whole ear and jaw stood bare. Now down and back to the ear's front edge, y 0.03.))
                    Qy = SW['y'] + SW['keep'] * (P_[1] - SW['y']); Qz = P_[2] - SW['drop']
                    xs_ = np.linspace(0.12, 0.7, 117)
                    d_, _g = HR._sample(sdf, np.c_[sg[q] * xs_, np.full(len(xs_), Qy), np.full(len(xs_), Qz)])
                    # (John 2026-11-30: "hair is hugging the face too tightly, you need more separation between the two
                    # sides from the root". MEASURED (gapgauge): the face frame's inner edge 0.24 to 0.28 head heights
                    # from the middle from the brow to the jaw, the photo's 0.29 to 0.34; it was laid 3 mm off the
                    # cheek. Each group's sweep may take its own gap: the frame's lands that far off the face's side.)
                    out_ = np.where(d_ > (HG['clear_mm'] + SW.get('gap_mm', HG['sweep']['gap_mm'])) * MM)[0]
                    Q_ = np.array([sg[q] * (xs_[out_[0]] if len(out_) else abs(P_[0])), Qy, Qz])
                    # (John 2026-11-30, the side view: a rim at the brow like a bowl's edge. DRAWN: every combed line
                    # ran straight down to one height, z 0.56, and only there turned back, a square corner on one level
                    # line round the head. The turn now starts higher on the head, HG['sweep']['from_mm'] before the
                    # hair would have left it, at each hair's own share of that (0.4 to 1.6), so the hair leaves the
                    # part already turning and no two neighbours turn at one height.)
                    t0_ = abs(np.arctan2((P_[0] - SF.AXIS[0]) * sg[q], -(P_[1] - SF.AXIS[1])))
                    fm_ = HG['sweep'].get('from_mm', 0.0) * (0.4 + 1.2 * (1 - SF.sm(0.2, 1.4, t0_))) if HG['sweep'].get('by') == 'angle' \
                        else HG['sweep'].get('from_mm', 0.0) * (0.4 + 1.2 * ((hang[q] * 0.6180339887) % 1.0))
                    h0 = max(h_ - int(fm_ * MM / step), min(h_, 6)); extra_ = np.linalg.norm(np.diff(l[h0:h_ + 1], axis=0), axis=1).sum()
                    P_ = l[h0]; own += extra_
                    # (round the head by angle and height, each point stood on the skin: a straight chord from the
                    # forehead to behind the ear would run through the skull)
                    u_ = np.linspace(0, 1, 48); e_ = u_ * u_ * (3 - 2 * u_)
                    tP = np.arctan2((P_[0] - SF.AXIS[0]) * sg[q], -(P_[1] - SF.AXIS[1])); tQ = np.arctan2((Q_[0] - SF.AXIS[0]) * sg[q], -(Q_[1] - SF.AXIS[1]))
                    pw_ = HG['sweep'].get('turn', 1.0)
                    ta = tP + (tQ - tP) * u_ ** HG['sweep'].get('turn_a', 1.0); za = P_[2] + (Q_[2] - P_[2]) * (1 - (1 - u_) ** pw_ if pw_ != 1.0 else e_)
                    rs_ = np.linspace(0.12, 0.7, 59)
                    G_ = np.stack([np.c_[SF.AXIS[0] + sg[q] * r_ * np.sin(ta), SF.AXIS[1] - r_ * np.cos(ta), za] for r_ in rs_])     # [r, u, 3]
                    dd = HR._sample(sdf, G_.reshape(-1, 3))[0].reshape(len(rs_), len(u_))
                    # (John 2026-11-30, circling the top front: "fix this". The swept hair was stood on the bare skin,
                    # 2.6 mm off it, while the hair round it lies 10 to 14 mm off: both temples were sunken patches with
                    # the centre lock standing over them as a band. It now keeps the height it has where it starts,
                    # and comes down to the skin only over its last third, beside the cheekbone or the ear.)
                    hP = float(HR._sample(sdf, P_[None])[0][0]); hQ = max((HG['clear_mm'] + SW.get('gap_mm', HG['sweep']['gap_mm'])) * MM, HG['sweep'].get('end_h', 0.0) * hP)
                    ht_ = np.maximum(hP + (hQ - hP) * SF.sm(0.65, 1.0, u_), HG['clear_mm'] * MM)
                    ir = np.argmax(dd > ht_[None], axis=0)
                    rP = np.hypot(P_[0] - SF.AXIS[0], P_[1] - SF.AXIS[1]); rQ = np.hypot(Q_[0] - SF.AXIS[0], Q_[1] - SF.AXIS[1])
                    ra = np.maximum(rs_[ir], rP + (rQ - rP) * u_)       # (no nearer the skin than its two ends)
                    ra = rP + (ra - rP) * np.minimum(u_ / 0.15, 1.0); ra[-1] = max(ra[-1], rQ)
                    bz = np.c_[SF.AXIS[0] + sg[q] * ra * np.sin(ta), SF.AXIS[1] - ra * np.cos(ta), za]
                    for c_ in range(3):
                        bz[1:-1, c_] = np.convolve(np.r_[bz[0, c_], bz[:, c_], bz[-1, c_]], [0.25, 0.5, 0.25], mode='valid')[1:-1]
                    sb = np.r_[0, np.cumsum(np.linalg.norm(np.diff(bz, axis=0), axis=1))]
                    tb = np.arange(step, sb[-1], step)
                    lead = np.c_[[np.interp(tb, sb, bz[:, c]) for c in range(3)]].T
                    if len(lead) > 3 and own > sb[-1] + 4 * sgm:
                        lines[hang[q]] = l = np.r_[l[:h0 + 1], lead, l[h_ + 1:]]
                        LEAD_DEBUG[hang[q]] = (h0, h0 + len(lead))        # (for drawings: where the laid sweep runs)
                        hand[hang[q]] = h_ = h0 + len(lead); P_ = l[h_]
                        T_ = l[h_] - l[h_ - 3]; T_ = T_ / max(np.linalg.norm(T_), 1e-12)
                        own -= sb[-1]
                    else:
                        P_ = l[h_]; own -= extra_
                nn[j] = min(int((own if grp[j] == 2 else max(own, HG['len_mm'] * MM)) / sgm) + 1, Nn)
                # (the start: carried by the hand. A straight run from where it leaves the head to the point in front of
                # the chest where the hand lets go, the rest hanging from there. Started hanging behind and combed
                # forward, the strands ran into the back of the shoulder and none came over it)
                Hd = np.array([sg[q] * HG['hand'][0], HG['hand'][1], HG['hand'][2]]); c_ = np.linalg.norm(Hd - P_)
                s_ = np.arange(Nn) * sgm
                X0[j] = np.where((s_ < c_)[:, None], P_ + s_[:, None] * (Hd - P_) / c_, Hd + np.c_[0 * s_, 0 * s_, -(s_ - c_)])
                if grp[j] and P_[1] < HG['free_y']:                       # (P_: after any sweep)
                    # (hair that leaves the head in front of the shoulder needs no hand: it starts plumb and is not
                    # combed. Carried and combed forward like the rest, the face frame's long pieces were still swinging
                    # back when the solve ended and stood 40 mm in front of the chin in the side view)
                    X0[j] = P_ + np.c_[0 * s_, 0 * s_, -s_]; free_[j] = True
                X0[j, 2:] += (P_ + T_ * sgm) - X0[j, 1]                  # (the run starts from the pinned second node: every
                X0[j, 1] = P_ + T_ * sgm                                  #  segment at its length, or the length solve diverges)
            # (solved on every HG['every']th strand, each standing for that many; the rest are laid between their two
            # solved neighbours in the order round the head)
            ev = HG['every']; sel = np.zeros(len(qs), bool)
            for sd_, g_ in ((1.0, 0), (-1.0, 0), (1.0, 1), (-1.0, 1), (1.0, 2), (-1.0, 2)):
                ks = np.array([j for j, q in enumerate(qs) if sg[q] == sd_ and grp[j] == g_], int)
                if not len(ks):
                    continue
                ks = ks[np.argsort([a0[qs[j]] for j in ks])]
                sel[ks[::ev]] = True; sel[ks[-1:]] = True
                # (the comb lays the section out as a ribbon: each strand drawn forward and a little across, the ones
                # rooted nearest the ear outward, the ones from farthest back toward the middle, so they do not cross)
                fx = np.interp(np.arange(len(ks)) / max(len(ks) - 1, 1), [0, 1], (HG['fan'] if g_ == 0 else HG['side_fan'])[::-1])
                for r_, j in enumerate(ks):
                    c_ = np.array([sd_ * fx[r_], HG['comb_dir'][1], HG['comb_dir'][2]]); cdir[j] = c_ / np.linalg.norm(c_) * (0.0 if free_[j] else 1.0)
            hw = np.array([hairs[hang[q]] for q in qs]) * (len(qs) / max(sel.sum(), 1))
            # (keyed on what the solve is given, not on all of HG: the cut, the layers and the bang length are read after
            # it, and changing them rebuilt it)
            key = (head_key, HG['voxel_mm'], _arr_key(X0[sel], nn[sel], hw[sel], cdir[sel]), round(float(sgm), 7),
                   [HG[k] for k in ('passes', 'gravity', 'bend', 'bend_tip', 'clear_mm', 'friction', 'stick', 'fill', 'fill_voxel_mm', 'comb')],
                   _src_key(open(HR.__file__).read()))
            Xs, hrep = _cached(cache, 'hang', key,
                               lambda: HR.solve(X0[sel], nn[sel], sdf, sgm, hairs=hw[sel], passes=HG['passes'], gravity=HG['gravity'],
                                                bend=HG['bend'], bend_tip=HG['bend_tip'], clear=HG['clear_mm'] * MM,
                                                friction=HG['friction'], stick=HG['stick'], fill_rest=HG['fill'], fill_voxel=HG['fill_voxel_mm'] * MM,
                                                comb=(cdir[sel], HG['comb'][0], HG['comb'][1], HG['comb'][2]), mm=MM, log=log), log, keep=8)
            log('on_top_hang %s' % {k: (round(v, 4) if isinstance(v, float) else v) for k, v in hrep.items()})
            Xa = np.zeros_like(X0); Xa[sel] = Xs
            for sd_, g_ in ((1.0, 0), (-1.0, 0), (1.0, 1), (-1.0, 1), (1.0, 2), (-1.0, 2)):
                ks = np.array([j for j, q in enumerate(qs) if sg[q] == sd_ and grp[j] == g_], int)
                if not len(ks):
                    continue
                ks = ks[np.argsort([a0[qs[j]] for j in ks])]
                sv = np.where(sel[ks])[0]
                for r_, j in enumerate(ks):
                    if sel[j]:
                        continue
                    b_ = np.searchsorted(sv, r_); lo_, hi_ = sv[max(b_ - 1, 0)], sv[min(b_, len(sv) - 1)]
                    w_ = 0.0 if hi_ == lo_ else (r_ - lo_) / (hi_ - lo_)
                    Xa[j] = Xa[ks[lo_]] * (1 - w_) + Xa[ks[hi_]] * w_
                    nn[j] = min(nn[j], nn[ks[lo_]], nn[ks[hi_]])
            # (the cut: the section's ends in one line at the photo's height. Combed out as a ribbon its inner strands
            # run the shorter way and hung to z -1.0, the outer to -0.73)
            for j in range(len(qs)):
                # (John 2026-11-30: "then cut the bangs". The face frame is the curtain bangs: cut at the cheekbone,
                # HG['bang_z'], above the lobe's lowest point so the lobe shows below them)
                cz_ = (HG['bang_z'][0] + HG['bang_z'][1] * (2 * ((hang[qs[j]] * 0.6180339) % 1.0) - 1)) if (grp[j] == 2 and HG.get('bang_z')) else HG['cut_z'] + (RAGGED * ((hang[qs[j]] * 0.6180339) % 1.0) if grp[j] else 0.0)
                if BANG_FROM_ROOTS and x['bang'][hang[qs[j]]]:
                    # (the bangs' cut: the curtain line, MEASURED on the photo, by where the hair hangs; point cut)
                    cz_ = curtain_z(np.abs(Xa[j, :nn[j], 0])) + FRINGE_FEATHER * (2 * ((hang[qs[j]] * 0.6180339) % 1.0) - 1)
                under_ = np.where(Xa[j, :nn[j], 2] < cz_)[0]
                if len(under_):
                    nn[j] = max(under_[0], 4)
            # (John 2026-11-30, on the fullness: 74,500 of the 84,000 hairs at the cheek still ran at the collarbone. The
            # photo's cut is long layers: hair is cut at a LENGTH from its root, so hair rooted high, which first runs
            # over the head, ends higher than hair rooted by the ear. Each strand gives up HG['layers'] of the extra
            # way it runs on the head (0: one length, every hair to the hem; 1: one length from the root). MEASURED on
            # the photo: its ends show from the jaw (z about 0.1) through the collarbone to the hem.)
            if HG.get('layers'):
                sh_ = np.array([np.linalg.norm(np.diff(lines[hang[q]][:hand[hang[q]] + 1], axis=0), axis=1).sum() for q in qs])
                s0_ = np.percentile(sh_[grp != 2], 50) if (grp != 2).any() else 0.0
                for j in range(len(qs)):
                    if grp[j] != 2:
                        nn[j] = max(int(nn[j] - HG['layers'] * max(sh_[j] - s0_, 0.0) / sgm), 8)
            v_ = (np.arange(Nn) * HG['seg_mm'])[:, None]
            for j, q in enumerate(qs):
                i = hang[q]; h_ = hand[i]; l = lines[i]
                x_ = Xa[j, :nn[j]] + (l[h_] - Xa[j, 0])[None] * np.exp(-v_[:nn[j]] / 40.0)      # (from its own release point)
                s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x_, axis=0), axis=1))]
                tt = np.arange(0, s_[-1], step)
                x_ = np.c_[[np.interp(tt, s_, x_[:, c]) for c in range(3)]].T
                head_pre[i] = l[:h_ + 1].copy()
                lines[i] = _join(np.r_[l[:h_], x_], h_)
                lifted += 1
        for q, i in enumerate(hang):
            if not inner[q] or ON_TOP.get('solve'):
                continue
            l = lines[i].copy(); h_ = hand[i]
            seg = l[h_:]
            th_ = SF.theta(seg); rr_ = np.hypot(seg[:, 0] - SF.AXIS[0], seg[:, 1] - SF.AXIS[1])
            ia = np.clip(np.digitize(np.abs(th_), A_) - 1, 0, nb_a - 1); iz = np.clip(np.digitize(seg[:, 2], Z_) - 1, 0, nb_z - 1)
            k_ = int(sg[q] < 0)
            want = np.zeros(len(seg))
            for t_, (u_, v_) in enumerate(zip(ia, iz)):
                nbh = Rmax[k_, max(u_ - 1, 0):u_ + 2, max(v_ - 1, 0):v_ + 2]
                if np.isfinite(nbh).any():
                    want[t_] = np.nanmax(nbh) + ON_TOP['gap_mm'] * MM
            w_ = SF.sm(ON_TOP['in_z'][0], ON_TOP['in_z'][1], seg[:, 2])
            push = np.maximum(want - rr_, 0) * w_
            push = _g1(push, FAIR_MM / SEG_MM, mode='nearest') * w_
            if push.max() > 0:
                lifted += 1
            rn = rr_ + push
            seg = np.c_[SF.AXIS[0] + rn * np.sin(th_), SF.AXIS[1] - rn * np.cos(th_), seg[:, 2]]
            lines[i] = np.r_[l[:h_], seg]
        sides_over = 0
        if ON_TOP.get('order') == 'back_first' and not (ON_TOP.get('solve') and ON_TOP_HANG.get('sides')):
            # (John 2026-11-29: "you got the wrong order of layering: first you let the back flow bare to the chest, then
            # the sides overlaid on top". The back section is solved on the body above; now each side line (face frame
            # and front fall) stands at least ON_TOP['gap_mm'] outside the back section's outer face at its angle and
            # height, the push faired along the hair and held at the head end)
            Gmax = np.full((2, nb_a, nb_z), np.nan)
            for q, i in enumerate(hang):
                if not inner[q]:
                    continue
                l = lines[i][hand[i]:]
                th_ = SF.theta(l); rr_ = np.hypot(l[:, 0] - SF.AXIS[0], l[:, 1] - SF.AXIS[1])
                ia = np.clip(np.digitize(np.abs(th_), A_) - 1, 0, nb_a - 1); iz = np.clip(np.digitize(l[:, 2], Z_) - 1, 0, nb_z - 1)
                k_ = int(sg[q] < 0)
                for u_, v_, r_ in zip(ia, iz, rr_):
                    if not (Gmax[k_, u_, v_] >= r_):
                        Gmax[k_, u_, v_] = r_
            from scipy.ndimage import gaussian_filter as _gf
            for k_ in (0, 1):
                fin = np.isfinite(Gmax[k_]); w_ = _gf(fin.astype(float), 1.0)
                Gmax[k_] = np.where(w_ > 0.15, _gf(np.where(fin, Gmax[k_], 0.0), 1.0) / np.maximum(w_, 1e-6), np.nan)
            for q, i in enumerate(hang):
                if not front[q] or basin[i] not in (1, 2):
                    continue
                l = lines[i].copy(); h_ = hand[i]; seg = l[h_:]
                th_ = SF.theta(seg); rr_ = np.hypot(seg[:, 0] - SF.AXIS[0], seg[:, 1] - SF.AXIS[1])
                ia = np.clip(np.digitize(np.abs(th_), A_) - 1, 0, nb_a - 1); iz = np.clip(np.digitize(seg[:, 2], Z_) - 1, 0, nb_z - 1)
                k_ = int(sg[q] < 0)
                want = Gmax[k_, ia, iz] + ON_TOP['gap_mm'] * MM
                push = np.where(np.isfinite(want), np.maximum(want - rr_, 0), 0.0)
                if push.max() <= 0:
                    continue
                hold_ = 1 - np.exp(-np.arange(len(seg)) / 3.0)      # (none at the release, full within 8 mm: the side over the back section from just below the head, measured 20 mm inside it at the ear when held over 25 mm)
                push = _g1(push, FAIR_MM / SEG_MM, mode='nearest')
                push = push * hold_
                rn = rr_ + push
                lines[i] = np.r_[l[:h_], np.c_[SF.AXIS[0] + rn * np.sin(th_), SF.AXIS[1] - rn * np.cos(th_), seg[:, 2]]]
                sides_over += 1
        log('on_top %s' % dict(lines=int(inner.sum()), lifted=lifted, sides_over=sides_over, order=ON_TOP.get('order')))
    hand_all = hand
    if ROOT_SOLVE['on']:
        # (the bangs take part in the root solve: they lie on the head for their whole length)
        hand = hand.copy()
        for i in np.where(kind == 1)[0]:
            if ROOT_SOLVE.get('bangs', True) and hand[i] < 6 and len(lines[i]) > 12:
                hand[i] = len(lines[i]) - 1
        _os = __import__("os"); __import__("sys").path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "solvers", "hair")); import hang_rods as HR
        from scipy.spatial import cKDTree as _KD
        RS = ROOT_SOLVE; sg_ = RS['seg_mm'] * MM
        hsdf = _cached(cache, 'headsdf', (head_key, RS['voxel_mm'], _src_key(open(HR.__file__).read().split('def _sample')[0])),
                       lambda: HR.body_field(lambda X_: depth(X_) > 0, (-0.62, -0.68, 0.15), (0.62, 0.72, 1.2), RS['voxel_mm'] * MM), log)
        ids = np.array([i for i in range(n) if basin[i] >= 0 and hand[i] >= 6 and len(lines[i]) > hand[i]], int)
        arc = lambda l: np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
        rs = np.random.default_rng(11)
        # (every RS['every']th root by its place on the scalp: a spread of roots, each standing for its neighbours)
        o_ = ids[np.lexsort((np.round(np.array([lines[i][0, 1] for i in ids]) / (6 * MM)), np.round(np.array([lines[i][0, 2] for i in ids]) / (6 * MM))))]
        sel_ = o_[::RS['every']]
        _, site = _KD(F['P']).query(np.array([lines[i][0] for i in sel_]))
        Ys = []; ns = []; T1 = []; pull = []; sets = []; Yo = []
        for k_, i in enumerate(sel_):
            # (the strand: the line ON THE HEAD, then over_mm straight on the way it leaves. It took the hung line there
            # before, so every change to the side hang rebuilt the roots, John 2026-11-30: "cache properly so you don't
            # rebuild the entire roots each time". The overhang only gives the strand's end something to be drawn by.)
            # Taken before the fall is faired in: the fairing moves the last 14 nodes on the head by up to 1.4 mm, MEASURED,
            # and that alone rebuilt the roots on every change to the hang.
            l = head_pre.get(i, lines[i][:hand[i] + 1]); s_ = arc(l)
            pd = l[-1] - l[max(hand[i] - 8, 0)]; pd = pd / max(np.linalg.norm(pd), 1e-12)
            t_ = np.arange(0, s_[-1] + RS['over_mm'] * MM, sg_)
            Y = np.c_[[np.interp(t_, s_, l[:, c]) for c in range(3)]].T + np.maximum(t_ - s_[-1], 0)[:, None] * pd; Yo.append(Y)
            N_ = F['N'][site[k_]]; g_ = F['dir'][site[k_]]
            a_ = np.radians(F['exit_deg'][site[k_]] + rs.uniform(-1, 1) * RS['jitter_deg'][0]); b_ = np.radians(rs.uniform(-1, 1) * RS['jitter_deg'][1])
            g_ = np.cos(b_) * g_ + np.sin(b_) * np.cross(N_, g_)
            a_ = min(a_ + np.radians(RS['lift_deg']), np.radians(85.0))
            T1.append(np.cos(a_) * g_ + np.sin(a_) * N_)
            # (the set: from the root along T1, over into the line's own way at 1.2 set lengths, a Hermite curve)
            ks_ = int(min(1.2 * RS['set_mm'] * MM / sg_, len(Y) - 3))
            if ks_ >= 4:
                p1_ = Y[ks_]; m1_ = Y[ks_ + 1] - Y[ks_ - 1]; m1_ = m1_ / max(np.linalg.norm(m1_), 1e-12)
                c_ = np.linalg.norm(p1_ - Y[0]); u_ = (np.arange(ks_ + 1) / ks_)[:, None]
                Hc = (2 * u_ ** 3 - 3 * u_ ** 2 + 1) * Y[0] + (u_ ** 3 - 2 * u_ ** 2 + u_) * T1[-1] * c_ * 1.3 + (-2 * u_ ** 3 + 3 * u_ ** 2) * p1_ + (u_ ** 3 - u_ ** 2) * m1_ * c_ * 1.3
                sH = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Hc, axis=0), axis=1))]
                kn = int(sH[-1] / sg_)                                    # (at the strand's own step: the arch is longer than the chord)
                Hn = np.c_[[np.interp(np.arange(kn + 1) * sg_, sH, Hc[:, c]) for c in range(3)]].T
                Y = np.r_[Hn, Y[ks_ + 1:]]
            sets.append(min(int(RS['set_mm'] * MM / sg_), len(Y) - 2))
            pull.append(pd)
            Ys.append(Y); ns.append(len(Y))
        Nn_ = max(ns); X0r = np.zeros((len(sel_), Nn_, 3))
        for k_, Y in enumerate(Ys):
            e_ = Y[-1] - Y[-2]; e_ = e_ / max(np.linalg.norm(e_), 1e-12)   # (past its end: straight on, at full step, so the
            X0r[k_, :len(Y)] = Y                                           #  length solve has no zero segments)
            X0r[k_, len(Y):] = Y[-1] + (np.arange(1, Nn_ - len(Y) + 1) * sg_)[:, None] * e_
            X0r[k_, 1] = Y[0] + np.array(T1[k_]) * sg_
        ns = np.array(ns); hw_ = np.array([hairs[i] for i in sel_]) * (len(ids) / max(len(sel_), 1))
        # (the set and the volume, as Iben et al. hold a groom: the first set_mm drawn to the styled arch, most at the
        # root and not at all at its end; and each node kept at least its own height off the skin. A strand's height
        # is the start state's (each LINE then lies at its own share of it, RS['depth'], below): the hairs fill the
        # layer from the outer face in, where the field laid them all in that face, a hollow shell. With neither, 600 passes pressed every strand
        # flat onto the skin, 0.8 mm off it: the fill's 4 mm grid cannot hold a layer that is 0.65 mm of solid hair.)
        d0_ = HR._sample(hsdf, X0r.reshape(-1, 3))[0].reshape(len(sel_), Nn_)
        kk_ = np.arange(Nn_)[None]
        setw = np.clip(1 - kk_ / np.maximum(np.array(sets)[:, None], 1), 0, 1) ** 2
        # (and the combed way held lightly all along the head, RS['comb_hold']: with the set held only at the root,
        # the pull on each strand's end drew it taut from root to tip; the side hair over the forehead moved 20 to
        # 27 mm back, MEASURED, and left only the thin front pieces there: the recesses John circled at both temples)
        setw = np.maximum(setw, RS['comb_hold'] * (kk_ < (ns[:, None] - int(RS['over_mm'] / RS['seg_mm']))))
        floor_ = np.maximum(d0_, RS['clear_mm'] * MM) * (kk_ < (ns[:, None] - int(RS['over_mm'] / RS['seg_mm'])))
        rest_ = X0r.copy()                                               # (the rest shape: the set, then straight)
        for k_ in range(len(sel_)):
            e_ = rest_[k_, sets[k_]] - rest_[k_, sets[k_] - 1]
            rest_[k_, sets[k_] + 1:] = rest_[k_, sets[k_]] + np.arange(1, Nn_ - sets[k_])[:, None] * e_
        # (keyed on what the solve is given: the depth share and the fade are read after it)
        key = (head_key, RS['voxel_mm'], _arr_key(X0r, ns, hw_, rest_, setw, floor_, np.array(pull)), round(float(sg_), 7),
               [RS[k] for k in ('passes', 'gravity', 'bend', 'bend_tip', 'clear_mm', 'friction', 'stick', 'fill', 'fill_voxel_mm', 'pull', 'floor_w')],
               _src_key(open(HR.__file__).read()))
        Xr, rrep = _cached(cache, 'rootsolve', key,
                           lambda: HR.solve(X0r, ns, hsdf, sg_, hairs=hw_, rest=rest_, styled=(X0r, setw), floor=(floor_, RS['floor_w']), passes=RS['passes'], gravity=RS['gravity'], bend=RS['bend'],
                                            bend_tip=RS['bend_tip'], clear=RS['clear_mm'] * MM, friction=RS['friction'], stick=RS['stick'],
                                            fill_rest=RS['fill'], fill_voxel=RS['fill_voxel_mm'] * MM,
                                            comb=(np.array(pull), RS['pull'][0], RS['passes'], RS['pull'][1]), mm=MM, log=log), log, keep=8)
        log('root_solve %s' % {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rrep.items()})
        if RAISED_ROOTS:
            # (John 2026-12-01: "swap to the ponytail branch with the new raised roots", "ReUse the same solved roots":
            # the natural part's solved roots, part and lift, over the first 20 to 45 mm; see raised_roots.py)
            import raised_roots as RRt
            Xr, grep_ = RRt.graft(Xr, ns, np.array([lines[i][0] for i in sel_]), sg_, hsdf, sample=HR._sample)
            log('raised_roots %s' % grep_)
        if globals().get('ROOT_DEBUG'):
            __import__('pickle').dump(dict(X0=X0r, X=Xr, n=ns, sets=sets, rest=rest_, sdf=hsdf), open(ROOT_DEBUG, 'wb'))
        # (each line takes the change of the three solved roots nearest its own, on its side of the part, by arc length
        # from the root, and gives it up before it leaves the head)
        Dr = np.zeros_like(Xr)                                           # (against the line as it was, by arc length from the root)
        for k_, Y in enumerate(Yo):
            m_ = min(len(Y), ns[k_]); Dr[k_, :m_] = Xr[k_, :m_] - Y[:m_]; Dr[k_, m_:] = Dr[k_, m_ - 1]
        rt_ = np.array([lines[i][0] for i in sel_]); kd_ = [_KD(rt_[rt_[:, 0] >= 0]), _KD(rt_[rt_[:, 0] < 0])]
        map_ = [np.where(rt_[:, 0] >= 0)[0], np.where(rt_[:, 0] < 0)[0]]
        for i in ids:
            l = lines[i]; h_ = hand[i]; s_ = arc(l[:h_ + 1]); sd = int(l[0, 0] < 0)
            if len(map_[sd]) < 2:
                continue
            kq = min(3, len(map_[sd]))
            dd_, jj = kd_[sd].query(l[0], k=kq); jj = map_[sd][jj]
            # (its own mix of the three: a random share of each on top of nearness, so neighbouring hairs do not move as
            # one sheet; with plain nearness neighbours still differed by under 1 mm in height)
            ww = (1.0 / np.maximum(dd_, 2 * MM)) * np.random.default_rng(i).dirichlet(np.ones(kq) * 0.6); ww = ww / ww.sum()
            f_ = s_ / sg_; k0 = np.floor(f_).astype(int); fr_ = (f_ - k0)[:, None]
            D = np.zeros((len(s_), 3))
            for w_, j in zip(ww, jj):
                ka = np.minimum(k0, ns[j] - 1); kb_ = np.minimum(k0 + 1, ns[j] - 1)
                D += w_ * (Dr[j, ka] * (1 - fr_) + Dr[j, kb_] * fr_)
            # (along the skin the change is kept only near the root, where the hair turns out of its growth direction;
            # past two set lengths the hair stays where it was combed. Kept all the way, the solve drew every swept
            # hair taut from root to tip, off the forehead's corners, and left bare scalp at both temples. Its height
            # off the skin, the layer the hairs fill, is kept to where the hair leaves the head.)
            gn_ = HR._sample(hsdf, l[:h_ + 1])[1]; gn_ = gn_ / np.maximum(np.linalg.norm(gn_, axis=1, keepdims=True), 1e-9)
            Dn_ = (D * gn_).sum(1, keepdims=True) * gn_
            D = Dn_ + (D - Dn_) * (1 - SF.sm(RS['set_mm'] * MM, 2 * RS['set_mm'] * MM, s_))[:, None]
            D *= (1 - SF.sm(s_[-1] - RS['fade_mm'] * MM, s_[-1], s_))[:, None]
            new = l[:h_ + 1] + D; new[0] = l[0]
            # (John 2026-11-30: "fix this", "the recesses of hair", circling both temples. The share of the layer's
            # depth each hair lies at was given to the SOLVED strands, 0.25 to 1, and each line took a mix of three:
            # the mixes averaged out near 0.6, so no line lay in the outer face any more and the whole front top
            # sank from 15 to 22 mm off the skin to 5 to 13, MEASURED, while the hair beside it stayed at 21 to 28.
            # The share is now each LINE's own, 0.55 to 1 of its height, so the outer face stays where the groom
            # put it and the hairs under it differ by a few millimetres.)
            u_i = RS['depth'][0] + (RS['depth'][1] - RS['depth'][0]) * ((i * 0.6180339887) % 1.0)
            d_, gg = HR._sample(hsdf, new); gg = gg / np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-9)
            new = new - gg * (np.maximum(d_, 0) * (1 - u_i) * SF.sm(0.0, RS['set_mm'] * MM, s_) * (1 - SF.sm(s_[-1] - RS['fade_mm'] * MM, s_[-1], s_)))[:, None]
            new[0] = l[0]
            for _ in range(2):                                           # (kept off the skin)
                d_, gg = HR._sample(hsdf, new); gg = gg / np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-9)
                new[1:] += (gg * np.maximum(RS['clear_mm'] * MM - d_, 0)[:, None])[1:]
            lines[i] = np.r_[new, l[h_ + 1:]]
    hand = hand_all
    if BANG_OVER['on'] and ROOT_SOLVE['on']:
        # (John 2026-11-30: "what are those ... the tufts below the roots". The bangs lay 5 to 8 mm off the skin and the
        # swept side hair 15 to 20 mm, MEASURED: over the temples the side hair covered the bangs, and only their flicked
        # tips came through it, as tufts beside the eyes. Curtain bangs are the front-most section and lie ON the side
        # hair (the photo: their ends rest over the face frame at the cheekbones). Each bang node is now stood at least
        # BANG_OVER['gap_mm'] over the outer face of the other hair under it (the highest within BANG_OVER['reach_mm']
        # round it, by direction from the head's centre), faired along the hair, and never pushed in.)
        from scipy.spatial import cKDTree as _KD2
        from scipy.ndimage import gaussian_filter1d as _g1d
        BO = BANG_OVER
        oth = [l[:min(len(l), (hand[i] if hand[i] > 0 else len(l)) + 40)] for i, l in enumerate(lines) if basin[i] > 0]
        Po = np.concatenate(oth); Po = Po[(Po[:, 1] < 0.1) & (Po[:, 2] > 0.3)]
        Uo = Po - SF.CENTRE; Uo /= np.linalg.norm(Uo, axis=1, keepdims=True)
        ho = HR._sample(hsdf, Po)[0]; kdo = _KD2(Uo)
        lifted_b = 0
        for i in np.where(basin == 0)[0]:
            l = lines[i]
            if len(l) < 4:
                continue
            d_, gg = HR._sample(hsdf, l); gg = gg / np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-9)
            U_ = l - SF.CENTRE; r_ = np.linalg.norm(U_, axis=1); U_ /= r_[:, None]
            nb = kdo.query_ball_point(U_, BO['reach_mm'] * MM / np.maximum(r_, 1e-6).mean())
            want = np.array([ho[j].max() if len(j) else 0.0 for j in nb]) + BO['gap_mm'] * MM
            up = np.maximum(want - d_, 0.0)
            up[:2] = 0.0
            up = np.maximum(_g1d(up, BO['fair']), 0.0) * SF.sm(0.0, 0.15, np.linspace(0, 1, len(l)))
            if up.max() > 0:
                lifted_b += 1
            lines[i] = l + gg * up[:, None]
        log('bang_over %s' % dict(lifted=lifted_b, of=int((basin == 0).sum())))
    # gauges (the recipe's): rank swaps between neighbours, lines turning back, one sink per basin, the photo's widths
    g = {}
    fw_ = np.zeros(len(lines), bool); fw_[hang[inner]] = True           # (the section combed forward is gauged apart: it
    for nm, b, fwd_ in (('front', 2, False), ('back', 3, False), ('back_forward', 3, True)):   # crosses the rest of the back by design)
        for s_ in (1.0, -1.0):
            m = np.where((basin == b) & (fw_ == fwd_) & (np.array([l[0, 0] for l in lines]) * s_ > 0))[0]
            if len(m) < 10:
                continue
            aa = {}
            for zq in (0.4, 0.0, -0.4):
                v = [(abs(SF.theta(lines[i][np.argmin(np.abs(lines[i][:, 2] - zq))][None])[0]), i) for i in m
                     if lines[i][-1, 2] < zq - 0.01]
                aa[zq] = dict((i, t_) for t_, i in v)
            both = [i for i in aa[0.0] if i in aa[-0.4]]                 # (between two heights below every root)
            o = sorted(both, key=lambda i: aa[0.0][i])
            r2 = np.argsort(np.argsort([aa[-0.4][i] for i in o]))
            g['rank_moves_over_3pct_%s_%s' % (nm, 'L' if s_ > 0 else 'R')] = '%d of %d' % (int((np.abs(r2 - np.arange(len(o))) > 0.03 * len(o)).sum()), len(o))
    g['lines_turning_up'] = int(sum((np.diff(lines[i][hand[i]:, 2]) > 1e-6).any() for i in hang if basin[i] > 0))
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gauges', 'hair'))
    import flow_smooth as FS
    bi = sorted(base)
    g['smooth_falls'] = FS.gauge([base[i] for i in bi], [hand[i] for i in bi], 'free')
    # (the fringe is gauged in two parts since it took the falls' root: past the root's arc against the brush, as before,
    # and the arc itself reported apart: a root stood up by the dryer leaves the skin over ROOT_RISE_MM, tighter than
    # any brush, and the falls' roots, the same arc, were never in this gauge: theirs starts where they leave the head)
    def _past(l):
        s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))] / MM
        return l[s_ >= ROOT_RISE_MM + 8.0]
    fr_ = [lines[i] for i in np.where(basin == 0)[0]]
    g['smooth_fringe'] = FS.gauge([p_ for p_ in map(_past, fr_) if len(p_) > 4], None, 'set')
    g['smooth_fringe_with_root'] = {k_: v_ for k_, v_ in FS.gauge(fr_, None, 'set').items() if k_ in ('share_under_bound', 'radius_mm_min', 'ok')}
    tot = hairs.sum()
    g['basin_share_pct'] = {nm: round(100 * float(hairs[basin == b].sum() / tot), 1) for nm, b in
                            (('fringe', 0), ('face framing', 1), ('front fall', 2), ('back fall', 3), ('on the head', -1))}
    A = [l for l, b in zip(lines, basin) if b > 0]
    g['half_width'] = {str(zq): round(float(np.percentile([abs(l[np.argmin(np.abs(l[:, 2] - zq)), 0]) for l in A if l[-1, 2] < zq], 98)), 3)
                       for zq in (0.52, 0.2, -0.15)}
    g['half_width_photo'] = {'0.52': 0.45, '0.2': 0.54, '-0.15': 0.63}
    _fe = [abs(l[np.argmin(np.abs(l[:, 2] + 0.15)), 0]) for l, b in zip(lines, basin) if b == 2 and l[-1, 2] < -0.15]
    g['front_inner_edge_at_-0.15'] = round(float(np.percentile(_fe, 2)), 3) if _fe else None   # (none since the front is cut at the jaw)
    g['ends_z_p5'] = round(float(np.percentile([l[-1, 2] for l in A], 5)), 3)
    log('field2 %s' % g)
    # (the tips' final upward bend, after the gauges: 'lines_turning_up' counts faults in the fall, and this turn is meant)
    inner_l = np.zeros(n, bool); inner_l[np.asarray(hang)[inner]] = True
    hung_l = inner_l.copy()                                              # (every line the hang solve laid: no flick, and its lock carries the whole wave)
    if ON_TOP['on'] and ON_TOP.get('solve') and ON_TOP_HANG.get('sides'):
        for q, i in enumerate(hang):
            if front[q] and basin[i] in (1, 2):
                hung_l[i] = True
    # (the back section that comes forward has no outward flick: its ends turn in, lock_fall's ON_TOP_END. John 2026-11-29:
    # "don't end in tips, it should flow inwards like the picture")
    lines = [_tip_flick(l, *FRINGE_SIDE_FLICK, side=True) if basin[i] == 0 and FRINGE_SIDE_FLICK[1] > 0 else l
             for i, l in enumerate(lines)]
    lines = [_tip_flick(l, *(TIP_FLICK['fringe'] if basin[i] == 0 else TIP_FLICK['side'] if basin[i] in (1, 2) else TIP_FLICK['fall']))
             if basin[i] >= 0 and not hung_l[i] else l for i, l in enumerate(lines)]
    return dict(line=lines, basin=basin, hairs=hairs, root=x['root'], sec=sec, release=hand, kind=kind, gauges=g, inner=inner_l, hung=hung_l)



# ---- locks inside the falls (the ponytail recipe's step 6, for hair that is not tied) ----
# A fall drawn as offsets from one field is one sheet with a texture. Real hair is a bundle of locks: neighbours on the
# head gather into a lock below it, each lock carries its own share of the wave (a little ahead of or behind its
# neighbours, so the locks part in depth), and toward the ends a lock opens into sub-locks. The field stays the shape:
# a lock's axis is the mean of its own field lines, so the locks fill the field's fall and keep its order.
LOCK_SIZE = 160             # DRAFT: field lines per lock (16,000 lines: about 45 locks a side; the recipe's tail took 33)
LOCK_SCALE = {1: 0.25, 2: 2.5, 3: 0.7}   # lock size by fall, as a share of LOCK_SIZE (John 2026-11-28: "use thicker locks and
                            # fewer like the picture for the hair that rests on the chest and thinner ones for the shoulder
                            # locks"): face framing finest, the front fall on the chest 2.5x (the photo shows about 4 or 5
                            # broad locks a side there), the back fall over the shoulders 0.7x
FRONT_TRACE = {1: (0.6,), 2: (2.6, 0.0)}   # TRACED on the photo (hair-rebuild/wavy-photo/photo-lock-trace.png): the front of
                            # each side is two big locks, the inner one beside the face and down the chest and the outer
                            # one over the shoulder's front, waving about half a wave apart (the inner bulges where the
                            # outer draws in); the face-framing pieces ride as one lock. Phase (rad) per lock, inner first
FRONT_SHAPE = {(2, 1.0): ((0.9, 1.05, -0.19, 0.0), (1.95, 1.0, 0.39, 0.0)),
               (2, -1.0): ((0.68, 1.05, -0.15, 0.7), (1.2, 0.92, 0.47, 0.7))}
                            # (the swings 1.5x the traced ratios since SUB_WAVE: pieces out of step thin the lock's mean
                            # swing, and at the traced 0.6 to 1.3 the S read flat in the front test, 2026-11-30)
                            # John 2026-11-30: "vary the waves now". MEASURED on photo-lock-trace.png (679 px per HH, pupils
                            # 190 px apart): per front lock (inner, outer) its swing against WAVE['amp_hh'], its wavelength
                            # against WAVE['lam_hh'], the height its wave starts (z, HH) and a phase added to FRONT_TRACE's.
                            # The outer locks wave from the cheek (z 0.39 one side, 0.47 the other) with peaks 80 and 50 px
                            # apart (1.3x and 0.8x); the inner locks run straight down the chest to the collarbone (z -0.19)
                            # and only then wave, at about half the swing; one side's waves sit 35 px (0.7 rad) below the
                            # other's. Before, all four front locks had the same swing, start and wavelength, so both sides
                            # waved as mirror copies
# (John 2026-11-29, the side view: "figure out what causes that jaggedness". The sides gathered each lock to 0.7 of its
# spread: the lock before the ear and the lock behind it pulled apart, which opened a window behind the jaw, and every
# lock's edge read as a step in the outline. Tested by switching off each lock term in turn: only the gather made the
# window and the steps. The sides no longer gather; their locks part by their own waves.)
CLUMP_B = {3: 0.85, 2: 1.0, 1: 1.0}         # the back fall barely gathers, and LOCK_PLAY scales its locks' own wave and opening: the back is
LOCK_PLAY = {3: 0.3}        # one continuous sheet (John 2026-11-28: "back should be continuous"; gathered, the back's locks
                            # left gaps and a step where they began under the head)
CLUMP = 0.45                # recipe step 6: a lock gathers to this share of its spread on the head
CLUMP_Z = 0.10              # HH below the release over which it gathers
FRONT_DRAW = {0: (0.11, 0.25, -0.20, 0.6, -0.55)}
                            # John 2026-11-30 "keep iterating". MEASURED (gapgauge; photo-lock-trace.png): below the chin the
                            # photo's inner front lock runs in across the collarbone, its inner edge 0.24 head heights from the
                            # middle at the chin and 0.19 at z -0.19, 0.24 lower down; ours hung plumb from the jaw at 0.31 to
                            # 0.32. By the traced lock's index (0 the inner): how far it is drawn in (HH) between two heights,
                            # and the share it goes back out by a third (the lock opens over the bust, 0.27 at z -0.5)
SUB_WAVE = dict(on=True, per=150, ph_sd=0.7, amp=0.35, strand_ph=0.3)   # (per 90, ph_sd 1.1: so many pieces so far out of step
                            # that the lock's S averaged out flat, r115)
                            # John 2026-11-30: "fix the waves", "they are all moving in sync, you need to vary". Each side's
                            # front is two traced locks of about 500 lines, and every line in a lock took the lock's one wave,
                            # so the whole side swung as one sheet. On the photo each big lock is several pieces whose S
                            # curves are offset (one piece bulges where its neighbour draws in). Each lock is now cut across
                            # its width into pieces of about `per` lines (by place across the fall, not by angle round the
                            # axis), each with its own phase of the lock's wave (sd ph_sd rad) and swing (1 +- amp), and each
                            # strand a little phase of its own (sd strand_ph rad)
END_LOCKS = dict(on=True, per=28, t=0.30, k=0.85, k1=0.6, k_from=0.45, k_pow=1.5, k1_pow=1.0, cut=0.45, basins=(1, 2), flat=0.7,
                 curl_mm=(3.0, 7.0), curl_t=0.15, stray=0.01, stray_k=0.5, frame=dict(k1=0.0, k=0.6, curl=0.0))
                            # (r118, John 2026-11-30 "go for it" on toning down: the face frame's pieces gathered from the
                            # release into ropes that, each with its own wave phase, read as ringlets in the side view, and
                            # strays held at 0.2 of the pull stood out at the neck. The face frame (frame) now takes no
                            # primary gather, a lighter thin-lock pull and no end turn; strays 1% at half the pull; turns
                            # 6 to 12 mm. Were curl 8 to 16, stray 2% at 0.2)
                            # (k1 0.6, linear (k1_pow 1): the pieces gather from higher up, so each front lock reads as a few
                            # ribbons with gaps between them, as the photo's do; was 0.3 at tl^1.5, after the flat piece waves
                            # removed the spiral that made this read as ringlets)
                            # John 2026-11-30: "thin locks to finish the ends, right now it's just one flat hair" (circled: the
                            # front falls' ends over the chest). The forward locks kept their full width to a soft cut (no
                            # tip draw for them: TIP_K is off on fwd_lock), so each side ended as one flat sheet. Over the last
                            # t of its fall each front lock now splits across its width into thin locks of about `per`
                            # strands: each strand draws k of the way onto its thin lock's middle, and each thin lock ends at
                            # its own height (up to cut of t shorter), its outer strands first, so every one ends in a point
                            # John, the same day: "research how to get good structured ends" (hair-rebuild/wavy-photo/
                            # ends-research.md; Houdini Hair Clump, XGen Clump, MetaHuman): clumping is a RAMP along the
                            # length, tight at the tip, at two levels. Now: the SUB_WAVE pieces gather k1 x tl^k_pow from the
                            # release (primary), the thin locks k x ((tl - k_from) / (1 - k_from))^k_pow (secondary, convex);
                            # each thin lock is pressed flat across the fall's depth toward the tip (flat: XGen Flatness
                            # Scale) and its end turns through curl_mm (8 to 16 mm) over its last curl_t, neighbours turning
                            # opposite ways (XGen Curl on the clump); stray: the share of strands that keep out of their lock
SUBLOCKS, SUB_OPEN, HAIR_OPEN = 3, 1.4, 0.7   # recipe step 6: 3 sub-locks, middles 1.4x farther out at the tip, hairs 0.7x
END_FADE = 0.08              # HH: a member is weighed out of its lock's axis over this much of its fall's end
OPEN_FROM = 0.0            # recipe step 6: opening starts 12% down the lock
LOCK_IN = 0.20              # HH below the release over which a lock's own wave grows in (John 2026-11-28: "separate locks
                            # earlier"; it grew in with the side's wave, from z 0.38 to 0.12, so the locks parted only low)
LOCK_SWING = 0.5            # DRAFT: a lock's swing across the fall off its side's, as a share of the wave (at 1.0, with the
                            # phase sd 0.9 and the wavelength 12% off, round 4 read as crimp, not loose waves)
LOCK_LAM = 0.04            # DRAFT: a lock's wavelength within this share of its side's
LOCK_PHASE = 0.5            # rad: a lock's own wave phase against its side's (wavy_flow's jitter: a twelfth of a wave)
BACK_VARY = dict(on=True, ph=(1.6, 2.0, 0.8, 3.3), amp=(0.3, 1.3), lam=(0.08, 1.7))
                            # John 2026-11-30: "vary the waves now". RENDERED r112: the back waved as one rippled sheet, every
                            # band level across it, because its locks keep only LOCK_PLAY 0.3 of their own wave (random per
                            # lock, they opened gaps). The back's locks now take their phase, swing and wavelength from smooth
                            # functions of their angle round the body: neighbours stay nearly in step (no gaps), while across
                            # the back the bands tilt and bend. ph: 1.6 sin(2.0 th) + 0.8 sin(3.3 th + 1); amp: 1 + 0.3
                            # sin(1.3 th + 2); lam: 1 + 0.08 sin(1.7 th)
LOCK_DEPTH_MM = 3.0         # DRAFT: and the lock's own swing out of the fall with it (the locks part in depth)


# (John 2026-11-30: "root lift needs a 3d solve so you can get the proper twisting shapes, right now the root looks
# flat". MEASURED on the hair as it was: every root made one arch, 13 mm up in its first 20 mm and then level with the
# scalp; neighbours differed by 2 degrees in direction and under 1 mm in height, so the top shaded as a moulded cap.
# The hair on the head is now SOLVED from the root (solvers/hair/hang_rods.py): each strand a rod that leaves the skin
# in its GROWTH direction (the scalp field's: away from the whorl, forward at the front) at its exit angle (15 to 20
# degrees at the frontal hairline, 5 to 10 at the temples, 30 to 45 on the mid-scalp: scalp_field's exit_deg), and
# has to turn from there into the way it is combed. That turn is the lift and the twist. It lies on the head by
# contact and on other hair by the fill; the hair hanging below is a pull on its end (pull: steps a pass, the share
# of the strand pulled). jitter_deg: each strand's own exit angle and direction (DRAFT). fade_mm: the solve's change
# runs out over this length before the hair leaves the head, so the fall joins as it did.
# Solved with no set, the roots lay flat: 3.5 mm off the scalp at 10 mm, heading down. That is unstyled long hair. The
# photo's roots are blow-dried up (MEASURED: the hair stands 24 mm past the skin at the temple). So the first set_mm of
# each strand, what a set holds, has a REST shape: it leaves in the growth direction lift_deg above its exit angle and
# turns over into the combed way (a curve in 3D), and the solve bends it from there under its weight and the hair on
# it. This is the rest-shape hold of Iben et al., "Holding the Shape in Hair Simulation" (Pixar, SIGGRAPH 2019 Talks).
# lift_deg DRAFT, fitted to the photo's width on the head.)
RAISED_ROOTS = True          # the natural part's solved roots laid over the root solve's first 45 mm (raised_roots.py)
ROOT_SOLVE = dict(on=True, seg_mm=4.0, over_mm=40.0, every=4, passes=1200, gravity=0.05, bend=0.6, bend_tip=0.25, clear_mm=1.0,
                  friction=0.6, stick=0.05, fill=0.05, fill_voxel_mm=4.0, voxel_mm=3.0, pull=(0.1, 0.2), jitter_deg=(6.0, 12.0), fade_mm=30.0, set_mm=45.0, lift_deg=25.0, depth=(0.55, 1.0), floor_w=0.5, comb_hold=0.05)


ON_TOP_END = dict(share=0.22, in_mm=0.0, body_mm=0.0, gather=0.95, wave=1.0)   # DRAFT: the forward section's ends turn in over this share of its fall, by this much toward the (gather: it keeps its width, no rope;
                                                         # at in_mm 22 the two sides met in a point on the breastbone)
                                                         # middle of the chest and this much onto the body (John 2026-11-29: "it should flow inwards like the picture")
TIP_T, TIP_K, TIP_CUT = 0.22, 0.85, 0.7   # DRAFT: the share of a lock's fall over which it draws to a tip, how far in, and how much
                                          # earlier its outermost hairs end
BANG_TIP = 1.0                            # DRAFT: how far a bang lock's hairs draw onto its centre line at the end


TEX = dict(amp=0.25, lam=0.10, tip_amp=0.15, tip_lam=0.0, sub_amp=0.08, sub_lam=0.55, hair_mm=0.5, layer_lam=0.8)   # DRAFT
# (John 2026-11-30 "fix the waves": the sub-lock wave at 0.55 of the wavelength (0.22 of the swing), the hair's at 0.42 of
# it (1.2 mm) and the wavelength shortening 15% to the tip laid a fine ripple over every S: crimp, where the photo's S is
# smooth. The variety now comes from SUB_WAVE's offset pieces instead. Were tip_lam 0.15, sub_amp 0.22, hair_mm 1.2)
LOCK_LONG = 1.2             # HH: the longest locks' fall (release to tip), against which a lock is 'short'


def lock_fall(Fd, seed=5, log=print):
    """Groups the hanging lines (face framing, front and back falls) into locks and rebuilds each line below the head
    as its lock's axis plus its own offset, gathered and then opened. Returns (Fd with new lines and 'lock', gauges)."""
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    rng = np.random.default_rng(seed)
    lines = list(Fd['line']); basin = Fd['basin']; rel = Fd['release']
    lock = np.full(len(lines), -1)
    nl = 0
    fixed = {}; shape = {}; shape_ix = {}
    zg = -0.05                                                        # (where the locks are read: below the jaw, in the fall)
    for b in (1, 2, 3):
        for sd in (1.0, -1.0):
            m = np.where((basin == b) & (np.array([l[0, 0] for l in lines]) * sd > 0))[0]
            if len(m) < 4:
                continue
            feat = []
            for i in m:
                l = lines[i]; r = l[min(rel[i], len(l) - 1)]
                q = l[np.argmin(np.abs(l[:, 2] - zg))] if l[-1, 2] < zg else l[-1]
                feat.append(np.r_[r, q])
            feat = np.array(feat)
            k = max(1, int(round(len(m) / (LOCK_SIZE * LOCK_SCALE[b]))))
            if b in FRONT_TRACE:
                # (traced on the photo, John 2026-11-28: "there are two big ones otherwise it's continuous on the
                # front": the fall is split by its order round the body into the traced locks, each with the traced
                # phase, and nothing finer)
                tr = FRONT_TRACE[b]
                rk = np.argsort(np.argsort(np.abs(SF.theta(feat[:, 3:6])))) / max(len(m) - 1, 1)
                lab = np.minimum((rk * len(tr)).astype(int), len(tr) - 1)
                if b == 1 and len(LAYER_END) > 1:
                    # (the face frame's layers are locks by where they end, not by their place round the body: each
                    # layer draws to its own tip at its own height, so the layers' ends show one above the other)
                    tr = LAYER_PHASE
                    ez = np.array([lines[i][-1, 2] for i in m])
                    cutz = RELEASE_Z - (RELEASE_Z - 0.5 * (LAYER_END[0] + LAYER_END[1])) * TAKE
                    cutz = RELEASE_Z - (RELEASE_Z - cutz) / TAKE
                    lab = (ez < cutz).astype(int)
                shp = FRONT_SHAPE.get((b, sd))
                for j, ph_ in enumerate(tr):
                    fixed[nl + j] = ph_
                    if shp is not None and b != 1:
                        shape[nl + j] = shp[min(j, len(shp) - 1)]; shape_ix[nl + j] = j
                        fixed[nl + j] = ph_ + shape[nl + j][3]
                lock[m] = nl + lab
                nl += len(tr)
                continue
            cen = feat[rng.choice(len(m), k, replace=False)]
            for _ in range(6):                                            # (a few Lloyd steps: even, compact locks)
                lab = cKDTree(cen).query(feat)[1]
                cen = np.array([feat[lab == j].mean(0) if (lab == j).any() else cen[j] for j in range(k)])
            lock[m] = nl + lab
            nl += k
    rep = dict(locks=int(nl), lines_per_lock=round(float((lock >= 0).sum() / max(nl, 1)), 1))
    step = SEG_MM * MM
    inner_l = np.asarray(Fd.get('hung', Fd.get('inner', np.zeros(len(lines), bool))))
    for j in range(nl):
        m = np.where(lock == j)[0]
        if len(m) == 0:
            continue
        fwd_lock = bool(inner_l[m].mean() > 0.5)
        top = max(lines[i][min(rel[i], len(lines[i]) - 1), 2] for i in m)
        bot = min(lines[i][-1, 2] for i in m)
        zz = np.arange(top, bot - step, -step)
        # each member's fall as x(z), y(z): monotonic in z below its release (gauged: no line turns up)
        X = np.full((len(m), len(zz), 2), np.nan)
        for a_, i in enumerate(m):
            f = lines[i][rel[i]:]
            if len(f) < 2:
                continue
            o = np.argsort(-f[:, 2]); zf = -f[o, 2]
            ok = (zz <= f[0, 2] + 1e-9) & (zz >= f[-1, 2] - 1e-9)
            X[a_, ok, 0] = np.interp(-zz[ok], zf, f[o, 0]); X[a_, ok, 1] = np.interp(-zz[ok], zf, f[o, 1])
        # (each member is held at its last place past its end and weighed out over the last END_FADE of its fall, so
        # the axis does not jump where a shorter hair ends: a mean that loses a member in one step turns a corner)
        Xh = X.copy(); Wt = np.zeros(X.shape[:2])
        for a_ in range(len(m)):
            ok = ~np.isnan(X[a_, :, 0])
            if not ok.any():
                continue
            last = np.where(ok)[0][-1]; first = np.where(ok)[0][0]
            Xh[a_, last + 1:] = X[a_, last]; Xh[a_, :first] = X[a_, first]
            zl = zz[last]
            Wt[a_] = SF.sm(zl, zl + END_FADE, zz) * (np.arange(len(zz)) >= first)
        Wt = Wt + 1e-9
        ax = (Xh * Wt[..., None]).sum(0) / Wt.sum(0)[:, None]
        for c in range(2):
            ax[:, c] = gaussian_filter1d(ax[:, c], 4.0, mode='nearest')
        # the lock's own wave: a phase ahead of or behind its side's, out of the fall (radially from the body's axis)
        # (the side's wave is replaced by the lock's own: its phase and wavelength a little off its side's, the swing
        # across the fall as large as the side's and LOCK_DEPTH_MM out of it. With the side's wave alone every lock
        # waved in step and the fall read as one rippled sheet in the first render.)
        bl = int(basin[m[0]])
        en = SF.sm(RELEASE_Z, RELEASE_Z - LOCK_IN, zz) * LOCK_PLAY.get(bl, 1.0)                  # (from the release: the locks part high)
        ph = rng.normal(0, LOCK_PHASE); lam_l = WAVE['lam_hh'] * (1 + LOCK_LAM * rng.uniform(-1, 1))
        if j in fixed:
            ph, lam_l = fixed[j], WAVE['lam_hh']
        psi = 2 * np.pi * (WAVE_OUT_Z - zz) / WAVE['lam_hh']
        # (John 2026-11-29: "read how to vary frequency, amplitude and wave length to get layering and texture". What the
        # grooming tools do, and what is done here:
        #  - a clump has its own noise, "Noise Frequency" in "cycles per-clump", and "Noise Correlation" keeps
        #    "neighboring hairs" together (Maya XGen Clump modifier): each lock has its own wavelength and size
        #    (TEX['lam'], TEX['amp']: a share either way), its hairs waving with it;
        #  - "Noise Scale" is a ramp from root to tip and a curl's radius runs from "Factor Start" to "Factor End", its
        #    "Frequency" free to "vary for different points of the same curve" (XGen; Blender Curl Hair Curves): the
        #    wave grows toward the tip (TEX['tip_amp']) and its wavelength shortens (TEX['tip_lam']), as a curl
        #    tightens where the hair is lighter;
        #  - clumps are stacked, a secondary Clump at a higher "Density" under the primary (XGen workflow tips), and a
        #    curl takes a "Random Offset per curve": each sub-lock carries a smaller, shorter wave of its own
        #    (TEX['sub_amp'], TEX['sub_lam']) and each hair a small one about its sub-lock's (TEX['hair_mm']);
        #  - layers: a shorter lock's wave is also shorter (its wavelength scaled toward TEX['layer_lam'] by how much
        #    shorter than the longest it is), so the layers do not wave in step and each reads apart.)
        fr = np.clip((top - zz) / max(top - bot, 1e-6), 0, 1)
        short = float(np.clip(1 - (top - bot) / LOCK_LONG, 0, 1))
        amp_l = (1 + TEX['amp'] * rng.uniform(-1, 1)) * (1 + TEX['tip_amp'] * fr)
        lam_l = lam_l * (1 + TEX['lam'] * rng.uniform(-1, 1)) * (1 - (1 - TEX['layer_lam']) * short)
        st = 1.0
        if j in fixed:
            a_s, l_s, z_s = (shape[j][0], shape[j][1], shape[j][2]) if j in shape else (FRAME_WAVE[0], FRAME_WAVE[1], None)
            amp_l, lam_l = a_s * (1 + TEX['tip_amp'] * fr), WAVE['lam_hh'] * l_s
            if z_s is not None:
                st = SF.sm(z_s, z_s - 0.15, zz)                                   # (the lock hangs straight above its wave)
        vary_b = BACK_VARY['on'] and bl == 3 and not fwd_lock and j not in fixed
        if vary_b:
            mid_ = len(zz) // 2
            th_ = float(np.arctan2(ax[mid_, 0] - SF.AXIS[0], -(ax[mid_, 1] - SF.AXIS[1])))
            a1, f1, a2, f2 = BACK_VARY['ph']
            ph = a1 * np.sin(f1 * th_) + a2 * np.sin(f2 * th_ + 1.0)
            amp_l = (1 + BACK_VARY['amp'][0] * np.sin(BACK_VARY['amp'][1] * th_ + 2.0)) * (1 + TEX['tip_amp'] * fr)
            lam_l = WAVE['lam_hh'] * (1 + BACK_VARY['lam'][0] * np.sin(BACK_VARY['lam'][1] * th_))
            en = SF.sm(RELEASE_Z, RELEASE_Z - LOCK_IN, zz)
        lam_z = lam_l * (1 - TEX['tip_lam'] * fr)
        psl = 2 * np.pi * (WAVE_OUT_Z - top) / lam_l + ph + np.cumsum(2 * np.pi * step / lam_z)
        ph_sub = rng.uniform(0, 2 * np.pi, SUBLOCKS)
        out = ax - np.array(SF.AXIS)[None]
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        tan = np.c_[-out[:, 1], out[:, 0]]
        ax2 = ax + out * (st * en * amp_l * LOCK_DEPTH_MM * MM * np.sin(psl + 0.5 * np.pi))[:, None] \
            + tan * (st * WAVE['amp_hh'] * ((ON_TOP_END['wave'] * SF.sm(RELEASE_Z, RELEASE_Z - LOCK_IN, zz) * amp_l * np.sin(psl)) if fwd_lock else en * (1.0 if vary_b else LOCK_SWING) * (amp_l * np.sin(psl) - np.sin(psi))))[:, None] * (1.0 if vary_b else np.sign(np.mean(ax[:, 0]) + 1e-9))
        # (the back's swing keeps one direction round the body, not mirrored by side: mirrored, the two locks either side
        # of the middle would swing apart and open a seam down the back)
        # (the forward section is hung straight, with no wave of the fall's in it: its locks carry the whole wave, where
        # the other falls' locks carry only their difference from their side's)
        # sub-locks: by the side of the axis each member lies on at mid-fall
        mid = len(zz) // 2
        om = np.nan_to_num(X[:, mid] - ax[mid])
        ang = np.arctan2(om[:, 1], om[:, 0])
        far = np.linalg.norm(om, axis=1); far = np.argsort(np.argsort(far)) / max(len(far) - 1, 1)
        sub = np.floor(((ang - ang.min()) / max(np.ptp(ang), 1e-9)) * SUBLOCKS * 0.999).astype(int)
        if SUB_WAVE['on']:
            npc = max(2, int(round(len(m) / SUB_WAVE['per'])))
            across = om @ tan[mid]
            piece = np.minimum((np.argsort(np.argsort(across)) / max(len(m), 1) * npc).astype(int), npc - 1)
            pc_ph = rng.normal(0, SUB_WAVE['ph_sd'] * LOCK_PLAY.get(bl, 1.0), npc);   # (the back stays one sheet)
            pc_amp = 1 + SUB_WAVE['amp'] * rng.uniform(-1, 1, npc)
            env_ = st * (ON_TOP_END['wave'] * SF.sm(RELEASE_Z, RELEASE_Z - LOCK_IN, zz) if fwd_lock else SF.sm(RELEASE_Z, RELEASE_Z - LOCK_IN, zz))
            sgn_ = 1.0 if vary_b else np.sign(np.mean(ax[:, 0]) + 1e-9)
        el_on = END_LOCKS['on'] and bl in END_LOCKS['basins'] and (fwd_lock or bl == 1)
        if el_on:
            acr_ = om @ tan[mid]
            nst = max(1, int(round(len(m) / END_LOCKS['per'])))
            strip = np.minimum((np.argsort(np.argsort(acr_)) / max(len(m), 1) * nst).astype(int), nst - 1)
            st_cut = rng.uniform(0, 1, nst)                                     # (each thin lock its own length)
            r_in = np.zeros(len(m))                                             # (each strand's place from its thin lock's middle)
            for k_ in range(nst):
                w_ = np.where(strip == k_)[0]
                if len(w_) > 1:
                    d_ = np.abs(acr_[w_] - np.median(acr_[w_])); r_in[w_] = np.argsort(np.argsort(d_)) / (len(w_) - 1)
            NEW = np.full((len(m), len(zz), 2), np.nan)
        pend = []
        for a_, i in enumerate(m):
            f = lines[i][rel[i]:]
            if len(f) < 2:
                continue
            ok = ~np.isnan(X[a_, :, 0])
            if ok.sum() < 3:
                continue
            zi = zz[ok]; Xi = X[a_, ok]; A = ax[ok]; A2 = ax2[ok]
            t = np.clip((zi[0] - zi) / max(zi[0] - zi[-1], 1e-6), 0, 1)                  # (0 at the release, 1 at the tip)
            gather = 1 - (1 - (ON_TOP_END['gather'] if fwd_lock else CLUMP_B.get(bl, CLUMP))) * SF.sm(zi[0], zi[0] - CLUMP_Z, zi)
            opn = SF.sm(OPEN_FROM, 1.0, t) * LOCK_PLAY.get(bl, 1.0)
            ss = sub == sub[a_]
            sc = (((Xh[ss] - ax[None]) * Wt[ss][..., None]).sum(0) / Wt[ss].sum(0)[:, None])[ok]
            sc = np.c_[[gaussian_filter1d(sc[:, c], 4.0, mode='nearest') for c in range(2)]].T
            own = (Xi - A) - sc
            # (John 2026-11-29: "make all locks to a tip like the picture". Over the last TIP_T of the lock's fall its
            # hairs draw in onto the axis (by TIP_K), and the hairs farthest from the axis end first (up to TIP_CUT of
            # that stretch earlier), so the lock ends in a point, not a cut edge.)
            tl = np.clip((top - zi) / max(top - bot, 1e-6), 0, 1)
            conv = 1 - TIP_K * SF.sm(1 - TIP_T, 1.0, tl) * (0.0 if fwd_lock else 1.0)
            new = A2 + (sc * (gather + (SUB_OPEN - 1) * opn * gather)[:, None] + own * (gather * (1 + (HAIR_OPEN) * opn))[:, None]) * conv[:, None]
            # (the sub-lock's own wave and the hair's, across the fall and out of it a quarter wave on)
            ps_ = psl[ok] * (1.0 / TEX['sub_lam']) + ph_sub[sub[a_]]
            ph_ = ps_ * 1.3 + 2 * np.pi * ((i * 0.6180339) % 1.0)
            wv_ = (TEX['sub_amp'] * WAVE['amp_hh'] * np.sin(ps_) + TEX['hair_mm'] * MM * np.sin(ph_)) * (en[ok] * (1 + TEX['tip_amp'] * fr[ok]))
            wo_ = 0.5 * (TEX['sub_amp'] * WAVE['amp_hh'] * np.cos(ps_) + TEX['hair_mm'] * MM * np.cos(ph_)) * en[ok]
            new = new + (tan[ok] * wv_[:, None] + out[ok] * wo_[:, None]) * conv[:, None]
            if SUB_WAVE['on']:
                # (the piece's and the strand's own phase of the lock's wave: the difference from the lock's swing)
                d_ = pc_ph[piece[a_]] + rng.normal(0, SUB_WAVE['strand_ph'])
                env = env_ if np.ndim(env_) else np.full(len(zz), env_)
                dw = WAVE['amp_hh'] * env[ok] * amp_l[ok] * (pc_amp[piece[a_]] * np.sin(psl[ok] + d_) - np.sin(psl[ok]))
                do = SUB_WAVE.get('depth', 0.0) * LOCK_DEPTH_MM * MM * env[ok] * amp_l[ok] * (np.cos(psl[ok] + d_) - np.cos(psl[ok]))
                # (depth 0: a piece waves in the plane of its fall. With a quarter-turned swing in depth as well, each
                # piece made a helix, and once the ends gathered the pieces into ropes (END_LOCKS k1) they read as
                # ringlets in the side view, r118 and r119. 2B waves are flat S bends, not spirals)
                new = new + (tan[ok] * (sgn_ * dw)[:, None] + out[ok] * do[:, None]) * conv[:, None]
            if bl == 1 and LAYER_HOOK[0] > 0:
                # (a layer's end turns in toward the neck, the hook John drew at the jaw on the photo: the round
                # brush's turn at the ends, over the last LAYER_HOOK[1] of the layer's fall)
                new = new.copy()
                new[:, 0] -= np.sign(np.mean(ax[:, 0]) + 1e-9) * LAYER_HOOK[0] * MM * SF.sm(1 - LAYER_HOOK[1], 1.0, tl) ** 2
            if j in shape_ix and shape_ix[j] in FRONT_DRAW:
                dd_, za_, zb_, bk_, zc_ = FRONT_DRAW[shape_ix[j]]
                new = new.copy()
                new[:, 0] -= np.sign(np.mean(ax[:, 0]) + 1e-9) * dd_ * (SF.sm(za_, zb_, zi) - bk_ * SF.sm(zb_, zc_, zi))
            if fwd_lock:
                # (the forward section keeps its width to the end and its ends turn IN, toward the middle of the chest and
                # onto the body, as the photo's locks on the chest do: a round brush's turn under)
                e_ = SF.sm(1 - ON_TOP_END['share'], 1.0, tl) ** 2
                new = new.copy()
                new[:, 0] -= np.sign(np.mean(ax[:, 0]) + 1e-9) * ON_TOP_END['in_mm'] * MM * e_
                new = new - out[ok] * (ON_TOP_END['body_mm'] * MM * e_)[:, None]
            if el_on:
                NEW[a_, ok] = new
            pend.append((a_, i, ok, new, zi, tl))
        if el_on:
            with np.errstate(invalid='ignore'):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    SC = np.stack([np.nanmean(np.where((strip == k_)[:, None, None], NEW, np.nan), axis=0) for k_ in range(nst)])
                    PCc = np.stack([np.nanmean(np.where((piece == k_)[:, None, None], NEW, np.nan), axis=0) for k_ in range(npc)]) \
                        if SUB_WAVE['on'] else None
            curl_amt = rng.uniform(*END_LOCKS['curl_mm'], nst) * np.where(np.arange(nst) % 2, 1.0, -1.0)
            stray = rng.uniform(0, 1, len(m)) < END_LOCKS['stray']
        for a_, i, ok, new, zi, tl in pend:
            keep = zi >= bot + TIP_CUT * TIP_T * (top - bot) * far[a_] * (0.35 if fwd_lock else 1.0)     # (the forward section: a soft line, not a ruled one, and no point)
            if el_on:
                T_ = END_LOCKS['t']; E = END_LOCKS
                c_ = SC[strip[a_], ok]
                good = ~np.isnan(c_[:, 0])
                kp = E['stray_k'] if stray[a_] else 1.0                         # (a stray keeps partly out of its lock)
                fr_ = E['frame'] if bl == 1 else dict(k1=1.0, k=1.0, curl=1.0)   # (the face frame: shares of each)
                new = new.copy()
                if PCc is not None:
                    pc_ = PCc[piece[a_], ok]; g1 = kp * E['k1'] * (fr_['k1'] if bl == 1 else 1.0) * tl ** E.get('k1_pow', E['k_pow'])
                    gg = good & ~np.isnan(pc_[:, 0])
                    new[gg] += (pc_[gg] - new[gg]) * g1[gg, None]
                    c_ = c_.copy(); c_[gg] += (pc_[gg] - c_[gg]) * g1[gg, None]            # (the thin lock goes with its piece)
                g_ = kp * E['k'] * (fr_['k'] if bl == 1 else 1.0) * np.clip((tl - E['k_from']) / (1 - E['k_from']), 0, 1) ** E['k_pow']
                new[good] = new[good] + (c_[good] - new[good]) * g_[good, None]
                # flatness: the strand's offset from its thin lock's middle, pressed across the fall's depth
                o_ = out[ok][good]; d_ = ((new[good] - c_[good]) * o_).sum(1)
                new[good] -= o_ * (d_ * E['flat'] * np.clip(tl[good] / 1.0, 0, 1) ** 2)[:, None]
                # the thin lock's end turns (the same for all its strands, so the lock bends as one)
                end_s = 1.0 - E['cut'] * T_ * st_cut[strip[a_]]
                u_ = np.clip((tl - (end_s - E['curl_t'])) / E['curl_t'], 0, 1)
                new += (tan[ok] * (curl_amt[strip[a_]] * MM * u_ * u_)[:, None] - out[ok] * (0.3 * abs(curl_amt[strip[a_]]) * MM * u_ * u_)[:, None]) * fr_['curl']
                # (the thin lock's end: its own length, and its outer strands end first, so it comes to a point)
                end_t = 1.0 - END_LOCKS['cut'] * T_ * st_cut[strip[a_]] - 0.5 * T_ * r_in[a_] ** 1.5
                keep = keep & (tl <= end_t)
            p = np.c_[new, zi]
            if keep.sum() >= 4:
                p = p[keep]
            p[:, :2] = p[:, :2] + (lines[i][rel[i], :2] - p[0, :2]) * np.exp(-np.arange(len(p)) / 6.0)[:, None]
            lines[i] = _join(np.r_[lines[i][:rel[i]], p], rel[i])
    out_ = dict(Fd); out_['line'] = lines; out_['lock'] = lock
    log('lock_fall %s' % rep)
    return out_, rep


FCOL = {0: [(217, 138, 31), (180, 100, 10)], 1: [(194, 51, 122), (150, 30, 90)],
        2: [(47, 111, 179), (111, 163, 216), (29, 74, 128)], 3: [(44, 156, 90), (122, 79, 201), (20, 120, 110)], -1: [(150, 150, 150)]}


def draw2(Fd, head_pts, depth, path, views=((0, 4, 'front'), (40, 6, 'three quarter'), (90, 4, 'side'), (180, 4, 'back'), (0, 80, 'top')),
          every=5, px=330):
    """The field as lines over a clay head and body: fringe orange, face framing magenta, the front fall in blues and
    the back fall in greens and purples (the shade changes every section, so the order across a fall can be followed),
    and in red the line where the hair leaves the head."""
    from PIL import Image, ImageDraw
    W, H = int(1.9 * px), int(2.5 * px)
    im = Image.new('RGB', (W * len(views), H + 40), (250, 249, 247))
    dr = ImageDraw.Draw(im)
    pc = head_pts[head_pts[:, 2] > -0.95]
    for v, (az, el, name) in enumerate(views):
        a, e = math.radians(az), math.radians(el)
        fwd = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
        right = np.cross([0, 0, 1.0], fwd); right /= np.linalg.norm(right)
        up = np.cross(fwd, right)
        P = lambda X: np.c_[v * W + W / 2 + (X @ right) * px, 40 + H * 0.36 - (X @ up - 0.5) * px]

        def hid(X):
            t = np.linspace(0.02, 1.3, 22)[None, :, None]
            Q = (X[:, None] + fwd[None, None] * t).reshape(-1, 3)
            return (depth(Q) > 0.004).reshape(len(X), -1).any(1)
        nrm = pc - np.c_[np.zeros(len(pc)), np.full(len(pc), 0.06), np.minimum(pc[:, 2], SF.CENTRE[2])]
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        sh = np.clip(0.74 + 0.26 * (nrm @ (fwd + 0.5 * up - 0.4 * right) / 1.2), 0.5, 1.0)
        vis = ~hid(pc + nrm * 0.006)
        for (x_, y_), s_ in zip(P(pc)[vis], sh[vis]):
            g = int(225 * s_); dr.ellipse((x_ - 2.5, y_ - 2.5, x_ + 2.5, y_ + 2.5), fill=(g, int(g * 0.98), int(g * 0.95)))
        items = []
        for i in range(0, len(Fd['line']), every):
            X = Fd['line'][i][::2]
            if len(X) < 2:
                continue
            cs = FCOL[int(Fd['basin'][i])]; col = cs[int(Fd['sec'][i]) % len(cs)]
            h = hid(X); q = P(X); z = X @ fwd
            for j in range(len(X) - 1):
                if not (h[j] or h[j + 1]):
                    items.append((0.5 * (z[j] + z[j + 1]), tuple(q[j]), tuple(q[j + 1]), col, 1))
            r = Fd['release'][i]
            if Fd['basin'][i] > 0 and 0 < r < len(Fd['line'][i]) - 1:
                Y = Fd['line'][i][r - 1:r + 1]
                if not hid(Y).any():
                    items.append((float(Y[0] @ fwd) + 0.01, tuple(P(Y)[0]), tuple(P(Y)[1]), (224, 32, 32), 3))
        for z, p0, p1, col, w in sorted(items, key=lambda t: t[0]):
            dr.line([p0, p1], fill=col, width=w)
        dr.text((v * W + 12, 12), name, fill=(0, 0, 0))
    im.save(path)
