"""Front locks in place of the fringe (John, 2026-11-30, with a photo of a high ponytail: "Locks in the front instead
of bangs", "Let front grow longer as well"; then, after the fringe grown on into two slabs, "Match the photo").

The photo: the whole front is brushed back into the tie, and one thin lock on each side is left out at the temple's
hairline. It leaves the hairline forward, falls in front of the ear over the cheek in a soft S, and ends below the
jaw. So the fringe's section goes to the tie (ponytail_flow.FRONT_LOCKS swaps the bang section for these patches, and
the root solve sees them as tied hair), and the patches' hairs are laid by lock_line, a design element as the fringe
was. It hangs plumb from the widest point above it (bang_comb._on_skin), never tucking in under the jaw.

    import front_locks as FL; FL.install()      # before ponytail_flow.build / ponytail_render.fibres
"""
import math

import numpy as np

import scalp_field as SF
import ponytail_flow as PF
from bang_comb import _on_skin

MM = SF.MM
TH = (0.55, 0.72)        # |theta| of the patch: the temple's hairline, outside the eye's corner (0.42) and in front of
                         # the temple lock (0.75 to 0.95)
DEPTH_MM = 8.0           # DRAFT: a thin section taken at the hairline (the photo's lock is a narrow ribbon)
END_Z = -0.03            # HH over the chin: the lock ends just below the chin (the photo's ends fall past the jaw;
                         # John: "let front grow longer")
STAGGER_HH = 0.08        # DRAFT: the ends spread up from END_Z by up to this (tapered, not one blunt end)
FORWARD = 0.06           # rad: the lock's middle comes this far round toward the face as it falls (the photo's lock
                         # leaves the hairline forward and hangs over the cheek, in front of the ear)
GATHER = 0.35            # share of a hair's offset from the lock's middle kept at its end (the lock narrows to a ribbon)
WAVE_MM = 70.0           # DRAFT: the S's length (the photo: about one and a half bends over the lock)
WAVE_RAD = 0.07          # DRAFT: its sway round the head (about 9 mm on the cheek)
OFF_MM = (1.0, 6.0)      # the lock's stand-off from the skin at the root and once it hangs
_SIDE = {}


def _side(B, sx):
    if sx not in _SIDE:
        P = B['P'][B['basin'] == 1]
        P = P[np.sign(P[:, 0]) == sx]
        _SIDE[sx] = float(np.mean(SF.theta(P)))
    return _SIDE[sx]


def lock_line(B, i, k=40):
    surf = B['surf']
    P = B['P'][i]
    sx = 1.0 if P[0] >= 0 else -1.0
    th0 = float(SF.theta(P[None])[0]); z0 = float(P[2])
    thm = _side(B, sx)
    u1 = (math.sin(P[0] * 9973.0 + P[1] * 7919.0 + P[2] * 6151.0) * 43758.5453) % 1.0
    z1 = END_Z + STAGGER_HH * u1
    t = np.linspace(0, 1, k)
    z = z0 + (z1 - z0) * t
    th1 = thm - sx * FORWARD + (th0 - thm) * GATHER
    L = (z0 - z1) / MM
    th = th0 + (th1 - th0) * SF.sm(0.0, 0.3, t) + sx * WAVE_RAD * SF.sm(0.1, 0.35, t) * np.sin(2 * np.pi * t * L / WAVE_MM)
    S, d = _on_skin(surf, th, z)
    off = (OFF_MM[0] + (OFF_MM[1] - OFF_MM[0]) * SF.sm(0.0, 0.2, t)) * MM
    out = S + d * off[:, None]
    out[0] = P + B['N'][i] * 1.0 * MM
    return out


def install():
    PF.FRONT_LOCKS = dict(th=TH, depth_mm=DEPTH_MM)
    PF.bang_line = lock_line
    _SIDE.clear()
