"""Front locks in place of the fringe, from unbound hair (John, 2026-11-30, with a photo of a high ponytail: "Locks
in the front instead of bangs", "Let front grow longer as well", "the framing locks should be the side", "Don't add
locks, let the locks come from unbound hair from the roots").

The photo: the whole front is brushed back into the tie, and a thin strand each side is left out at the side hairline
in front of the ear. So the fringe's section goes to the tie (ponytail_flow.FRONT_LOCKS swaps the bang section for
the patches below), and the patches' hairs are left unbound: nothing is drawn for them. bangs_creator_asset leaves
them out of the tied root solve and hangs each from its root under gravity (root_solve.hang_free). This file only
says WHICH hair is left out and HOW LONG it is cut; the line it hands over is a placeholder the hang replaces.

    import front_locks as FL; FL.install()      # before ponytail_flow.build / ponytail_render.fibres
"""
import numpy as np

import scalp_field as SF
import ponytail_flow as PF
import stage_cache as SC

MM = SF.MM
TH = (1.08, 1.20)        # |theta| of the patch: the side hairline just in front of the ear's top (the hairline drops from
                         # z 0.66 to 0.55 there; the ear's front is near 1.3). "Two thin strands at the temples"
                         # (HairsAide). 0.55 to 0.72, the forehead's corners: rejected by John; 1.02 to 1.25 at 8 mm
                         # deep (536 hairs): "you took too much hair"
DEPTH_MM = 4.0           # DRAFT: a thin section at the hairline ("thin strands"; no source gives a width)
END_Z = 0.0              # HH: cut to reach the chin. "Jawline-length or shorter" (Hershesons); John: "let front grow
                         # longer", so the long end of that
STAGGER_HH = 0.10        # DRAFT: the ends spread up from END_Z to the jaw by this (ends cut into, not blunt)
TAKE = 1.9               # the length a curl takes up: one turn of CURL in root_solve.FREE_CURL (radius 9, pitch 28 mm)
                         # is 63 mm of hair for 28 mm of drop; the curl grows in, and gravity opens it, so less than that


def length_mm(roots):
    """Each unbound hair's cut length by its root: to END_Z plus its own share of the stagger."""
    u = SC.unit_hash(SC.point_keys(roots), 5)
    return (roots[:, 2] - (END_Z + STAGGER_HH * u)) / MM * TAKE


def lock_line(B, i, k=40):
    """A placeholder (root, then plumb): the hair is hung by root_solve.hang_free."""
    P = B['P'][i]
    L = float(length_mm(P[None])[0]) * MM
    out = np.repeat((P + B['N'][i] * 1.0 * MM)[None], k, 0)
    out[:, 2] -= np.linspace(0, L, k)
    return out


def install():
    PF.FRONT_LOCKS = dict(th=TH, depth_mm=DEPTH_MM)
    # the temple lock (ponytail_flow.LOOSE: drawn lines from the temple back over the ear) goes to the tie as well, so
    # the only hair left out is the unbound strip above (John, 2026-11-30: "get rid of the side fringes")
    PF.LOOSE = {}
    PF.bang_line = lock_line
