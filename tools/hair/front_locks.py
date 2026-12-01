"""Face-framing pieces on pulled-back hair, from unbound hair (John, 2026-11-30, with a photo of a high ponytail:
"Locks in the front instead of bangs", "the framing locks should be the side", "Don't add locks, let the locks come
from unbound hair from the roots", "You took too much hair and it needs to be curly", "research and do framing locks
on pulled back hair correct").

How stylists do it (six guides read 2026-11-30, agreeing):
  - WHERE and HOW MUCH: "two thin pieces out at each temple" (herhairdo, bridal updos); "a tendril or two on each
    side" (Glam); "two or three strands near the temple" for a high ponytail (Unice). So PIECES: two thin pieces a
    side at the temple's hairline, each its own section.
  - WHEN: left out before the hair is gathered ("Before you secure the pony, simply pluck out a section", Glam;
    "Leave two thin pieces out at each temple. Gather the rest", herhairdo). So the rest of the front goes to the tie
    and these roots never do: they leave the scalp in their own growth direction and hang.
  - LENGTH: "The right length should hit around your jawline" (latest-hairstyles); "jaw-length" (Unice); "jawline
    length or shorter" (Hershesons). So END_Z at the jaw.
  - SHAPE: curled on a small iron, "1-inch iron" (herhairdo), "away from the face" (Glam, herhairdo), cooled and
    "brushed out with your fingers" (herhairdo), "pull a few loops wider". A curled piece is ONE coil: the section is
    wound round the barrel together, so all its hairs share the coil's turn (root_solve.hang_free `group`), and the
    brushing out loosens it and parts its hairs a little. The coil's size is in root_solve.FREE_CURL.

This file says which hair is left out and how long it is cut; the hang (root_solve.hang_free) does the rest.

    import front_locks as FL; FL.install()      # before ponytail_flow.build / ponytail_render.fibres
"""
import numpy as np

import scalp_field as SF
import ponytail_flow as PF
import stage_cache as SC

MM = SF.MM
# Each piece: (|theta| of its middle, its half-width round the head). The temple's hairline runs from |theta| 0.8
# (z 0.76) to 1.1 (z 0.60) on this head (the hairline map: scalp_field). One piece at the temple's front, one at its
# back over the sideburn's top. A half-width of 0.035 rad is 3 mm each way on the head's 92 mm radius there: a thin
# piece. DRAFT widths ("thin": no guide gives a number).
# Round 5 (John, 2026-11-30, with a photo of a sleek pony with a long loose front section: "Let a section hang so you
# can style, right now you pulled everything back", "This is the type of locks to aim for"): one section a side, from
# the forehead's corner (|theta| 0.58) back over the temple (1.06), 8 mm deep, cut below the chin, split in three pieces
# so it breaks into a few waves rather than one. Overrides the thin pieces of the guides above (followed the photo).
# Round 14 (John, 2026-12-01: "should be two, one larger than the other"): the same span in two pieces, the larger at
# the front (forehead corner to mid temple), a thinner one behind it over the temple.
PIECES = ((0.73, 0.15), (0.97, 0.09))
TH = (0.58, 1.06)        # (the span, for the gauges)
DEPTH_MM = 8.0           # DRAFT: a section's depth back from the hairline
END_Z = -0.02            # HH: the longest hairs' end, below the chin, as the photo's section (round 6 cut at the jaw,
                         # 0.04: with the stagger the median tip sat at the jaw, z 0.10, MEASURED; the guides' "hit around
                         # your jawline" is overridden by John's photo)
STAGGER_HH = 0.14        # DRAFT: the ends spread up from END_Z by up to this (a piece's ends are not one blunt cut)
TAKE = 1.08              # the length the curl takes up. A brushed-out coil (root_solve.FREE_CURL) holds about this
                         # much hair per mm of drop (sqrt(1 + (2 pi r / pitch)^2): 1.08 for radius 7, pitch 110); set by the hang's own gauge (tip height against END_Z)


def length_mm(roots):
    """Each unbound hair's cut length by its root: to END_Z plus its own share of the stagger."""
    u = SC.unit_hash(SC.point_keys(roots), 5) ** 0.5     # (round 16: more short hairs than long, so a piece tapers to wisps)
    return (roots[:, 2] - (END_Z + STAGGER_HH * u)) / MM * TAKE


def piece_of(roots):
    """Which piece each root is in (0, 1, ... per side; the left side's numbers after the right's)."""
    th = SF.theta(roots)
    # (by each piece's own span: the pieces differ in width, so the nearest middle is not the piece)
    k = np.argmin(np.abs(np.abs(th)[:, None] - np.array([p[0] for p in PIECES])[None]) / np.array([p[1] for p in PIECES])[None], axis=1)
    return k + len(PIECES) * (th < 0)


def lock_line(B, i, k=40):
    """A placeholder (root, then plumb): the hair is hung by root_solve.hang_free."""
    P = B['P'][i]
    L = float(length_mm(P[None])[0]) * MM
    out = np.repeat((P + B['N'][i] * 1.0 * MM)[None], k, 0)
    out[:, 2] -= np.linspace(0, L, k)
    return out


def install():
    PF.FRONT_LOCKS = dict(pieces=PIECES, depth_mm=DEPTH_MM)
    PF.bang_line = lock_line
    # the temple lock (ponytail_flow.LOOSE: drawn lines from the temple back over the ear) goes to the tie as well, so
    # the only hair left out is the pieces above (John, 2026-11-30: "get rid of the side fringes")
    PF.LOOSE = {}
