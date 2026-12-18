#!/usr/bin/env python3
"""The brow hairs laid on the ridge's own surface (John 2026-12-14: "make the brow line follow the ridges ... its lines
over the lines and twisting on that brow ridge", "solve the field of how the ridge deforms the eyebrows get that
beautiful planebreak"). docs/faces/brow-study.md, "The field on the ridge".

The brow's field is drawn in the front view (paintBrows: flow(u, dz), the herringbone along the brow's line) and each
hair is then carried onto the head (growBrowStrands). The carry took each front-view step (dx, dy, 0) and dropped it
onto the skin's tangent plane (T = V - n (n.V)), then walked the full step length along T. Where the skin faces the
camera that is the same direction; where the ridge turns back toward the temple (the normal swings out to the side),
the dropped step loses most of its sideways part and keeps all of its downward part, so the walk turns down: measured
on the strand mesh (brow_shots.cjs, brow_geo.json) the lateral half's hairs ran 26 to 53 degrees under the brow's line
in the front view, where the field asks for about 5 and John's photo has 0 to 7. The field was right and the carry bent
it: a 3D fault, not a tuning one.

The carry now takes, at each step, the one direction in the skin's tangent plane whose front view is the field's
direction: T = (Vx, Vy, -(nx Vx + ny Vy) / nz) (n.T = 0, and T's x and y are V's), and walks the hair's length along it
on the skin (brow hairs' lengths are lengths along the skin: Nguyen, Hu and Tosti 2022; White 2015). So the front view
keeps the field exactly, and the hair follows the skin over the ridge: where the ridge turns back it runs back into the
temple, foreshortened in front, and where it crosses the crest it bends over it with the skin, which is the plane break.
nz is held at 0.2 or more (78 degrees from the camera), so a hair at the side of the head cannot run off to infinity.

    python3 apply-brow-ridge.py face-creator.html
"""
import sys

MARK = '/* brow on the ridge (apply-brow-ridge.py) */'
f = sys.argv[1]; s = open(f).read()
if MARK in s: print('already applied'); sys.exit(0)
A = ("        var T = sAdd(Vf, nrm, -sDot(Vf, nrm)), lt = Math.hypot(T[0], T[1], T[2]);\n"
     "        if (lt > 1e-9) q = sAdd(q, T, L / lt);\n")
B = ("        var nzr = Math.max(nrm[2], 0.2), T = [Vf[0], Vf[1], -(nrm[0] * Vf[0] + nrm[1] * Vf[1]) / nzr], lt = Math.hypot(T[0], T[1], T[2]);      " + MARK + "\n"
     "        if (lt > 1e-9) q = sAdd(q, T, L / lt);\n")
# the brow's carry is the one after growBrowStrands' head; the lashes' own carry (if any) is left alone
i = s.index('function growBrowStrands(S, out) {')
j = s.index(A, i)
s = s[:j] + B + s[j + len(A):]
open(f, 'w').write(s); print('applied')
