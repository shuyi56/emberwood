#!/usr/bin/env python3
"""The skin round the eye moves sideways with the eye as one field (John, 2026-12-11: 'any future eye change will
automatically readjust').

Before: when eye spacing changed, the nose term scaled x by the inner corners' ratio out to 16 mm from the midline and
dropped to nothing by 26 mm, inside the eye's own footprint. At spacing +0.03 the eye moved 6.6 mm, the skin beside the
nose up to 8.6 mm, and the cheek under the new eye not at all: a line of creases ran down the cheek at that edge
(edges over 15 degrees away from the eye: 109 at the defaults, 429 at +0.03).

Now the sideways move u(x) is one profile anchored on the eye:
  - midline to the inner corner: x scaled by the inner corners' ratio (the nose widens with the eyes, as before);
  - inner corner to outer corner: the eye's own move (so the cheek and brow under and over the eye go with it);
  - past the outer corner: eased to nothing over 24 mm, and before the head turns to its side (forward 1.6 to 2.5).
Up and down it is full from 12 mm below the eye to 15 mm above and eased out by 50 mm (the nose keeps its own window,
subnasale to radix). Inside the eye's ring the thin-plate eye warp already carries the eye's move, so the field is
weighted by (1 - ring weight): the two never add.

Measured on the Warden (edges over 15 degrees away from the eye): spacing +0.03: 429 -> 124; defaults, lift, tilt unchanged
(109, 110, 113).

Usage: apply-eye-anchored-shift.py face-creator.html
"""
import sys
p = sys.argv[1]; s = open(p).read()
if 'eye-anchored shift' in s: print('eye-anchored shift: already applied'); sys.exit(0)
a = "wn6 = sm(26, 16, xm6) * sm(-12, -3, zm6) * sm(56, 46, zm6);"
b = "dx6 += cx6 * (kN - 1) * wn6;"
assert s.count(a) == 1 and s.count(b) == 1
s = s.replace(a, "wn6 = sm(-12, -3, zm6) * sm(56, 46, zm6);")
s = s.replace(b, "/* eye-anchored shift (apply-eye-anchored-shift.py) */ var xi6 = EB ? (Math.abs(EB.x) - RX) * MM : 0, xo6 = EB ? (Math.abs(EB.x) + RX) * MM : 0, dl6 = xi6 * (kN - 1) / MM, zr6 = zq6 * MM, "
              "wc6 = sm(-50, -12, zr6) * sm(50, 15, zr6), wv6 = wn6 + (wc6 - wn6) * sm(16, 26, xm6), "
              "u6 = xm6 <= xi6 ? ax6 * (kN - 1) : dl6 * sm(xo6 + 24, xo6, xm6) * sm(1.6, 2.5, cf6); "
              "dx6 += sg6 * u6 * wv6 * (1 - w6);")
open(p, 'w').write(s); print('eye-anchored shift: applied')
