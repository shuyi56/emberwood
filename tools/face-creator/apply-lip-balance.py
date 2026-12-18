#!/usr/bin/env python3
"""The upper lip against the lower under lipstick (John 2026-12-18: "Fix what's wrong with the upper lips explain how
makeup solves that tension between top and bottom"). EXPERIMENTAL until John accepts it.

Measured on the current Warden, front, the creator's light (docs/faces/makeup-value-tone-fields.md section 8): bare, the
upper lip sits 5.0 L* below the lower (it faces down, out of the key light; the lower lip faces up into it). With her
lipstick (#6e2438 at 0.85) the gap doubles to 9.7 L* and the upper lip gains +4.5 a* on the lower: the upper lip reads as
a dark band over a lit pillow.

The cause is in lipAt: the lipstick's colour is scaled by `shade`, the natural lip colour's brightness over its middle
tone, so it inherits everything the natural paint does to the upper lip (its darker UP tone, the inner shade) and the
light then darkens the upper lip again for its form: the split is counted twice. A lipstick is one film of pigment over
both lips, opaque enough to hide the lip's own colour; the light, not the paint, makes the upper lip darker (the
Beer-Lambert film of Li, Zhou and Lin 2015, CVPR, "Simulating makeup through physics-based manipulation of intrinsic
image layers": makeup changes the albedo, the shading stays the face's). So `shade` keeps only 35 % of the natural
variation under the lipstick (the centre of each lip a touch lighter, the corners and the parting a touch deeper: the
ombre artists use to keep the lips round), and the upper lip's own darker tone is no longer carried into the lipstick.

    python3 apply-lip-balance.py PAGE.html
"""
import sys
p = sys.argv[1]; s = open(p).read()
if '@@LIP_BALANCE@@' in s: print('already'); sys.exit(0)
old = "    col = mix3(col, [fam.LS[0] * shade, fam.LS[1] * shade, fam.LS[2] * shade], P.lipstickAmt * (1 - 0.6 * part));"
new = ("    /* @@LIP_BALANCE@@ the lip contour artists use: the film lighter in the centre of each lip, deeper at the outer\n"
       "       corners (Charlotte Tilbury, \"How to lip contour\"), and the upper lip's centre lifted most, so the lip that faces\n"
       "       away from the light keeps its share of it (\"add light and size to the top lip\", Butterfield in ipsy, \"Lip shapes\") */\n"
       "    var cenU = upper > lower ? Math.exp(-Math.pow((tu - 0.55) / 0.35, 2)) * Math.exp(-Math.pow(x / 0.055, 2)) : 0;\n"
       "    var cenL = lower >= upper ? Math.exp(-Math.pow((tl - 0.45) / 0.35, 2)) * Math.exp(-Math.pow(x / 0.05, 2)) : 0;\n"
       "    var lift = (1 + LIP_UP_LIFT * cenU + LIP_LO_LIFT * cenL) * (1 - LIP_CORNER_DEEP * corner);\n"
       "    shade = (1 + 0.35 * (shade - 1)) * lift;      // (an opaque film: 35 % of the lip's own variation shows through)\n"
       "    col = mix3(col, [Math.min(255, fam.LS[0] * shade), Math.min(255, fam.LS[1] * shade), Math.min(255, fam.LS[2] * shade)], P.lipstickAmt * (1 - 0.6 * part));")
assert s.count(old) == 1, 'lipstick mix'
s = s.replace(old, new)
k = 'function lipAt(X, w, fam) {'
assert s.count(k) == 1
s = s.replace(k, 'var LIP_UP_LIFT = 0.45, LIP_LO_LIFT = 0.12, LIP_CORNER_DEEP = 0.15;      // (apply-lip-balance.py: set so the lipstick keeps the bare lips\' upper-to-lower value ratio, EXPERIMENTAL)\n' + k, 1)
open(p, 'w').write(s); print('lip balance in')
