#!/usr/bin/env python3
"""The upper lids' gradient, gloss and roughness (John 2026-12-14: "Eye lids also need the gradient and gloss and
roughness"; docs/faces/brow-study.md, "Lids").

What made them before (pinned down in the thread):
- the gradient: the eyeshadow wash (washAt, with apply-blush-normal.py's socket-aware form) and the light on the carved
  socket. The wash's alpha was 0.8 lid + 0.1 crease, so the mobile lid came out as dark as the crease (lid against
  crease 0.82 to 0.99, eyeshadow_ramp.py), one flat plum plate from the lash line up;
- roughness: one map for the whole face, 0.56 - 0.18 gloss oil - 0.16 highlight; the Warden's oil is 0, so the lids
  were 0.56 like the cheeks, with only the waterline set apart (0.18);
- gloss: the one skin material (specularIntensity 0.55, ior 1.4, sheen 0.35): nothing for the lids.

The changes:
1. The gradient. Placement guides put the medium tone on the mobile lid and the deepest in the crease, with the brow
   bone lightest (Temptalia's eye diagram; e.l.f.: lighter inner, medium lid, darker outer and crease). The wash's
   strength on the mobile lid is now LIDF.lid (0.65) of the crease's, rising to the full strength where the wash's own
   crease weight (deep) is 1, so the lid reads lighter than the fold over it and the value runs lid, crease, brow bone.
   EXPERIMENTAL: 0.65 (the guides say "medium" against "darker", no number).
2. Roughness. Weyrich et al. 2006 (SIGGRAPH, 149 faces, ten regions): the eyelids are among the regions with the
   highest specular coefficient, and the smallest roughness goes to skin without fine wrinkles. The open mobile lid is
   skin stretched over the globe (its folds gather in the crease), so it takes the low end of their roughness, Beckmann
   m about 0.23, which in three.js's GGX (alpha = roughness squared) is roughness 0.48; the crease and the rest keep
   0.56 (m 0.31, their high end). The mobile lid's region: from the lash line to 0.3 of the wash's height (TPS:BFS 0.31
   in women, Evans et al. 2021), faded over 0.3 to 0.55 of it and toward the corners, the upper lid only.
3. Gloss. Higher specular on the lids (Weyrich: eyelids among the highest rho_s) comes with the lower roughness:
   at the same intensity a tighter lobe peaks higher (GGX's peak goes as 1 / alpha squared: 0.31 to 0.23 is 1.8 times),
   so the convex lid over the cornea catches a highlight while the crease stays soft. The material's global
   specularIntensity is left as it is.

    python3 apply-lid-finish.py face-creator.html
"""
import sys

MARK = '/* lid finish (apply-lid-finish.py) */'
f = sys.argv[1]; s = open(f).read()
if MARK in s: print('already applied'); sys.exit(0)
E = [
    # the constants, before washAt
    ("function washAt(u, dz, base, dark, low) {\n",
     MARK + " var LIDF = { lid: 0.65, rough: 0.48, tps: 0.3 };\nfunction washAt(u, dz, base, dark, low) {\n"),
    # 1. the lid lighter than the crease
    ("  var col = mix3(base, dark, deep), a = 0.8 * lid * across + 0.1 * deep * lid * across;\n",
     "  var col = mix3(base, dark, deep), a = 0.8 * lid * across * (LIDF.lid + (1 - LIDF.lid) * deep) + 0.1 * deep * lid * across;      " + MARK + "\n"
     "  WASH.mob = dz > 0 ? sm(-0.005, 0.02, above) * (1 - sm(LIDF.tps * tall, 0.55 * tall, above)) * sm(1.15, 0.85, Math.abs(u)) * (1 - deep) : 0;      " + MARK + "\n"),
    # 2. the mobile lid's roughness, in the paint loop beside the waterline's
    ("      if (WASH.wl > 0) {      // (the waterline: moist, pinker, and glossy)\n",
     "      if (WASH.mob > 0 && (xx & 3) === 0 && (yy & 3) === 0) { var rl = (yy >> 2) * RW + (xx >> 2); RGH[rl] = lerp(RGH[rl], LIDF.rough, WASH.mob); }      " + MARK + "\n"
     "      if (WASH.wl > 0) {      // (the waterline: moist, pinker, and glossy)\n"),
]
for a, b in E:
    assert s.count(a) == 1, 'anchor not found once: ' + a[:50]
    s = s.replace(a, b)
open(f, 'w').write(s); print('applied')
