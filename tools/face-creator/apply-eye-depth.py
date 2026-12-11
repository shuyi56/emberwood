#!/usr/bin/env python3
"""EXPERIMENTAL, not in the default build. The eyeball's depth, set against the face it actually sits in (John, 2026-12-11: 'settle the eye's depth first').

The page sets the cornea 10 mm behind the brow's soft tissue and 3.5 mm ahead of the cheek's (Plastic Surgery Key,
Infraorbital rim: the supraorbital soft tissue lies 10 mm in front of the cornea, the infraorbital 3 mm behind it), but
it reads brow and cheek off the plain creator head. The carved baseline's brow and cheek stand further forward, so on the
face as built the eye sat too deep:

    brow ahead of the cornea            12.9 mm   (source 10)       2.9 mm too deep
    under-eye rim behind the cornea      0.7 mm   (source 3)        2.3 mm too deep
    skin 20 to 22 mm lateral, behind    12.2 to 14.5 mm  (Hertel, bony rim, women 15.4; EyeWiki, Exophthalmometry)

The baseline's globe takes its depth from the sculpt's eye table (HEADT.eyes.apex_y), which was set on another surface.
DEPTH mm (default 2.6, the mean of the two soft-tissue errors) brings the globe, and the lids the builder lays on it,
forward by that much. Measure the result on the final surface with
tools/gauges/face/eye_depth_gauge.py, and re-solve the surround (build_page.sh with no arguments).

Result of the first try (Warden, DEPTH 2.6): the cornea came 2.6 mm forward and the outer rim read 14.3 to 16.8 mm (in the
normal range), but the brow stayed 12.4 mm ahead and the under-eye 0.7 mm behind, and the eye's surround stood out as a
mound. The surround solve rebuilds the skin out to about 22 mm from the lash line, past the orbital rims (the brow's crest
is 16 mm above the globe's centre, the under-eye rim 17 mm below), so the rims ride forward with the lids. The depth can
only be settled once the rims are held as the frame and the rebuilt lid surface is kept inside them.

Usage: apply-eye-depth.py face-creator.html [DEPTH_MM]
"""
import sys
p = sys.argv[1]; d = float(sys.argv[2]) if len(sys.argv) > 2 else 2.6; s = open(p).read()
a = "S.cy = HEADT.eyes.apex_y + S.apex; /*the sculpt's own depth*/"
assert s.count(a) == 1, s.count(a)
s = s.replace(a, "S.cy = HEADT.eyes.apex_y + S.apex - %.3f * HH / 219; /*the sculpt's own depth, brought forward: eye depth (apply-eye-depth.py)*/" % d)
open(p, 'w').write(s); print('eye depth: %.1f mm forward' % d)
