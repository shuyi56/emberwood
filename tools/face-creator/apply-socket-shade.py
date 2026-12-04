"""The socket's skin takes the head's own shut-in shade (cavityWorld: world-space discs of 1.8 and 6.4 mm), not a
shade read from ring and spoke neighbours by index.

Why: the index-based shade took neighbours 2 and 7 rings away with fixed weights, so it assumed evenly spaced rings.
The lid loft (apply-lid-loft.py) packs 9 rings on the 4.5 mm plate and 5 round the fold and spreads the rest over
15 mm, so the same index step spans 0.5 mm in one place and 3 mm in the next: the shade read the spacing change as a
deep cavity and drew a dark band at the fold and under the lower lid that the shape does not have (John: "Fix the
dark crease bad shading"). World-space discs measure the same distance everywhere and match the head round the
block's border. The margin, wet line, sac and cap keep their own neighbour shade (they lie against the ball, where a
disc would read across the gap).

    python3 tools/face-creator/apply-socket-shade.py [FILES...]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sys.argv[1:] or [os.path.join(HERE, f) for f in ('main.js', 'face-creator.html')]
A = "      if (v < inf.cap) {\n        var r = Math.floor(v / nb), t = v % nb; occ = 0;"
B = "      if (v < inf.rim) occ = clamp(CAV[kk], 0, 1);      // (the skin and the lash line: the head's world-space shade, apply-socket-shade.py)\n      else if (v < inf.cap) {\n        var r = Math.floor(v / nb), t = v % nb; occ = 0;"
for fn in FILES:
    s = open(fn).read()
    if 'apply-socket-shade.py' in s: print('already', fn); continue
    if s.count(A) != 1: sys.exit('%s: anchor found %d times' % (fn, s.count(A)))
    open(fn, 'w').write(s.replace(A, B)); print('patched', fn)
