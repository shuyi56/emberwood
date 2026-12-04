"""The caruncle's outer edge (the plica) reaches the ball at every height, so no notch is left where the mound, the
lid and the ball meet. The mound's edge ran 0.8 to 1.2 of its width out from the inner tip (narrowest at the lids), but
the ball's edge at the lower wet line lies about 4 mm out (the ball, 12 mm in radius, meets the lower lid 4.1 mm below
its centre at 11.3 mm nasal of the pupil), so the lower corner stopped 0.8 mm short of the ball and left a notch in 3/4.
The plica lies on the globe (Gray's Anatomy: the plica semilunaris, a fold of the bulbar conjunctiva), so its edge is
carried at least 0.5 mm onto the ball at each height. Run after apply-caruncle.py and apply-caruncle-wetline.py (PR #103).

    python3 tools/face-creator/apply-caruncle-reach.py main.js face-creator.html"""
import sys
A = "    var u = i / n, v = j / m, xl = x0c + w * u * (0.8 + 0.4 * Math.pow(Math.sin(Math.PI * v), 0.8));\n"
B = ("    var u = i / n, v = j / m, we = w * (0.8 + 0.4 * Math.pow(Math.sin(Math.PI * v), 0.8));\n"
     "    var xe = x0c + we, ze = cZ(xe, true) + (cZ(xe, false) - cZ(xe, true)) * v, dzE = ze - S.cz;      // (the plica's edge onto the ball at every height: apply-caruncle-reach.py)\n"
     "    we = Math.max(we, -Math.sqrt(Math.max(0, S.r * S.r - dzE * dzE)) + 0.5 * S.e - x0c);\n"
     "    var xl = x0c + we * u;\n")
for fn in sys.argv[1:]:
    s = open(fn).read()
    if 'apply-caruncle-reach.py' in s: print('already', fn); continue
    if s.count(A) != 1: sys.exit('%s: anchor found %d times' % (fn, s.count(A)))
    open(fn, 'w').write(s.replace(A, B)); print('reached', fn)
