"""EXPERIMENTAL. The lids hold the eyeball: over the tarsal plate the lid lies on the ball (apposed to the globe,
Gray's Anatomy; Entokey, Anatomy of the Eyelids), a lid's thickness over it, and the skin leaves the ball only above
the plate, at the crease. Before this the skin field left the ball 4 to 5 mm above the upper lash line in the middle
and at once near the inner corner (5.5 mm off the ball 3 mm above the wet line), so there was no crease and the lids
did not hold the eye.

The plate's height: upper 8 mm (the upper lid crease in women 7.98 +/- 2.2 mm, PMC5586704, lies on the plate's upper
border), lower 4 mm (Entokey: the lower tarsus about 4 mm), both narrowing to the canthi as the plates do (half an
ellipse along the lid). The lid's thickness: margin_t at the lash line easing to lid_t over 2 mm. The skin then rises
to the face over a 3.5 mm crease, set at most 3 mm behind the face's own surface (EXPERIMENTAL: no source with a crease
depth was reachable), and not at the canthi.

    python3 tools/face-creator/apply-tarsal-apposition.py       (patches orbit.js, main.js, face-creator.html, or the files named)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sys.argv[1:] or [os.path.join(HERE, f) for f in ('orbit.js', 'main.js', 'face-creator.html')]
LIFE_A = " lid_t: 1.4,"
LIFE_B = " lid_t: 1.4, tarsus_up: 8.0, tarsus_lo: 4.0, crease_w: 3.5, crease_cap: 3.0,"
SPEC_A = "crease: L.crease * e, crease_d: L.crease_d * e,"
SPEC_B = "crease: L.crease * e, crease_d: L.crease_d * e, tarsus_up: L.tarsus_up * e, tarsus_lo: L.tarsus_lo * e, crease_w: L.crease_w * e, crease_cap: L.crease_cap * e,"
RING_A = "      if (wb > 0) y = y + (headY(side * x, z) - y) * wb;\n"
RING_B = """      // (the lid on the ball over its tarsal plate, a lid's thickness out, leaving it at the crease: apply-tarsal-apposition.py)
      if (S.tarsus_up > 0) {
        var sT = Math.hypot(x - LA[t][0], z - LA[t][2]), fT = (t % nh) / nh, uT = 2 * fT - 1, upT = t > 0 && t < nh;
        var HT = (upT ? S.tarsus_up : S.tarsus_lo) * Math.sqrt(Math.max(0, 1 - uT * uT));
        var thT = S.lid_t + (S.margin_t * (0.2 + 0.8 * osm(0, 0.22, fr0[t])) - S.lid_t) * (1 - osm(0, 2 * S.e, sT));
        var yA = Math.min(orbitBed(S, x, z) - S.film - thT, y + S.crease_cap), wT = (1 - osm(HT, HT + S.crease_w, sT)) * osm(0.02, 0.2, fr0[t]);      // (at most crease_cap behind the face's own surface, and none at the canthi, which the tendons tie to the bone)
        y = y + (yA - y) * wT * osm(0, 1.0 * S.e, sT);      // (the lash line itself kept: the margin strip is built from it)
      }
""" + RING_A
for fn in FILES:
    s = open(fn).read()
    if 'apply-tarsal-apposition.py' in s: print('already', fn); continue
    for a, b in ((LIFE_A, LIFE_B), (SPEC_A, SPEC_B), (RING_A, RING_B)):
        if s.count(a) != 1: sys.exit('%s: anchor found %d times: %r' % (fn, s.count(a), a[:60]))
        s = s.replace(a, b)
    open(fn, 'w').write(s); print('patched', fn)
