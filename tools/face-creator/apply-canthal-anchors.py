"""EXPERIMENTAL. The corners tied where the tendons tie them: the tissue the lids' corners lie on, beyond the ball, is
no longer the same bowl all round. Toward the nose it comes forward to the medial canthal tendon's anchor on the
anterior lacrimal crest, the medial rim (Turvey and Golden 2012: "The attachment is primarily at the anterior lacrimal
crest"); toward the temple it stays set back, the lateral tendon running to Whitnall's tubercle 3-4 mm inside the
lateral rim (StatPearls NBK537078), "the least projected" rim.

Before: the bed beyond the ball was one parabola of the distance from the ball's centre, so the inner corner, further
from the centre (15.9 mm against 13.3 mm), sat 1.5 mm BEHIND the outer one (1.9 against 3.4 mm forward of the ball's
centre, Warden). Sculpting practice has the inner corner forward of the outer ("the inside tear duct of the eye is more
forward in space than the outer corner", Proko, How to Sculpt the Eye).

canthus_med_fwd 3.5 mm: the bed's forward shift at the inner corner, eased in from the ball's edge (where the plica's
edge lies, so the plica stays on the ball), on the nasal side only. It puts the inner corner about 2 mm forward of the outer. EXPERIMENTAL: no source reached gives the
medial canthus's depth.

The lids do not follow that floor: they are slung between the ball and the corner. Their bed (the hard bed) is a shelf
at the corner's depth, which the ball rises through about 10.5 mm from its centre. Raising the lids' bed along the
floor instead left a valley across both lids where they crossed the ball's edge (rejection 322).

    python3 tools/face-creator/apply-canthal-anchors.py [FILES...]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sys.argv[1:] or [os.path.join(HERE, f) for f in ('main.js', 'face-creator.html')]
EDITS = [
  (" lid_t: 1.4,", " lid_t: 1.4, canthus_med_fwd: 3.5,"),
  ("tarsus_up: L.tarsus_up * e,", "tarsus_up: L.tarsus_up * e, canthus_med_fwd: L.canthus_med_fwd * e,"),
  ("  return S.cy + ointerp(d, p.D, p.Y) + (d > Dl ? p.G[p.G.length - 1] * (d - Dl) : 0);\n}",
   "  // (the nasal side comes forward to the medial tendon's anchor on the rim: apply-canthal-anchors.py)\n"
   "  var base = ointerp(d, p.D, p.Y) + (d > Dl ? p.G[p.G.length - 1] * (d - Dl) : 0);\n"
   "  if (S.canthus_med_fwd > 0 && d > 1e-9) {\n"
   "    var wN = osm(0.35, 0.9, -(x - S.cx) / d);\n"
   "    if (wN > 0) {\n"
   "      // (soft: the floor the caruncle lies on, raised from the ball's edge to the corner. Hard: what the lids lie on.\n"
   "      // They are slung from the ball to the corner and do not follow the floor down between the two, so their bed is a\n"
   "      // shelf at the corner's depth, met by the ball where the ball falls behind it)\n"
   "      if (soft) base -= wN * S.canthus_med_fwd * osm(S.r - 0.5 * S.e, S.med, d);\n"
   "      else { var Fc = S.canthus_med_fwd - ointerp(S.med, p.D, p.Y); base += wN * (-osmax(-base, Fc, 1.5 * S.e) - base); }\n"
   "    }\n"
   "  }\n"
   "  return S.cy + base;\n}"),
  # the caruncle's faces were each turned to face away from the ball's centre. Raised to the corner, its slope down
  # onto the ball faces the centre more than the viewer, so those faces turned their backs and were culled: a hole
  # with a sawtooth edge (rejection 317). One winding for the whole sheet, by the majority.
  ("  return { P: P, F: oFacing(P, F, [side * S.cx, S.cy, S.cz]), U: U, J: V };",
   "  var Fo = oFacing(P, F, [side * S.cx, S.cy, S.cz]), nFl = 0;      // (one winding for the whole sheet: apply-canthal-anchors.py)\n"
   "  Fo.forEach(function (f, q) { if (f !== F[q]) nFl++; });\n"
   "  return { P: P, F: 2 * nFl > F.length ? F.map(function (f) { return [f[0], f[2], f[1]]; }) : F, U: U, J: V };"),
]
for fn in FILES:
    s = open(fn).read()
    if 'apply-canthal-anchors.py' in s: print('already', fn); continue
    for a, b in EDITS:
        if s.count(a) != 1: sys.exit('%s: anchor found %d times: %r' % (fn, s.count(a), a[:70]))
        s = s.replace(a, b)
    open(fn, 'w').write(s); print('patched', fn)
