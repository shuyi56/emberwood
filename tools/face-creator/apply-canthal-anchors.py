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

THE SLING (round 3, John: "the eyelids are not tracing beautiful smooth curves like the eye, fix the connection").
Measured on the Warden, the lid lines turned 22 to 32 degrees at single points, at the same four places in the live page
and in the drafts: 2 to 3 mm inside each corner, on both lids. That is where the bed stops being the ball and becomes
the tissue beyond it: the two were joined as height fields near the ball's edge, where the ball's slope runs to
vertical, so the join was a corner however it was blended (the lash line had already been given a softened bed and
an averaged normal to hide it).

The lids are a sheet under tension between the tendons (the tarsal plates, 29 mm, tied at both ends: StatPearls
NBK482304). So their bed beyond the ball is now the straight line from an anchor to the ball's surface, touching it:
the tangent. Ball and sling share a slope where they meet by construction. The anchors form a ring: at each corner's
distance on the corners' line, the ball's radius above and below, as far forward as the old tissue was there, plus
canthus_med_fwd toward the nose. Lid lines after: worst turn 11.6 degrees (at the inner corner's own rounding), mean
1.1 against 2.1 to 3.4.

canthus_med_fwd 2.5 mm (was 3.5): with the sling, a corner further forward lifts the lids off the ball earlier (the
lid floats 1.4 mm off the white 10 mm from the centre at 2.5, 1.8 mm at 3.5). 2.5 puts the inner corner 1 mm forward
of the outer. Still EXPERIMENTAL.

    python3 tools/face-creator/apply-canthal-anchors.py [FILES...]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sys.argv[1:] or [os.path.join(HERE, f) for f in ('main.js', 'face-creator.html')]
EDITS = [
  (" lid_t: 1.4,", " lid_t: 1.4, canthus_med_fwd: 2.5,"),
  ("tarsus_up: L.tarsus_up * e,", "tarsus_up: L.tarsus_up * e, canthus_med_fwd: L.canthus_med_fwd * e,"),
  ("  return S.cy + ointerp(d, p.D, p.Y) + (d > Dl ? p.G[p.G.length - 1] * (d - Dl) : 0);\n}",
   "  // (the lids are slung from the ball to a ring of anchors, the corners' tendons among them: apply-canthal-anchors.py)\n"
   "  var base = ointerp(d, p.D, p.Y) + (d > Dl ? p.G[p.G.length - 1] * (d - Dl) : 0);\n"
   "  if (S.canthus_med_fwd >= 0 && d > 1e-9) {\n"
   "    var ux = (x - S.cx) / d, uz = (z - S.cz) / d, wN = osm(0.35, 0.9, -ux);\n"
   "    if (soft === 'floor') base -= wN * S.canthus_med_fwd * osm(S.r - 0.5 * S.e, S.med, d);      // (the floor the caruncle lies on, raised from the ball's edge to the corner)\n"
   "    else {\n"
   "      // (the anchor ring: as far out as each corner on the corners' line, the ball's radius above and below; as far\n"
   "      // forward as the tissue was there, and further toward the nose. The lid leaves the ball where the straight line\n"
   "      // from the anchor touches it, so ball and sling share a tangent and the lid's line has no corner in it)\n"
   "      var Dx = S.lat + (S.med - S.lat) * (0.5 - 0.5 * ux), Dn = 1 / Math.sqrt(ux * ux / (Dx * Dx) + uz * uz / (S.r * S.r));\n"
   "      var Fn = 0.55 * S.r - 0.22 * Dn * Dn / S.r + S.canthus_med_fwd * wN;\n"
   "      var thT = Math.atan2(Dn, Fn) - Math.acos(Math.min(1, S.r / Math.hypot(Dn, Fn))), dT = S.r * Math.sin(thT);\n"
   "      if (d > dT) base = ointerp(dT, p.D, p.Y) + Math.tan(thT) * (d - dT);\n"
   "    }\n"
   "  }\n"
   "  return S.cy + base;\n}"),
  # the caruncle on the floor between the ball and the corner, under the sling
  ("    var y = orbitBed(S, S.cx + xl, z, true) - S.film - Math.min(0.3 * w, 0.6 * S.margin_t) * swell;",
   "    var y = orbitBed(S, S.cx + xl, z, 'floor') - S.film - Math.min(0.3 * w, 0.6 * S.margin_t) * swell;"),
  # the lash line's normal from the bed the lids lie on (it was the soft bed's, to dodge the corner in the hard one)
  ("    var gx = (orbitBed(S, mx + hq, mz, true) - orbitBed(S, mx - hq, mz, true)) / (2 * hq), gz = (orbitBed(S, mx, mz + hq, true) - orbitBed(S, mx, mz - hq, true)) / (2 * hq);",
   "    var gx = (orbitBed(S, mx + hq, mz) - orbitBed(S, mx - hq, mz)) / (2 * hq), gz = (orbitBed(S, mx, mz + hq) - orbitBed(S, mx, mz - hq)) / (2 * hq);      // (apply-canthal-anchors.py)"),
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
