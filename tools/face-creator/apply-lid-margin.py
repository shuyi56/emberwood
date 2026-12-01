"""The lid margin as a strip square to the ball, not a step along the view axis (eye shape thread, 2026-12-01).

    python3 tools/face-creator/apply-lid-margin.py face-creator.html main.js orbit.js   (in place; every anchor once)

Measured on the Ranger (tools/gauges/face/eye_measure.cjs, eye_views.cjs): the lash line and the wet line sat at the same
point of the front view, the lash line only further forward in depth, so the margin was a wall running straight back
along the camera axis. In the front view it had no width at all, and in profile and from below the lid ended in a
thin forward-pointing beak (the skin above sloping back over the ball, the margin face running straight back), which
read as a paper flap rather than a lid.

Anatomy: the lid margin is about 2 mm thick (Entokey, Anatomy of the Eyelids: "The margin of each eyelid is about
2 mm thick"); its posterior edge lies on the globe (the lids are apposed to the bulb: Gray's Anatomy, via Wikipedia,
Canthi), and its anterior edge is rounded while the posterior one is sharp (Gray's Anatomy, the eyelids). So the
margin runs from the wet line on the ball out along the ball's normal to the lash line, 2 mm, and the lash line is the
wet line pushed out along that normal. In the front view this gives the margin a width of 2 mm times the sine of the
ball's slope there (about 1 mm over the cornea's edge), the band seen along the lower lid and under the upper one.
The wet line stays where the creator's almond puts it (the white's outline, which the photo trace matched). The
anterior lip is rounded by a bulge of 0.3 of the thickness laid on the strip, heaviest a third of the way in from the
lash line; the posterior edge is left sharp on the ball.

Life value changed: margin_t 1.8 -> 2.0 mm (Entokey). Mirror in blender/shared/orbit.py (carve: lash, rim).
"""
import sys

A1 = "  var skin = [];\n"
B1 = """  // (the lash line: the wet line pushed out along the ball's normal by the margin's thickness, so the margin is a strip
  // square to the ball and not a step along the view axis: apply-lid-margin.py. Tapered to a fifth at the corners, where the two margins meet in the commissure against the ball)
  // (the normal from the soft bed over 1 mm, then averaged along the margin over about 2 mm each way: where the ball
  // meets the socket's tissue the bed's slope turns sharply, and a raw normal there threw the lash line out in a notch)
  var fr0 = [], Wy0 = [], NB0 = [], NB = [], LA = [], hq = 1.0 * S.e, q;
  for (t = 0; t < nb; t++) fr0.push(Math.min(t % nh, nh - t % nh) / nh);
  for (t = 0; t < nb; t++) {
    var mx = M[t][0], mz = M[t][1];
    var gx = (orbitBed(S, mx + hq, mz, true) - orbitBed(S, mx - hq, mz, true)) / (2 * hq), gz = (orbitBed(S, mx, mz + hq, true) - orbitBed(S, mx, mz - hq, true)) / (2 * hq);
    var gl = Math.sqrt(1 + gx * gx + gz * gz);
    Wy0.push(orbitBed(S, mx, mz) - S.film); NB0.push([gx / gl, -1 / gl, gz / gl]);
  }
  var nsm = Math.max(2, Math.round(nb / 40));
  for (t = 0; t < nb; t++) {
    var sx = 0, sy = 0, sz = 0;
    for (q = -2 * nsm; q <= 2 * nsm; q++) { var wq = Math.exp(-Math.pow(q / nsm, 2)), nq = NB0[(t + q + nb) % nb]; sx += wq * nq[0]; sy += wq * nq[1]; sz += wq * nq[2]; }
    var sl = Math.hypot(sx, sy, sz), T0 = S.margin_t * (0.2 + 0.8 * osm(0, 0.22, fr0[t]));
    NB.push([sx / sl, sy / sl, sz / sl]); LA.push([M[t][0] + T0 * sx / sl, Wy0[t] + T0 * sy / sl, M[t][1] + T0 * sz / sl]);
  }
  var LAd = LA.map(function (q) { return q[1] - field(q[0], q[2]); });
  var skin = [];
"""
A2 = "      var x = M[t][0] + (B[t][0] - M[t][0]) * fk, z = M[t][1] + (B[t][1] - M[t][1]) * fk, y = field(x, z);\n"
B2 = """      var x = LA[t][0] + (B[t][0] - LA[t][0]) * fk, z = LA[t][2] + (B[t][1] - LA[t][2]) * fk, y = field(x, z);
      y += LAd[t] * (1 - osm(0, 2.5 * S.e, Math.hypot(x - LA[t][0], z - LA[t][2])));      // (the skin meets the lash line exactly, eased into the field over 2.5 mm)
"""
A3 = """  var PROF = [[0.88, 0.10], [0.65, 0.16], [0.45, 0.17], [0.25, 0.14], [0.08, 0.07]], mt = S.margin_t, rim = [], wet = [];
  var Ay = M.map(function (p) { return field(p[0], p[1]); }), Wy = M.map(function (p) { return orbitBed(S, p[0], p[1]) - S.film; });
  PROF.forEach(function (pr) {
    var ring = [];
    for (t = 0; t < nb; t++) {
      var tp = 0.5 + 0.5 * osm(0, 0.18, frac[t]), xx = M[t][0] + pr[1] * mt * tp * inward[t][0], zz = M[t][1] + pr[1] * mt * tp * inward[t][1];
      var yy = Math.min(Wy[t] + (Ay[t] - Wy[t]) * pr[0], orbitBed(S, xx, zz) - 2 * S.film);
      ring.push([side * xx, yy, zz]);
    }
    rim.push(ring);
  });
"""
B3 = """  // the margin: a strip from the lash line in along the ball's normal to the wet line, its anterior lip rounded (a bulge
  // of 0.3 of its thickness, heaviest a third of the way in), its posterior edge sharp on the ball (apply-lid-margin.py)
  var PROF = [0.12, 0.3, 0.5, 0.7, 0.88], mt = S.margin_t, rim = [], wet = [], Wy = Wy0;
  PROF.forEach(function (s) {
    var ring = [], bump = 6.75 * s * (1 - s) * (1 - s) * 0.3;
    for (t = 0; t < nb; t++) {
      var tp = 0.2 + 0.8 * osm(0, 0.22, frac[t]), T1 = mt * tp, n3 = NB[t], iw = inward[t], dn = iw[0] * n3[0] + iw[1] * n3[2];
      var ex = iw[0] - dn * n3[0], ey = -dn * n3[1], ez = iw[1] - dn * n3[2], el = Math.max(1e-9, Math.hypot(ex, ey, ez));      // (the bulge's direction: into the opening, square to the strip)
      ex /= el; ey /= el; ez /= el;
      var xx = LA[t][0] + (M[t][0] - LA[t][0]) * s + ex * bump * T1, zz = LA[t][2] + (M[t][1] - LA[t][2]) * s + ez * bump * T1;
      var yy = Math.min(LA[t][1] + (Wy[t] - LA[t][1]) * s + ey * bump * T1, orbitBed(S, xx, zz) - 2 * S.film);
      ring.push([side * xx, yy, zz]);
    }
    rim.push(ring);
  });
"""
A4 = "margin_t: 1.8, lid_t: 1.4,"
B4 = "margin_t: 2.0, lid_t: 1.4,"
for f in sys.argv[1:]:
    s = open(f).read()
    if 'apply-lid-margin.py' in s:
        print('already', f); continue
    for a, b in ((A1, B1), (A2, B2), (A3, B3), (A4, B4)):
        assert s.count(a) == 1, (f, a[:60], s.count(a))
        s = s.replace(a, b)
    open(f, 'w').write(s); print('ok', f)
