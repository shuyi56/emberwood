"""EXPERIMENTAL (John 2026-12-04, a crease circled at each corner of the eye: "Redesign properly get rid of both these
creases").

What the creases were (curvature maps of both corners, eye-curves/curv2 numbers in mm^-1, Laplacian of the depth):
- Outer: apply-lid-corner-hood.py carried the fold's roll round the lateral canthus at half height. That is a raised
  band wrapping the corner (ridge -2.43) and, where it drops back to the rim, a hollow arc 5 mm out (0.96). Nothing in
  the anatomy wraps the lateral canthus: the upper lid overlaps the lower there, and the skin runs flat back to the
  lateral rim, the least projecting part of the orbit (Turvey and Golden 2012). The hood band is removed.
- Inner: the loft is built spoke by spoke (plate, roll, corner sheet, membrane), so nothing keeps the skin smooth ACROSS
  the spokes. Beside the medial canthus the lid's plate lies on the ball and the corner's sheet climbs the nose's side
  wall, side by side: a hollow of 2.0 mm^-1 round the tip (a bend radius under 1 mm; lid skin does not fold that tight
  outside a true crease), with a branch running down from the lower lid.

The redesign: after the loft, the skin's depth is faired over the (ring, spoke) net near both canthi: 100 passes of
Laplacian smoothing (the umbrella operator with 1 / distance weights; Taubin 1995, A signal processing approach to fair
surface design, section 3. Taubin's non-shrinking lambda | mu filter was tried first and passes a 1.5 mm crease
untouched on a 0.25 mm net, so the plain low-pass is used; the lash line and the lids' middles are fixed, so nothing
shrinks away). Weight: 1 within a fifth of the lid of each canthus, fading to 0 at the lid's middle; from the outer
half of the plate (ring 3 to KP), fading out between the fold's crest and the rim, so the rim and the head keep their
shape and no seam is left at the edge (fading past the rim left one).

Warden, before -> after: inner hollow max 2.02 -> 0.47, p99 0.97 -> 0.39; outer ridge min -2.43 -> -1.00, hollow max
0.96 -> 0.46, rms 0.40 -> 0.16.

    python3 tools/face-creator/apply-corner-fair.py FILES...      (after apply-canthus-round.py)"""
import sys
FILES = sys.argv[1:]
A = """  }
  skin.reverse();
  // the margin: lash line (the skin's last ring)"""
FAIR = """  }
  orbitFairCorners(skin, fr0, KP, KP + KF + KR, 100);
  skin.reverse();
  // the margin: lash line (the skin's last ring)"""
FN = """// (the corners faired: the loft is built spoke by spoke, so nothing in it keeps the skin smooth ACROSS the spokes, and at
// each canthus the lid's plate and the corner's own sheet meet side by side: a crease round the tip. Here the skin's depth
// is faired over the (ring, spoke) net by Laplacian smoothing (the umbrella operator, Taubin 1995, A signal processing
// approach to fair surface design), neighbours weighted by 1 / distance, only near the canthi, from the outer half of the
// plate to short of the rim. The lash line, the lids' middles, the rim and the head stay put: apply-corner-fair.py)
function orbitFairCorners(skin, fr0, KP, KRIM, N) {
  var nk = skin.length, nb = skin[0].length, W = [], k, t, it, pass;
  for (k = 0; k < nk; k++) { W.push([]); for (t = 0; t < nb; t++) W[k].push(k === 0 || k >= nk - 1 ? 0 : (1 - osm(0.2, 0.5, fr0[t])) * osm(3, KP, k) * (1 - osm(KP + 4, KRIM, k))); }
  function dist(a, b) { return Math.max(1e-9, Math.hypot(a[0] - b[0], a[2] - b[2])); }
  var NBR = [];
  for (k = 0; k < nk; k++) { NBR.push([]); for (t = 0; t < nb; t++) {
    var q = [], p = skin[k][t];
    if (W[k][t] > 0) [[k - 1, t], [k + 1, t], [k, (t + 1) % nb], [k, (t - 1 + nb) % nb]].forEach(function (c) { q.push([c[0], c[1], 1 / dist(p, skin[c[0]][c[1]])]); });
    NBR[k].push(q);
  } }
  for (it = 0; it < N; it++) for (pass = 0; pass < 2; pass++) {
    var f = pass === 0 ? 0.5 : 0, dy = [];
    for (k = 0; k < nk; k++) { dy.push(new Float64Array(nb)); for (t = 0; t < nb; t++) {
      var q2 = NBR[k][t]; if (!q2.length) continue;
      var sw = 0, sy = 0; for (var i = 0; i < q2.length; i++) { sw += q2[i][2]; sy += q2[i][2] * skin[q2[i][0]][q2[i][1]][1]; }
      dy[k][t] = f * W[k][t] * (sy / sw - skin[k][t][1]);
    } }
    for (k = 0; k < nk; k++) for (t = 0; t < nb; t++) skin[k][t][1] += dy[k][t];
  }
}
function orbitWetLine(S, n) {"""
H = "      if (latw > 0 && k > KP) nw -= 0.5 * S.fold_over * latw * (upT ? 1 - wC[t] : 1) * Math.sin(0.5 * Math.PI * Math.min(1, (k - KP) / KF));\n"
for f in FILES:
    s = open(f).read()
    if 'orbitFairCorners' in s: print(f, 'already applied'); continue
    for a, b in [(A, FAIR), ("function orbitWetLine(S, n) {", FN), (H, "")]:
        assert s.count(a) == 1, a[:60]
        s = s.replace(a, b)
    open(f, 'w').write(s); print(f, 'ok')
