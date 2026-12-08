"""EXPERIMENTAL (John 2026-12-03: "replicate the reference picture curve"). Three changes so a lid curve traced off a
photo lands on the carved eye as drawn:

1. The lid's spokes are spaced by arc length along the lid (byBorder took half of each spoke's place from its angle
   about the eye's centre; on a lid that runs along the corner line, as the traced lower lid does on its inner third,
   that bunched the spokes and left one 3 mm step at the inner corner: the "pinch". Largest step 1.0 -> 0.4 mm).
2. The corners are rounded with a true circle of the canthus's radius, tangent to both lids (oFillet). The quintic
   blend needed a long setback to reach its radius and put the rounded tip 1.5 mm above the corner line at 0.5 mm.
3. The lids are no longer stretched until the rounded tips reach the corners: the stretch spread the rounding over
   the whole lid (lower lid off the photo by 0.4 to 1.0 mm on average). The tip now sits inside the traced corner by
   the fillet's own setback, and the error stays at the corner.

Warden with the photo's curves (lid tables from photo-trace/fit.py), front view against the photo, anchored on the
traced corners: upper lid 0.23 mm off on average, lower 0.13 mm (max 1.2 mm, at the tip only), canthus_r_med 0.5.

    python3 tools/face-creator/apply-traced-lids.py FILES..."""
import sys
FILES = sys.argv[1:]
FILLET = r"""function oFillet(A, B, r) {      // A, B: the two lids from their shared corner outward. A circle of radius r tangent to both (apply-canthus-fillet.py)
  var SA = oArc(A), SB = oArc(B), reach = Math.min(SA[SA.length - 1], SB[SB.length - 1]) * 0.45;
  function cut(C, S_) { var o = []; for (var i = 0; i < C.length && S_[i] <= reach; i++) o.push(C[i]); return o; }
  var a = cut(A, SA), b = cut(B, SB);
  function offs(C, O) {      // the curve moved r toward the other lid
    var mo = [0, 0]; O.forEach(function (p) { mo[0] += p[0] / O.length; mo[1] += p[1] / O.length; });
    return C.map(function (p, i) {
      var q0 = C[Math.max(0, i - 1)], q1 = C[Math.min(C.length - 1, i + 1)], tx = q1[0] - q0[0], tz = q1[1] - q0[1], tl = Math.hypot(tx, tz) || 1, nx = -tz / tl, nz = tx / tl;
      if (nx * (mo[0] - p[0]) + nz * (mo[1] - p[1]) < 0) { nx = -nx; nz = -nz; }
      return [p[0] + r * nx, p[1] + r * nz];
    });
  }
  var oa = offs(a, b), ob = offs(b, a), c = null, i, j;
  for (i = 0; i < oa.length - 1 && !c; i++) for (j = 0; j < ob.length - 1; j++) {
    var p = oa[i], p2 = oa[i + 1], q = ob[j], q2 = ob[j + 1], d1x = p2[0] - p[0], d1z = p2[1] - p[1], d2x = q2[0] - q[0], d2z = q2[1] - q[1], den = d1x * d2z - d1z * d2x;
    if (Math.abs(den) < 1e-18) continue;
    var s = ((q[0] - p[0]) * d2z - (q[1] - p[1]) * d2x) / den, u = ((q[0] - p[0]) * d1z - (q[1] - p[1]) * d1x) / den;
    if (s >= 0 && s <= 1 && u >= 0 && u <= 1) { c = [p[0] + s * d1x, p[1] + s * d1z]; break; }
  }
  if (!c) return oRoundCorner(A, B, r);
  function near(C) { var bi = 0, bd = Infinity; for (var k = 0; k < C.length; k++) { var dd = Math.hypot(C[k][0] - c[0], C[k][1] - c[1]); if (dd < bd) { bd = dd; bi = k; } } return bi; }
  var ia = near(a), ib = near(b), ap = A[0], ta = Math.atan2(A[ia][1] - c[1], A[ia][0] - c[0]), tb = Math.atan2(B[ib][1] - c[1], B[ib][0] - c[0]), tm = Math.atan2(ap[1] - c[1], ap[0] - c[0]);
  var db = Math.atan2(Math.sin(tb - ta), Math.cos(tb - ta)), dm = Math.atan2(Math.sin(tm - ta), Math.cos(tm - ta));
  if (dm * db < 0 || Math.abs(dm) > Math.abs(db)) db = db > 0 ? db - 2 * Math.PI : db + 2 * Math.PI;      // (the arc on the corner's side)
  var Q = [], n = 40, jt = 0, best = Infinity;
  for (var k = 0; k <= n; k++) {
    var th = ta + db * k / n, pt = [c[0] + r * Math.cos(th), c[1] + r * Math.sin(th)]; Q.push(pt);
    var dd = Math.hypot(pt[0] - ap[0], pt[1] - ap[1]); if (dd < best) { best = dd; jt = k; }
  }
  return { A: Q.slice(0, jt + 1).reverse().concat(A.slice(ia + 1)), B: Q.slice(jt).concat(B.slice(ib + 1)), tip: Q[jt] };
}
"""
EDITS = [
  ("function orbitWetLine(S, n) {", FILLET + "function orbitWetLine(S, n) {"),
  ("var L1 = oRoundCorner(up, lo.slice().reverse(), S.canthus_r_lat);", "var L1 = oFillet(up, lo.slice().reverse(), S.canthus_r_lat);"),
  ("var L2 = oRoundCorner(L1.A.slice().reverse(), L1.B.slice().reverse(), S.canthus_r_med);", "var L2 = oFillet(L1.A.slice().reverse(), L1.B.slice().reverse(), S.canthus_r_med);"),
  ("  for (it = 0; it < 6; it++) {\n    var up = [], lo = [];", "  for (it = 0; it < 1; it++) {      // (no stretch: apply-traced-lids.py)\n    var up = [], lo = [];"),
  ("f = 0.5 * sb[m2] + 0.5 * ointerp(fa, fl, sl);", "f = sb[m2];      // (by arc length: apply-traced-lids.py)"),
  ("canthus_r_med: 1.0,", "canthus_r_med: 0.5,"),
]
for fn in FILES:
    s = open(fn).read()
    if 'apply-traced-lids.py' in s: print('already', fn); continue
    for a, b in EDITS:
        if s.count(a) != 1: sys.exit('%s: anchor found %d times: %r' % (fn, s.count(a), a[:70]))
        s = s.replace(a, b)
    open(fn, 'w').write(s); print('patched', fn)
