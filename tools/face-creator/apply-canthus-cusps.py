"""The eye's corners (canthi) as the anatomy has them, in the carved socket: the wet line's corners rounded in the
drawn curve itself (inner tip radius 1.0 mm round the caruncle and lacus, outer 0.4 mm, the floor the ~2 mm margin
tapered to a fifth allows; G2 blends; docs/faces/eye-shape.md section 7), the lids stretched a few per cent across
so the rounded tips sit on the measured corners, and the 40-pass corner smoothing of the wet line dropped (it rounded
both corners alike to about 0.6 mm and cut 0.6 to 0.75 mm off each end of the opening).

    python3 tools/face-creator/apply-canthus-cusps.py      (patches orbit.js, main.js and face-creator.html, or the files named)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sys.argv[1:] or [os.path.join(HERE, f) for f in ('orbit.js', 'main.js', 'face-creator.html')]

LIFE_A = " lid_t: 1.4,"
LIFE_B = " lid_t: 1.4, canthus_r_med: 1.0, canthus_r_lat: 0.4,"
SPEC_A = "caruncle_w: L.caruncle_w * e, tabTop: tabTop,"
SPEC_B = "caruncle_w: L.caruncle_w * e, canthus_r_med: L.canthus_r_med * e, canthus_r_lat: L.canthus_r_lat * e, tabTop: tabTop,"
FN_A = "/* 2. the bed */\n"
FN_B = r"""/* the wet line with its corners (the canthi): the medial a soft U round the caruncle and the lacus lacrimalis
   ("slightly rounded", tip radius S.canthus_r_med), the lateral a sharp peak ("more acute", S.canthus_r_lat, the floor
   the margin allows). Each corner is a quintic blend that leaves each lid in its own direction with no curvature (G2),
   its setback solved so its tightest radius is the asked one; the lids are stretched across (heights kept) until the
   rounded tips sit on the measured corners. Returns { up: lateral -> medial, lo: medial -> lateral } as [x, z] with
   x absolute (cx + xl). docs/faces/eye-shape.md section 7, tools/face-creator/eye-curves/cusp.py. */
function oArc(C) { var s = [0]; for (var i = 1; i < C.length; i++) s.push(s[i - 1] + Math.hypot(C[i][0] - C[i - 1][0], C[i][1] - C[i - 1][1])); return s; }
function oAtArc(C, S_, s) {
  var i = Math.min(C.length - 2, Math.max(0, oSearch(S_, s, false) - 1)), f = (s - S_[i]) / Math.max(1e-12, S_[i + 1] - S_[i]);
  var p = [C[i][0] + (C[i + 1][0] - C[i][0]) * f, C[i][1] + (C[i + 1][1] - C[i][1]) * f];
  var a = C[Math.max(0, i - 1)], b = C[Math.min(C.length - 1, i + 2)], tl = Math.hypot(b[0] - a[0], b[1] - a[1]);
  return { p: p, t: [(b[0] - a[0]) / tl, (b[1] - a[1]) / tl], i: i + 1 };
}
function oCuspBlend(A, SA, B, SB, t) {
  var qa = oAtArc(A, SA, t), qb = oAtArc(B, SB, t), m = 1.2 * Math.hypot(qb.p[0] - qa.p[0], qb.p[1] - qa.p[1]), Q = [];
  for (var k = 0; k <= 120; k++) {
    var s = k / 120, s3 = s * s * s, s4 = s3 * s, s5 = s4 * s;
    var H0 = 1 - 10 * s3 + 15 * s4 - 6 * s5, H1 = s - 6 * s3 + 8 * s4 - 3 * s5, H4 = -4 * s3 + 7 * s4 - 3 * s5, H5 = 10 * s3 - 15 * s4 + 6 * s5;
    Q.push([H0 * qa.p[0] - H1 * qa.t[0] * m + H4 * qb.t[0] * m + H5 * qb.p[0], H0 * qa.p[1] - H1 * qa.t[1] * m + H4 * qb.t[1] * m + H5 * qb.p[1]]);
  }
  return { Q: Q, ia: qa.i, ib: qb.i };
}
function oCurvAbs(Q) {
  var k = [];
  for (var i = 0; i < Q.length; i++) {
    var a = Q[Math.max(0, i - 1)], b = Q[Math.min(Q.length - 1, i + 1)], h = (i === 0 || i === Q.length - 1) ? 1 : 2;
    k.push([(b[0] - a[0]) / h, (b[1] - a[1]) / h]);
  }
  var out = [];
  for (i = 0; i < Q.length; i++) {
    var d1 = k[i], c = k[Math.max(0, i - 1)], e = k[Math.min(Q.length - 1, i + 1)], h2 = (i === 0 || i === Q.length - 1) ? 1 : 2;
    var d2 = [(e[0] - c[0]) / h2, (e[1] - c[1]) / h2];
    out.push(Math.abs(d1[0] * d2[1] - d1[1] * d2[0]) / Math.max(1e-30, Math.pow(Math.hypot(d1[0], d1[1]), 3)));
  }
  return out;
}
function oRoundCorner(A, B, r) {      // A, B: the two lids from their shared corner outward
  var SA = oArc(A), SB = oArc(B), lo = 1e-6, hi = 0.45 * Math.min(SA[SA.length - 1], SB[SB.length - 1]), it, bl, km, k;
  for (it = 0; it < 40; it++) {
    var t = 0.5 * (lo + hi); bl = oCuspBlend(A, SA, B, SB, t); km = oCurvAbs(bl.Q);
    var mx = 0; for (k = 3; k < km.length - 3; k++) mx = Math.max(mx, km[k]);
    if (1 / Math.max(1e-30, mx) < r) lo = t; else hi = t;
  }
  bl = oCuspBlend(A, SA, B, SB, hi); km = oCurvAbs(bl.Q);
  var j = 3; for (k = 3; k < km.length - 3; k++) if (km[k] > km[j]) j = k;
  return { A: bl.Q.slice(0, j + 1).reverse().concat(A.slice(bl.ia)), B: bl.Q.slice(j).concat(B.slice(bl.ib)), tip: bl.Q[j] };
}
function orbitWetLine(S, n) {
  n = n || 800;
  var a2 = S.a, xc2 = S.xc, out, it, k;
  for (it = 0; it < 6; it++) {
    var up = [], lo = [];
    for (k = 0; k < n; k++) {
      var xl = xc2 + a2 - 2 * a2 * k / (n - 1), u = (xl - xc2) / a2, zl = S.cz - S.lift + S.tilt * xl;
      up.push([S.cx + xl, zl + S.kt * S.a * otab(S.tabTop, u)]);
    }
    for (k = 0; k < n; k++) {
      var xl2 = xc2 - a2 + 2 * a2 * k / (n - 1), u2 = (xl2 - xc2) / a2, zl2 = S.cz - S.lift + S.tilt * xl2;
      lo.push([S.cx + xl2, zl2 - S.kb * S.a * otab(S.tabBot, u2)]);
    }
    if (!(S.canthus_r_lat > 0 && S.canthus_r_med > 0)) return { up: up, lo: lo };
    var L1 = oRoundCorner(up, lo.slice().reverse(), S.canthus_r_lat);
    var L2 = oRoundCorner(L1.A.slice().reverse(), L1.B.slice().reverse(), S.canthus_r_med);
    out = { up: L2.A.slice().reverse(), lo: L2.B, tipLat: L1.tip, tipMed: L2.tip };
    var dl = S.cx + S.lat - L1.tip[0], dm = L2.tip[0] - (S.cx - S.med);
    if (Math.max(Math.abs(dl), Math.abs(dm)) < 0.005 * S.mm) break;
    a2 += 0.5 * (dl + dm); xc2 += 0.5 * (dl - dm);
  }
  return out;
}

/* 2. the bed */
"""
CARVE_A = """  var up = [], lo = [];
  for (k = 0; k < 800; k++) { var xl = S.lat + (-S.med - S.lat) * k / 799; up.push([cx + xl, orbitMarginZ(S, xl, true)]); }
  for (k = 0; k < 800; k++) { var xl2 = -S.med + (S.lat + S.med) * k / 799; lo.push([cx + xl2, orbitMarginZ(S, xl2, false)]); }
"""
CARVE_B = """  // (the corners rounded as the canthi are, in the curve itself: orbitWetLine, apply-canthus-cusps.py)
  var WL = orbitWetLine(S, 800), up = WL.up, lo = WL.lo;
"""
SMOOTH_A = """  var wr = [];
  for (t = 0; t < nb; t++) { var fr = Math.min(t % nh, nh - t % nh); wr.push(Math.exp(-Math.pow(fr / 4, 2))); }
  for (var it = 0; it < 40; it++) {
    M = M.map(function (p, t2) {
      var a = M[(t2 - 1 + nb) % nb], b = M[(t2 + 1) % nb];
      return [p[0] + 0.5 * wr[t2] * (0.5 * (a[0] + b[0]) - p[0]), p[1] + 0.5 * wr[t2] * (0.5 * (a[1] + b[1]) - p[1])];
    });
  }
"""
SMOOTH_B = """  // (no smoothing of the corners here any more: it rounded both alike to about 0.6 mm and cut each end of the opening
  // short; the corners now come rounded, each as its canthus is, from orbitWetLine)
"""
for fn in FILES:
    s = open(fn).read()
    if 'function orbitWetLine' in s: print('already', fn); continue
    for a, b in ((LIFE_A, LIFE_B), (SPEC_A, SPEC_B), (FN_A, FN_B), (CARVE_A, CARVE_B), (SMOOTH_A, SMOOTH_B)):
        if s.count(a) != 1: sys.exit('%s: anchor found %d times: %r' % (fn, s.count(a), a[:60]))
        s = s.replace(a, b)
    open(fn, 'w').write(s); print('patched', fn)
