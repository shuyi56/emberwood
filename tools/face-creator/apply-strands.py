#!/usr/bin/env python3
"""Lashes and brows grown as hair strands with a hair shader, and the lower lid margin's own texture
(John 2026-12-12: "Normals and shading for lashes are wrong get proper shader for lashes some lashes are flat against
the surface of the eye bottom eyelid needs their own texture"; "Brows should move across the brow ridge across the
plane not flat on the side").

The cause, upstream of both: the creator painted lashes and brows into the skin's texture, which is projected flat from
the front (uv = x, z). A painted lash takes the skin's normal and lies on the lid; a painted brow keeps its front-view
shape, so where the brow ridge turns back toward the temple the hairs smear along the side instead of following the
ridge's planes. So both are grown as geometry here, on the head as it is (the Blender head), and shaded as hair.

Lashes (EXPERIMENTAL where marked):
- Rooted on the carved lid's lash line (orbitCarve's lash ring, the margin's anterior edge), scattered in 2 to 4
  imperfect rows over the front 45 % of the margin (2-4 rows: "Eyelashes, not like other hair", beautyjournaal 2009;
  up to six layers: Aumond and Bitton 2018 via Wikipedia, Eyelash).
- Counts from the creator's sliders, lashUp and lashLow, per lid (upper 90-160, lower 75-80: StatPearls, Patel 2023).
- None on the lacrimal part, the medial 14 % of each lid (EXPERIMENTAL, as the eye shape thread's draft
  apply-lash-strands.py; lashes stop at the punctum, no number found).
- Length: upper 7.5 mm, lower 5.5 mm at the longest, times lashLen (upper typically 7-8 mm, rarely over 10; lower
  5-6 mm: Thibaut et al. 2009 and the Japanese eyelash study via Wikipedia), falling to 0.6 and 0.5 at the lid's ends.
- Section: root diameter 75 um, thickest (+30 %) a third of the way out, 5 um at the tip (root 70-80 um, middle
  80-120 um, tip 5-10 um: beautyjournaal 2009). Lower lashes 0.85 of that (PROVISIONAL, "finer": no number found).
- Take-off and curl as the eye shape thread's draft found them, after its round 1 laid them flat on the lid: leave
  along the ball's normal, upper tipped 7 deg toward its lid, lower straight out; curl 0.35 + 0.9 lashCurl rad over the
  upper lash, 0.12 rad over the lower; swept toward the temple by 0.45 lashLean rad at the outer end. EXPERIMENTAL.
- Kept off the eye: every point at least 0.15 mm outside the eyeball's own surface (cornea included), and off the
  skin by 0.1 mm past the first two segments.

Brows: the creator's own brow hairs (paintBrows' Poisson-disk roots and growth flow, kept as ground truth), each
step of each hair carried from the front view onto the head's surface: the step's direction is the front-view step
projected into the skin's tangent plane, its length the front-view length, so a hair keeps its front-view look where
the brow faces the camera and runs round the ridge, at its true length, where the ridge turns away. Hairs lie on the
skin ("grows flat on the skin": eyebrow transplantation, PMC3358936), lifted 0.06 mm at the root and 0.25 mm at most
along their length (EXPERIMENTAL). Root diameter 0.09 mm (EXPERIMENTAL: brow hair is thinner than scalp hair,
PMC3358936). The painted hairs are dropped; the painted powder under them stays at STRANDS.POWDER of its strength
(EXPERIMENTAL), as the skin of a brow is shaded by its follicles and vellus, not bare.

The hair shader (both): Kajiya and Kay 1989 with two shifted lobes after Marschner et al. 2003 and Scheuermann 2004:
- diffuse: the wrapped cylinder term max(0, 0.75 N.L + 0.25) (Scheuermann 2004), N the strand's round normal across
  its width (the strand is a ribbon turned to the camera, its normal bent round as a cylinder's);
- R, the surface reflection: the tangent tilted by -0.10 (alpha_R about -6 deg, Marschner: -5 to -10 deg), exponent 80,
  white, 0.12;
- TRT, the light that entered and reflected inside: tilted by +0.15 (-1.5 alpha_R), exponent 24, tinted by the hair's
  colour, 0.35;
- the light from the creator's own lights (key, fill, rim, hemisphere), in three.js's units (albedo / pi);
- a root shade (shut in by the lid and the other lashes): 0.35 at the root to 1 at 45 % of the lash; brows 0.6 to 1;
- strands thinner than a pixel are drawn a pixel wide with their coverage as alpha (the usual strand rendering rule,
  as in TressFX and Unreal's strands), so they thin out instead of flickering.

The lower lid margin's own texture (lower lid only; f is the fraction across the margin from the lash line, 0, to the
wet line, 1; the margin is about 2 mm thick, apply-lid-margin.py):
- f < 0.18: the lash roots, darkened by their follicle openings, about 3 a mm in 3 rows;
- f 0.42: the grey line (the muscle of Riolan seen through the margin), a faint grey band;
- f 0.68: the meibomian orifices, 26 along the lid (lower lid median 26, range 20-30: Knop et al. 2011, IOVS), each
  about 0.13 mm across (central duct lumen 100-150 um, Knop 2011), pale and a little yellow with a darker rim;
- f 0.76: the mucocutaneous junction (Marx's line, 150-200 um wide: Knop et al. 2011, PMC3077527);
- f 0.76 to 1: the lid wiper and the waterline, pinker and wet (roughness 0.18).

    python3 apply-strands.py face-creator.html
"""
import sys

MARK = '/* strands (apply-strands.py) */'

JS = r"""
%(M)s var STRANDS = { key: null, mesh: null, gen: 0, POWDER: (window.__browHairs ? 0 : 0.35) }, BROW_HAIRS = [], LASH_RINGS_TMP = null;
function strandLin(c) { return c.map(function (v) { v /= 255; return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }); }
function strandSurface(geo) {      // (the head round the eyes and brows: nearest points in space, and in the front view's uv)
  var pa = geo.attributes.position.array, na = geo.attributes.normal.array, ua = geo.attributes.uv.array, n = pa.length / 3;
  var CS = 0.06, C2 = 0.005, g3 = new Map(), g2 = new Map(), y0 = 0.38 * HH, y1 = 0.78 * HH;
  for (var i = 0; i < n; i++) {
    var x = pa[i * 3], y = pa[i * 3 + 1], z = pa[i * 3 + 2];
    if (y < y0 || y > y1 || Math.abs(x) > 0.42 * HH) continue;
    var k = Math.floor(x / CS) + ',' + Math.floor(y / CS) + ',' + Math.floor(z / CS), L = g3.get(k); if (!L) g3.set(k, L = []); L.push(i);
    if (na[i * 3 + 2] > 0.02) { var k2 = Math.floor(ua[i * 2] / C2) + ',' + Math.floor(ua[i * 2 + 1] / C2), L2 = g2.get(k2); if (!L2) g2.set(k2, L2 = []); L2.push(i); }
  }
  function plane(ids, wf) {
    var W = 0, v = [0, 0, 0], nn = [0, 0, 0];
    ids.forEach(function (i) { var w = wf(i); if (w <= 0) return; W += w; for (var e = 0; e < 3; e++) { v[e] += w * pa[i * 3 + e]; nn[e] += w * na[i * 3 + e]; } });
    if (W <= 0) return null;
    var l = Math.hypot(nn[0], nn[1], nn[2]) || 1;
    return { v: [v[0] / W, v[1] / W, v[2] / W], n: [nn[0] / l, nn[1] / l, nn[2] / l] };
  }
  function project(p) {      // (p onto the skin: the plane of the nearby points, weighted by distance)
    var bx = Math.floor(p[0] / CS), by = Math.floor(p[1] / CS), bz = Math.floor(p[2] / CS), ids = [];
    for (var a = -1; a <= 1; a++) for (var b = -1; b <= 1; b++) for (var c = -1; c <= 1; c++) { var L = g3.get((bx + a) + ',' + (by + b) + ',' + (bz + c)); if (L) ids.push.apply(ids, L); }
    if (!ids.length) return null;
    var h = 0.035;
    var pl = plane(ids, function (i) { var d2 = Math.pow(pa[i * 3] - p[0], 2) + Math.pow(pa[i * 3 + 1] - p[1], 2) + Math.pow(pa[i * 3 + 2] - p[2], 2); return Math.exp(-d2 / (h * h)) + 1e-12 * (d2 < 4 * CS * CS); });
    if (!pl) return null;
    var d = (p[0] - pl.v[0]) * pl.n[0] + (p[1] - pl.v[1]) * pl.n[1] + (p[2] - pl.v[2]) * pl.n[2];
    return { q: [p[0] - d * pl.n[0], p[1] - d * pl.n[1], p[2] - d * pl.n[2]], n: pl.n, d: d };
  }
  function fromUV(u, v) {      // (a point of the front view onto the skin it was painted on)
    var bu = Math.floor(u / C2), bv = Math.floor(v / C2), ids = [];
    for (var a = -2; a <= 2; a++) for (var b = -2; b <= 2; b++) { var L = g2.get((bu + a) + ',' + (bv + b)); if (L) ids.push.apply(ids, L); }
    if (!ids.length) return null;
    var h = 0.6 * C2, pl = plane(ids, function (i) { var d2 = Math.pow(ua[i * 2] - u, 2) + Math.pow(ua[i * 2 + 1] - v, 2); return Math.exp(-d2 / (h * h)); });
    return pl ? project(pl.v) : null;
  }
  return { project: project, fromUV: fromUV };
}
function strandEyeFits() {      // (each eyeball, cornea included: its centre and its surface's radius by direction, 2 deg bins)
  return eyeMeshes.map(function (m) {
    var pa = m.geometry.attributes.position; if (!pa) return null;
    var n = pa.count, c = [0, 0, 0], NT = 90, NP = 180, R = new Float32Array(NT * NP);
    for (var i = 0; i < n; i++) { c[0] += pa.getX(i) / n; c[1] += pa.getY(i) / n; c[2] += pa.getZ(i) / n; }
    function bin(d) { var t = Math.acos(Math.max(-1, Math.min(1, d[1]))), ph = Math.atan2(d[0], d[2]); return [Math.min(NT - 1, Math.floor(t / Math.PI * NT)), ((Math.floor((ph + Math.PI) / (2 * Math.PI) * NP) %% NP) + NP) %% NP]; }
    for (i = 0; i < n; i++) {
      var d = [pa.getX(i) - c[0], pa.getY(i) - c[1], pa.getZ(i) - c[2]], r = Math.hypot(d[0], d[1], d[2]); if (r < 1e-9) continue;
      var b = bin([d[0] / r, d[1] / r, d[2] / r]); R[b[0] * NP + b[1]] = Math.max(R[b[0] * NP + b[1]], r);
    }
    function radius(dn) {
      var b = bin(dn), own = R[b[0] * NP + b[1]]; if (own > 0) return own;
      var m2 = 0; for (var a = -2; a <= 2; a++) for (var e = -2; e <= 2; e++) { var t = b[0] + a; if (t < 0 || t >= NT) continue; m2 = Math.max(m2, R[t * NP + ((b[1] + e + NP) %% NP)]); } return m2;
    }
    return { c: c, radius: radius };
  }).filter(Boolean);
}
function lidLines(geo, S, E, MM) {
  /* the wet line and the lash line round one eye, measured on the head as it is: the wet line is where the lid
     touches the ball nearest the cornea, bin by bin round the eye's forward axis; the lash line is the margin's front
     edge, found by walking out along the ball's normal from the wet line while the skin stays on that line (the
     margin is a strip square to the ball, about 2 mm: apply-lid-margin.py) */
  var pa = geo.attributes.position.array, n = pa.length / 3, NB = 240, best = [], sx = Math.sign(E.c[0]) || 1;
  for (var i = 0; i < n; i++) {
    var d = [pa[i * 3] - E.c[0], pa[i * 3 + 1] - E.c[1], pa[i * 3 + 2] - E.c[2]], r = Math.hypot(d[0], d[1], d[2]);
    if (r > 25 * MM || r < 1e-9) continue;
    var dn = [d[0] / r, d[1] / r, d[2] / r]; if (dn[2] < 0.2) continue;
    var gap = r - E.radius(dn); if (gap < -0.5 * MM || gap > 0.35 * MM) continue;
    var th = Math.acos(dn[2]), ph = Math.atan2(dn[1], dn[0] * sx), b = Math.min(NB - 1, Math.floor((ph + Math.PI) / (2 * Math.PI) * NB));
    if (!best[b] || th < best[b].th) best[b] = { th: th, ph: ph, w: [pa[i * 3], pa[i * 3 + 1], pa[i * 3 + 2]], dn: dn };
  }
  var pts = [];
  for (var k = 0; k < NB; k++) {
    var B = best[k]; if (!B) continue;
    // (walk out along the margin itself, on the skin, from the wet line away from the ball, until the skin faces
    // forward: the lash line is the margin's front lip, where its face (down on the upper lid, up on the lower) turns
    // into the lid's front, normal 45 deg between. Measured on the Warden: the upper margin is a shelf about 5 mm
    // deep in front of the ball, so the ball's normal is not the margin's direction there)
    var q = B.w, walk = [q], nq = null, len = 0, out = B.dn;
    for (var st = 0; st < 100; st++) {
      var pr = S.project(q); if (!pr) break; nq = pr.n;
      if (st > 0 && nq[2] > 0.7071) break;
      var dir = sAdd(out, nq, -sDot(out, nq)), dl = Math.hypot(dir[0], dir[1], dir[2]); if (dl < 1e-6) break;
      dir = [dir[0] / dl, dir[1] / dl, dir[2] / dl]; out = dir;
      var q2 = S.project(sAdd(pr.q, dir, 0.1 * MM)); if (!q2) break;
      len += Math.hypot(q2.q[0] - pr.q[0], q2.q[1] - pr.q[1], q2.q[2] - pr.q[2]); q = q2.q; walk.push(q);
    }
    pts.push({ ph: B.ph, th: B.th, w: B.w, dn: B.dn, width: len, lash: q, out: len > 0.2 * MM ? sNorm([q[0] - B.w[0], q[1] - B.w[1], q[2] - B.w[2]]) : B.dn, walk: walk });      // (out: the margin's own direction, wet line to lash line)
  }
  pts.sort(function (a, b) { return a.ph - b.ph; });
  // (the corners: the opening's most medial and most lateral wet points; the upper lid runs between them over the top)
  var iL = 0, iM = 0; pts.forEach(function (p, j) { if (p.w[0] * sx > pts[iL].w[0] * sx) iL = j; if (p.w[0] * sx < pts[iM].w[0] * sx) iM = j; });
  var phL = pts[iL].ph, phM = pts[iM].ph, up = [], lo = [];
  function md(a) { return ((a %% (2 * Math.PI)) + 2 * Math.PI) %% (2 * Math.PI); }      // (angles round the eye, 0..2 pi)
  pts.forEach(function (p) { (md(p.ph - phL) < md(phM - phL) ? up : lo).push(p); });      // (over the top: from the lateral corner on round to the medial one)
  lo.sort(function (a, b) { return md(a.ph - phM) - md(b.ph - phM); });      // (medial to lateral, under the eye)
  up.sort(function (a, b) { return md(phM - a.ph) - md(phM - b.ph); });      // (medial to lateral, over the eye)
  function smooth(path) {      // (the measured widths median-filtered over 7 bins, the lash line and its out-direction averaged over 5)
    var W = path.map(function (p, j) { var a = []; for (var e = -3; e <= 3; e++) { var q = path[Math.max(0, Math.min(path.length - 1, j + e))]; a.push(q.width); } a.sort(function (x, y) { return x - y; }); return a[3]; });
    var Lp = path.map(function (p, j) { var acc = 0, w = p.walk; for (var i = 1; i < w.length; i++) { var d = Math.hypot(w[i][0] - w[i - 1][0], w[i][1] - w[i - 1][1], w[i][2] - w[i - 1][2]); if (acc + d >= W[j]) { var f = (W[j] - acc) / Math.max(d, 1e-9); return [w[i - 1][0] + (w[i][0] - w[i - 1][0]) * f, w[i - 1][1] + (w[i][1] - w[i - 1][1]) * f, w[i - 1][2] + (w[i][2] - w[i - 1][2]) * f]; } acc += d; } return w[w.length - 1]; });
    var O = path.map(function (p) { return p.out; });
    path.forEach(function (p, j) { var c = [0, 0, 0], o = [0, 0, 0], m = 0; for (var e = -2; e <= 2; e++) { var k = j + e; if (k < 0 || k >= path.length) continue; c = sAdd(c, Lp[k], 1); o = sAdd(o, O[k], 1); m++; } p.width = W[j]; p.lash = [c[0] / m, c[1] / m, c[2] / m]; p.out = sNorm(o); });
  }
  smooth(up); smooth(lo);
  (window.__lidPts = window.__lidPts || []).push(up.concat(lo).map(function (p) { return [p.ph, p.th, p.w, p.width / MM, p.lash, p.out]; })); window.__lidC = phL + "," + phM;
  return { up: up, lo: lo, sx: sx };
}
function strandRot(d, ax, a) {      // (Rodrigues: d turned by a about the unit axis ax)
  var c = Math.cos(a), s = Math.sin(a), k = ax[0] * d[0] + ax[1] * d[1] + ax[2] * d[2], x = [ax[1] * d[2] - ax[2] * d[1], ax[2] * d[0] - ax[0] * d[2], ax[0] * d[1] - ax[1] * d[0]];
  return [d[0] * c + x[0] * s + ax[0] * k * (1 - c), d[1] * c + x[1] * s + ax[1] * k * (1 - c), d[2] * c + x[2] * s + ax[2] * k * (1 - c)];
}
function sNorm(v) { var l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; }
function sDot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function sCross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function sAdd(a, b, k) { return [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k]; }
function growLashStrands(geo, S, EF, out) {
  if (!EF.length) return;
  var MM = BLENDER_HEAD.scale, pa = geo.attributes.position.array, r = rng(P.seed * 613 + 17), stats = [];
  var marg = new Float32Array(pa.length);
  var lin = new Float32Array(pa.length / 3 * 4), na = geo.attributes.normal ? geo.attributes.normal.array : null, lt = hex(P.linerTone || '#140d0e'), ltl = [strandLin(lt)[0], strandLin(lt)[1], strandLin(lt)[2]];      // (the liner on the lid's own skin: apply-strands.py)      // (the margin's own coordinates for the skin shader: across 0..1, along in mm, lower lid 1)
  EF.forEach(function (E) {
    var LL = lidLines(geo, S, E, MM), sx = LL.sx;
    [[true, LL.up], [false, LL.lo]].forEach(function (pair) {
      var top = pair[0], path = pair[1]; if (path.length < 4) return;
      var sAcc = [0]; for (var q = 1; q < path.length; q++) { var a0 = path[q - 1].lash, a1 = path[q].lash; sAcc.push(sAcc[q - 1] + Math.hypot(a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2])); }
      var SL = sAcc[sAcc.length - 1]; if (SL <= 0) return;
      var ws = path.map(function (p) { return p.width / MM; }).sort(function (a, b) { return a - b; });
      stats.push({ side: sx, top: top, bins: path.length, length_mm: +(SL / MM).toFixed(1), margin_mm_median: +ws[ws.length >> 1].toFixed(2), margin_mm_max: +ws[ws.length - 1].toFixed(2) });
      function at(s) { var j = 1; while (j < sAcc.length - 1 && sAcc[j] < s) j++; var f = Math.max(0, Math.min(1, (s - sAcc[j - 1]) / Math.max(1e-9, sAcc[j] - sAcc[j - 1]))), a = path[j - 1], b = path[j];
        function L(u, v) { return [u[0] + (v[0] - u[0]) * f, u[1] + (v[1] - u[1]) * f, u[2] + (v[2] - u[2]) * f]; }
        return { w: L(a.w, b.w), dn: sNorm(L(a.dn, b.dn)), width: a.width + (b.width - a.width) * f, lash: L(a.lash, b.lash), out: sNorm(L(a.out, b.out)) }; }
      // (the upper liner laid on the skin, not painted from the front: a band that starts at the measured lash line and runs
      // outward along the lid, never onto the margin or the eye. Width as the painted liner's (apply-eye-makeup.py):
      // 0.8 mm in the inner third to 2.4 mm at the outer corner at liner 1, fading in from the inner corner.)
      if (top && P.liner > 0 && na) {
        var la = Math.min(0.92, 0.45 + 0.6 * P.liner);
        for (var i2 = 0; i2 < pa.length / 3; i2++) {
          var v2 = [pa[i2 * 3], pa[i2 * 3 + 1], pa[i2 * 3 + 2]], dc = Math.hypot(v2[0] - E.c[0], v2[1] - E.c[1], v2[2] - E.c[2]); if (dc > 25 * MM) continue;
          var bj2 = -1, bd2 = 4 * MM;
          for (var j2 = 0; j2 < path.length; j2++) { var L2 = path[j2].lash, dd2 = Math.hypot(L2[0] - v2[0], L2[1] - v2[1], L2[2] - v2[2]); if (dd2 < bd2) { bd2 = dd2; bj2 = j2; } }
          if (bj2 < 0) continue;
          var Lj = path[bj2].lash, oj = path[bj2].out, o2 = (v2[0] - Lj[0]) * oj[0] + (v2[1] - Lj[1]) * oj[1] + (v2[2] - Lj[2]) * oj[2];
          if (o2 < -0.05 * MM) continue;                                       // (the margin side of the lash line: no liner)
          var nz = na[i2 * 3 + 2]; if (nz < 0.25) continue;                     // (only skin that faces forward, never the shelf facing the eye)
          var aa2 = sAcc[bj2] / SL, uu2 = -1 + 2 * aa2, smf = function (e0, e1, x) { var t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0))); return t * t * (3 - 2 * t); };
          var wmm = Math.max(0.3, P.liner * (0.04 + 0.08 * smf(-0.3, 1.0, uu2)) * 20) * smf(-0.62, -0.3, uu2);
          if (wmm <= 0) continue;
          var k2 = 1 - smf(0.75 * wmm, wmm, bd2 / MM);
          if (k2 * la > lin[i2 * 4 + 3]) { lin[i2 * 4] = ltl[0]; lin[i2 * 4 + 1] = ltl[1]; lin[i2 * 4 + 2] = ltl[2]; lin[i2 * 4 + 3] = k2 * la; }
        }
      }
      // (the lower lid's margin coordinates for its texture: each vertex on the strip between the wet and lash lines)
      if (!top) {
        var dirs = path.map(function (p) { return p.dn; });
        for (var i = 0; i < pa.length / 3; i++) {
          var v = [pa[i * 3], pa[i * 3 + 1], pa[i * 3 + 2]], d = [v[0] - E.c[0], v[1] - E.c[1], v[2] - E.c[2]], rr = Math.hypot(d[0], d[1], d[2]); if (rr > 25 * MM || rr < 1e-9) continue;
          var bestD = 0.5 * MM, bf = -1, bj = -1;
          for (var j = 0; j < path.length; j++) {
            var wk = path[j].walk; if (Math.abs(wk[0][0] - v[0]) > 3 * MM) continue;
            var acc = 0; for (var t = 0; t < wk.length; t++) { if (t) acc += Math.hypot(wk[t][0] - wk[t - 1][0], wk[t][1] - wk[t - 1][1], wk[t][2] - wk[t - 1][2]); var dd = Math.hypot(wk[t][0] - v[0], wk[t][1] - v[1], wk[t][2] - v[2]); if (dd < bestD) { bestD = dd; bf = acc / Math.max(path[j].width, 0.2 * MM); bj = j; } }
          }
          if (bj < 0 || bf > 1.1) continue;
          marg[i * 3] = Math.max(0, Math.min(1, 1 - bf)); marg[i * 3 + 1] = sAcc[bj] / MM; marg[i * 3 + 2] = 1;      // (across: 0 at the lash line, 1 at the wet line)
        }
      }
      var N = top ? P.lashUp : P.lashLow, peak = (top ? 7.5 : 5.5) * P.lashLen * MM, endF = top ? 0.6 : 0.5, sd = P.seed * 31 + (top ? 0 : 7) + (sx > 0 ? 3 : 0);
      for (var n = 0; n < N; n++) {
        var a = 0.14 + 0.86 * r(), aa = (a - 0.14) / 0.86, row = 0.3 * Math.pow(r(), 1.5), A = at(a * SL);
        var pr0 = S.project(sAdd(A.lash, A.out, -row * Math.min(A.width, 2 * MM))), p0 = pr0 ? pr0.q : A.lash;
        var nb0 = A.out;      // (the lash leaves along the margin's own direction, out of its front lip)
        var up = [0, top ? 1 : -1, 0], o = sNorm(sAdd(up, nb0, -sDot(up, nb0)));
        var th = (top ? 7 : 0) * Math.PI / 180, d0 = sNorm([nb0[0] * Math.cos(th) + o[0] * Math.sin(th), nb0[1] * Math.cos(th) + o[1] * Math.sin(th), nb0[2] * Math.cos(th) + o[2] * Math.sin(th)]);
        var lat = [sx, 0, 0], lp = sNorm(sAdd(lat, d0, -sDot(lat, d0)));
        var outer = sm(0.3, 1.0, aa), clump = noise2(aa * 9, 0.5, sd + 41);
        var sweep = 0.45 * P.lashLean * outer + 0.08 * clump + 0.05 * (r() - 0.5);
        d0 = sNorm(strandRot(d0, sNorm(sCross(d0, lp)), sweep));
        o = sNorm(sAdd(o, d0, -sDot(o, d0)));
        var ax = sNorm(sCross(d0, o)), curl = (top ? 0.35 + 0.9 * P.lashCurl : 0.12) * (0.7 + 0.6 * r());
        var len = peak * (endF + (1 - endF) * Math.pow(Math.sin(Math.PI * Math.min(1, aa / 1.1 + 0.05)), 0.8)) * (1 + 0.15 * fbm1(aa * 3 + 5, sd + 21, 3)) * (0.85 + 0.3 * r());
        var K = 10, pts = [p0], p = p0;
        for (var k = 1; k <= K; k++) {
          var tm = (k - 0.5) / K, dir = strandRot(d0, ax, curl * tm);
          p = sAdd(p, dir, len / K);
          var dv = [p[0] - E.c[0], p[1] - E.c[1], p[2] - E.c[2]], dl = Math.hypot(dv[0], dv[1], dv[2]), dn2 = [dv[0] / dl, dv[1] / dl, dv[2] / dl], rr2 = E.radius(dn2) + 0.15 * MM;
          if (dl < rr2) p = [E.c[0] + dn2[0] * rr2, E.c[1] + dn2[1] * rr2, E.c[2] + dn2[2] * rr2];
          if (k > 2) { var pr = S.project(p); if (pr && pr.d < 0.1 * MM && pr.d > -1.0 * MM) p = sAdd(p, pr.n, 0.1 * MM - pr.d); }
          pts.push(p);
        }
        var th0 = 0.0375 * MM * P.lashThick * (top ? 1 : 0.85);
        out.push({ pts: pts, rad: (function (t0) { return function (t) { return t0 * (1 + 0.6 * t) * (1 - Math.pow(t, 2.5)) + 0.0025 * MM; }; })(th0), col: [strandLin([24, 17, 15]), strandLin([70, 52, 44])], alpha: 1, kind: 0 });
      }
    });
  });
  geo.setAttribute('aMarg', new THREE.BufferAttribute(marg, 3));
  geo.setAttribute('aLiner', new THREE.BufferAttribute(lin, 4));
  window.__lidLines = stats;
}
function growBrowStrands(S, out) {
  // (a preview hook: brow hairs grown outside the page, tools/solvers/face/brow_grow.py, replace the painted ones)
  if (window.__browHairs) { var mm0 = BLENDER_HEAD.scale; window.__browHairs.forEach(function (pts) { out.push({ pts: pts, rad: function (t) { return 0.05 * mm0 * (1 - 0.8 * t) + 0.003 * mm0; }, col: [strandLin([28, 20, 17]), strandLin([74, 56, 46])], alpha: 1, kind: 1 }); }); return; }
  var MM = BLENDER_HEAD.scale;
  BROW_HAIRS.forEach(function (H) {
    if (H.length < 2) return;
    var pr = S.fromUV(H[0][0] / HH + 0.5, (H[0][1] / HH + 0.13) / 1.13); if (!pr) return;
    var q = pr.q, nrm = pr.n, pts = [], cols = [], K = H.length - 1;
    for (var k = 0; k <= K; k++) {
      var t = k / K;
      if (k > 0) {
        var Vf = [H[k][0] - H[k - 1][0], H[k][1] - H[k - 1][1], 0], L = Math.hypot(Vf[0], Vf[1]);
        var T = sAdd(Vf, nrm, -sDot(Vf, nrm)), lt = Math.hypot(T[0], T[1], T[2]);
        if (lt > 1e-9) q = sAdd(q, T, L / lt);
        var p2 = S.project(q); if (p2) { q = p2.q; nrm = p2.n; }
      }
      var lift = 0.06 * MM + 0.25 * MM * Math.sin(Math.PI * Math.pow(t, 0.7)) * (1 - 0.3 * t);
      pts.push(sAdd(q, nrm, lift));
      var c = H[Math.max(1, k)]; cols.push(strandLin([c[2], c[3], c[4]]).concat([c[5]]));
    }
    var r0 = 0.045 * MM;
    out.push({ pts: pts, rad: function (t) { return r0 * (1 - 0.75 * t) + 0.003 * MM; }, cols: cols, kind: 1 });
  });
}
var STRAND_U = { uLd: { value: [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()] }, uLc: { value: [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()] },
  uSky: { value: new THREE.Vector3() }, uGround: { value: new THREE.Vector3() }, uResY: { value: 1000 }, uMinPx: { value: 1.0 } };
var STRAND_MAT = new THREE.ShaderMaterial({ uniforms: STRAND_U, transparent: true, depthWrite: false, side: THREE.DoubleSide,
  vertexShader: [
    'attribute vec3 aTan; attribute float aSide; attribute float aRad; attribute float aT; attribute vec4 aCol; attribute float aKind;',
    'uniform float uResY, uMinPx;',
    'varying vec3 vPos, vTan, vB; varying float vSide, vT, vCov, vKind; varying vec4 vCol;',
    'void main() {',
    '  vec3 wp = (modelMatrix * vec4(position, 1.0)).xyz, T = normalize(mat3(modelMatrix) * aTan), V = normalize(cameraPosition - wp);',
    '  vec3 B = cross(T, V); float bl = length(B); B = bl > 1e-5 ? B / bl : normalize(cross(T, vec3(0.0, 1.0, 0.0)));',
    '  vec4 c0 = projectionMatrix * viewMatrix * vec4(wp, 1.0);',
    '  float pw = 2.0 * c0.w / (projectionMatrix[1][1] * uResY), R = max(aRad, 0.5 * uMinPx * pw);',
    '  vCov = aRad / R; vec3 p = wp + B * aSide * R;',
    '  vPos = p; vTan = T; vB = B; vSide = aSide; vT = aT; vCol = aCol; vKind = aKind;',
    '  gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0);',
    '}'].join('\n'),
  fragmentShader: [
    'uniform vec3 uLd[3]; uniform vec3 uLc[3]; uniform vec3 uSky, uGround;',
    'varying vec3 vPos, vTan, vB; varying float vSide, vT, vCov, vKind; varying vec4 vCol;',
    'float kk(vec3 T, vec3 H, float e) { float c = dot(T, H); return pow(sqrt(max(0.0, 1.0 - c * c)), e); }',
    'void main() {',
    '  vec3 T = normalize(vTan), V = normalize(cameraPosition - vPos), B = normalize(vB), Nf = normalize(cross(B, T));',
    '  if (dot(Nf, V) < 0.0) Nf = -Nf;',
    '  float s = clamp(vSide, -1.0, 1.0); vec3 N = normalize(Nf * sqrt(max(0.0, 1.0 - s * s)) + B * s);',
    '  vec3 alb = vCol.rgb;',
    '  float ao = vKind < 0.5 ? mix(0.35, 1.0, smoothstep(0.0, 0.45, vT)) : mix(0.6, 1.0, smoothstep(0.0, 0.5, vT));',
    '  vec3 col = alb * mix(uGround, uSky, 0.5 + 0.5 * N.y) * 0.3183099 * ao;',
    '  vec3 T1 = normalize(T - 0.10 * N), T2 = normalize(T + 0.15 * N);',
    '  for (int i = 0; i < 3; i++) {',
    '    vec3 L = uLd[i], H = normalize(L + V);',
    '    float dif = max(0.0, 0.75 * dot(N, L) + 0.25), vis = smoothstep(-0.2, 0.3, dot(Nf, L) + 0.3);',
    '    vec3 spec = (vec3(0.12 * kk(T1, H, 80.0)) + 0.5 * alb * kk(T2, H, 24.0)) * 0.3183099;',
    '    col += (dif * alb * 0.3183099 + spec * vis) * uLc[i] * ao;',
    '  }',
    '  gl_FragColor = vec4(col, vCol.a * vCov);',
    '  #include <tonemapping_fragment>',
    '  #include <colorspace_fragment>',
    '}'].join('\n') });
function buildStrands() {
  var geo = head.geometry; if (!geo || !geo.attributes.position) return;
  if (STRANDS.mesh) { scene.remove(STRANDS.mesh); STRANDS.mesh.geometry.dispose(); STRANDS.mesh = null; }
  if (!P.strands) return;
  var S = strandSurface(geo), EF = strandEyeFits(), list = [];
  growLashStrands(geo, S, EF, list); growBrowStrands(S, list);
  var nv = 0, ni = 0; list.forEach(function (h) { nv += h.pts.length * 2; ni += (h.pts.length - 1) * 6; });
  var Pp = new Float32Array(nv * 3), Tn = new Float32Array(nv * 3), Sd = new Float32Array(nv), Rd = new Float32Array(nv), At = new Float32Array(nv), Cl = new Float32Array(nv * 4), Kd = new Float32Array(nv), Ix = new Uint32Array(ni), v = 0, q = 0;
  list.forEach(function (h) {
    var n = h.pts.length, v0 = v;
    for (var k = 0; k < n; k++) {
      var a = h.pts[Math.max(0, k - 1)], b = h.pts[Math.min(n - 1, k + 1)], tg = sNorm([b[0] - a[0], b[1] - a[1], b[2] - a[2]]), t = k / (n - 1);
      var c = h.cols ? h.cols[k] : [h.col[0][0] + (h.col[1][0] - h.col[0][0]) * t, h.col[0][1] + (h.col[1][1] - h.col[0][1]) * t, h.col[0][2] + (h.col[1][2] - h.col[0][2]) * t, h.alpha];
      for (var e = 0; e < 2; e++) {
        Pp.set(h.pts[k], v * 3); Tn.set(tg, v * 3); Sd[v] = e ? 1 : -1; Rd[v] = h.rad(t); At[v] = t; Cl.set(c, v * 4); Kd[v] = h.kind; v++;
      }
      if (k < n - 1) { var i0 = v0 + k * 2; Ix[q++] = i0; Ix[q++] = i0 + 1; Ix[q++] = i0 + 2; Ix[q++] = i0 + 1; Ix[q++] = i0 + 3; Ix[q++] = i0 + 2; }
    }
  });
  var g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(Pp, 3)); g.setAttribute('aTan', new THREE.BufferAttribute(Tn, 3)); g.setAttribute('aSide', new THREE.BufferAttribute(Sd, 1));
  g.setAttribute('aRad', new THREE.BufferAttribute(Rd, 1)); g.setAttribute('aT', new THREE.BufferAttribute(At, 1)); g.setAttribute('aCol', new THREE.BufferAttribute(Cl, 4)); g.setAttribute('aKind', new THREE.BufferAttribute(Kd, 1));
  g.setIndex(new THREE.BufferAttribute(Ix, 1)); g.computeBoundingSphere();
  var m = new THREE.Mesh(g, STRAND_MAT); m.renderOrder = 5; m.frustumCulled = false;
  var tv = new THREE.Vector2(), A = new THREE.Vector3(), Bv = new THREE.Vector3();
  m.onBeforeRender = function (rr) {
    rr.getDrawingBufferSize(tv); STRAND_U.uResY.value = tv.y;
    [key, fill, rim].forEach(function (l, i) {
      l.updateMatrixWorld(); l.target.updateMatrixWorld();
      A.setFromMatrixPosition(l.matrixWorld); Bv.setFromMatrixPosition(l.target.matrixWorld);
      STRAND_U.uLd.value[i].copy(A.sub(Bv).normalize());
      STRAND_U.uLc.value[i].set(l.color.r, l.color.g, l.color.b).multiplyScalar(l.visible ? l.intensity : 0);
    });
    STRAND_U.uSky.value.set(hemi.color.r, hemi.color.g, hemi.color.b).multiplyScalar(hemi.intensity);
    STRAND_U.uGround.value.set(hemi.groundColor.r, hemi.groundColor.g, hemi.groundColor.b).multiplyScalar(hemi.intensity);
  };
  scene.add(m); STRANDS.mesh = m; STRANDS.count = list.length;
  window.__strandPts = list.map(function (h) { return { k: h.kind, p: h.pts }; });
  window.__strands = { n: list.length, lash: list.filter(function (h) { return !h.kind; }).length, brow: list.filter(function (h) { return h.kind; }).length };
}
function strandsTick() {
  var k = (state.geoVersion || 0) + '|' + STRANDS.gen + '|' + keyFor(['strands', 'lashUp', 'lashLow', 'lashLen', 'lashLean', 'lashCurl', 'lashThick', 'seed', 'liner', 'linerTone'], 0);
  if (k === STRANDS.key || !head.geometry || !head.geometry.attributes.position) return false;
  STRANDS.key = k; buildStrands(); return true;
}
// (the lower lid margin's own texture, in the skin's shader: apply-strands.py)
(function () { var obc = skinMat.onBeforeCompile; skinMat.onBeforeCompile = function (sh) {
  obc(sh);
  sh.vertexShader = 'attribute vec3 aMarg;\nattribute vec4 aLiner;\nvarying vec3 vMarg;\nvarying vec4 vLiner;\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n  vMarg = aMarg; vLiner = aLiner;');
  sh.fragmentShader = ['varying vec3 vMarg;', 'varying vec4 vLiner;', 'float mHash(float n) { return fract(sin(n * 12.9898) * 43758.5453); }',
    'float mBand(float f, float c, float w) { return exp(-pow((f - c) / w, 2.0)); }', ''].join('\n') +
    sh.fragmentShader.replace('#include <color_fragment>', ['#include <color_fragment>',
    '  float mWet = 0.0;',
    '  diffuseColor.rgb = mix(diffuseColor.rgb, vLiner.rgb, vLiner.a);',
    '  if (vMarg.z > 0.5) {',
    '    float f = clamp(vMarg.x, 0.0, 1.0), al = vMarg.y;',
    '    vec3 base = diffuseColor.rgb; float lum = dot(base, vec3(0.3, 0.55, 0.15));',
    // (the lash roots: three rows, about 3 a mm, dark where a follicle opens)
    '    float rootZ = 1.0 - smoothstep(0.12, 0.2, f), dots = 0.0;',
    '    for (int r = 0; r < 3; r++) { float rowF = 0.03 + 0.05 * float(r), cell = 0.95, ca = floor(al / cell + 0.33 * float(r)), ph = mHash(ca + 17.0 * float(r));',
    '      float da = (al / cell + 0.33 * float(r) - ca - 0.2 - 0.6 * ph) * cell, df = (f - rowF) * 2.0; dots = max(dots, exp(-(da * da + df * df) / 0.0036)); }',
    '    base *= 1.0 - 0.35 * dots * rootZ;',
    // (the grey line)
    '    base = mix(base, vec3(lum * 0.92), 0.22 * mBand(f, 0.42, 0.035));',
    // (the meibomian orifices: 26 along the lid, pale with a darker rim)
    '    float oc = 0.92, oi = floor(al / oc), oj = mHash(oi + 3.1), oa = (al / oc - oi - 0.5 - 0.3 * (oj - 0.5)) * oc, of2 = (f - 0.68) * 2.0, od = sqrt(oa * oa + of2 * of2);',
    '    float pore = 1.0 - smoothstep(0.04, 0.07, od), poreRim = smoothstep(0.04, 0.07, od) * (1.0 - smoothstep(0.07, 0.11, od));',
    '    base = mix(base, base * 0.82, 0.6 * poreRim); base = mix(base, vec3(0.86, 0.76, 0.62) * max(lum * 1.25, 0.45), 0.55 * pore);',
    // (Marx's line, then the lid wiper and the waterline: pinker and wet)
    '    float wet = smoothstep(0.74, 0.8, f); mWet = wet;',
    '    base = mix(base, base * vec3(0.9, 0.8, 0.8), 0.35 * mBand(f, 0.77, 0.02));',
    '    base = mix(base, base * vec3(1.04, 0.8, 0.8), 0.7 * wet);',
    '    diffuseColor.rgb = base;',
    '  }'].join('\n')).replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\n  roughnessFactor = mix(roughnessFactor, 0.18, mWet);');
}; })();
"""

EDITS = [
    # the lid's rings kept on the built head, so the lashes are rooted on the lid that is shown
    ("    n += extra;\n",
     "    %s LASH_RINGS_TMP = SOCK.parts.map(function (pt) { var inf = pt.C.info, nb = inf.nb, rings = []; for (var rr = inf.nSkin - 1; rr <= inf.wet / nb; rr++) { var a = []; for (var j = 0; j < nb; j++) a.push(pt.vi(rr * nb + j)); rings.push(a); } return { side: pt.side, nb: nb, rings: rings }; });\n    n += extra;\n" % MARK),
    ("  geo.setAttribute('uv1', new THREE.BufferAttribute(uv1, 2));\n",
     "  geo.setAttribute('uv1', new THREE.BufferAttribute(uv1, 2));\n  %s geo.userData.lashRings = SOCK ? LASH_RINGS_TMP : null;\n" % MARK),
    # the strands rebuilt when the head, the brows' painting or the lash sliders change
    ("  if (needRender) { renderer.render(scene, camera); needRender = false; }",
     "  %s if (strandsTick()) needRender = true;\n  if (needRender) { renderer.render(scene, camera); needRender = false; }" % MARK),
    # the painted lashes and fuzz off (the liner stays)
    ("      for (var n = 0; n < pair[1]; n++) {", "      for (var n = 0; n < (P.strands ? 0 : pair[1]); n++) {      %s" % MARK),
    ("    for (var j = 0; j < P.lashFuzz; j++) {", "    for (var j = 0; j < (P.strands ? 0 : P.lashFuzz); j++) {      %s" % MARK),
    # the brows: the painted hairs recorded for the strands instead of stroked; the powder lighter
    ("d[o + 3] = clamp(powder * 255 * 0.9, 0, 255);", "d[o + 3] = clamp(powder * 255 * 0.9 * (P.strands ? STRANDS.POWDER : 1), 0, 255);"),
    ("function paintBrows(eyes) {\n", "function paintBrows(eyes) {\n  %s BROW_HAIRS = []; STRANDS.gen++;\n" % MARK),
    ("      var steps = 8, u = u0, z = z0, p = px(u, z), jit = 0.18 * angN + 0.08 * (r() - 0.5);\n",
     "      var steps = 8, u = u0, z = z0, p = px(u, z), jit = 0.18 * angN + 0.08 * (r() - 0.5);\n      var REC = [[E.x + s * u * RX, E.ez + z + u * RX * P.tilt, 0, 0, 0, 0]];      %s\n" % MARK),
    ("        c2.beginPath(); c2.moveTo(p[0], p[1]); c2.lineTo(qq[0], qq[1]); c2.stroke(); p = qq;\n      }\n",
     "        if (!P.strands) { c2.beginPath(); c2.moveTo(p[0], p[1]); c2.lineTo(qq[0], qq[1]); c2.stroke(); }\n"
     "        REC.push([E.x + s * u * RX, E.ez + z + u * RX * P.tilt, c[0] * dk, c[1] * dk, c[2] * dk, val * (1 - 0.45 * t)]); p = qq;\n      }\n"
     "      if (P.strands) BROW_HAIRS.push(REC);\n"),
    ("'tilt'], geoVersion);", "'tilt', 'strands'], geoVersion);"),
    ("'wing', 'seed'], geoVersion);", "'wing', 'seed', 'strands'], geoVersion);"),
    ("    if (P.liner > 0) {\n      var lt = hex(", "    if (P.liner > 0 && !P.strands) {      %s\n      var lt = hex(" % MARK),
    ("    if (P.wing > 0) {\n", "    if (P.wing > 0 && !P.strands) {      %s\n" % MARK),
    ("MESH_KEYS.push('blenderHead');", "MESH_KEYS.push('blenderHead');\n%s Object.assign(DEFAULTS, { strands: 1 }); if (typeof P !== 'undefined') P.strands = 1;" % MARK),
]


def main():
    path = sys.argv[1]; src = open(path).read()
    if MARK in src: raise SystemExit('already applied')
    for a, b in EDITS:
        assert src.count(a) == 1, a[:80]
        src = src.replace(a, b)
    anchor = 'var eyeMeshes = eyeMats.map'
    i = src.index(anchor); j = src.index('\n', i)
    src = src[:j + 1] + (JS % dict(M=MARK)) + src[j + 1:]
    open(path, 'w').write(src); print('ok')


if __name__ == '__main__':
    main()
