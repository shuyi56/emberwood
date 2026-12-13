#!/usr/bin/env python3
"""Normal-aware cheek colour: the blush and the cheek flush follow the form of the cheek (EXPERIMENTAL until John accepts it).

John 2026-12-13: "how do you get a smoother blend between blush and the skin above to get smoother value"; "change the blush
to be normal aware as well"; "right now its flat shading".

Diagnosis (measured, /mnt/project-files/blush-blend/): paintFace painted the cheek's pink into the albedo on the creator's
flat front projection, from separable Gaussians in X and Z, scaled by `front`, a guess at the facing from a cylinder
(|X| over the head's width). So the pink's edges were straight horizontal and vertical lines on the picture plane that
ignored the cheek's form: the same strength on the cheek-to-nose plane, which turns toward the nose, as on the apple,
and a level top edge under the eye. Most of that pink is the cheek flush (Warden flushAmt 1.6: a* 5.9..13.3 with it,
1.6..5.9 without); the blush slider adds a little on top. Both now use the same form-following weight.

1. The facing, measured from the head: the head's own vertex normals rasterised into the face texture's uv (z-buffered,
   the front-most surface wins, a quarter of the texture's resolution, bilinear), rebuilt only when the geometry changes.
2. The weight: a spherical Gaussian lobe round the apple's normal, G(n) = exp(k (n.d - 1)) (Wang et al. 2009, "All-frequency
   rendering of dynamic, spatially-varying reflectance", SIGGRAPH Asia: the SG lobe; k from its half width,
   k = ln 2 / (1 - cos theta_half)). d is the head's mean normal over a disc at the blush's centre (X 0.2, Z 0.375), one per
   side, so it is measured on each face, not assumed. theta_half = P.blushSpread degrees (default 38: the lobe is down to
   a half where the paranasal plane begins and near nothing on the nose's side wall and the floor of the orbit; the
   angles are printed to the console by the gauge). The positional Gaussians still place the colour; the lobe replaces
   the cylinder guess on the cheek terms and widens the vertical footprint (sigma_z x 1.35) so the edge is set by the
   turn of the form, not by a horizontal Gaussian.
3. The blush is mixed as a pigment layer, not a paint-over: a thin absorbing film multiplies the skin's reflectance per
   channel by T^w (Beer-Lambert; Li, Zhou, Lin, "Simulating makeup through physics-based manipulation of intrinsic image
   layers", CVPR 2015, model makeup as a layer over the skin's albedo that the shading then lights). With T taken as the
   blush colour over the bare skin in linear light and sRGB treated as gamma 2.2, that is c' = c (blush/base)^w per sRGB
   channel. L* then falls monotonically and smoothly with w, the skin's own variation shows through, and the lighting
   shades it like skin (it stays in the albedo; three.js lights it, so it is darker and deeper in shadow).

4. The cheekbone's highlight (the Cheeks group's third slider) was a narrow horizontal bar (sigma_z 0.03) sitting right on the
   blush's top edge, so the skin above the blush read as a pale stripe with a value step under it. It takes the same lobe
   round its own measured normal (X 0.22, Z 0.44) and a footprint 1.5 times as tall, so it melts into the blush.

Measured on the Warden (blush_ramp_sheet.py, /mnt/project-files/blush-blend/ramps4.png): the light bar under the eye is
gone (L* plateau 76.3 to 75.4 at the lid), the a* fade from apple to lid runs over about 35 px instead of 30, the nose's
side wall stays clear, and the slider now has range (a* peak 15.1 at blush 1.4 before, 19.8 after).

5. John 2026-12-13: "end the blush early, you are blushing below the nose". Blush is placed on the apple and blended up
   and out along the cheekbone toward the temple, staying above the bottom of the nose (the standard placement in makeup
   guides). The blush and the cheek flush are now one oval each, centred up on the apple (X 0.19, Z 0.40 to 0.41), its long
   axis 25 degrees up and out (sigma 0.095 to 0.11) and its short axis down and in (0.042 to 0.05), in place of the level
   X-by-Z Gaussians. A level cut (tried first) left a straight line; the oval ends on a curve along the bone.

6. Eyeshadow on the socket's form (John 2026-12-13: "work on eyeshadow next, normal aware shadow"). The wash was a shape in
   the eye's own flat coordinates with a level top edge, so it read as a stripe painted across the lid. Makeup is laid by
   the socket's planes: the lid colour on the mobile lid, a deeper colour pressed into the crease (the turn under the brow
   bone, where the surface faces down), blended out to end below the brow bone (where it turns up), which is left bare or
   highlighted. The head's normal at 1.5 mm (a crease brush's scale) gives those planes: n_y < 0 is the socket's
   down-facing sulcus, n_y > 0 above it the brow bone. The wash now fills the down-facing socket (n_y 0.03 to -0.3), ends as
   the surface turns up (n_y -0.05 to 0.3, above the mobile lid), and the deep colour follows the crease (n_y -0.05 to -0.4),
   most toward the outer corner, as the outer V. P.shadowForm 0 gives the old wash.

P.blushForm 0 gives the old paint exactly (for before and after); 1, the default, the new one.
    python3 apply-blush-normal.py face-creator.html     (idempotent; anchored; writes nothing if an anchor is missing)
"""
import sys

MARK = '/* @@BLUSH_NORMAL@@ */'
p = sys.argv[1]; s = open(p).read()
if MARK in s:
    print('already applied'); sys.exit(0)

FN = MARK + r'''
/* the head's normals in the face texture's uv, and the apple's direction each side (apply-blush-normal.py) */
var BLUSH_N = null;
function blushNormals(gv) {
  if (BLUSH_N && BLUSH_N.gv === gv) return BLUSH_N;
  var g = head.geometry, PA = g.attributes.position, UA = g.attributes.uv, NA = g.attributes.normal, I = g.index ? g.index.array : null;
  var GW = TW >> 2, GH = TH >> 2, nb = new Float32Array(GW * GH * 3), zb = new Float32Array(GW * GH).fill(-1e9);
  if (!PA || !UA || !NA || !I) { BLUSH_N = { gv: gv, ok: false }; return BLUSH_N; }
  var p = PA.array, u = UA.array, nn = NA.array;
  for (var f = 0; f < I.length; f += 3) {
    var a = I[f], b = I[f + 1], c = I[f + 2];
    if (nn[a * 3 + 2] + nn[b * 3 + 2] + nn[c * 3 + 2] < -0.6) continue;      // (facing away from the projection)
    var ax = u[a * 2] * GW, ay = (1 - u[a * 2 + 1]) * GH, bx = u[b * 2] * GW, by = (1 - u[b * 2 + 1]) * GH, cx = u[c * 2] * GW, cy = (1 - u[c * 2 + 1]) * GH;
    var den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy); if (Math.abs(den) < 1e-9) continue;
    var x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx))), x1 = Math.min(GW - 1, Math.ceil(Math.max(ax, bx, cx)));
    var y0 = Math.max(0, Math.floor(Math.min(ay, by, cy))), y1 = Math.min(GH - 1, Math.ceil(Math.max(ay, by, cy)));
    if (x1 - x0 > 40 || y1 - y0 > 40) continue;      // (a degenerate or parked triangle)
    for (var yy = y0; yy <= y1; yy++) for (var xx = x0; xx <= x1; xx++) {
      var px = xx + 0.5, py = yy + 0.5, wa = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / den, wb = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den, wc = 1 - wa - wb;
      if (wa < -1e-4 || wb < -1e-4 || wc < -1e-4) continue;
      var z = wa * p[a * 3 + 2] + wb * p[b * 3 + 2] + wc * p[c * 3 + 2], k = yy * GW + xx;
      if (z <= zb[k]) continue; zb[k] = z;
      for (var q = 0; q < 3; q++) nb[k * 3 + q] = wa * nn[a * 3 + q] + wb * nn[b * 3 + q] + wc * nn[c * 3 + q];
    }
  }
  for (var k2 = 0; k2 < GW * GH; k2++) { var L = Math.hypot(nb[k2 * 3], nb[k2 * 3 + 1], nb[k2 * 3 + 2]); if (L < 1e-6) { nb[k2 * 3 + 2] = 1; } else { nb[k2 * 3] /= L; nb[k2 * 3 + 1] /= L; nb[k2 * 3 + 2] /= L; } }
  // the brush's scale. Blush answers the cheek's large form, not the lid crease or the tear trough's fold: sigma 6 mm (a blush
  // brush is 2 to 3 cm across; head height 232 mm, LIP_LAYERS.HEAD_MM). Eyeshadow answers the lid and the socket: sigma
  // 1.5 mm (a shader or crease brush is 5 to 8 mm across). Three box passes each way approximate the Gaussian (Wells 1986,
  // "Efficient synthesis of Gaussian filters by cascaded uniform filters"); a box of width w has variance (w^2 - 1) / 12.
  function blurN(src, mm) {
    var sg = mm / (232 / (TPX / 4)), rB = Math.max(1, Math.round((Math.sqrt(4 * sg * sg + 1) - 1) / 2)), a0 = new Float32Array(src), tmp = new Float32Array(src.length);
    for (var pass = 0; pass < 6; pass++) {
      var hor = pass % 2 === 0, len = hor ? GW : GH, cnt = hor ? GH : GW;
      for (var li = 0; li < cnt; li++) for (var q = 0; q < 3; q++) {
        var acc = 0, idx = function (j) { j = j < 0 ? 0 : j >= len ? len - 1 : j; return (hor ? li * GW + j : j * GW + li) * 3 + q; };
        for (var j = -rB; j <= rB; j++) acc += a0[idx(j)];
        for (var j2 = 0; j2 < len; j2++) { tmp[idx(j2)] = acc / (2 * rB + 1); acc += a0[idx(j2 + rB + 1)] - a0[idx(j2 - rB)]; }
      }
      var sw = a0; a0 = tmp; tmp = sw;
    }
    for (var k3 = 0; k3 < GW * GH; k3++) { var L3 = Math.hypot(a0[k3 * 3], a0[k3 * 3 + 1], a0[k3 * 3 + 2]) || 1; a0[k3 * 3] /= L3; a0[k3 * 3 + 1] /= L3; a0[k3 * 3 + 2] /= L3; }
    return a0;
  }
  var nfine = blurN(nb, 1.5); nb = blurN(nb, 6);
  function at(X, Z) { var gx = (X + 0.5) * TPX / 4 - 0.5, gy = (1 - Z) * TPX / 4 - 0.5; return [gx, gy]; }
  function apple(X0, Z0) {      // (the mean normal over a disc of 0.03 head heights round a point)
    var s = [0, 0, 0], c0 = at(X0, Z0), r = 0.03 * TPX / 4;
    for (var yy = Math.floor(c0[1] - r); yy <= c0[1] + r; yy++) for (var xx = Math.floor(c0[0] - r); xx <= c0[0] + r; xx++) {
      if ((xx - c0[0]) * (xx - c0[0]) + (yy - c0[1]) * (yy - c0[1]) > r * r) continue; var k = yy * GW + xx; s[0] += nb[k * 3]; s[1] += nb[k * 3 + 1]; s[2] += nb[k * 3 + 2]; }
    var L = Math.hypot(s[0], s[1], s[2]); return [s[0] / L, s[1] / L, s[2] / L];
  }
  BLUSH_N = { gv: gv, ok: true, GW: GW, GH: GH, n: nb, dL: apple(-0.2, 0.375), dR: apple(0.2, 0.375), hL: apple(-0.22, 0.44), hR: apple(0.22, 0.44), at: at, nf: nfine };
  window.__blushN = BLUSH_N;
  return BLUSH_N;
}
function blushNormalAt(BN, x, y, out, arr) {      // (bilinear, texture pixel -> grid)
  var gx = (x + 0.5) / 4 - 0.5, gy = (y + 0.5) / 4 - 0.5, x0 = Math.max(0, Math.min(BN.GW - 2, Math.floor(gx))), y0 = Math.max(0, Math.min(BN.GH - 2, Math.floor(gy)));
  var fx = clamp(gx - x0, 0, 1), fy = clamp(gy - y0, 0, 1), n = arr || BN.n, k = (y0 * BN.GW + x0) * 3, W = BN.GW * 3;
  for (var q = 0; q < 3; q++) out[q] = (n[k + q] * (1 - fx) + n[k + 3 + q] * fx) * (1 - fy) + (n[k + W + q] * (1 - fx) + n[k + W + 3 + q] * fx) * fy;
  var L = Math.hypot(out[0], out[1], out[2]) || 1; out[0] /= L; out[1] /= L; out[2] /= L; return out;
}
'''

edits = [
    ("function paintFace(eyes, geoVersion) {", FN + "function paintFace(eyes, geoVersion) {\n"
     "  // (@@BLUSH_NORMAL@@: the cheek colour's footprint, an oval on the apple angled 25 degrees up and out along the cheekbone)\n"
     "  function cheekEll(cx, cz, sMaj, sMin) { var ax = Math.abs(X) - cx, az = Z - cz, ca = 0.906, sa = 0.423, u = ax * ca + az * sa, v = -ax * sa + az * ca; return Math.exp(-(u * u) / (sMaj * sMaj) - (v * v) / (sMin * sMin)); }\n"
     "  var BN = P.blushForm > 0 ? blushNormals(geoVersion) : null, bnV = [0, 0, 1], bnK = Math.LN2 / (1 - Math.cos((P.blushSpread || 38) * Math.PI / 180));      // (@@BLUSH_NORMAL@@)\n"
     "  if (BN && !BN.ok) BN = null;"),
    ("    var zBl = zg(0.375, 0.055),",
     "    var zBlF = zg(0.375, 0.055 * (BN ? lerp(1, 1.35, P.blushForm) : 1)), zFlF = BN ? zg(0.365, 0.06 * lerp(1, 1.35, P.blushForm)) : 0, zHF = BN ? zg(0.44, 0.03 * lerp(1, 1.5, P.blushForm)) : 0;      // (@@BLUSH_NORMAL@@: the footprint opened up; the form sets the edge)\n"
     "    var zBl = zg(0.375, 0.055),"),
    ("      var flush = front * (0.95 * (gFl[x] + gFr[x]) * zFl + 0.8 * gNose[x] * zNose",
     "      var cheekN = front;      // (@@BLUSH_NORMAL@@: the cheek's facing against the apple's, a spherical Gaussian lobe)\n"
     "      var hiN = front;\n"
     "      if (BN) { blushNormalAt(BN, x, y, bnV); var dA = X < 0 ? BN.dL : BN.dR, hA = X < 0 ? BN.hL : BN.hR; cheekN = lerp(front, Math.exp(bnK * (bnV[0] * dA[0] + bnV[1] * dA[1] + bnV[2] * dA[2] - 1)), P.blushForm);\n"
     "        hiN = lerp(front, Math.exp(bnK * (bnV[0] * hA[0] + bnV[1] * hA[1] + bnV[2] * hA[2] - 1)), P.blushForm); }\n"
     "      var flush = (BN ? 0.95 * cheekEll(0.19, 0.40, 0.11, 0.05) * cheekN : 0) + front * ((BN ? 0 : 0.95 * (gFl[x] + gFr[x]) * zFl) + 0.8 * gNose[x] * zNose"),
    ("      if (P.blush > 0) { t = clamp(0.55 * P.blush * front * (gBl[x] + gBr[x]) * zBl, 0, 1); r0 += (blushC[0] - r0) * t; g0 += (blushC[1] - g0) * t; b0_ += (blushC[2] - b0_) * t; }",
     "      if (P.blush > 0 && BN) {      // (@@BLUSH_NORMAL@@: a pigment film, Beer-Lambert per channel, weighted by the form)\n"
     "        t = clamp(0.42 * P.blush * cheekN * cheekEll(0.19, 0.41, 0.095, 0.042), 0, 1);      // (0.42, not the paint-over's 0.55: the film is stronger per unit (ln(blush/skin) against blush/skin - 1), so the Warden's default lands near her old peak)\n"
     "        r0 *= Math.pow(clamp(blushC[0] / base[0], 0.05, 1.2), t); g0 *= Math.pow(clamp(blushC[1] / base[1], 0.05, 1.2), t); b0_ *= Math.pow(clamp(blushC[2] / base[2], 0.05, 1.2), t);\n"
     "      } else if (P.blush > 0) { t = clamp(0.55 * P.blush * front * (gBl[x] + gBr[x]) * zBl, 0, 1); r0 += (blushC[0] - r0) * t; g0 += (blushC[1] - g0) * t; b0_ += (blushC[2] - b0_) * t; }"),
    ("        hiAmt = clamp(P.highlight * front * ((gHl[x] + gHr[x]) * zH + 0.7 * gHn[x] * zHn * sm(0.38, 0.44, Z) + 0.6 * gHb[x] * zHb), 0, 1);",
     "        hiAmt = clamp(P.highlight * ((gHl[x] + gHr[x]) * (BN ? hiN * zHF : front * zH) + front * (0.7 * gHn[x] * zHn * sm(0.38, 0.44, Z) + 0.6 * gHb[x] * zHb)), 0, 1);      // (@@BLUSH_NORMAL@@: the cheekbone's highlight on the same form, its bar opened to a lobe)"),
    ("blushTone: '#d77a7c', blush: 0, contour: 0, highlight: 0", "blushTone: '#d77a7c', blush: 0, blushForm: 1, blushSpread: 38, shadowForm: 1, contour: 0, highlight: 0"),
    # eyeshadow on the socket's form (John 2026-12-13: "work on eyeshadow next, normal aware shadow"), see 6. in the docstring
    ("function washAt(u, dz, base, dark, low) {",
     "var WASH_NY = null;      // (@@BLUSH_NORMAL@@: the up component of the head's normal under the pixel, 1.5 mm scale; null when off)\n"
     "function washAt(u, dz, base, dark, low) {"),
    ("  var col = mix3(base, dark, deep), a = 0.8 * lid * across + 0.1 * deep * lid * across;",
     "  if (WASH_NY !== null && P.shadowForm > 0) {      // (@@BLUSH_NORMAL@@: the lid wash fills the socket's down-facing turn and ends where the brow bone turns up)\n"
     "    var ny = WASH_NY, sock = sm(0.03, -0.3, ny) * sm(0.05 * tall, 0.3 * tall, above) * (1 - sm(0.5 * tall, 1.8 * tall, above));      // (a long fade: no level edge)\n"
     "    var lidF = lid * (1 - sm(-0.05, 0.3, ny) * sm(0.9 * tall, 1.4 * tall, above));\n"
     "    var crease = sm(-0.05, -0.4, ny) * sm(0.15 * tall, 0.6 * tall, above) * (1 - sm(0.6 * tall, 1.6 * tall, above)) * sm(-0.7, 0.4, u);\n"
     "    lid = lerp(lid, clamp(Math.max(lidF, 0.85 * sock), 0, 1), P.shadowForm);\n"
     "    deep = lerp(deep, clamp(Math.max(deep, 0.75 * crease), 0, 1), P.shadowForm);\n"
     "  }\n"
     "  var col = mix3(base, dark, deep), a = 0.8 * lid * across + 0.1 * deep * lid * across;"),
    ("y0 = Math.max(0, Math.floor(texY(E.oz + 1.1 * E.k)))", "y0 = Math.max(0, Math.floor(texY(E.oz + (BN && P.shadowForm > 0 ? 1.7 : 1.1) * E.k)))"),      # (the socket reaches past the old box's top: the box cut the wash on a level line)
    ("      washAt(u, dz, shadowBase, shadowDark, shadowLow);",
     "      WASH_NY = BN && P.shadowForm > 0 ? blushNormalAt(BN, xx, yy, bnV, BN.nf)[1] : null;      // (@@BLUSH_NORMAL@@)\n"
     "      washAt(u, dz, shadowBase, shadowDark, shadowLow);"),
]
for a, b in edits:
    if s.count(a) != 1:
        print('anchor not found once:', a[:70]); sys.exit(1)
for a, b in edits:
    s = s.replace(a, b)
open(p, 'w').write(s); print('applied', len(edits))
