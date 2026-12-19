#!/usr/bin/env python3
"""The lid crease and fold edges shaded the way real-time skin shaders do it, and the wet under-eye (John 2026-12-14:
"Remove the lashes for now and improve the edge shading so the folds and creases read as 3d read how shaders do it";
"What is that skin path below the eyes that looks glossy called"). docs/faces/brow-study.md, "Lid folds".

What was wrong (measured against John's photo, in iris radii r, a vertical line 0.95 r out from the pupil):
- the photo's crease is a narrow dark groove, about 0.9 mm across (FWHM) at 0.31 of the lid's brightness under it,
  with a lit roll on the lid just below it (1.1 to 1.3 times the lid) and the dark lash line about 3 mm lower;
- ours sat at the right height (-1.9 r against -1.8 r) but was a broad soft dip at 0.9 of the lid: section cuts through
  the head mesh show the crease as a soft concave corner (second derivative about 1 /mm), no fold, and the bump map is
  off (texture 0). A wash of paint cannot make it read: nothing in the lighting knew there was a groove.

How shaders do it (and what this step takes from each):
1. A height map below the mesh's resolution, turned into a normal per pixel (Mikkelsen 2010, "Bump Mapping
   Unparametrized Surfaces on the GPU": the surface gradient from the height's screen derivatives, in world units).
   The crease is a groove with a steep upper wall (the fold of skin coming over it) and a gentle lower wall (the lid
   rolling out over the tarsus), so the light from above darkens the upper wall and lifts a lit roll just below.
2. Ambient occlusion for the indirect light: a cavity sees less of the sky. The fold's occlusion cannot be baked from
   geometry we do not have, so it is laid in the map with the photo's measured width.
3. Micro-shadowing for the direct light (Chan 2018, "Material Advances in Call of Duty: WWII", SIGGRAPH course; as in
   Filament's computeMicroShadowing): the visibility V gives a cone half-angle, cos a = sqrt(1 - V), and the light is
   kept by clamp(N.L / cos a, 0, 1) squared, so a cavity's direct light falls off as the light comes in low.
4. Specular occlusion for the reflections (Lagarde and de Rousiers 2014, "Moving Frostbite to PBR", eq. for
   computeSpecOcclusion): clamp(pow(N.V + V, exp2(-16 roughness - 1)) - 1 + V, 0, 1).
5. The wet under-eye: the tear meniscus (the strip of tear film along the lower lid margin against the eye, 0.2 to
   0.4 mm high in healthy eyes: Mainstone et al. 1996, Curr Eye Res 15:653, mean 0.24 mm; Shen et al. 2009, OCT,
   about 0.3 mm) is a concave water surface, so it is near-mirror smooth (water, roughness ~0.05) and its normal sweeps
   up toward the eye, which puts a thin bright line along the lid. Below it the infraorbital skin is thin and smooth
   (Weyrich et al. 2006: the lids' region among the highest specular, lowest roughness for skin without wrinkles):
   roughness 0.48 like the mobile lid (apply-lid-finish.py), and its microrelief (plateaus between the primary lines,
   0.2 to 1 mm across: Leveque 1999, skin microrelief) breaks the highlight into small beads, as in the photo.

The map (lidDet, full face texture resolution, 0.17 mm a pixel; painted with the face and cached with it). The tear
meniscus is not in it: it is drawn in the shader on the lower margin strip's own coordinates (vMarg, 0 at the lash line,
1 at the wet line, laid on the mesh by growLashStrands), across 0.88 to 0.96, roughness LFD.wet:
  R: occlusion 1 - V;  G: height, 128 + h * LFD.hk (h in mm);  B: gloss (the roughness pulled toward LFD.wet).
The crease line is found per column on the mesh itself (lidBake: the head baked into the eye's box at full texture
resolution): going up from the wet line (orbitMarginZ), the lid plate faces forward (up normal about -0.2) and the
fold's underside faces down (about -0.8); the crease is where the up normal falls fastest, 0.8 to 5 mm over the margin
(at least LFD.cmin 0.05 a mm). Earlier passes, kept as lessons: a sign change of the up normal (there is none: the
whole lid faces down), then the 1.5 mm blurred normals (they smear the 2 to 3 mm plate into the margin and the fold,
and the strongest turn left was the fold's top, 5 mm too high).

Numbers and where they come from:
  occ.s 0.54 mm: the photo's dark band, FWHM 0.9 mm (exp(-(d/s)^2) has FWHM 1.665 s).
  occ.k 0.7, groove depth 0.45 mm, upper wall 0.35 mm, lower wall 0.9 mm: EXPERIMENTAL, set against the photo's
    ratios (crease 0.31 of the lid, lit roll about 1 to 1.5 mm below the crease).
  meniscus 0.88 to 0.96 of the margin strip (its last 0.2 to 0.3 mm on a strip about 2 mm across: the cited heights),
    roughness 0.05 (water); no normal tilt: the strip already faces up toward the eye.
  beads: cell 0.7 mm, radius 0.22 mm, 0.06 mm high, gloss 0.55: EXPERIMENTAL inside Leveque's plateau sizes.
  pxmm 5.85: the face texture's pixels per mm on this head (the skull similarity used for the brows, bone-a7).

    python3 apply-lid-folds.py face-creator.html
"""
import sys

MARK = '/* lid folds (apply-lid-folds.py) */'
f = sys.argv[1]; s = open(f).read()
if MARK in s: print('already applied'); sys.exit(0)

GLOBALS = r"""
var LFD = { on: 1, pxmm: 5.85, hk: 200, cmin: 0.05,      %(M)s
  occ: { k: 0.7, s: 0.54 }, groove: { d: 0.45, up: 0.35, lo: 0.9 },
  men: { lo: 0.8, hi: 0.9 }, wet: 0.05,      // (the meniscus: across the lower margin strip, 0 lash line to 1 wet line)
  ue: { rough: 0.48, lo: 6 }, bead: { cell: 0.7, r: 0.22, h: 0.035, g: 0.85 } };
var lidDetCanvas = document.createElement('canvas'); lidDetCanvas.width = TW; lidDetCanvas.height = TH;
var lidDetCtx = lidDetCanvas.getContext('2d'), lidDetImg = lidDetCtx.createImageData(TW, TH);
var lidDetTex = new THREE.CanvasTexture(lidDetCanvas); lidDetTex.anisotropy = 4;
function lidDetClear() { new Uint32Array(lidDetImg.data.buffer).fill(0xFF008000); }      // (R 0, G 128, B 0, A 255)
function lfHash(i, j) { var h = Math.imul(i * 374761393 + j * 668265263 | 0, 1274126177); h = Math.imul(h ^ (h >>> 13), 1103515245); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; }
/* the crease line per texture column, round one eye. The face texture is the head's planar front projection, so a
   texture row is a height on the mesh; the lids' own spec (E.S) gives the mesh's wet line (orbitMarginZ: 4.0 mm over the
   pupil on the Warden, as the mesh has it). The head is baked into the eye's box at the texture's full resolution
   (position and normal per pixel, the front-most surface, as blushNormals does at quarter resolution): the 1.5 mm
   normals blur the lid plate (2 to 3 mm tall) into the margin and the fold, so they cannot find the corner.
   Going up a column from the margin, the plate faces forward (up normal about -0.2) and the fold's underside faces
   down (about -0.8): the crease is where the up normal falls fastest, 0.8 to 5 mm over the margin. The line starts
   at the middle of the lid (at the median height there) and is followed outward (see below); then a 2 mm running mean. */
function lidSpecU(E, xm) { var S = E.S, xl = xm * E.s - S.cx; return { xl: xl, u: (xl - S.xc) / S.a }; }
function lidBake(x0, x1, y0, y1) {      // (texture box -> the head's up position and up normal per pixel; NaN where no skin)
  var g = head.geometry, PA = g.attributes.position, UA = g.attributes.uv, NA = g.attributes.normal, I = g.index ? g.index.array : null;
  var W = x1 - x0, H = y1 - y0, py = new Float32Array(W * H).fill(NaN), ny = new Float32Array(W * H).fill(NaN), zb = new Float32Array(W * H).fill(-1e9);
  if (!PA || !UA || !NA || !I) return null;
  var p = PA.array, uu = UA.array, nn = NA.array;
  for (var f = 0; f < I.length; f += 3) {
    var a = I[f], b = I[f + 1], c = I[f + 2];
    var ax = uu[a * 2] * TW, ay = (1 - uu[a * 2 + 1]) * TH, bx = uu[b * 2] * TW, by = (1 - uu[b * 2 + 1]) * TH, cx = uu[c * 2] * TW, cy = (1 - uu[c * 2 + 1]) * TH;
    var fx0 = Math.max(x0, Math.floor(Math.min(ax, bx, cx))), fx1 = Math.min(x1 - 1, Math.ceil(Math.max(ax, bx, cx)));
    var fy0 = Math.max(y0, Math.floor(Math.min(ay, by, cy))), fy1 = Math.min(y1 - 1, Math.ceil(Math.max(ay, by, cy)));
    if (fx0 > fx1 || fy0 > fy1) continue;
    if (nn[a * 3 + 2] + nn[b * 3 + 2] + nn[c * 3 + 2] < -0.6) continue;      // (facing away from the projection)
    var den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy); if (Math.abs(den) < 1e-9) continue;
    for (var yy = fy0; yy <= fy1; yy++) for (var xx = fx0; xx <= fx1; xx++) {
      var qx = xx + 0.5, qy = yy + 0.5, wa = ((by - cy) * (qx - cx) + (cx - bx) * (qy - cy)) / den, wb = ((cy - ay) * (qx - cx) + (ax - cx) * (qy - cy)) / den, wc = 1 - wa - wb;
      if (wa < -1e-4 || wb < -1e-4 || wc < -1e-4) continue;
      var k = (yy - y0) * W + xx - x0, z = wa * p[a * 3 + 2] + wb * p[b * 3 + 2] + wc * p[c * 3 + 2];
      if (z <= zb[k]) continue; zb[k] = z;
      var n0 = wa * nn[a * 3] + wb * nn[b * 3] + wc * nn[c * 3], n1 = wa * nn[a * 3 + 1] + wb * nn[b * 3 + 1] + wc * nn[c * 3 + 1], n2 = wa * nn[a * 3 + 2] + wb * nn[b * 3 + 2] + wc * nn[c * 3 + 2];
      py[k] = wa * p[a * 3 + 1] + wb * p[b * 3 + 1] + wc * p[c * 3 + 1]; ny[k] = n1 / (Math.hypot(n0, n1, n2) || 1);
    }
  }
  return { x0: x0, y0: y0, W: W, H: H, py: py, ny: ny };
}
function lidCreaseRows(E, x0, x1, y0, y1) {
  var cy = new Float32Array(x1 - x0).fill(NaN), S = E.S, st = 2;
  var none = { cy: cy, wt: new Float32Array(x1 - x0) };
  if (!LFD.on || !S) return none;
  var B = lidBake(x0, x1, y0, y1); if (!B) return none;
  function nyAt(xx, yy) { var a = 0, n = 0; for (var j = -1; j <= 1; j++) { var y2 = yy + j - y0; if (y2 < 0 || y2 >= B.H) continue; var v = B.ny[y2 * B.W + xx - x0]; if (v === v) { a += v; n++; } } return n ? a / n : NaN; }
  function scan(xx, lo, hi) {
    var q = lidSpecU(E, (xx + 0.5) / PXU - HH / 2), zM = orbitMarginZ(S, q.xl, true), best = LFD.cmin, by = NaN, bh = NaN;
    for (var yy = y1 - 1 - st; yy >= y0 + st; yy--) {
      var mm = ((TPX - (yy + 0.5)) / PXU - zM) / S.mm;
      if (mm < lo) continue; if (mm > hi) break;
      var k = (nyAt(xx, yy - st) - nyAt(xx, yy + st)) / (2 * st / LFD.pxmm);      // (d ny / d mm, going up: row yy - st is the higher)
      if (-k > best) { best = -k; by = yy; bh = mm; }
    }
    return [by, bh, q.u];
  }
  // the line is followed out from the middle of the lid, column by column, within 0.5 mm of the last row; where the
  // corner gives out (no turn of LFD.cmin), it keeps its height over the margin and fades out over 2 mm, so it ends
  // where the fold does instead of being cut
  var mid = [], cols = [];
  for (var xx = x0; xx < x1; xx++) { var r0 = scan(xx, 0.8, 5); cols.push(r0); if (Math.abs(r0[2]) < 0.6 && r0[1] === r0[1]) mid.push(r0[1]); }
  if (!mid.length) return { cy: cy, wt: new Float32Array(x1 - x0) };
  mid.sort(function (a, b) { return a - b; }); var hMed = mid[mid.length >> 1]; LFD.hMed = hMed;
  var c0 = -1, bu = 9;
  for (var i0 = 0; i0 < cols.length; i0++) { var r2 = cols[i0]; if (r2[1] === r2[1] && Math.abs(r2[1] - hMed) < 0.5 && Math.abs(r2[2] - 0.1) < bu) { bu = Math.abs(r2[2] - 0.1); c0 = i0; } }
  var wt = new Float32Array(x1 - x0); if (c0 < 0) return { cy: cy, wt: wt };
  var win = 0.5 * LFD.pxmm, fade = 2 * LFD.pxmm;
  [1, -1].forEach(function (dir) {
    var hPrev = cols[c0][1], lost = 0;
    for (var i1 = dir > 0 ? c0 : c0 - 1; i1 >= 0 && i1 < cols.length; i1 += dir) {
      var r3 = scan(x0 + i1, hPrev - win / LFD.pxmm, hPrev + win / LFD.pxmm);
      if (Math.abs(r3[2]) > 1.2) break;
      if (r3[0] === r3[0]) { cy[i1] = r3[0]; hPrev = r3[1]; lost = 0; }
      else { var q3 = lidSpecU(E, (x0 + i1 + 0.5) / PXU - HH / 2); cy[i1] = TPX - (orbitMarginZ(S, q3.xl, true) + hPrev * S.mm) * PXU - 0.5; lost++; }
      wt[i1] = 1 - sm(0, fade, lost);
      if (lost > fade) break;
    }
  });
  var sm2 = new Float32Array(cy), w = Math.round(1.0 * LFD.pxmm);      // (a 2 mm running mean along the line)
  for (var i = 0; i < cy.length; i++) { var a = 0, n = 0; for (var j = i - w; j <= i + w; j++) if (j >= 0 && j < cy.length && cy[j] === cy[j]) { a += cy[j]; n++; } sm2[i] = cy[i] === cy[i] && n ? a / n : NaN; }
  return { cy: sm2, wt: wt };
}
/* one pixel of the map, round one eye */
function lidDetAt(LD, o, xx, yy, cyv, cwt, E) {
  var S = E.S; if (!S) return 0;
  var q = lidSpecU(E, (xx + 0.5) / PXU - HH / 2), u = q.u, zm = (TPX - (yy + 0.5)) / PXU, occ = 0, h = 0, g = 0;
  if (cyv === cyv) {      // the crease (the fold tapers to nothing at the medial canthus and past the lateral one)
    var d = (yy - cyv) / LFD.pxmm, w = cwt * sm(-0.9, -0.5, u) * sm(1.2, 0.9, u);      // (d > 0 below the crease, toward the lashes)
    occ = LFD.occ.k * w * Math.exp(-(d / LFD.occ.s) * (d / LFD.occ.s));
    var sg = d < 0 ? LFD.groove.up : LFD.groove.lo;
    h -= LFD.groove.d * w * Math.exp(-(d / sg) * (d / sg));
  }
  var below = (orbitMarginZ(S, q.xl, false) - zm) / S.mm, ue = 0;      // (mm under the lower wet line)
  if (below > 0) {      // the under-eye: smooth, and broken into small beads
    ue = sm(0.3, 1.0, below) * (1 - sm(LFD.ue.lo, LFD.ue.lo + 3, below)) * sm(-1.0, -0.6, u) * sm(1.3, 0.95, u);
    if (ue > 0) {
      var X = xx / LFD.pxmm / LFD.bead.cell, Y = yy / LFD.pxmm / LFD.bead.cell, ci = Math.floor(X), cj = Math.floor(Y), bh = 0;
      for (var a2 = -1; a2 <= 1; a2++) for (var b2 = -1; b2 <= 1; b2++) {
        var i2 = ci + a2, j2 = cj + b2; if (lfHash(i2, j2) > 0.6) continue;
        var px = i2 + 0.25 + 0.5 * lfHash(j2 + 7, i2 - 3), py = j2 + 0.25 + 0.5 * lfHash(i2 + 11, j2 + 5);
        var rr = Math.hypot(X - px, Y - py) * LFD.bead.cell / LFD.bead.r;
        if (rr < 1) { var q2 = 1 - rr * rr; bh = Math.max(bh, q2 * q2); }
      }
      h += LFD.bead.h * ue * bh; g = Math.max(g, LFD.bead.g * ue * bh);
    }
  }
  LD[o] = Math.max(LD[o], Math.round(255 * clamp(occ, 0, 1)));
  LD[o + 1] = clamp(Math.round(LD[o + 1] + h * LFD.hk), 0, 255);
  LD[o + 2] = Math.max(LD[o + 2], Math.round(255 * clamp(g, 0, 1)));
  return ue;
}
/* the shader: the map's normal, occlusion, micro-shadow, specular occlusion and gloss on the skin */
var LFD_U = { lidDet: { value: lidDetTex }, lidDetOn: { value: 1 }, lidDetH: { value: 0 }, lidDetTx: { value: new THREE.Vector2(1 / TW, 1 / TH) }, lidDetWet: { value: 0.05 }, lidDetMen: { value: new THREE.Vector2(0.8, 0.9) } };
function lidFoldShader(sh) {
  LFD_U.lidDetH.value = 255 / LFD.hk * LFD.pxmm / PXU; LFD_U.lidDetWet.value = LFD.wet; LFD_U.lidDetMen.value.set(LFD.men.lo, LFD.men.hi); LFD_U.lidDetOn.value = LFD.on;
  Object.keys(LFD_U).forEach(function (k) { sh.uniforms[k] = LFD_U[k]; });
  var fs = sh.fragmentShader;
  var pre = 'uniform sampler2D lidDet;\nuniform float lidDetOn, lidDetH, lidDetWet;\nuniform vec2 lidDetTx, lidDetMen;\nfloat lfV = 1.0;\nvec4 lfD = vec4( 0.0, 0.5, 0.0, 1.0 );\n' +
    'float lfMicro( float NoL ) { if ( lfV > 0.999 ) return 1.0; float m = clamp( NoL * inversesqrt( 1.0 - lfV ), 0.0, 1.0 ); return m * m; }\n' +      // (Chan 2018)
    'vec3 lfPerturb( vec3 p, vec3 n, vec2 dB, float fd ) { vec3 sS = dFdx( p ), sT = dFdy( p ), r1 = cross( sT, n ), r2 = cross( n, sS ); float det = dot( sS, r1 ) * fd;\n' +
    '  return normalize( abs( det ) * n - sign( det ) * ( dB.x * r1 + dB.y * r2 ) ); }\n';      // (Mikkelsen 2010)
  var RA = 'roughnessFactor = mix(roughnessFactor, clamp(skRough + roughnessFactor - 0.56, 0.05, 1.0), skLay);';
  if (fs.indexOf(RA) < 0) throw new Error('lid folds: the skin roughness line changed');
  fs = fs.replace(RA, RA + '\n  if ( lidDetOn > 0.5 ) { lfD = texture2D( lidDet, vMapUv ); lfV = 1.0 - lfD.r; roughnessFactor = mix( roughnessFactor, lidDetWet, lfD.b );\n' +
    '    if ( vMarg.z > 0.5 ) roughnessFactor = mix( roughnessFactor, lidDetWet, smoothstep( lidDetMen.x, lidDetMen.y, vMarg.x ) ); }');
  var NA = 'skN0 = nonPerturbedNormal;';
  if (fs.indexOf(NA) < 0) throw new Error('lid folds: the skin normal line changed');
  fs = fs.replace(NA, NA + '\n  if ( lidDetOn > 0.5 ) {\n' +
    '    float lhx = ( texture2D( lidDet, vMapUv + vec2( lidDetTx.x, 0.0 ) ).g - texture2D( lidDet, vMapUv - vec2( lidDetTx.x, 0.0 ) ).g ) / ( 2.0 * lidDetTx.x );\n' +
    '    float lhy = ( texture2D( lidDet, vMapUv + vec2( 0.0, lidDetTx.y ) ).g - texture2D( lidDet, vMapUv - vec2( 0.0, lidDetTx.y ) ).g ) / ( 2.0 * lidDetTx.y );\n' +
    '    vec2 lgu = vec2( lhx, lhy ) * lidDetH;\n' +      // (height per uv, in world units; to the screen by the uv's own derivatives)
    '    vec2 ldB = vec2( dot( lgu, dFdx( vMapUv ) ), dot( lgu, dFdy( vMapUv ) ) );\n' +
    '    if ( dot( lgu, lgu ) > 0.0 ) normal = lfPerturb( - vViewPosition, normal, ldB, faceDirection );\n  }');
  var DL = 'RE_Direct( directLight, geometryPosition';
  if (fs.indexOf(DL) < 0) throw new Error('lid folds: RE_Direct call not found');
  fs = fs.split(DL).join('directLight.color *= lfMicro( dot( geometryNormal, directLight.direction ) );\n\t\t' + DL);
  var AO = '#include <aomap_fragment>';
  if (fs.indexOf(AO) < 0) throw new Error('lid folds: aomap chunk not found');
  fs = fs.replace(AO, AO + '\n  if ( lidDetOn > 0.5 && lfV < 0.999 ) { reflectedLight.indirectDiffuse *= lfV;\n' +
    '    float lfNV = clamp( dot( geometryNormal, geometryViewDir ), 0.0, 1.0 );\n' +
    '    reflectedLight.indirectSpecular *= clamp( pow( lfNV + lfV, exp2( -16.0 * material.roughness - 1.0 ) ) - 1.0 + lfV, 0.0, 1.0 ); }');      // (Lagarde 2014)
  sh.fragmentShader = pre + fs;
}
""" % {'M': MARK}

E = [
    ("var skinMaskTex = new THREE.CanvasTexture(skinMaskCanvas); skinMaskTex.anisotropy = 4;\n",
     "var skinMaskTex = new THREE.CanvasTexture(skinMaskCanvas); skinMaskTex.anisotropy = 4;\n" + GLOBALS.lstrip('\n')),
    # the shader step, after the lid margin's (which declares vMarg, the lower margin strip's coordinates)
    ("roughnessFactor = mix(roughnessFactor, 0.18, mWet);');\n}; })();\n",
     "roughnessFactor = mix(roughnessFactor, 0.18, mWet);');\n}; })();\n"
     "(function () { var obc = skinMat.onBeforeCompile; skinMat.onBeforeCompile = function (sh) { obc(sh); lidFoldShader(sh); }; })();      " + MARK + "\n"),
    # the paint: cleared before the eyes, the crease rows per eye, one pixel after washAt
    ("  // eyeshadow and the lid margins, round each eye\n  eyes.forEach(function (E) {\n",
     "  // eyeshadow and the lid margins, round each eye\n  lidDetClear(); var LDD = lidDetImg.data;      " + MARK + "\n  eyes.forEach(function (E) {\n"),
    ("    for (var yy = y0; yy < y1; yy++) for (var xx = x0; xx < x1; xx++) {\n      var xm = (xx + 0.5) / PXU - HH / 2, zm = (TPX - (yy + 0.5)) / PXU, u = (xm - E.ox) * E.s / (RX * E.k)",
     "    var LCY = lidCreaseRows(E, x0, x1, y0, y1);      " + MARK + "\n"
     "    for (var yy = y0; yy < y1; yy++) for (var xx = x0; xx < x1; xx++) {\n      var xm = (xx + 0.5) / PXU - HH / 2, zm = (TPX - (yy + 0.5)) / PXU, u = (xm - E.ox) * E.s / (RX * E.k)"),
    ("      washAt(u, dz, shadowBase, shadowDark, shadowLow);\n      var o = (yy * TW + xx) * 4;\n",
     "      washAt(u, dz, shadowBase, shadowDark, shadowLow);\n      var o = (yy * TW + xx) * 4;\n"
     "      var lfUe = LFD.on ? lidDetAt(LDD, o, xx, yy, LCY.cy[xx - x0], LCY.wt[xx - x0], E) : 0;      " + MARK + "\n"
     "      if (lfUe > 0 && (xx & 3) === 0 && (yy & 3) === 0) { var rue = (yy >> 2) * RW + (xx >> 2); RGH[rue] = lerp(RGH[rue], LFD.ue.rough, lfUe); }      " + MARK + "\n"),
    ("  skinMaskCtx.putImageData(skinMaskImg, 0, 0); skinMaskOver(browLayer); skinMaskOver(lashLayer);",
     "  skinMaskCtx.putImageData(skinMaskImg, 0, 0); skinMaskOver(browLayer); skinMaskOver(lashLayer); lidDetCtx.putImageData(lidDetImg, 0, 0);      " + MARK),
    # the face cache keeps the map with the face
    ("    if (Fc && !Fc.lip) Fc = null;", "    if (Fc && !Fc.lip) Fc = null;\n    if (Fc && !Fc.lid) Fc = null;      " + MARK),
    ("lipMapCanvas().x.putImageData(Fc.lip, 0, 0); }", "lipMapCanvas().x.putImageData(Fc.lip, 0, 0); lidDetCtx.putImageData(Fc.lid, 0, 0); }"),
    ("lip: lipMapCanvas().x.getImageData(0, 0, TW, TH) };", "lip: lipMapCanvas().x.getImageData(0, 0, TW, TH), lid: lidDetCtx.getImageData(0, 0, TW, TH) };"),
    ("faceTex.needsUpdate = true; roughTex.needsUpdate = true; skinMaskTex.needsUpdate = true; state.faceKey = fk;",
     "faceTex.needsUpdate = true; roughTex.needsUpdate = true; skinMaskTex.needsUpdate = true; lidDetTex.needsUpdate = true; state.faceKey = fk;"),
]
for a, b in E:
    n = s.count(a)
    if n != 1: raise SystemExit('anchor found %d times: %r' % (n, a[:90]))
    s = s.replace(a, b)
open(f, 'w').write(s); print('applied')
