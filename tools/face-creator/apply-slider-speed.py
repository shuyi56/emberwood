#!/usr/bin/env python3
"""Faster shape and lid sliders, with the same head, eyes and paint bit for bit (John 2026-12-18: "work the face sliders
which cause major lag").

Measured first (profile-sliders.cjs: Chrome's CPU profiler over update(), the step a drag runs once it pauses, headless
Chromium with SwiftShader, 4 cores; then a timing copy of the page with every stage wrapped). Per shape slider move,
before: the head's rebuild 3.4 s (the eye sockets' field solve 1.1 s of it, the cavity shade 0.6 s), the eyes' repaint
2 to 3 s on any slider that moves an eye, the face paint 0.9 s, the hair's shade on the head 0.4 s, and the hair's refit
3.7 s on the six sliders that move the scalp. What was spent for nothing:

1. The lid curves. lidCurve built a string key from seven settings and looked it up on every call; paintEye calls it
   twice per texel, 5 million times a paint. The last table is now checked by value first (same table returned), and
   paintEye reads the two lid heights once per column, since they depend on the column only.
2. The white of the eye. makeSclera reads its four sliders and the lid curves, nothing about where the eyes sit, but it
   was keyed on the eyes' placement, so every slider that moved an eye painted the 2048 px white again (1.5 s). It is now
   keyed on the lid curves' own values; the eye painting, which does read the placement, takes eyeSig in its own key.
3. The eye sockets' harmonic field (2500 SOR sweeps on a 198 x 154 grid per eye). Kept for the last 8 sets of inputs,
   compared by value, so a slider that leaves the orbit's border, lid points and wet line as they were (jaw, chin,
   cheeks, mouth) reuses the solve (copies of it). The sweep runs over a list of the free cells made once, in the same
   order, so it does the same sums.
4. The cavity shade (cavityWorld) and the hair's shade on the skin (hairShade): each vertex reads only what lies within
   a radius (the neighbouring grid cells, or the hair points near it). The last call's inputs and results are kept; a
   vertex whose cells hold nothing that moved, turned or changed (the hair the same) keeps its value. A slider moves 14
   to 70 per cent of the head's 84,619 vertices, most under 25 per cent.

Each is an exact rewrite: compare-sliders.cjs hashes the head, ears, eyes and hair geometry and the face, mask and eye
textures after every slider move on the old page and on this one, and they match bit for bit on every shape and lid
slider and a sample of paint sliders. Numbers in docs/face/slider-speed.md.

    python3 apply-slider-speed.py face-creator.html     (idempotent; anchored; writes nothing if an anchor is missing)
"""
import sys

MARK = '@@SLIDER_SPEED@@'
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
if MARK in s:
    print('already applied'); sys.exit(0)

edits = [
    ("  var key = [top, P.open, P.peakPos, P.innerAngle, P.innerRun, P.archFull, P.outerAngle].join(',');\n  if (LID_CACHE[key]) return LID_CACHE[key];",
     "  var LF = LID_FAST[top ? 1 : 0];      // (@@SLIDER_SPEED@@: the last table, checked by value: paintEye asks for it 5 million times a paint)\n  if (LF.c === LID_CACHE && LF.o === P.open && LF.p === P.peakPos && LF.ia === P.innerAngle && LF.ir === P.innerRun && LF.af === P.archFull && LF.oa === P.outerAngle) return LF.t;\n  var key = [top, P.open, P.peakPos, P.innerAngle, P.innerRun, P.archFull, P.outerAngle].join(',');\n  if (LID_CACHE[key]) return lidFast(top, LID_CACHE[key]);"),
    ('  return (LID_CACHE[key] = tab);\n}',
     '  return lidFast(top, LID_CACHE[key] = tab);\n}\nvar LID_FAST = [{}, {}];\nfunction lidFast(top, t) { LID_FAST[top ? 1 : 0] = { c: LID_CACHE, o: P.open, p: P.peakPos, ia: P.innerAngle, ir: P.innerRun, af: P.archFull, oa: P.outerAngle, t: t }; return t; }'),
    ('  var glx = icx - 0.38 * IR, glz = icz + 0.42 * IR, glr = 0.13 * IR;\n  for (var y = 0; y < EH; y++) for (var x = 0; x < EW; x++) {\n    var i = y * EW + x, u = (x + 0.5) / EW * 2 - 1, dz = (1 - (y + 0.5) / EH * 2) * RZ * K, uc = clamp(u, -1, 1), Tp = lidTop(uc), Bt = lidBot(uc);',
     '  var glx = icx - 0.38 * IR, glz = icz + 0.42 * IR, glr = 0.13 * IR;\n  var TpX = new Float64Array(EW), BtX = new Float64Array(EW);      // (@@SLIDER_SPEED@@: the lids depend on the column only)\n  for (var x = 0; x < EW; x++) { var uc = clamp((x + 0.5) / EW * 2 - 1, -1, 1); TpX[x] = lidTop(uc); BtX[x] = lidBot(uc); }\n  for (var y = 0; y < EH; y++) for (var x = 0; x < EW; x++) {\n    var i = y * EW + x, u = (x + 0.5) / EW * 2 - 1, dz = (1 - (y + 0.5) / EH * 2) * RZ * K, uc = clamp(u, -1, 1), Tp = TpX[x], Bt = BtX[x];'),
    ("  var sk = keyFor(['vessels', 'tint', 'seed', 'milk'], eyeSig());",
     "  var sk = keyFor(['vessels', 'tint', 'seed', 'milk'], lidSig());      // (@@SLIDER_SPEED@@: makeSclera reads the lids, not the eyes' placement)"),
    ("  var pk = keyFor(['irisSize', 'gazeX', 'lift', 'glint', 'flush', 'redness', 'scleraGain'], cache.iris.k + cache.sclera.k + (SCLERA_MAP ? 'map' : ''));",
     "  var pk = keyFor(['irisSize', 'gazeX', 'lift', 'glint', 'flush', 'redness', 'scleraGain'], cache.iris.k + cache.sclera.k + eyeSig() + (SCLERA_MAP ? 'map' : ''));"),
    ("var EYE_SIG = { gv: -1, s: '' };",
     "var EYE_SIG = { gv: -1, s: '' };\n/* @@SLIDER_SPEED@@ */ function lidSig() { var a = lidCurve(true), b = lidCurve(false); return 'L' + Array.prototype.join.call(a, ',') + '/' + Array.prototype.join.call(b, ','); }      // (the lid curves' own values, exactly)"),
    ('function orbitHarmonicSpokes(S, up, lo, B, nh, Min) {',
     "var SPOKES_MEMO = [];      // (@@SLIDER_SPEED@@: the last few solves, each with its inputs' values; a hit returns copies)\nfunction oFlat(list) { var out = []; (function walk(v) { if (typeof v === 'number') out.push(v); else { out.push(-1e300, v.length); for (var i = 0; i < v.length; i++) walk(v[i]); } })(list); return Float64Array.from(out); }\nfunction orbitHarmonicSpokes(S, up, lo, B, nh, Min) {\n  var key = oFlat([S.e, nh, up, lo, B, Min]), hit = null;\n  for (var m = 0; m < SPOKES_MEMO.length && !hit; m++) { var K0 = SPOKES_MEMO[m].key; if (K0.length !== key.length) continue; var same = true; for (var i = 0; i < key.length; i++) if (K0[i] !== key[i]) { same = false; break; } if (same) hit = SPOKES_MEMO[m]; }\n  var cp = function (A) { return A.map(function (r) { return r.map(function (p) { return p.slice ? p.slice() : p; }); }); };\n  if (!hit) { hit = { key: key, r: orbitHarmonicSpokesSolve(S, up, lo, B, nh, Min) }; hit.r = { P: cp(hit.r.P), L: cp(hit.r.L) }; SPOKES_MEMO.unshift(hit); SPOKES_MEMO.length = Math.min(SPOKES_MEMO.length, 8); }\n  else { SPOKES_MEMO.splice(SPOKES_MEMO.indexOf(hit), 1); SPOKES_MEMO.unshift(hit); }\n  return { M: Min, P: cp(hit.r.P), L: cp(hit.r.L) };\n}\nfunction orbitHarmonicSpokesSolve(S, up, lo, B, nh, Min) {"),
    ('  var S = scales.length, sw = new Float64Array(S), sx = new Float64Array(S), sy = new Float64Array(S), sz = new Float64Array(S);\n  for (k = 0; k < n; k++) {\n    if (!area[k]) continue;\n    var px = pos[k * 3],',
     "  var S = scales.length, sw = new Float64Array(S), sx = new Float64Array(S), sy = new Float64Array(S), sz = new Float64Array(S);\n  // (@@SLIDER_SPEED@@: a vertex's value reads only the vertices in its own and the 26 cells round it. When the last call\n  // had the same mesh layout, a cell is dirty if a vertex that moved, turned or changed area sat in it then or sits in it\n  // now; a vertex whose 27 cells are all clean keeps its last value, which the same sums in the same order would give)\n  var Mc = CAV_MEMO, inc = !!(Mc && Mc.n === n && Mc.R === R && Mc.sc === JSON.stringify(scales) && Mc.idx.length === idx.length), dirty = null, near = null;\n  if (inc) for (q = 0; q < idx.length; q++) if (Mc.idx[q] !== idx[q]) { inc = false; break; }\n  if (inc) {\n    dirty = new Set(); near = new Map(); var mp = Mc.pos, mn = Mc.nrm, ma = Mc.area, f3;\n    for (k = 0; k < n; k++) {\n      f3 = k * 3;\n      if (pos[f3] !== mp[f3] || pos[f3 + 1] !== mp[f3 + 1] || pos[f3 + 2] !== mp[f3 + 2] || nrm[f3] !== mn[f3] || nrm[f3 + 1] !== mn[f3 + 1] || nrm[f3 + 2] !== mn[f3 + 2] || area[k] !== ma[k]) {\n        dirty.add(key(Math.floor(pos[f3] / R), Math.floor(pos[f3 + 1] / R), Math.floor(pos[f3 + 2] / R)));\n        dirty.add(key(Math.floor(mp[f3] / R), Math.floor(mp[f3 + 1] / R), Math.floor(mp[f3 + 2] / R)));\n      }\n    }\n  }\n  for (k = 0; k < n; k++) {\n    if (!area[k]) continue;\n    if (inc) {\n      var kx = Math.floor(pos[k * 3] / R), ky = Math.floor(pos[k * 3 + 1] / R), kz = Math.floor(pos[k * 3 + 2] / R), ck = key(kx, ky, kz), nd = near.get(ck);\n      if (nd === undefined) { nd = false; for (var ax_ = -1; ax_ <= 1 && !nd; ax_++) for (var ay_ = -1; ay_ <= 1 && !nd; ay_++) for (var az_ = -1; az_ <= 1 && !nd; az_++) if (dirty.has(key(kx + ax_, ky + ay_, kz + az_))) nd = true; near.set(ck, nd); }\n      if (!nd) { out[k] = Mc.out[k]; continue; }\n    }\n    var px = pos[k * 3],"),
    ('    out[k] = clamp(occ, 0, 1);\n  }\n  return out;\n}',
     '    out[k] = clamp(occ, 0, 1);\n  }\n  CAV_MEMO = { n: n, R: R, sc: JSON.stringify(scales), idx: idx.slice(), pos: pos.slice(), nrm: nrm.slice(), area: area, out: out.slice() };\n  return out;\n}\nvar CAV_MEMO = null;'),
    ('    var pos = g.attributes.position.array, nr = g.attributes.normal.array, n = pos.length / 3, R2 = HAIR_AO_R * HAIR_AO_R;\n    for (var v = 0; v < n; v++) {\n      var vx = pos[v * 3],',
     '    var pos = g.attributes.position.array, nr = g.attributes.normal.array, n = pos.length / 3, R2 = HAIR_AO_R * HAIR_AO_R;\n    // (@@SLIDER_SPEED@@: with the same hair points as the last call, a vertex whose place, normal and base colour are as\n    // they were gets the colour it got then: the shade reads nothing else)\n    var Mh = HSHADE_MEMO, same = !!(Mh && Mh.n === n && Mh.CS === CS && Mh.R2 === R2 && Mh.max === HAIR_AO_MAX && Mh.step === step && Mh.hp.length === hp.length), bc = g.userData.baseCol;\n    if (same) for (q = 0; q < hp.length; q++) if (Mh.hp[q] !== hp[q]) { same = false; break; }\n    for (var v = 0; v < n; v++) {\n      if (same) { var v3 = v * 3; if (pos[v3] === Mh.pos[v3] && pos[v3 + 1] === Mh.pos[v3 + 1] && pos[v3 + 2] === Mh.pos[v3 + 2] && nr[v3] === Mh.nr[v3] && nr[v3 + 1] === Mh.nr[v3 + 1] && nr[v3 + 2] === Mh.nr[v3 + 2] && bc[v3] === Mh.bc[v3] && bc[v3 + 1] === Mh.bc[v3 + 1] && bc[v3 + 2] === Mh.bc[v3 + 2]) { c[v3] = Mh.out[v3]; c[v3 + 1] = Mh.out[v3 + 1]; c[v3 + 2] = Mh.out[v3 + 2]; continue; } }\n      var vx = pos[v * 3],'),
    ('      c[v * 3] *= 1 - 0.78 * occ; c[v * 3 + 1] *= 1 - occ; c[v * 3 + 2] *= 1 - 0.96 * occ;\n    }\n  }',
     '      c[v * 3] *= 1 - 0.78 * occ; c[v * 3 + 1] *= 1 - occ; c[v * 3 + 2] *= 1 - 0.96 * occ;\n    }\n    HSHADE_MEMO = { n: n, CS: CS, R2: R2, max: HAIR_AO_MAX, step: step, hp: hp, pos: pos.slice(), nr: nr.slice(), bc: bc.slice(), out: c.slice() };\n  }'),
    ('function hairShade() {',
     'var HSHADE_MEMO = null;\nfunction hairShade() {'),
    ('  for (var it = 0; it < 2500; it++) {      // (SOR, omega 1.9)\n    for (j = 1; j < nz - 1; j++) for (i = 1; i < nx - 1; i++) { k = j * nx + i; if (fix[k]) continue; phi[k] += 1.9 * (0.25 * (phi[k - 1] + phi[k + 1] + phi[k - nx] + phi[k + nx]) - phi[k]); }\n  }',
     "  var free = new Int32Array(N), nf = 0;      // (@@SLIDER_SPEED@@: the free cells listed once, in the sweep's own order, so each sweep does the same sums without testing every cell)\n  for (j = 1; j < nz - 1; j++) for (i = 1; i < nx - 1; i++) { k = j * nx + i; if (!fix[k]) free[nf++] = k; }\n  for (var it = 0; it < 2500; it++) {      // (SOR, omega 1.9)\n    for (var fi = 0; fi < nf; fi++) { k = free[fi]; phi[k] += 1.9 * (0.25 * (phi[k - 1] + phi[k + 1] + phi[k - nx] + phi[k + nx]) - phi[k]); }\n  }"),
]

for a, b in edits:
    n = s.count(a)
    if n != 1:
        print('anchor found %d times, nothing written:' % n, a[:100]); sys.exit(1)
for a, b in edits:
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8').write(s)
print('applied', len(edits), 'edits')
