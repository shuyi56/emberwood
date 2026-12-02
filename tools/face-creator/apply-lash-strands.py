"""EXPERIMENTAL. The lashes grown as hair with the creator's own grower (the hair kit's hairClump, which grows the
beard's clumps and the moustache's locks), rooted on the carved lid's lash line, instead of painted strokes on the
skin's texture. The painted strokes read as a flat comb of sticks lying on the lid in every 3/4 and below view.

Each lash: rooted on the anterior lid margin (between the lash line and the margin's rounded lip, a few imperfect
rows), leaving the lid along the ball's normal tipped toward the lid (upper: up, lower: down), curling further as it
grows, the outer lashes swept toward the temple. One strand per lash, round in section, tapering to its tip.

Grounding:
- Count: upper 90-160, lower 75-80 (StatPearls, Anatomy, Head and Neck: Eyelash; Wikipedia, Eyelash). The creator's
  own sliders (lashUp, lashLow) set the count, per eye.
- Length: upper typically 7-8 mm, rarely over 10 mm; lower 5-6 mm; "the longest lashes usually grow from the centre
  of the eyelid" (Wikipedia, Eyelash, after Thibaut et al. 2010 and Na et al. 2006). Here upper 7.5 mm and lower
  5.5 mm at the peak, times lashLen, falling to 0.6 and 0.5 of that at the ends.
- Diameter: 61 um (Caucasian) to 72 um (Asian) (Na et al. 2006, via Wikipedia): root radius 0.035 mm, times lashThick.
- Rows: "up to six layers", "multiple imperfect rows" (Wikipedia): roots scattered over the margin's front strip.
- None on the lacrimal part of the lid, medial to the punctum (the medial 14% here; EXPERIMENTAL, no number found).
- EXPERIMENTAL, no number found (curl angles are measured by phototrichogram, StatPearls, but no values were
  readable): the take-off angle (7 deg from the ball's normal toward the lid, upper; straight out along it, lower, as at 13 deg they lay on the
  lower lid) and the curl over
  the length (0.35 + 0.9 * lashCurl rad upper, 0.12 rad lower; round 1's 26 deg and 0.97 rad laid them flat on the lid), and the sweep (0.45 * lashLean at the outer end).

The painted long strokes are dropped when lashStrands is on (default 1); the painted fuzz and the liner stay.

    python3 tools/face-creator/apply-lash-strands.py [FILES...]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sys.argv[1:] or [os.path.join(HERE, f) for f in ('main.js', 'face-creator.html')]
EDITS = [
  # the sockets kept with the built mesh, so the lashes can be grown on the lid that is shown
  ("  return { geo: geo, eyes: eyes };\n", "  return { geo: geo, eyes: eyes, sock: SOCK };\n"),
  ("      M = { geo: built.geo, eyes: built.eyes, eyeGeos: built.eyes.map(buildEyeGeometry), gv: ++GEO_ID };",
   "      M = { geo: built.geo, eyes: built.eyes, eyeGeos: built.eyes.map(buildEyeGeometry), gv: ++GEO_ID, sock: built.sock };"),
  ("    head.geometry = M.geo; state.eyes = M.eyes; state.meshKey = mk; state.geoVersion = M.gv; LID_CACHE = M.lid;",
   "    head.geometry = M.geo; state.eyes = M.eyes; state.meshKey = mk; state.geoVersion = M.gv; LID_CACHE = M.lid; state.sock = M.sock;"),
  # the grower: a round section on request (a lash is round, not a ribbon of hair)
  ("        rx.push(ww); ry.push(Math.max(0.018 / 8.6, 0.16 * ww));",
   "        rx.push(ww); ry.push(opts.round ? ww : Math.max(0.018 / 8.6, 0.16 * ww));      // (opts.round: a round strand, the lashes: apply-lash-strands.py)"),
  # the painted strokes off when the lashes are grown
  ("    [[true, P.lashUp], [false, P.lashLow]].forEach(function (pair) {\n      var top = pair[0];\n      for (var n = 0; n < pair[1]; n++) {",
   "    [[true, P.lashUp], [false, P.lashLow]].forEach(function (pair) {\n      var top = pair[0];\n      for (var n = 0; n < (P.lashStrands ? 0 : pair[1]); n++) {      // (grown as strands instead: apply-lash-strands.py)"),
  ("  var lk = keyFor(['lashUp', 'lashLen', 'lashLean', 'lashCurl', 'lashFuzz', 'lashThick', 'lashLow', 'liner', 'linerTone', 'wing', 'seed'], geoVersion);",
   "  var lk = keyFor(['lashUp', 'lashLen', 'lashLean', 'lashCurl', 'lashFuzz', 'lashThick', 'lashLow', 'liner', 'linerTone', 'wing', 'seed', 'lashStrands'], geoVersion);"),
  ("Object.assign(DEFAULTS, { socket: 1 });", "Object.assign(DEFAULTS, { socket: 1, lashStrands: 1 });"),
  ("  if (window.__updateBeard) __updateBeard();      // (the facial hair, male.js)\n",
   "  if (window.__updateBeard) __updateBeard();      // (the facial hair, male.js)\n  updateLashStrands();      // (the lashes, grown: apply-lash-strands.py)\n"),
  ("function paintLashes(eyes) {\n", r"""/* ---- the lashes grown as hair (apply-lash-strands.py, EXPERIMENTAL): the hair kit's grower, one round strand a
   lash, rooted on the carved lid's lash line. Counts, lengths and the diameter from StatPearls and Wikipedia (Thibaut
   et al. 2010; Na et al. 2006); the take-off, curl and sweep are experimental. ---- */
var LASH3D = { meshes: [], key: null, mat: null };
function growLashes(SO) {
  var K = window.__HAIR_KIT, out = [];
  if (!K || !SO) return out;
  if (!LASH3D.mat) { LASH3D.mat = new THREE.MeshStandardMaterial({ color: 0x17100e, roughness: 0.42, metalness: 0, vertexColors: true }); LASH3D.mat.userData.accessory = true; }
  var S = SO.S, mmK = S.mm / HH, r = rng(P.seed * 613 + 17);
  SO.parts.forEach(function (pt) {
    var C = pt.C, I = C.info, nb = I.nb, nh = nb >> 1, P3 = C.P, side = pt.side, rL = I.nSkin - 1;
    function ring(rr, t) {
      var t0 = Math.floor(t), f = t - t0, a = ((t0 % nb) + nb) % nb, b = (a + 1) % nb, qa = (rr * nb + a) * 3, qb = (rr * nb + b) * 3;
      return [(P3[qa] + (P3[qb] - P3[qa]) * f) / HH, (P3[qa + 1] + (P3[qb + 1] - P3[qa + 1]) * f) / HH, (P3[qa + 2] + (P3[qb + 2] - P3[qa + 2]) * f) / HH];
    }
    var cK = [side * S.cx / HH, S.cy / HH, S.cz / HH];
    [[true, P.lashUp], [false, P.lashLow]].forEach(function (pair) {
      var top = pair[0], N = Math.round(pair[1]);
      for (var i = 0; i < N; i++) {
        // (along the lid: lat 1 at the outer corner, 0 at the inner; none on the lacrimal part, medial to the punctum)
        var lat = (top ? 0.03 : 0.05) + ((top ? 0.83 : 0.75) * (i + 0.5 + 0.8 * (r() - 0.5)) / N), t = top ? (1 - lat) * nh : nh + lat * nh;
        var root0 = ring(rL, t), lip = ring(I.nSkin + 1, t), row = 0.55 * r(), p0 = K.mixv(root0, lip, row);
        // (round 4: the lash leaves forward, leaning only a third of the way to the ball's own normal. On the ball's normal
        // alone the outer lashes left 50 deg sideways and lay along the lid: 4.7 mm sideways against 4.0 forward, median)
        var nR = K.norm(K.sub(p0, cK)), n = K.norm(K.add(K.scl([0, -1, 0], 0.65), K.scl(nR, 0.35))), up = K.sub(ring(rL - 1, t), root0); up = K.norm(K.sub(up, K.scl(n, K.dot(up, n))));
        var al = K.norm(K.sub(ring(rL, t + 1), ring(rL, t - 1))), latD = top ? K.scl(al, -1) : al;
        // (round 5: the fan is measured from the face's own up and outward, as it was on the photograph, not from the
        // lid line's perpendicular, which swings round at the corners and laid the inner lashes flat toward the nose)
        var fo = osm(0, 0.18, Math.min(lat, 1 - lat) + 0.02), uW = [0, 0, top ? 1 : -1], xW = [side, 0, 0];
        uW = K.norm(K.sub(uW, K.scl(n, K.dot(uW, n)))); xW = K.norm(K.sub(xW, K.scl(n, K.dot(xW, n))));
        up = uW; latD = xW;
        var mid = Math.sin(Math.PI * Math.min(1, Math.max(0, (lat - 0.03) / 0.83)));
        var Lmm = (top ? 7.5 * (0.6 + 0.4 * Math.pow(mid, 0.7)) : 5.5 * (0.5 + 0.5 * Math.pow(mid, 0.7))) * (0.85 + 0.3 * r()) * P.lashLen;
        var a0 = (top ? 0.2 : 0.0) + 0.1 * (r() - 0.5), curl = (top ? 0.35 + 0.9 * P.lashCurl : 0.12) * (0.8 + 0.4 * r());      // (round 2: the first take-off, 26 deg and 0.97 rad of curl, laid the lashes flat on the lid)
        // (round 3, measured on John's reference, iris 267 px = 11.7 mm: the lashes fan, leaning 55 deg to the nose at the
        // inner end, 16 deg out at the middle, 57 deg out at the outer end, and stand 3.2, 4.6 and 5.3 mm tall from the
        // front. They also gather at the tips in threes: each leans toward the middle one of its group)
        var gN = 3, gc = Math.floor(i / gN) * gN + (gN - 1) / 2, latC = (top ? 0.03 : 0.05) + (top ? 0.83 : 0.75) * (gc + 0.5) / N;
        var fan = P.lashLean * (-0.96 + 1.95 * lat) + 0.7 * (latC - lat) * 29 / (0.6 * Lmm) + 0.1 * (r() - 0.5), fdir = K.norm(K.add(K.scl(up, Math.cos(fan)), K.scl(latD, Math.sin(fan))));
        var NSG = 12, L = Lmm * mmK, pth = [p0], O = [], p = p0;
        for (var k = 1; k <= NSG; k++) {
          var s = (k - 0.5) / NSG, a = a0 + curl * Math.pow(s, 1.3);
          var d = K.norm(K.add(K.scl(n, Math.cos(a)), K.scl(fdir, Math.sin(a))));
          p = K.add(p, K.scl(d, L / NSG)); pth.push(p);
        }
        for (k = 0; k < pth.length; k++) { var T = K.norm(K.sub(pth[Math.min(NSG, k + 1)], pth[Math.max(0, k - 1)])); O.push(K.norm(K.cross(al, T))); }
        var r0 = 0.035 * mmK * P.lashThick * (top ? 1 : 0.8);      // (the lower lashes finer)
        K.hairClump(pth, O, function (u) { return r0 / 2.4 * (1 - 0.8 * Math.pow(u, 1.4)); }, 1, 4100 + i * 2 + (top ? 0 : 1) + (side > 0 ? 0 : 900), 0.9 + 0.2 * r(), LASH3D.mat, out, { round: true, stagger: 0, spread: 0, curl: false });
      }
    });
  });
  out.forEach(function (m) { m.castShadow = false; m.receiveShadow = false; m.userData.lash = true; });
  return out;
}
function updateLashStrands() {
  var key = [state.geoVersion, P.lashStrands, P.lashUp, P.lashLow, P.lashLen, P.lashLean, P.lashCurl, P.lashThick, P.seed].join('|');
  if (LASH3D.key === key) return;
  LASH3D.meshes.forEach(function (m) { scene.remove(m); m.geometry.dispose(); });
  LASH3D.meshes = P.lashStrands && P.socket ? growLashes(state.sock) : [];
  LASH3D.meshes.forEach(function (m) { scene.add(m); });
  LASH3D.key = key;
}
function paintLashes(eyes) {
"""),
]
for fn in FILES:
    s = open(fn).read()
    if 'apply-lash-strands.py' in s: print('already', fn); continue
    for a, b in EDITS:
        if s.count(a) != 1: sys.exit('%s: anchor found %d times: %r' % (fn, s.count(a), a[:70]))
        s = s.replace(a, b)
    open(fn, 'w').write(s); print('patched', fn)
