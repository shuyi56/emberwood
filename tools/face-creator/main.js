/* ======================================================================================================
   Face creator. Units follow ranger.py: the head is built in head heights (chin z 0, crown z 1, face toward -y)
   and scaled by HEAD_H; the eyes, lids and makeup are in model units round each eye (u -1 inner .. 1 outer
   corner, dz up from the line between the corners). Three.js shows model (x, y, z) as (x, z, -y).
   ====================================================================================================== */
/* ---- the startup cache: the slow, fixed things (the hair's tip and strand textures, the skin's bump tile, the
   hair's drape, the face painting and the hair's shade on the skin) are kept in the browser's IndexedDB between
   visits, under a hash of this script, so a second load reuses them instead of building them again. Any change to the
   code changes the hash and throws the old entries away. If the store is missing or slow, everything is built as before. ---- */
var PC = await (async function () {
  var mem = new Map(), db = null, ver = '', kinds = {}, LIM = { face: 3, shade: 6, drape: 6 };
  try {
    var src = (document.querySelector('script[type="module"]') || {}).textContent || '', hsh = 2166136261;
    for (var i = 0; i < src.length; i++) { hsh ^= src.charCodeAt(i); hsh = Math.imul(hsh, 16777619); }
    ver = (hsh >>> 0).toString(36) + '.' + src.length;
    db = await new Promise(function (res) {
      var t = setTimeout(function () { res(null); }, 800), rq = indexedDB.open('face-creator-cache', 1);
      rq.onupgradeneeded = function () { rq.result.createObjectStore('c'); };
      rq.onsuccess = function () { clearTimeout(t); res(rq.result); };
      rq.onerror = rq.onblocked = function () { clearTimeout(t); res(null); };
    });
    if (db) await new Promise(function (res) {
      var t = setTimeout(res, 4000), tx = db.transaction('c', 'readwrite'), cur = tx.objectStore('c').openCursor();
      cur.onsuccess = function () {
        var c = cur.result; if (!c) return;
        if (String(c.key).indexOf(ver + '|') === 0) { var k = c.key.slice(ver.length + 1), kd = k.split('|')[0]; mem.set(k, c.value); (kinds[kd] = kinds[kd] || []).push(k); }
        else c.delete();      // (an older version's)
        c.continue();
      };
      tx.oncomplete = tx.onerror = tx.onabort = function () { clearTimeout(t); res(); };
    });
  } catch (e) { db = null; }
  return {
    get: function (k) { return mem.get(k); },
    // (stored as it is now: IndexedDB copies the value at once, so changing it afterwards does not reach the store)
    put: function (k, v) {
      if (!db) return;
      try {
        var tx = db.transaction('c', 'readwrite'), st = tx.objectStore('c'), kd = k.split('|')[0], L = kinds[kd] = kinds[kd] || [];
        if (L.indexOf(k) < 0) L.push(k);
        while (LIM[kd] && L.length > LIM[kd]) { var old = L.shift(); mem.delete(old); st.delete(ver + '|' + old); }
        st.put(v, ver + '|' + k);
      } catch (e) { }
    },
    clear: function () { mem.clear(); kinds = {}; if (db) try { db.transaction('c', 'readwrite').objectStore('c').clear(); } catch (e) { } }
  };
})();
window.__cache = PC;
var HH = 8.6, NECK = -0.13, EYE_LIFT = -0.05, MOUTH_Z = 0.232;
var DEFAULTS = {
  // face shape (multipliers on face_relief's forms; 1 is the ranger)
  jawWidth: 0, jawDef: 1, jawSharp: 1, jawAngle: 0, jawUnder: 0, chinProj: 1, chinWidth: 1, chinHeight: 1, chinTaper: 0,
  jawShade0: 0.25, jawShadeRange: 1, jawShadeAmt: 1.1,      // (the cool shade under the jaw: from what downward tilt, over how much, how strong)
  cheekWidth: 0, cheekbones: 1, cbHeight: 0, apples: 1, cheekFull: 1,
  noseProj: 1, noseWidth: 1, noseLen: 0, tipBall: 1, nostrils: 1,
  browRidge: 1, sockets: 1, eyeSpacing: 0.14,
  mouthWidth: 1, lipUpper: 1, lipLower: 1, smile: 1,
  // eyes (the eye generator's names and the ranger's values)
  ramp: 'green', custom: '#48703a', irisSize: 0.31, pupil: 0.33, fibre: 0.30, crypts: 38, collarette: 0.14, limbal: 0.5, warm: 0.45, glint: 0.15,
  vessels: 1400, redness: 0.8, flush: 0.18, tint: 0, milk: 1,
  open: 0.72, tilt: 0.092, peakPos: -0.18, innerAngle: 50, innerRun: 0.05, archFull: 1.25, outerAngle: 44, gazeX: 0, lift: 0.11, seed: 7,
  // brows
  browColor: '#744224', browThick: 1, browArch: 1, browHeight: 0, browLen: 1, browDensity: 1,
  // lips
  lipTone: '#b26860', lipLine: 1, lipstick: '#9c2f3a', lipstickAmt: 0, lipGloss: 0, lipLines: 1, lipMoist: 1, lipLayers: 1,
  // skin
  skinTone: '#cf9f84', flushTone: '#cc8070', flushAmt: 1, noseFlush: 1, coolUnder: 1, freckles: 1, blotch: 1, texture: 1, oil: 1, sss: 1,
  hair: true, hairTone: '#7e4c34', hairStyle: 'ranger', hairEnds: 1,
  // makeup
  shadow: '#6e4652', shadowStrength: 1.15, shadowInner: 1, smoke: 1, lower: 1, liner: 0.75, wing: 0.15, linerTone: '#3a2228',      // (the Ranger's eyes: apply-eye-makeup.py)
  lashUp: 110, lashLen: 1, lashLean: 1, lashCurl: 0.18, lashFuzz: 260, lashThick: 1, lashLow: 55,
  blushTone: '#d77a7c', blush: 0, contour: 0, highlight: 0
};
/* male faces and facial hair (male.js below): sex, 0 the base head (female) to 1 a male head, modelled in the sculpt
   itself (the male skull's sections, maleRelief, the jaw, the throat, the brows; see "Male head" in the hair guide),
   so every slider then varies a male face as it varies hers; and the facial hair's own settings */
Object.assign(DEFAULTS, { skinLayers: 1, veins: 1, sunspots: 1, moles: 1 });      // (the layered skin: skin_layers.py, below)
Object.assign(DEFAULTS, { sex: 0,
  beard: 'none', beardTone: '#5a3c2a', beardLen: 1, beardDensity: 1, beardGrey: 0, cheekLine: 0, neckLine: 0 });
Object.assign(DEFAULTS, { mouthLoops: 1 });      // (the mouth's grid re-laid as loops round the parting line: carveMouth, below; 0: the plain grid)
Object.assign(DEFAULTS, { noseMesh: 1 });      // (the nose built as a solid and the grid laid on it: buildNose, below; 0: the old nose pushed out of the face)
Object.assign(DEFAULTS, { socket: 1 });      // (the carved eye sockets and round eyeballs: orbitCarve, below; 0: the old sculpted lids and almond ball)
var P = JSON.parse(JSON.stringify(DEFAULTS));
var MESH_KEYS = ['jawWidth', 'jawDef', 'jawSharp', 'jawAngle', 'jawUnder', 'jawShade0', 'jawShadeRange', 'jawShadeAmt', 'chinProj', 'chinWidth', 'chinHeight', 'chinTaper', 'cheekWidth', 'cheekbones', 'cbHeight', 'apples', 'cheekFull',
  'noseProj', 'noseWidth', 'noseLen', 'tipBall', 'nostrils', 'browRidge', 'sockets', 'eyeSpacing', 'mouthWidth', 'lipUpper', 'lipLower', 'smile',
  'open', 'tilt', 'peakPos', 'innerAngle', 'innerRun', 'archFull', 'outerAngle'];
MESH_KEYS.push('sex');
MESH_KEYS.push('socket', 'lift', 'mouthLoops');
MESH_KEYS.push('noseMesh');      // (the corner line's drop below the pupil shapes the carved opening)
function gauss(x, z, x0, z0, sx, sz, amp) { var a = (x - x0) / sx, b = (z - z0) / sz; return amp * Math.exp(-a * a - b * b); }
function hexRgb(h) { return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]; }
function rgbHex(c) { return '#' + c.map(function (v) { return ('0' + Math.round(clamp(v, 0, 255)).toString(16)).slice(-2); }).join(''); }
function hex(h) { return hexRgb(h); }
function mix3(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
function scale3(c, r) { return [c[0] * r[0], c[1] * r[1], c[2] * r[2]]; }
function ratio(from, to) { return [to[0] / from[0], to[1] / from[1], to[2] / from[2]]; }
/* how fair the skin is, 0 at the ranger's tone and darker, 1 at the Fair swatch. Skin colour comes mostly from two
   pigments: melanin (brown, in the top layer) and the blood's haemoglobin (red, below it). Less melanin lets more of
   the blood's red through, so on fair skin the flush, the mottling and the shade in pores and folds turn pink and red
   instead of brown or grey (Donner and Jensen 2006, Aliaga et al. 2022). */
function skinFair(base) { return sm(165, 215, 0.3 * base[0] + 0.59 * base[1] + 0.11 * base[2]); }

/* ---- smooth_curve: monotone cubic (Fritsch-Carlson) through (z, value) knots, as in ranger.py ---- */
function smoothCurve(knots) {
  var zs = knots.map(function (k) { return k[0]; }), vs = knots.map(function (k) { return k[1]; }), n = zs.length, d = [], m = [], i;
  for (i = 0; i < n - 1; i++) d.push((vs[i + 1] - vs[i]) / (zs[i + 1] - zs[i]));
  m.push(d[0]); for (i = 1; i < n - 1; i++) m.push(d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2); m.push(d[n - 2]);
  for (i = 0; i < n - 1; i++) {
    if (d[i] === 0) { m[i] = m[i + 1] = 0; continue; }
    var a = m[i] / d[i], b = m[i + 1] / d[i];
    if (a * a + b * b > 9) { var t = 3 / Math.sqrt(a * a + b * b); m[i] = t * a * d[i]; m[i + 1] = t * b * d[i]; }
  }
  return function (z) {
    if (z <= zs[0]) return vs[0];
    if (z >= zs[n - 1]) return vs[n - 1];
    var i = 0; while (i < n - 2 && zs[i + 1] <= z) i++;
    var h = zs[i + 1] - zs[i], t = (z - zs[i]) / h, t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * vs[i] + (t3 - 2 * t2 + t) * h * m[i] + (-2 * t3 + 3 * t2) * vs[i + 1] + (t3 - t2) * h * m[i + 1];
  };
}
var HEAD_W = smoothCurve([[NECK, 0.2], [-0.07, 0.172], [-0.02, 0.15], [0.03, 0.122], [0.07, 0.156], [0.12, 0.197],
  [0.18, 0.236], [0.25, 0.268], [0.32, 0.296], [0.41, 0.323], [0.52, 0.342], [0.62, 0.353], [0.7, 0.36]]);
var HEAD_F = smoothCurve([[NECK, 0.165], [-0.07, 0.14], [-0.035, 0.12], [-0.012, 0.15], [0.005, 0.2], [0.025, 0.268],
  [0.05, 0.315], [0.08, 0.352], [0.12, 0.376], [0.18, 0.4], [0.25, 0.41], [0.33, 0.415], [0.42, 0.42], [0.52, 0.42], [0.62, 0.42]]);
var HEAD_B = smoothCurve([[NECK, 0.24], [-0.07, 0.245], [0.05, 0.27], [0.2, 0.31], [0.3, 0.35], [0.38, 0.385], [0.46, 0.415], [0.54, 0.435], [0.64, 0.445]]);
var HEAD_MID = smoothCurve([[NECK, 0.045], [0.3, 0.04], [1.0, 0.04]]);
var HEAD_NF = smoothCurve([[NECK, 2.0], [-0.02, 2.0], [0.06, 2.1], [0.14, 2.02], [0.3, 1.98], [0.45, 2.12], [0.6, 2.25], [0.8, 2.2]]);
var HEAD_NB = smoothCurve([[NECK, 2.0], [0.3, 2.1], [0.6, 2.3], [0.85, 2.1]]);
var FACE_WARP = smoothCurve([[0.0, 0.0], [0.09, 0.1], [0.232, 0.258], [0.335, 0.36], [0.45, 0.455], [0.6, 0.6], [1.0, 1.0]]);

/* the half-width, with the face-shape sliders for the jaw and the cheekbones */
function headW(z) {
  var jw = sm(-0.05, 0.08, z) * sm(0.42, 0.2, z), cw = Math.exp(-Math.pow((z - 0.42) / 0.12, 2));
  // (chinTaper: how the jaw runs in to the chin, + a V to a pointed chin (heart), - held wide to a square chin; it works
  // only below the mouth, where the jaw narrows, so the cheeks keep their width)
  var ct = Math.exp(-Math.pow((z - 0.1) / 0.075, 2)) * sm(-0.06, 0.03, z);
  return HEAD_W(z) * (1 + P.jawWidth * jw + P.cheekWidth * cw - 0.2 * P.chinTaper * ct);
}
var WF = { f: headW };
function dome(f, z, z0) { if (z <= z0) return f(z); var t = Math.min(1, (z - z0) / (1 - z0)); return f(z0) * Math.sqrt(Math.max(0, 1 - t * t)); }
var SEC = [0, 0];
function section(z, c, s) {
  var w = dome(headW, z, 0.7), yw = HEAD_MID(z), front = dome(HEAD_F, z, 0.62) + yw, back = dome(HEAD_B, z, 0.66) - yw;
  if (P.sex) {      // the male skull's sections: maleW wider (the jaw and chin most, the neck most of all), the forehead sloping back, the chin forward
    var sx = P.sex; w *= 1 + sx * maleW(z); front += sx * maleF(z); back *= 1 + 0.03 * sx;
  }
  var n = c >= 0 ? HEAD_NF(z) + (P.sex || 0) * 0.0 * Math.exp(-Math.pow((z - 0.13) / 0.1, 2)) : HEAD_NB(z), e = 2 / n;      // (his jaw squarer in section)
  var sps = s === 0 ? 0 : (s > 0 ? 1 : -1) * Math.pow(Math.abs(s), e);
  SEC[0] = w * sps;
  SEC[1] = c >= 0 ? yw - front * Math.pow(c, e) : yw + back * Math.pow(-c, e);
}
/* The male skull against hers (forensic and sculpting references, as averages): broader overall, the mandible broader still
   across the angles (bigonial width) and at the chin, and the neck much thicker; the forehead sloping back above the brow
   ridge; the chin carried forward. Fractions of her half-width, and an offset of the face's front in head heights. */
function maleW(z) {
  return 0.03 + 0.02 * Math.exp(-Math.pow((z - 0.16) / 0.06, 2)) + 0.06 * Math.exp(-Math.pow((z - 0.05) / 0.04, 2)) - 0.01 * Math.exp(-Math.pow((z - 0.3) / 0.07, 2)) + 0.22 * sm(0.0, -0.09, z);
}
function maleF(z) { return -0.014 * sm(0.68, 0.9, z) * sm(1.0, 0.92, z) + 0.008 * Math.exp(-Math.pow((z - 0.06) / 0.05, 2)) + 0.012 * sm(0.0, -0.08, z); }
function headSection(z, c, s) {
  if (z < NECK + 0.02) {
    var k = Math.sqrt(Math.max(0, 1 - Math.pow((NECK + 0.02 - z) / 0.02, 2)));
    section(Math.max(NECK, z), c, s);
    var yw = HEAD_MID(z); SEC[0] *= k; SEC[1] = yw + (SEC[1] - yw) * k; return;
  }
  section(z, c, s);
}

/* ---- face_relief and mouth_relief, with the sliders as multipliers on their forms ---- */
function faceRelief(x, z) {
  z = FACE_WARP(z);
  var d = 0, es = P.eyeSpacing / 0.14, nw = P.noseWidth, nl = P.noseLen, cb = P.cbHeight;
  for (var s = -1; s <= 1; s += 2) {
    // (the brow ridge falls away toward the middle and eases down into the sockets: a ridge that ran on across the
    // bridge as a shelf threw a band of shade between the eyes)
    d += gauss(x, z, s * 0.15 * es, 0.62, x * s < 0.15 * es ? 0.075 : 0.12, 0.052, 0.03 * P.browRidge);
    /* brow arc (apply-brow-arc.py): ridge */ d += browRidgeArc(x * s, z, es);      // (the ridge curves with the brow: apply-brow-arc.py)
    /* brow arc (apply-brow-arc.py): groove */ if (x * s > 0) { var gy = (0.525 - z) * 219 / 63, gx = (8.5 - 15.8 * gy + 42.4 * gy * gy + 1.6) / 219; d -= 1 / 219 * Math.exp(-Math.pow((x * s - gx) / (1.6 / 219), 2)) * sm(-0.05, 0.05, gy) * sm(0.58, 0.48, gy); }      // (the nasofacial groove along the photo's line: apply-brow-arc.py)
    /* brow arc (apply-brow-arc.py): paranasal */ if (x * s > 0) d -= -1.5 / 219 * sm(24 / 219, 11 / 219, x * s) * sm(4 / 219, 8 / 219, x * s) * sm(0.37, 0.40, z) * sm(0.47, 0.44, z);      // (the cheek beside the nose, toward it (+) or brought forward (-): apply-brow-arc.py)
    d += gauss(x, z, s * 0.14 * es, 0.525, 0.08, 0.05, -0.06 * P.sockets);
    d += gauss(x, z, s * 0.23, 0.415 + cb, 0.09, 0.06, 0.028 * P.cheekbones);
    d += gauss(x, z, s * 0.145, 0.375 + 0.5 * cb, 0.07, 0.06, 0.04 * P.apples);
    d += gauss(x, z, s * 0.19, 0.28, 0.11, 0.11, 0.032 * P.cheekFull);
    d += gauss(x, z, s * 0.18, 0.2, 0.09, 0.09, 0.016 * P.cheekFull);
    if (!P.noseMesh) {      // (the old nose's wings and nostrils: with the solid nose, buildNose, they are its own)
    d += gauss(x, z, s * 0.05 * nw, 0.37 + nl, 0.021 * nw, 0.02, 0.018 * P.nostrils);
    d += gauss(x, z, s * 0.037 * nw, 0.378 + nl, 0.008, 0.02, -0.004 * P.nostrils);
    // the nostrils: two openings in the nose's underside, between the columella in the middle and the wings, cut up
    // into the nose so they hold real shade; the wing's rim stands a little proud round each one
    d += gauss(x, z, s * 0.02 * nw, 0.35 + nl, 0.0115 * nw, 0.0075, -0.014 * P.nostrils);
    d += gauss(x, z, s * 0.043 * nw, 0.351 + nl, 0.009, 0.007, 0.003 * P.nostrils);
    }
    d += gauss(x, z, s * 0.235 * es, 0.53, 0.035, 0.085, 0.016);

  }
  var zt = 0.36 + nl, h;
  if (P.noseMesh) h = 0;
  else if (z > zt) {
    var t = Math.min(1, Math.max(0, (0.6 - z) / (0.6 - zt)));
    h = (0.012 + 0.04 * Math.pow(t, 1.6)) * Math.exp(-Math.pow(Math.max(0, z - 0.58), 2) / 0.0008);
  } else h = 0.05 * Math.exp(-Math.pow((zt - z) / 0.022, 2));
  h *= P.noseProj * (1 + 0.3 * (P.sex || 0));      // (his nose higher and longer in profile)
  var w = (1 + 0.12 * (P.sex || 0)) * (0.026 + 0.01 * Math.min(1, Math.max(0, (0.56 - z) / 0.18)) + 0.012 * Math.max(0, 1 - Math.abs(z - (0.37 + nl)) / 0.06)) * nw;
  d += h * Math.exp(-Math.pow(x / (1.15 * w), 2));
  d += gauss(x, z, 0, 0.635, 0.07, 0.03, 0.012);
  d += gauss(x, z, 0, 0.27, 0.16, 0.1, 0.018);
  d += mouthRelief(x / P.mouthWidth, z);
  d += gauss(x, z, 0, 0.088 * (0.6 + 0.4 * P.chinHeight), 0.046 * P.chinWidth, 0.044 * P.chinHeight, 0.028 * P.chinProj);
  for (s = -1; s <= 1; s += 2) d += gauss(x, z, s * 0.09 * P.chinWidth, 0.11, 0.045, 0.06, -0.003);
  if (P.sex) d += P.sex * maleRelief(x, z);
  return d;
}
/* The male face's own forms, in faceRelief's (warped) heights, added at full strength for sex 1:
   - the supraorbital torus: one bar of bone across above both eyes, strongest over the inner half of each orbit and
     at the glabella between them, fading out at the temples (hers is two soft swells that fall away at the middle);
   - under it the orbit's roof set deeper, so the eyes sit in shade under the bar;
   - lean cheeks: less fat over the apples and the cheeks, a hollow under the cheekbone, the zygomatic arch standing
     out toward the ear;
   - a larger nose: a slight hump where bone meets cartilage, a fuller tip and broader wings;
   - the chin square: the two mental tubercles either side of a flat front, the fold under the lower lip deeper;
   - the philtrum's columns more marked. */
function maleRelief(x, z) {
  var d = 0, ax = Math.abs(x), nw = P.noseWidth, nl = P.noseLen, cb = P.cbHeight;
  d += 0.03 * Math.exp(-Math.pow((z - (0.63 - 0.03 * Math.pow(ax / 0.25, 2))) / 0.03, 2)) * Math.exp(-Math.pow(ax / 0.26, 4));
  d += gauss(x, z, 0, 0.615, 0.05, 0.035, 0.012);
  for (var s = -1; s <= 1; s += 2) {
    d += gauss(x, z, s * 0.145, 0.57, 0.075, 0.026, -0.018);
    d -= 0.85 * (gauss(x, z, s * 0.145, 0.375 + 0.5 * cb, 0.07, 0.06, 0.04 * P.apples) + gauss(x, z, s * 0.19, 0.28, 0.11, 0.11, 0.032 * P.cheekFull) + gauss(x, z, s * 0.18, 0.2, 0.09, 0.09, 0.016 * P.cheekFull));
    d += gauss(x, z, s * 0.215, 0.3, 0.07, 0.06, -0.008);      // (a soft hollow: deeper made the bone above it stand out as a lump)
    d += gauss(x, z, s * 0.3, 0.435, 0.06, 0.03, 0.0);
    if (!P.noseMesh) d += gauss(x, z, s * 0.058 * nw, 0.37 + nl, 0.024 * nw, 0.022, 0.009);
    d += gauss(x, z, s * 0.055, 0.075, 0.032, 0.04, 0.02);
    d += gauss(x, z, s * 0.012, 0.31, 0.006, 0.016, 0.0012);
  }
  if (!P.noseMesh) { d += gauss(x, z, 0, 0.47, 0.02 * nw, 0.03, 0.011 * P.noseProj); d += gauss(x, z, 0, 0.385 + nl, 0.032 * nw, 0.026, 0.01); }
  d += gauss(x, z, 0, 0.1, 0.06, 0.05, 0.005);
  d += gauss(x, z, 0, 0.168, 0.06, 0.015, -0.005);
  return d;
}
function lipHeights() { var k = 1 - 0.2 * (P.sex || 0); return [(0.6 + 0.4 * P.lipUpper) * k, (0.6 + 0.4 * P.lipLower) * k]; }      // (his lips' red is narrower)
function mouthRelief(x, z) {
  var ax = Math.abs(x), d = 0, hl = lipHeights();
  var zl = 0.258 + 0.007 * P.smile * Math.pow(ax / 0.082, 2);
  var pinch = Math.sqrt(Math.max(0, 1 - Math.pow(ax / 0.081, 2)));
  var bow = 0.006 * Math.exp(-Math.pow((ax - 0.019) / 0.011, 2));
  var top = 0.258 + (0.038 + bow - 0.012 * Math.pow(ax / 0.082, 2)) * hl[0];
  top = zl + (top - zl) * Math.pow(pinch, 0.8);
  var t = (z - zl) / Math.max(0.004, top - zl);
  var fall = 0.0095 * Math.max(0.4, pinch);
  if (z < top + fall) {
    var prof = t <= 0 ? 0.42 * Math.exp(-Math.pow((zl - z) / 0.003, 2)) : t <= 1 ? Math.pow(Math.sin((0.11 + 0.85 * t) * Math.PI), 0.8)
      : Math.pow(Math.sin(0.96 * Math.PI), 0.8) * (0.5 + 0.5 * Math.cos(Math.PI * (z - top) / fall));
    d += 0.016 * P.lipUpper * Math.pow(pinch, 1.6) * prof;
  }
  d += gauss(x, z, 0, 0.266, 0.02, 0.01, 0.005 * P.lipUpper);
  var low = 0.034 * hl[1] * Math.pow(pinch, 1.4);
  var zc = zl - 0.56 * low, sg = Math.max(0.004, 0.47 * low);
  d += 0.017 * P.lipLower * Math.pow(pinch, 2) * Math.exp(-Math.pow((z - zc) / (z > zc ? sg * 1.25 : sg), 2));
  d -= 0.0065 * Math.pow(pinch, 0.5) * Math.exp(-Math.pow((z - zl) / 0.0035, 2)) * Math.exp(-Math.pow(x / 0.079, 6));
  for (var sx = -1; sx <= 1; sx += 2) {
    d += gauss(x, z, sx * 0.079, 0.262, 0.012, 0.011, -0.002);
    d += gauss(x, z, sx * 0.022, 0.306, 0.013, 0.016, 0.0012);
    for (var k = 0; k < 6; k++) {
      var u = k / 5, px = sx * (0.07 + 0.032 * u), pz = 0.355 - 0.1 * u;
      d += gauss(x, z, px, pz, 0.014, 0.02, -0.0015 * (1 - 0.5 * u));
      d += gauss(x, z, px + sx * 0.022, pz, 0.018, 0.022, 0.002 * (1 - 0.5 * u));
    }
  }
  d += gauss(x, z, 0, 0.308, 0.012, 0.018, -0.0008);
  // the philtrum: two soft columns from the nostril sill down to the peaks of the Cupid's bow, spreading as they
  // fall, with a shallow groove between them
  var pt = clamp((0.338 - z) / 0.036, 0, 1), penv = sm(0.348, 0.332, z) * sm(top - 0.002, top + 0.007, z);
  d += penv * (0.0026 * Math.exp(-Math.pow((ax - (0.009 + 0.011 * pt)) / 0.0055, 2)) - 0.0012 * Math.exp(-Math.pow(x / 0.0075, 2)));
  if (!P.noseMesh) d += gauss(x, z, 0, 0.385 + P.noseLen, 0.028 * P.noseWidth, 0.024, 0.006 * P.tipBall);      // (the old nose's tip; the solid nose has its own)
  d += gauss(x, z, 0, 0.19, 0.05, 0.014, -0.008);
  return d;
}
var JAWK = [0.3, 0.5];      // (sex: how much more his jaw's side stands out, and his angle; more and the lower cheek bulges past the cheekbone)
function jawRelief(y, z) {
  var zl = 0.17 * Math.pow(Math.min(1, Math.max(0, (y + 0.34) / 0.4)), 1.7);
  function ss(t) { t = Math.min(1, Math.max(0, t)); return t * t * (3 - 2 * t); }
  // (as the rogue's jaw_relief, female.py: jawSharp how crisply the edge turns, jawAngle a corner under the ear,
  // jawUnder lets the jaw fall softly into the neck with no crease; at 1, 0, 0 it is the ranger's jaw exactly)
  var sxj = P.sex || 0, js = P.jawSharp * (1 + 0.25 * sxj), tail = P.jawUnder;      // (sex: his jaw's edge crisper, its angle stronger)
  var below = ss((z - zl + 0.03 / js + tail) / (0.1 / js + tail));
  var behind = ss((0.11 + tail - y) / (0.11 / (1 + 0.3 * (js - 1)) + tail));
  var up = ss((zl + 0.26 - z) / 0.26);
  var angle = (P.jawAngle + JAWK[1] * sxj) * Math.exp(-Math.pow((y - 0.06) / 0.065, 2) - Math.pow((z - 0.19) / 0.07, 2)) * below * behind;
  return 0.02 * (P.jawDef + JAWK[0] * sxj) * below * behind * up + 0.016 * angle;
}
/* one point of the sculpted head (sculpted_head), in head heights, into OUT[0..2]; OUT[3] how squarely it faces forward */
var OUT = [0, 0, 0, 0, 0];
function headPoint(z, th) {
  var c = Math.cos(th), s = Math.sin(th), e = 1e-3;
  headSection(z, c, s); var x = SEC[0], y = SEC[1];
  headSection(z, Math.cos(th + e), Math.sin(th + e)); var xa = SEC[0], ya = SEC[1];
  var za = Math.min(1, z + e), zb = Math.max(NECK, z - e);
  headSection(za, c, s); var xz = SEC[0], yz = SEC[1];
  headSection(zb, c, s); var xb = SEC[0], yb = SEC[1];
  var t1x = xa - x, t1y = ya - y, t2x = xz - xb, t2y = yz - yb, t2z = za - zb;
  var nx = t1y * t2z, ny = -t1x * t2z, nz = t1x * t2y - t1y * t2x, nl = Math.hypot(nx, ny, nz);
  if (nl < 1e-12) { OUT[0] = x; OUT[1] = y; OUT[2] = z; OUT[3] = 0; OUT[4] = x; return; }
  nx /= nl; ny /= nl; nz /= nl;
  if (nx * x + ny * (y - 0.04) < 0) { nx = -nx; ny = -ny; nz = -nz; }
  var f = Math.max(0, -ny), u = Math.min(1, Math.max(0, (z - 0.005) / 0.04));
  var d = (f > 0 && u > 0 ? faceRelief(x, z) * f * u * u * (3 - 2 * u) : 0) + jawRelief(y, z);
  if (P.sex) d += P.sex * f * (0.016 * Math.exp(-Math.pow(x / 0.04, 2) - Math.pow((z + 0.07) / 0.028, 2)) + 0.006 * Math.exp(-Math.pow((Math.abs(x) - 0.1) / 0.035, 2)) * sm(0.04, -0.03, z));      // (his throat: the thyroid cartilage, and the two neck muscles either side)
  OUT[0] = x + nx * d; OUT[1] = y + ny * d; OUT[2] = z + nz * d; OUT[3] = f; OUT[4] = x;
}

/* ---- the mesh: rings up the head, denser through the face; segments round it, denser at the front ---- */
var NS = 300;
function ringZs() {
  var zs = [], z = NECK;
  while (z < 1) { zs.push(z); var dens = 0.28 + 0.72 * sm(-0.02, 0.12, z) * sm(0.84, 0.72, z); z += 0.0038 * (1 - 0.5 * sm(0.29, 0.305, z) * sm(0.39, 0.375, z)) / dens; }
  zs.push(1); return zs;
}
var ZS = ringZs(), NR = ZS.length, THS = new Float32Array(NS);
for (var i0 = 0; i0 < NS; i0++) { var tau = -1 + 2 * i0 / NS; THS[i0] = Math.PI * (0.5 * tau + 0.5 * tau * tau * tau); }

/* skin_y in build_eye: the front of the plain head (before the lids are sculpted) at (x, z), model units */
function frontYRaw(xm, zm) {
  var z = zm / HH, x = Math.abs(xm) / HH, lo = 0, hi = 1.5;
  for (var k = 0; k < 24; k++) { var mid = (lo + hi) / 2; headPoint(z, mid); if (OUT[0] < x) lo = mid; else hi = mid; }
  headPoint(z, (lo + hi) / 2); return OUT[1] * HH;
}
var FY = null;
function buildFrontGrid() {
  var ex = P.eyeSpacing * HH, ez = 0.525 * HH + EYE_LIFT, x0 = ex - 1.4, x1 = ex + 1.4, z0 = ez - 0.9, z1 = ez + 0.9, NX = 57, NZ = 37;
  var g = new Float32Array(NX * NZ);
  for (var j = 0; j < NZ; j++) for (var i = 0; i < NX; i++) g[j * NX + i] = frontYRaw(x0 + (x1 - x0) * i / (NX - 1), z0 + (z1 - z0) * j / (NZ - 1));
  FY = { g: g, x0: x0, x1: x1, z0: z0, z1: z1, NX: NX, NZ: NZ };
}
function frontY(xm, zm) {
  var x = Math.abs(xm), fx = clamp((x - FY.x0) / (FY.x1 - FY.x0) * (FY.NX - 1), 0, FY.NX - 1.001), fz = clamp((zm - FY.z0) / (FY.z1 - FY.z0) * (FY.NZ - 1), 0, FY.NZ - 1.001);
  var i = Math.floor(fx), j = Math.floor(fz), tx = fx - i, tz = fz - j, g = FY.g, N = FY.NX;
  return lerp(lerp(g[j * N + i], g[j * N + i + 1], tx), lerp(g[(j + 1) * N + i], g[(j + 1) * N + i + 1], tx), tz);
}
function eyeCentres() {
  var ez = 0.525 * HH + EYE_LIFT;
  return [-1, 1].map(function (s) { var x = s * P.eyeSpacing * HH; return { s: s, x: x, ez: ez, ey: frontY(x, 0.525 * HH), ox: x, oz: ez, k: 1 }; });
}
/* eye_relief (ranger.py), summed over both eyes, model units */
function eyeReliefAt(xm, zm, eyes) {
  var d = 0;
  for (var k = 0; k < 2; k++) {
    var E = eyes[k], u = (xm - E.x) * E.s / RX;
    if (Math.abs(u) > 1.9) continue;
    var dz = zm - E.ez - u * RX * P.tilt;
    if (dz > 1.2 || dz < -1.0) continue;
    d += eyeRelief(u, dz, P);
  }
  return d;
}

/* ======================================================================================================
   The eye socket (orbit), the lids and the eyeball, carved into the head's ring grid (the JavaScript port of
   blender/shared/orbit.py, kept line for line with it: a change there comes here too). Units are the model's,
   in orbit.py's frame: x across, y depth (the face toward -y), z up; the eye at x > 0 (side s mirrors it).
   1. orbitSpec    measure the head and derive the eye from it (life sizes scaled to the head)
   2. orbitBed     the surface the lids rest on: the ball (with the cornea's bulge), past its edge the socket's tissue
   3. orbitCarve   a block of the ring grid round each eye re-laid as concentric loops: the skin of the lids and
                   folds, the margin (lash line, rounded margin, wet line on the ball), and the conjunctiva running
                   back round the ball and closed behind it, so the head has no hole
   4. orbitGlobe   the eyeball mesh, on the same surface the lids were laid on
   5. orbitCaruncle the caruncle in the inner corner
   ====================================================================================================== */
var ORBIT_LIFE = {
  head_h: 219.0, globe_r: 12.0, cornea_r: 7.8, limbus_r: 5.85, iris_back: 0.5, film: 0.06, margin_t: 2.0, lid_t: 1.4, tarsus_up: 8.0, tarsus_lo: 4.0, crease_w: 3.5, crease_cap: 3.0, canthus_r_med: 1.0, canthus_r_lat: 0.4,
  cover_up: 1.5, cover_lo: 0.3, lift: 1.3, lateral: 1.1, medial: 0.25, crease: 8.0, crease_d: 0.5, lower_fold: 9.0,
  brow_ahead: 10.0, cheek_behind: 2.0, caruncle_w: 5.0
};
function osm(e0, e1, x) { var t = (x - e0) / (e1 - e0); t = t < 0 ? 0 : t > 1 ? 1 : t; return t * t * (3 - 2 * t); }
function osmax(a, b, k) { var h = 0.5 + 0.5 * (a - b) / k; h = h < 0 ? 0 : h > 1 ? 1 : h; return b + (a - b) * h + k * h * (1 - h); }
function ointerp(x, xp, fp) {       // np.interp: xp increasing, clamped at the ends
  var n = xp.length;
  if (x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  var lo = 0, hi = n - 1;
  while (hi - lo > 1) { var m = (lo + hi) >> 1; if (xp[m] <= x) lo = m; else hi = m; }
  var t = (x - xp[lo]) / (xp[hi] - xp[lo]);
  return fp[lo] + (fp[hi] - fp[lo]) * t;
}
function otab(tab, u) { var f = (Math.min(1, Math.max(-1, u)) + 1) / 2 * (tab.length - 1), i = Math.min(tab.length - 2, Math.floor(f)); return tab[i] + (tab[i + 1] - tab[i]) * (f - i); }

/* 1. the measure. H: chin to crown; ipd: between the pupils; pupilZ: their height; frontY(x, z): the depth of the
   head's front at a point; tabTop, tabBot: the lids' curves (heights in half-widths over the corner line, 401
   samples over u -1..1); openK: the lids' opening against the curve's own (1: as derived from the iris) */
function orbitSpec(H, ipd, pupilZ, frontY, tabTop, tabBot, o) {
  o = o || {};
  var L = Object.assign({}, ORBIT_LIFE, o.life || {}), scale = o.scale || 1, tilt = o.tilt === undefined ? 0.092 : o.tilt;
  var mm = H / L.head_h;
  var e = mm * scale, r = L.globe_r * e, Rc = L.cornea_r * e, lim = L.limbus_r * e;
  var zl = Math.sqrt(r * r - lim * lim), cc = zl - Math.sqrt(Rc * Rc - lim * lim), apex = cc + Rc, px = ipd / 2;
  var brow = Infinity, cheek = Infinity, k;
  for (k = 0; k < 17; k++) brow = Math.min(brow, frontY(px, pupilZ + H * (0.06 + 0.08 * k / 16)));
  for (k = 0; k < 15; k++) cheek = Math.min(cheek, frontY(px, pupilZ - H * (0.06 + 0.07 * k / 14)));
  var apexY = 0.5 * ((brow + L.brow_ahead * mm) + (cheek + L.cheek_behind * mm));
  var med = px - L.medial * ipd * scale, lat = L.lateral * r, a = 0.5 * (med + lat), xc = 0.5 * (lat - med), lift = L.lift * e;
  var u0 = -xc / a, openK = o.openK || 1;
  var kt = ((lim - L.cover_up * e) + lift) / (a * otab(tabTop, u0)) * openK;
  var kb = ((lim - L.cover_lo * e) - lift) / (a * otab(tabBot, u0)) * openK;
  // (o.almond: the opening takes the creator's own almond for its shape: the lids' curves at their own heights
  // over the half-width (so the same proportions as the curves were drawn with in 2D), and the corner line as far
  // below the pupil, in half-widths, as the creator sets it. The corners and the ball stay as measured)
  if (o.almond) { kt = kb = 1; lift = o.almond.liftRatio * a; }
  var S = {
    mm: mm, e: e, H: H, ipd: ipd, scale: scale, cx: px, cy: apexY + apex, cz: pupilZ,
    r: r, cornea_R: Rc, cornea_c: cc, apex: apex, limbus: lim, limbus_z: zl, iris_r: lim, iris_back: L.iris_back * e,
    film: L.film * e, margin_t: L.margin_t * e, lid_t: L.lid_t * e, med: med, lat: lat, a: a, xc: xc, lift: lift,
    tilt: tilt, kt: kt, kb: kb, crease: L.crease * e, crease_d: L.crease_d * e, tarsus_up: L.tarsus_up * e, tarsus_lo: L.tarsus_lo * e, crease_w: L.crease_w * e, crease_cap: L.crease_cap * e, lower_fold: L.lower_fold * e,
    caruncle_w: L.caruncle_w * e, canthus_r_med: L.canthus_r_med * e, canthus_r_lat: L.canthus_r_lat * e, tabTop: tabTop, tabBot: tabBot,
    measured: { brow_y: brow, cheek_y: cheek, apex_y: apexY, pupil_z: pupilZ, fissure_mm: 2 * a / mm }
  };
  S.measured.aperture_mm = (orbitMarginZ(S, 0, true) - orbitMarginZ(S, 0, false)) / mm;
  return S;
}
/* the wet line in the front view: its z at xl out from the pupil (lateral +) */
function orbitMarginZ(S, xl, top) {
  var u = Math.min(1, Math.max(-1, (xl - S.xc) / S.a)), zline = S.cz - S.lift + S.tilt * xl;
  return top ? zline + S.kt * S.a * otab(S.tabTop, u) : zline - S.kb * S.a * otab(S.tabBot, u);
}

/* the wet line with its corners (the canthi): the medial a soft U round the caruncle and the lacus lacrimalis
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
function orbitGlobeRadius(S, th, k) {
  var sn = Math.sin(Math.min(th, Math.PI / 2)), cc = S.cornea_c, Rc = S.cornea_R;
  var tc = th < Math.PI / 2 ? cc * Math.cos(th) + Math.sqrt(Math.max(0, Rc * Rc - cc * sn * cc * sn)) : 0;
  return osmax(S.r, tc, k === undefined ? 0.35 * S.e : k);
}
function orbitProfile(S, soft) {
  var key = soft ? '_profSoft' : '_prof';
  if (S[key]) return S[key];
  var r = S.r, N = 1200, NT = 4000, D = new Float64Array(N), Y = new Float64Array(N), G = new Float64Array(N);
  var pairs = [], kk = (soft ? 2.5 : 0.9) * S.e, i;
  for (i = 0; i < NT; i++) { var th = Math.PI / 2 * i / (NT - 1), R = orbitGlobeRadius(S, th, kk); pairs.push([R * Math.sin(th), -R * Math.cos(th)]); }
  pairs.sort(function (p, q) { return p[0] - q[0]; });     // (np.argsort: stable on ties, as sort is)
  var dd = new Float64Array(NT), yy = new Float64Array(NT), ddMax = -Infinity;
  for (i = 0; i < NT; i++) { dd[i] = pairs[i][0]; yy[i] = pairs[i][1]; ddMax = Math.max(ddMax, dd[i]); }
  for (i = 0; i < N; i++) {
    D[i] = 1.75 * r * i / (N - 1);
    var ball = D[i] < ddMax ? ointerp(D[i], dd, yy) : 0, tissue = -0.55 * r + 0.22 * D[i] * D[i] / r;
    Y[i] = -osmax(-ball, -tissue, 0.1 * r);
  }
  for (i = 0; i < N; i++) G[i] = i === 0 ? (Y[1] - Y[0]) / (D[1] - D[0]) : i === N - 1 ? (Y[N - 1] - Y[N - 2]) / (D[N - 1] - D[N - 2]) : (Y[i + 1] - Y[i - 1]) / (D[i + 1] - D[i - 1]);
  return (S[key] = { D: D, Y: Y, G: G });
}
function orbitBed(S, x, z, soft) {
  var p = orbitProfile(S, soft), d = Math.hypot(x - S.cx, z - S.cz), Dl = p.D[p.D.length - 1];
  return S.cy + ointerp(d, p.D, p.Y) + (d > Dl ? p.G[p.G.length - 1] * (d - Dl) : 0);
}
function orbitBedSlope(S, x, z) { var p = orbitProfile(S, false); return ointerp(Math.hypot(x - S.cx, z - S.cz), p.D, p.G); }

/* the skin's surface: grids are Float64Array ny * nx, row-major (row j: z, column i: x) */
function oRelax(Y, fixed, ny, nx, iters) {
  var A = new Float64Array(Y.length), cur = Float64Array.from(Y);
  for (var it = 0; it < iters; it++) {
    for (var j = 0; j < ny; j++) {
      var jm = ((j - 1 + ny) % ny) * nx, jp = ((j + 1) % ny) * nx, jo = j * nx;
      for (var i = 0; i < nx; i++) {
        var k = jo + i;
        A[k] = fixed[k] ? cur[k] : 0.25 * (cur[jm + i] + cur[jp + i] + cur[jo + (i - 1 + nx) % nx] + cur[jo + (i + 1) % nx]);
      }
    }
    var t = cur; cur = A; A = t;
  }
  return cur;
}
function oHarmonic(Y, fixed, ny, nx, levels) {
  if (levels === undefined) levels = 5;
  if (levels === 0 || Math.min(ny, nx) < 12) return oRelax(Y, fixed, ny, nx, 600);
  var h = (ny >> 1) * 2, w = (nx >> 1) * 2, cy = h >> 1, cx = w >> 1, yc = new Float64Array(cy * cx), fc = new Uint8Array(cy * cx), j, i;
  for (j = 0; j < cy; j++) for (i = 0; i < cx; i++) {
    var s = 0, cnt = 0, all = 0;
    for (var dj = 0; dj < 2; dj++) for (var di = 0; di < 2; di++) { var k = (2 * j + dj) * nx + 2 * i + di; all += Y[k]; if (fixed[k]) { s += Y[k]; cnt++; } }
    yc[j * cx + i] = cnt > 0 ? s / cnt : all / 4; fc[j * cx + i] = cnt > 0 ? 1 : 0;
  }
  yc = oHarmonic(yc, fc, cy, cx, levels - 1);
  var Y2 = Float64Array.from(Y);
  for (j = 0; j < h; j++) for (i = 0; i < w; i++) { var kk = j * nx + i; if (!fixed[kk]) Y2[kk] = yc[(j >> 1) * cx + (i >> 1)]; }
  return oRelax(Y2, fixed, ny, nx, 120);
}
function oBlur(Y, ny, nx, n) {
  var ker = new Float64Array(2 * n + 1), s = 0, i, j, k;
  for (k = 0; k <= 2 * n; k++) { var t = -2.5 + 5 * k / (2 * n); ker[k] = Math.exp(-t * t); s += ker[k]; }
  for (k = 0; k <= 2 * n; k++) ker[k] /= s;
  var T = new Float64Array(Y.length), O = new Float64Array(Y.length);
  for (j = 0; j < ny; j++) for (i = 0; i < nx; i++) { var a = 0; for (k = -n; k <= n; k++) { var ii = Math.min(nx - 1, Math.max(0, i + k)); a += ker[k + n] * Y[j * nx + ii]; } T[j * nx + i] = a; }
  for (j = 0; j < ny; j++) for (i = 0; i < nx; i++) { var b = 0; for (k = -n; k <= n; k++) { var jj = Math.min(ny - 1, Math.max(0, j + k)); b += ker[k + n] * T[jj * nx + i]; } O[j * nx + i] = b; }
  return O;
}
function oArange(a, b, h) { var n = Math.ceil((b - a) / h), o = new Float64Array(n); for (var i = 0; i < n; i++) o[i] = a + i * h; return o; }
function oSearch(arr, v, right) { var lo = 0, hi = arr.length; while (lo < hi) { var m = (lo + hi) >> 1; if (right ? arr[m] <= v : arr[m] < v) lo = m + 1; else hi = m; } return lo; }
function oResample(P, n) {      // P: [[x, z], ...] -> n points evenly by arc length (both ends kept)
  var s = [0], i;
  for (i = 1; i < P.length; i++) s.push(s[i - 1] + Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]));
  var sx = P.map(function (p) { return p[0]; }), sz = P.map(function (p) { return p[1]; }), out = [];
  for (i = 0; i < n; i++) { var t = s[s.length - 1] * i / (n - 1); out.push([ointerp(t, s, sx), ointerp(t, s, sz)]); }
  return out;
}
/* the skin round the eye as one smooth surface y(x, z) over the box [x0, x1, z0, z1] (orbit.py's skin_field) */
function orbitSkinField(S, headY, box, M, nh) {
  var e = S.e, h = 0.3 * e, x0 = box[0], x1 = box[1], z0 = box[2], z1 = box[3], pad = 6 * h;
  var xs = oArange(x0 - pad, x1 + pad + h, h), zs = oArange(z0 - pad, z1 + pad + h, h), nx = xs.length, ny = zs.length, N = nx * ny;
  var dense = oResample(M.slice(0, nh + 1), 400).concat(oResample(M.slice(nh).concat([M[0]]), 400)), nd = dense.length;
  var dist = new Float64Array(N), nearUp = new Float64Array(N), along = new Float64Array(N), X = new Float64Array(N), Z = new Float64Array(N);
  var i, j, k, q;
  for (j = 0; j < ny; j++) for (i = 0; i < nx; i++) {
    k = j * nx + i; X[k] = xs[i]; Z[k] = zs[j];
    var best = Infinity, bq = 0;
    for (q = 0; q < nd; q++) { var dx = xs[i] - dense[q][0], dz = zs[j] - dense[q][1], d2 = dx * dx + dz * dz; if (d2 < best) { best = d2; bq = q; } }
    var dd = Math.sqrt(best), xl = xs[i] - S.cx, zt = orbitMarginZ(S, xl, true), zb = orbitMarginZ(S, xl, false);
    var inside = xl > -S.med && xl < S.lat && zs[j] < zt && zs[j] > zb;
    dist[k] = inside ? -dd : dd; nearUp[k] = bq < 400 ? 1 : 0; along[k] = Math.abs(Math.sin(Math.PI * (bq % 400) / 399));
  }
  var nrm = new Float64Array(N), L = new Float64Array(N), Hh = new Float64Array(N), out0 = new Uint8Array(N), edge = new Float64Array(N), Hn = headY.base ? new Float64Array(N) : null;
  for (k = 0; k < N; k++) {
    var bs = orbitBedSlope(S, X[k], Z[k]);
    nrm[k] = Math.min(1.5, Math.sqrt(1 + bs * bs));
    var thick = S.lid_t + (S.margin_t - S.lid_t) * Math.exp(-Math.pow(Math.max(dist[k], 0) / (1.2 * e), 2));
    L[k] = orbitBed(S, X[k], Z[k], true) - thick * nrm[k];
    Hh[k] = headY(X[k], Z[k]);
    if (Hn) { var hb = headY.base(X[k], Z[k]); Hn[k] = Hh[k] - hb; Hh[k] = hb; }      // (the span over the plain face, the nose added after)
    out0[k] = (X[k] < x0 || X[k] > x1 || Z[k] < z0 || Z[k] > z1) ? 1 : 0;
    edge[k] = Math.min(X[k] - x0, x1 - X[k], Z[k] - z0, z1 - Z[k]);
  }
  // the span: a Coons patch over the box, cubic along rows and columns from the head's depth and slope outside it
  function hermiteFill(V, axis) {
    var coord = axis === 0 ? zs : xs, lo = axis === 0 ? z0 : x0, hi = axis === 0 ? z1 : x1, n = coord.length;
    var a_ = Math.max(1, oSearch(coord, lo, false) - 1), b_ = Math.min(n - 2, oSearch(coord, hi, true)), Ln = coord[b_] - coord[a_];
    var O = Float64Array.from(V);
    for (var jj = 0; jj < ny; jj++) for (var ii = 0; ii < nx; ii++) {
      var c = axis === 0 ? jj : ii;
      if (coord[c] < coord[a_] || coord[c] > coord[b_]) continue;
      var t = Math.min(1, Math.max(0, (coord[c] - coord[a_]) / Ln)), t2 = t * t, t3 = t2 * t;
      var at = function (cc) { return axis === 0 ? V[cc * nx + ii] : V[jj * nx + cc]; };
      var va = at(a_), vb = at(b_), sa = (at(a_) - at(a_ - 1)) / h, sb = (at(b_ + 1) - at(b_)) / h;
      O[jj * nx + ii] = (2 * t3 - 3 * t2 + 1) * va + (t3 - 2 * t2 + t) * Ln * sa + (-2 * t3 + 3 * t2) * vb + (t3 - t2) * Ln * sb;
    }
    return O;
  }
  var Lv = hermiteFill(Hh, 0), Lu = hermiteFill(Hh, 1), LuLv = hermiteFill(Lv, 1), span = new Float64Array(N);
  for (k = 0; k < N; k++) span[k] = Lu[k] + Lv[k] - LuLv[k];
  var nb25 = Math.max(2, Math.round(2.5 * e / h));
  span = oBlur(span, ny, nx, nb25);
  for (k = 0; k < N; k++) Hh[k] = Hh[k] + (span[k] - Hh[k]) * osm(0, 6 * e, edge[k]) + (Hn ? Hn[k] : 0);
  /* brow arc (apply-brow-arc.py): carve */ if (S.carve) for (k = 0; k < N; k++) Hh[k] += S.carve(X[k] - S.cx, Z[k] - S.cz) * osm(0, 6 * e, edge[k]);      // (the socket under the brow's arc, the nose's side running into it: apply-brow-arc.py)
  var wu = oBlur(nearUp, ny, nx, Math.max(2, Math.round(2.0 * e / h)));
  var reach = new Float64Array(N), fixed = new Uint8Array(N), core = new Uint8Array(N), Dl = new Float64Array(N), Dm = new Float64Array(N);
  for (k = 0; k < N; k++) {
    // (deeper toward the corners: the canthi are tied back to the bone, the inner one deepest, so there the lid
    // follows the ball down instead of bridging to the face's plane. Held near the plane, the inner third of the
    // opening stood off the ball and showed the socket's lining)
    var sul = (1.5 + 1.0 * wu[k]) * e + (2.5 + 2.5 * osm(0.5 * S.a, -0.5 * S.a, X[k] - S.cx - S.xc)) * e * (1 - osm(0.0, 0.85, along[k]));
    var Lb = L[k], wmed = osm(0.5 * S.a, -0.5 * S.a, X[k] - S.cx - S.xc) * (1 - osm(0.0, 0.85, along[k]));
    L[k] = -osmax(-L[k], -(Hh[k] + sul), 4.0 * e);
    Dm[k] = (Lb - L[k]) * wmed * (1 - osm(0.5 * e, 2.0 * e, dist[k]));      // (the inner corner: the lid apposed to the ball down to the canthus, the lacrimal lake small; added to the surface below: apply-inner-corner.py, apply-inner-corner-blend.py)
    reach[k] = (wu[k] * S.crease + (1 - wu[k]) * 0.8 * S.lower_fold) * (0.3 + 0.7 * Math.pow(along[k], 0.6));
    core[k] = dist[k] <= reach[k] - 2.5 * e ? 1 : 0;
    fixed[k] = core[k] || out0[k];
    Dl[k] = core[k] ? L[k] - Hh[k] : 0;
  }
  Dl = oHarmonic(Dl, fixed, ny, nx);
  var Db = oBlur(Dl, ny, nx, nb25), Y = new Float64Array(N);
  for (k = 0; k < N; k++) {
    Dl[k] = Dl[k] + (Db[k] - Dl[k]) * (1 - out0[k]) * osm(reach[k] - 3.5 * e, reach[k], dist[k]);
    Y[k] = Hh[k] + Dl[k];
    Y[k] = L[k] + (Y[k] - L[k]) * osm(reach[k] - 2.5 * e, reach[k] + 2.5 * e, dist[k]);
  }
  // (the inner corner's extra depth, taken at the margin, softened and faded out over 8e, so the skin beside the corner
  // slopes down with the lid instead of stepping: apply-inner-corner-blend.py)
  var DmB = oBlur(Dm, ny, nx, Math.max(2, Math.round(1.5 * e / h)));
  for (k = 0; k < N; k++) Y[k] += DmB[k] * (1 - osm(1.0 * e, 8 * e, dist[k]));
  var Yb = oBlur(Y, ny, nx, nb25), r = S.r;
  for (k = 0; k < N; k++) {
    Y[k] = Y[k] + (Yb[k] - Y[k]) * (1 - out0[k]) * osm(1.5 * e, 3.5 * e, dist[k]);
    var xl2 = X[k] - S.cx, corner = osm(0, 0.3, Math.min(1, Math.max(0, 1 - Math.abs((xl2 - S.xc) / S.a)))), tb = osm(0, 4 * e, edge[k]);
    var cr = wu[k] * S.crease_d * Math.exp(-Math.pow((dist[k] - S.crease) / (1.1 * e), 2)) * corner;
    var fo = (1 - wu[k]) * 0.35 * S.crease_d * Math.exp(-Math.pow((dist[k] - S.lower_fold) / (1.8 * e), 2)) * corner;
    Y[k] += (cr + fo) * tb;
    var dc = Math.hypot(X[k] - S.cx, Z[k] - S.cz), mc = Math.min(dc, r);
    var ball = S.cy - Math.sqrt(Math.max(0, r * r - mc * mc)), floor = ball - 0.6 * S.lid_t * nrm[k] - 3 * S.film;
    Y[k] = Y[k] + (-osmax(-Y[k], -floor, 0.4 * S.lid_t) - Y[k]) * osm(1.02 * r, 0.9 * r, dc);
    Y[k] = Hh[k] + (Y[k] - Hh[k]) * osm(0, 6 * e, edge[k]);
  }
  function at(x, z) {
    var fx = Math.min(nx - 1.001, Math.max(0, (x - xs[0]) / h)), fz = Math.min(ny - 1.001, Math.max(0, (z - zs[0]) / h));
    var ii = Math.floor(fx), jj = Math.floor(fz), tx = fx - ii, tz = fz - jj, o = jj * nx + ii;
    return Y[o] * (1 - tx) * (1 - tz) + Y[o + 1] * tx * (1 - tz) + Y[o + nx] * (1 - tx) * tz + Y[o + nx + 1] * tx * tz;
  }
  at.grid = { xs: xs, zs: zs, Y: Y };
  return at;
}

/* 3. the carve. gridAt(j, i) -> [x, y, z] (the head's ring grid, rows j up, columns i round; orbit.py's frame);
   block [i0, i1, j0, j1] in grid indices for the eye at x > 0 (side -1: the mirrored block at x < 0). Returns the
   patch's new points (Float64Array, 3 per point), the border as grid [i, j] in order, the quads (4 per quad;
   negative: the border's point -1 - t), and info (lash and wet rings' first index, ring count, nb) */
function oCycle(i0, i1, j0, j1, jc) {
  var c = [], i, j;
  for (j = jc; j < j1; j++) c.push([i1, j]);
  for (i = i1; i > i0; i--) c.push([i, j1]);
  for (j = j1; j > j0; j--) c.push([i0, j]);
  for (i = i0; i < i1; i++) c.push([i, j0]);
  for (j = j0; j < jc; j++) c.push([i1, j]);
  return c;
}
function oUnwrap(a) { var o = [a[0]], off = 0; for (var i = 1; i < a.length; i++) { var d = a[i] - a[i - 1]; if (d > Math.PI) off -= 2 * Math.PI; else if (d < -Math.PI) off += 2 * Math.PI; o.push(a[i] + off); } return o; }
function orbitCarve(gridAt, block, S, headY, side, outRings, inRings) {
  outRings = outRings || 26; inRings = inRings || 9;
  var i0 = block[0], i1 = block[1], j0 = block[2], j1 = block[3], jc = (j0 + j1) >> 1, t, k;
  if (j1 - jc !== jc - j0) throw new Error('the block needs an odd number of rows, its corner row in the middle');
  var cyc = oCycle(i0, i1, j0, j1, jc);
  if (side < 0) cyc = cyc.map(function (c) { return [i0 + i1 - c[0], c[1]]; });
  var nb = cyc.length, nh = nb >> 1, cx = S.cx, cy = S.cy, cz = S.cz;
  var B = cyc.map(function (c) { var p = gridAt(c[1], c[0]); return [side * p[0], p[2]]; });
  // the wet line in the front view, each half resampled to the border's half so each spoke runs border -> lid
  // (the corners rounded as the canthi are, in the curve itself: orbitWetLine, apply-canthus-cusps.py)
  var WL = orbitWetLine(S, 800), up = WL.up, lo = WL.lo;
  function byBorder(Lc, Bh) {
    var sb = [0], sl = [0], m;
    for (m = 1; m < Bh.length; m++) sb.push(sb[m - 1] + Math.hypot(Bh[m][0] - Bh[m - 1][0], Bh[m][1] - Bh[m - 1][1]));
    for (m = 0; m < sb.length; m++) sb[m] /= sb[sb.length - 1];
    for (m = 1; m < Lc.length; m++) sl.push(sl[m - 1] + Math.hypot(Lc[m][0] - Lc[m - 1][0], Lc[m][1] - Lc[m - 1][1]));
    var slEnd = sl[sl.length - 1]; for (m = 0; m < sl.length; m++) sl[m] /= slEnd;
    var angB = oUnwrap(Bh.map(function (p) { return Math.atan2(p[1] - cz, p[0] - cx); })), angL = oUnwrap(Lc.map(function (p) { return Math.atan2(p[1] - cz, (p[0] - cx) * 0.5); }));
    var fl = angL.map(function (v) { return (v - angL[0]) / (angL[angL.length - 1] - angL[0]); });
    var lx = Lc.map(function (p) { return p[0]; }), lz = Lc.map(function (p) { return p[1]; });
    return Bh.map(function (p, m2) {
      var fa = (angB[m2] - angB[0]) / (angB[angB.length - 1] - angB[0]), f = 0.5 * sb[m2] + 0.5 * ointerp(fa, fl, sl);
      return [ointerp(f, sl, lx), ointerp(f, sl, lz)];
    });
  }
  var Mu = byBorder(up, B.slice(0, nh + 1)), Ml = byBorder(lo, B.slice(nh).concat([B[0]]));
  var M = Mu.slice(0, -1).concat(Ml.slice(0, -1));
  // (no smoothing of the corners here any more: it rounded both alike to about 0.6 mm and cut each end of the opening
  // short; the corners now come rounded, each as its canthus is, from orbitWetLine)
  // the skin, from the lash line out to the border: rings eased from the lid's shape to the block's
  var bx0 = Infinity, bx1 = -Infinity, bz0 = Infinity, bz1 = -Infinity;
  B.forEach(function (p) { bx0 = Math.min(bx0, p[0]); bx1 = Math.max(bx1, p[0]); bz0 = Math.min(bz0, p[1]); bz1 = Math.max(bz1, p[1]); });
  var hy = function (x, z) { return headY(side * x, z); };
  if (headY.base) hy.base = function (x, z) { return headY.base(side * x, z); };
  var field = orbitSkinField(S, hy, [bx0, bx1, bz0, bz1], M, nh);
  // (the lash line: the wet line pushed out along the ball's normal by the margin's thickness, so the margin is a strip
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
  for (k = 0; k < outRings; k++) {
    var rk = k / outRings, fk = Math.pow(rk, 1.35), wb = osm(0.94, 1.0, rk), ring = [];
    for (t = 0; t < nb; t++) {
      var x = LA[t][0] + (B[t][0] - LA[t][0]) * fk, z = LA[t][2] + (B[t][1] - LA[t][2]) * fk, y = field(x, z);
      y += LAd[t] * (1 - osm(0, 2.5 * S.e, Math.hypot(x - LA[t][0], z - LA[t][2])));      // (the skin meets the lash line exactly, eased into the field over 2.5 mm)
      // (the lid on the ball over its tarsal plate, a lid's thickness out, leaving it at the crease: apply-tarsal-apposition.py)
      if (S.tarsus_up > 0) {
        var sT = Math.hypot(x - LA[t][0], z - LA[t][2]), fT = (t % nh) / nh, uT = 2 * fT - 1, upT = t > 0 && t < nh;
        var HT = (upT ? S.tarsus_up : S.tarsus_lo) * Math.sqrt(Math.max(0, 1 - uT * uT));
        var thT = S.lid_t + (S.margin_t * (0.2 + 0.8 * osm(0, 0.22, fr0[t])) - S.lid_t) * (1 - osm(0, 2 * S.e, sT));
        var yA = Math.min(orbitBed(S, x, z) - S.film - thT, y + S.crease_cap), wT = (1 - osm(HT, HT + S.crease_w, sT)) * osm(0.02, 0.2, fr0[t]);      // (at most crease_cap behind the face's own surface, and none at the canthi, which the tendons tie to the bone)
        y = y + (yA - y) * wT * osm(0, 1.0 * S.e, sT);      // (the lash line itself kept: the margin strip is built from it)
      }
      if (wb > 0) y = y + (headY(side * x, z) - y) * wb;
      ring.push([side * x, y, z]);
    }
    skin.push(ring);
  }
  skin.reverse();
  // the margin: lash line (the skin's last ring), a rounded margin, the wet line on the ball
  var inward = [], frac = [], cen = [cx + S.xc, cz - S.lift + S.tilt * S.xc];
  for (t = 0; t < nb; t++) {
    var pa = M[(t + 1) % nb], pb = M[(t - 1 + nb) % nb], tx = pa[0] - pb[0], tz = pa[1] - pb[1], ix = -tz, iz = tx, il = Math.max(1e-9, Math.hypot(ix, iz));
    ix /= il; iz /= il;
    var sg = Math.sign(ix * (cx - M[t][0]) + iz * (cz - M[t][1])); ix *= sg; iz *= sg;
    var f2 = Math.min(t % nh, nh - t % nh) / nh, ccx = cen[0] - M[t][0], ccz = cen[1] - M[t][1], cl = Math.max(1e-9, Math.hypot(ccx, ccz));
    var wc = 1 - osm(0, 0.25, f2);
    ix = ix * (1 - wc) + ccx / cl * wc; iz = iz * (1 - wc) + ccz / cl * wc; il = Math.max(1e-9, Math.hypot(ix, iz));
    inward.push([ix / il, iz / il]); frac.push(f2);
  }
  // the margin: a strip from the lash line in along the ball's normal to the wet line, its anterior lip rounded (a bulge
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
  for (t = 0; t < nb; t++) wet.push([side * M[t][0], Wy[t], M[t][1]]);
  // the conjunctiva: from the wet line back round the ball, under the lids, to behind its equator
  var Cx = side * cx, TH_END = 95 * Math.PI / 180, th0 = [], ph0 = [], rad0 = [], phc = [];
  for (t = 0; t < nb; t++) {
    var vx = wet[t][0] - Cx, vy = wet[t][1] - cy, vz = wet[t][2] - cz, rr0 = Math.hypot(vx, vy, vz);
    rad0.push(rr0); th0.push(Math.acos(Math.min(1, Math.max(-1, -vy / rr0)))); ph0.push(Math.atan2(vz, side * vx));
    var ii = cyc[t][0], jj = cyc[t][1]; if (side < 0) ii = i0 + i1 - ii;
    var ua = 2 * (ii - i0) / (i1 - i0) - 1, va = 2 * (jj - j0) / (j1 - j0) - 1;
    var pc = Math.atan2(va * Math.sqrt(1 - ua * ua / 2), ua * Math.sqrt(1 - va * va / 2)), dph = pc - ph0[t];
    dph = Math.atan2(Math.sin(dph), Math.cos(dph));
    phc.push(ph0[t] + dph);
  }
  var sac = [];
  for (k = 1; k <= inRings; k++) {
    var tt = k / inRings, ring2 = [];
    for (t = 0; t < nb; t++) {
      var th = th0[t] + (TH_END - th0[t]) * Math.pow(osm(0, 1, tt), 0.8), ph = ph0[t] + (phc[t] - ph0[t]) * osm(0.35, 1, tt);
      var rr = rad0[t] + (S.r + 3 * S.film - rad0[t]) * osm(0, 1, tt);
      rr = Math.max(rr, orbitGlobeRadius(S, th) + S.film);
      ring2.push([Cx + rr * side * Math.sin(th) * Math.cos(ph), cy - rr * Math.cos(th), cz + rr * Math.sin(th) * Math.sin(ph)]);
    }
    sac.push(ring2);
  }
  // the cap behind the ball: the block's interior grid, its square mapped onto the back of the sphere
  var ni = i1 - i0, nj = j1 - j0, cap = [], capIJ = [], i, j;
  for (j = j0 + 1; j < j1; j++) for (i = i0 + 1; i < i1; i++) {
    var ua_ = 2 * (i - i0) / ni - 1, va_ = 2 * (j - j0) / nj - 1, du = ua_ * Math.sqrt(1 - va_ * va_ / 2), dv = va_ * Math.sqrt(1 - ua_ * ua_ / 2);
    var th2 = Math.PI - (Math.PI - TH_END) * Math.hypot(du, dv), ph2 = Math.atan2(dv, du), R2 = S.r + 3 * S.film;
    cap.push([Cx + R2 * side * Math.sin(th2) * Math.cos(ph2), cy - R2 * Math.cos(th2), cz + R2 * Math.sin(th2) * Math.sin(ph2)]);
    capIJ.push([i, j]);
  }
  var rings = skin.concat(rim, [wet], sac), nP = rings.length * nb + cap.length, P = new Float64Array(nP * 3), o = 0;
  rings.forEach(function (rg) { rg.forEach(function (p) { P[o++] = p[0]; P[o++] = p[1]; P[o++] = p[2]; }); });
  cap.forEach(function (p) { P[o++] = p[0]; P[o++] = p[1]; P[o++] = p[2]; });
  var quads = [], ringIdx = function (r2, t2) { return r2 === 0 ? -1 - t2 : (r2 - 1) * nb + t2; };
  for (var r2 = 0; r2 < rings.length; r2++) for (t = 0; t < nb; t++) {
    var t2 = (t + 1) % nb; quads.push(ringIdx(r2, t), ringIdx(r2, t2), ringIdx(r2 + 1, t2), ringIdx(r2 + 1, t));
  }
  var where = {}, base = rings.length * nb, last = rings.length;
  capIJ.forEach(function (ij, m) { where[ij[0] + ',' + ij[1]] = base + m; });
  cyc.forEach(function (c, m) { var ci = side > 0 ? c[0] : i0 + i1 - c[0]; where[ci + ',' + c[1]] = ringIdx(last, m); });
  for (j = j0; j < j1; j++) for (i = i0; i < i1; i++) quads.push(where[i + ',' + j], where[(i + 1) + ',' + j], where[(i + 1) + ',' + (j + 1)], where[i + ',' + (j + 1)]);
  return { P: P, cyc: cyc, quads: Int32Array.from(quads), info: { lash: (skin.length - 1) * nb, rim: skin.length * nb, wet: (skin.length + rim.length) * nb, sac: (skin.length + rim.length + 1) * nb, cap: base, rings: rings.length, nb: nb, nSkin: skin.length } };
}

/* 4. the eyeball: a sphere on the eye's axis (its pole at the cornea's apex), shaped by orbitGlobeRadius. Points
   (orbit.py's frame) and triangles, wound outward */
function orbitGlobe(S, side, seg, rings) {
  seg = seg || 96; rings = rings || 64;
  var Cx = side * S.cx, P = [], F = [], th = [], k, r;
  for (r = 1; r < rings; r++) th.push(Math.PI * Math.pow(r / rings, 1.35));
  P.push([Cx, S.cy - orbitGlobeRadius(S, 0), S.cz]);
  for (r = 0; r < th.length; r++) {
    var R = orbitGlobeRadius(S, th[r]);
    for (k = 0; k < seg; k++) { var ph = 2 * Math.PI * k / seg; P.push([Cx + side * R * Math.sin(th[r]) * Math.cos(ph), S.cy - R * Math.cos(th[r]), S.cz + R * Math.sin(th[r]) * Math.sin(ph)]); }
  }
  P.push([Cx, S.cy + S.r, S.cz]);
  var n = th.length, idx = function (r2, k2) { return 1 + r2 * seg + (k2 % seg); }, last = P.length - 1;
  for (k = 0; k < seg; k++) F.push([0, idx(0, k + 1), idx(0, k)]);
  for (r = 0; r < n - 1; r++) for (k = 0; k < seg; k++) { F.push([idx(r, k), idx(r, k + 1), idx(r + 1, k + 1)]); F.push([idx(r, k), idx(r + 1, k + 1), idx(r + 1, k)]); }
  for (k = 0; k < seg; k++) F.push([last, idx(n - 1, k), idx(n - 1, k + 1)]);
  return { P: P, F: oFacing(P, F, [Cx, S.cy, S.cz]) };
}
function oFacing(P, F, ref) {
  return F.map(function (f) {
    var a = P[f[0]], b = P[f[1]], c = P[f[2]], ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    var nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, mx = (a[0] + b[0] + c[0]) / 3 - ref[0], my = (a[1] + b[1] + c[1]) / 3 - ref[1], mz = (a[2] + b[2] + c[2]) / 3 - ref[2];
    return nx * mx + ny * my + nz * mz >= 0 ? f : [f[0], f[2], f[1]];
  });
}
/* 5. the caruncle in the inner corner: a soft mound, its outer edge (the plica) a crescent laid on the ball */
function orbitCaruncle(S, side, n, m) {
  n = n || 14; m = m || 8;
  var w = S.caruncle_w, P = [], F = [], i, j;
  for (i = 0; i <= n; i++) for (j = 0; j <= m; j++) {
    var u = i / n, v = j / m, xl = -S.med + w * u * (0.8 + 0.4 * Math.pow(Math.sin(Math.PI * v), 0.8));
    var zt = orbitMarginZ(S, xl, true), zb = orbitMarginZ(S, xl, false), z = zt + (zb - zt) * v;
    var swell = Math.sin(Math.PI * v) * Math.pow(Math.sin(Math.PI * Math.min(1, 0.2 + 0.8 * u)), 0.8) * (1 - u * u * u);
    var y = orbitBed(S, S.cx + xl, z, true) - S.film - Math.min(0.3 * w, 0.6 * S.margin_t) * swell;
    P.push([side * (S.cx + xl), y, z]);
  }
  for (i = 0; i < n; i++) for (j = 0; j < m; j++) { var a = i * (m + 1) + j; F.push([a, a + m + 1, a + m + 2]); F.push([a, a + m + 2, a + 1]); }
  return { P: P, F: oFacing(P, F, [side * S.cx, S.cy, S.cz]) };
}


/* the sockets carved into the head's grid. pos: the grid's points (three's frame: x, up, toward the viewer; orbit's
   y is -pos.z). Sets each eye's opening frame for the painting (the curves drawn in 2D keep their shape and land on
   the carved lids: E.ox, E.oz its centre, E.k its size against the 2D frame's RX) and returns the patches */
/* ---- the nose as a solid (John 2026-11-20: "fix the mouth and nose"). It had been a height field pushed forward out of
   the face, so it had no underside: the tip ran straight back into the lip, the wings were a smeared band across the face
   and the nostrils were only paint. Now it is built like the eye: measured from the head (the nasion, the subnasale, the
   eye spacing), with life sizes scaled to it (Farkas' adult female norms), as a solid: the bridge, the tip's two domes,
   the wings (alae), the columella and two nostrils cut up into it, blended into the face softly over the bridge and
   sharply at the wings' crease. The head's own grid is laid on it: each point is carried along the ray from a point
   inside the nose out to the solid's surface, then the points are relaxed over that surface. So the grid's rings and
   columns run on round the tip and under it, into the nostrils, with no pole and no point added; and the sockets and the
   mouth, carved after, see the nose as part of the head. ---- */
var NOSE_LIFE = {
  head_h: 219,          // mm, chin to crown (the eye's millimetre too: ORBIT_LIFE)
  tip: 0.375,           // sn-prn, how far the tip stands out from the subnasale, in nasal heights n-sn (19.0 of 50.6 mm)
  tip_up: 0.16,         // the pronasale's height over the subnasale, in nasal heights
  alar: 0.98,           // al-al, the wings' width, against the intercanthal width en-en (31.4 against 31.8 mm)
  rise: 15,             // degrees the columella rises from the subnasale (a nasolabial angle of about 105)
  dome_r: 5.4, dome_dx: 3.1,          // the tip's two domes (the lower lateral cartilages), mm
  radix: 1.2,           // the bridge's front over the plain face at the nasion, mm
  supratip: 1.3,        // the supratip break: the bridge's line passes this far behind the tip, mm
  ridge: [5.6, 4.4, 5.2],             // the bridge's rounding (half-width of its rounded top) at the radix, the middle, the supratip, mm
  side: [1.0, 0.95, 0.85],             // and the slope of its side walls there (depth per width)
  base: [0.8, 0.62, 4.0],             // the base of the nose seen from below (the lobule and the wings' floor): its half-width short of
                                      // the wings' (mm), its half-length in tip protrusions, its half-height (mm)
  ala: [4.2, 9.5, 4.6],               // the wing's bulge, an ellipsoid's half-axes across, along, up, mm
  columella_r: 2.6,     // mm (about 6 mm wide, flaring at its foot)
  nostril: [1.75, 5.0, 3.4]            // the nostril's opening and its depth up into the nose, half-axes, mm
};
Object.assign(NOSE_LIFE, {"ridge": [3.2, 3.0, 4.4], "side": [2.0, 2.1, 1.6], "ala": [3.6, 9.5, 4.6]});
Object.assign(NOSE_LIFE, {"scale": 0.8, "nostril": [1.75, 5.0, 3.4]});
/* face flow (apply-face-flow.py) */ Object.assign(NOSE_LIFE, {"ridge": [4.2, 3.4, NOSE_LIFE.ridge[2]], "side": [1.2, 1.28, NOSE_LIFE.side[2]]});      // (the bridge an hourglass on a pyramid: face flow, apply-face-flow.py)
function warpInv(w) { var lo = -0.2, hi = 1.2; for (var k = 0; k < 50; k++) { var m = (lo + hi) / 2; if (FACE_WARP(m) < w) lo = m; else hi = m; } return (lo + hi) / 2; }
function nSmin(a, b, k) { var h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * 0.25; }
function nEll(x, y, z, rx, ry, rz) {
  var k0 = Math.sqrt(x * x / (rx * rx) + y * y / (ry * ry) + z * z / (rz * rz)), k1 = Math.sqrt(x * x / (rx * rx * rx * rx) + y * y / (ry * ry * ry * ry) + z * z / (rz * rz * rz * rz));
  return k1 < 1e-12 ? -Math.min(rx, ry, rz) : k0 * (k0 - 1) / k1;
}
// a tapered capsule from a (radius ra) to b (rb), its section sx times wider across than deep
function nCone(x, y, z, a, b, ra, rb, sxa, sxb) {
  var ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], l2 = ux * ux + uy * uy + uz * uz;
  var t = clamp(((x - a[0]) * ux + (y - a[1]) * uy + (z - a[2]) * uz) / l2, 0, 1), sx = lerp(sxa, sxb, t);
  var dx = (x - a[0] - ux * t) / sx, dy = y - a[1] - uy * t, dz = z - a[2] - uz * t;
  return Math.sqrt(dx * dx + dy * dy + dz * dz) - lerp(ra, rb, t);
}
// rotate (x, y, z) about the vertical by yaw, then about the x axis by pitch (radians)
function nRot(x, y, z, yaw, pitch, o) {
  var c = Math.cos(yaw), s = Math.sin(yaw), x1 = c * x - s * y, y1 = s * x + c * y;
  c = Math.cos(pitch); s = Math.sin(pitch); o[0] = x1; o[1] = c * y1 - s * z; o[2] = s * y1 + c * z; return o;
}

/* the nose's solid from the head's measure (zSn, zN, ySn, yN: the subnasale and the nasion on the plain face's middle line)
   and the plain face's height field faceY(x, z): its signed distance D(x, y, z) in orbit.py's frame (model units, > 0
   outside) and its parts. Kept apart from the grid so it can be drawn and checked on its own. */
function noseSolid(zSn, zN, ySn, yN, faceY) {
  var NL = NOSE_LIFE, mm = HH / NL.head_h, sx = P.sex || 0, L = zN - zSn;
  // 2. the nose from those (model units)
  var np = P.noseProj, nw = P.noseWidth * (1 + 0.1 * sx), tb = 0.85 + 0.15 * P.tipBall, nos = Math.sqrt(Math.max(0.2, P.nostrils));
  var Tp = NL.tip * L * (0.6 + 0.4 * np) * (1 + 0.12 * sx), zPrn = zSn + NL.tip_up * L + 0.6 * P.noseLen * HH, yPrn;
  // (the tip's reach is held to the wings' width: a narrow nose cannot carry a tip as far out as a wide one, or its ball stands
  // off the base on a stalk)
  var Tp0 = Tp, aH0 = 0.5 * NL.alar * P.eyeSpacing * HH * nw;
  // (Goode: the tip's projection from the alar crease is a set share g of the nasion-to-tip length; solved for the tip's
  // reach from the subnasale, with the crease where the wing meets the cheek and the nasion where the bridge starts)
  (function () { var g = 0.55, fc = (0.32 - 0.5) * aH0, fn = -(yN - NL.radix * np * mm - ySn), H = (zN - zSn) - (zPrn - zSn);
    var A = 1 - g * g, Bq = -2 * (fc - g * g * fn), Cq = fc * fc - g * g * (fn * fn + H * H);
    Tp = (-Bq + Math.sqrt(Math.max(0, Bq * Bq - 4 * A * Cq))) / (2 * A); })();
  yPrn = ySn - Tp;
  var rise = Math.tan(NL.rise * Math.PI / 180);
  // the tip's domes
  // (their size from the bridge, not a length of its own: the bridge over the tip is a wedge, its crest rounded (half-width w,
  // so a crest of radius w / s) and its walls falling away at slope s. The tip is the ball that sits in that wedge: touching
  // both walls and standing proud of the bridge's line by the supratip break p. A circle touching both walls of a wedge of
  // half-angle th (tan th = 1 / s) has its front r (1 / sin th - 1) behind the wedge's point, which lies s w in front of the
  // crest, so r = (s w - p) / (sqrt(1 + s^2) - 1): a wider or blunter bridge carries a bigger tip, steeper walls a smaller.
  // That r is the tip's half-width over both domes; each dome's radius and its offset split it as the cartilages do.)
  var sT = NL.side[2] / (0.85 + 0.15 * nw), wT = NL.ridge[2] * nw * mm;
  var rEnv = Math.max(4.5 * mm, (sT * wT - NL.supratip * mm) / (Math.sqrt(1 + sT * sT) - 1)) * (0.7 + 0.3 * P.tipBall) * (1 + 0.1 * sx);
  var rT = rEnv * NL.dome_r / (NL.dome_r + NL.dome_dx), dxT = rEnv - rT, domeY = yPrn + rT;
  if (1) { rEnv *= Tp / Tp0; rT *= Tp / Tp0; dxT *= Tp / Tp0; domeY = yPrn + rT; }
  // (and its height to the base: the floor under the nose may rise to the tip by no more than a set share of the wings' width
  // at the break, so from the front the base is seen edge on, one line, and the ball sits in the lobule instead of over it)
  zPrn = nSmin(zPrn, zSn + rT + 2.0 * mm + 0.11 * aH0 * (Tp - rT) / clamp(Tp - rEnv, 0.55 * Tp, 0.75 * Tp), 1.0 * mm);
  // the bridge's line in profile, the radix to the supratip (his with a hump over the rhinion)
  var zRad = zN, yRad = yN - NL.radix * np * mm, zSup = zPrn + 0.14 * L, ySup = yPrn + 1.3 * mm;
  /* brow arc (apply-brow-arc.py): head */ var uHB = -0.6 * 1.1 / RX, aHB = browArcMM(uHB), xHB = P.eyeSpacing * HH + uHB * RX, zHB = 0.525 * HH + EYE_LIFT + (aHB[0] - aHB[1]) * mm + P.browHeight - 0.06 * sx;      // (the brow's head: its lower inner corner, where the dorsal line runs into it)
  var hump = (1.4 * sx - 0.25) * mm * (0.7 + 0.3 * np);
  // the base, from below: the lobule and the wings' floor, wide at the wings, narrowing to the tip, its floor rising forward
  var alarHalf = 0.5 * NL.alar * P.eyeSpacing * HH * nw;
  var bR = [alarHalf - NL.base[0] * mm, NL.base[1] * Tp, NL.base[2] * mm], bC = [0, ySn - 0.48 * Tp, zSn + NL.base[2] * mm + 0.48 * Tp * rise * 0.55];
  var aR = NL.ala.map(function (r) { return r * mm * (0.85 + 0.15 * nw); }), aC = [alarHalf - aR[0], ySn - 0.42 * Tp, zSn + 5.6 * mm];
  var rC = NL.columella_r * mm * (0.9 + 0.1 * nw), cA = [0, ySn - 1.0 * mm, zSn + 2.6 * mm], cB = [0, domeY + 0.2 * rT, zPrn - 0.55 * rT];
  var nR = NL.nostril.map(function (r, q2) { return r * mm * (q2 === 2 ? 1 : nos); });
  var nC = [0.5 * (1.25 * rC + aC[0] - 0.55 * aR[0]) + 0.1 * mm, ySn - 0.42 * Tp, 0];
  nC[2] = bC[2] - bR[2] + 0.55 * nR[2] + (bC[1] - nC[1]) * Math.tan(12 * Math.PI / 180);
  var S = { mm: mm, zSn: zSn, zN: zN, L: L, ySn: ySn, yN: yN, Tp: Tp, zPrn: zPrn, yPrn: yPrn, alarHalf: alarHalf,
            measured: { nasal_height_mm: L / mm, tip_mm: Tp / mm, alar_width_mm: 2 * alarHalf / mm } };
  // 3. the solid: its signed distance (model units, > 0 outside), the face's as its depth in front of the plain face
  var Q = [0, 0, 0], kNos = 2.2 * mm, bPitch = 12 * Math.PI / 180, aPitch = 18 * Math.PI / 180, nYaw = 17 * Math.PI / 180, nPitch = 14 * Math.PI / 180;
  // the lower third from contours: in the floor's frame (v forward along the floor from the subnasale, s up off it), each height s
  // has one outline, a half-width W(v, s): the lobule's (rounded at its front) plus the wing's bulge, which rises and falls along v
  // and fades up into the side wall with no slope at either end, so the wing's grooves are drawn into the outline instead of
  // being the crease of two solids joined
  var CT = {"wallr": 0.28, "rf0": 0.1, "rf1": 0.8, "dwall": 0.6, "uf": 0.78, "u1": 0.62, "up": 0.5, "hsh": 0.23, "dw": 0.2, "wfoot": 0.28, "wwaist": 0.2, "vwaist": 0.45, "clang": 35, "nback": 0.14, "vtop": 0.85, "cshow": 3.0, "show": 2.0, "hwr": 0.97, "wr": 0.52, "wm": 1, "ncol": 0.3, "wall": 3.0, "nlen": 0.25, "nmid": 0.37, "ang": 8, "off": 1.0, "sm": 0.25, "und": 0.6, "n": 2.0, "Hw": 0.3, "Hs": 0.42, "pz": 0.5, "pv": 0.35, "va": 0.44, "lean": 0.146, "la": 0.63, "lb": 1.0, "t0": 5.0, "t1": 6.5, "ts": 5.0, "vf": 0.97, "rec": 0.8, "s0": 0.2, "cap": 0.35, "aw": 1.12, "kfl": 3.0}, cPh = Math.min(90 * Math.PI / 180, Math.atan2(Math.max(0, zPrn - rT - CT.show * mm - zSn), Tp0 - rT) + 3 * Math.PI / 180),      // (the floor runs from the wings' base to the tip's underside, less the columella's show, so the line under the nose follows where this nose's tip sits)
       cC = Math.cos(cPh), cS = Math.sin(cPh), cHw = CT.hwr * alarHalf,      // (the wing's height and its length along the floor are shares of its own width: one oval, scaled with the nose)
       cHs = CT.Hs * L;
  /* brow arc (apply-brow-arc.py): lowbridge */ CT.wr = 0.65; CT.wm = 1;
  function lobW(v, s) {
    var sM = CT.sm * cHw, q = clamp(s / cHw, 0, 1), qq = s < sM ? CT.und * (sM - s) / sM : Math.min(1, (s - sM) / (cHw - sM)), gA = Math.pow(Math.max(0, 1 - Math.pow(qq, CT.n)), CT.pz);
    var va = (CT.va - CT.lean * q) * alarHalf, e = clamp(v < va ? (v - va) / (CT.lb * alarHalf) : (v - va) / (CT.la * alarHalf), -1, 1);
    var lobe = Math.pow(0.5 + 0.5 * Math.cos(Math.PI * e), CT.pv);
    var Tw = lerp(CT.t0, CT.t1, sm(0, CT.ts * mm, s)) * (rEnv / (NL.dome_r + NL.dome_dx)) * (1 - sm(0.5 * cHs, cHs, s));
    var vf = CT.vf * Tp - CT.rec * Math.max(0, s - CT.s0 * L), vc = vf - CT.cap * Tp;
    var cap = v > vc ? Math.sqrt(Math.max(0, 1 - Math.pow((v - vc) / (vf - vc), 2))) : 1;
    return Tw * cap + Math.max(0, alarHalf * CT.aw - Tw) * gA * lobe;
  }
  // the middle of the base (the columella and the infratip lobule), by the base view's proportions: the base's length from
  // the subnasale to the tip splits 2 : 1 at the columella's break, the nostrils beside the columella and the lobule ahead
  // of it; the columella is an hourglass, flared at its foot, narrowest about halfway up (about a fifth of the wings' width)
  // and widening into the lobule, which is a share of the ball's width; in profile it hangs below the wings' rims by the
  // columella's show and turns up at the break by the columella-lobule angle into the tip
  var vBr = Math.min(clamp(Tp - rEnv, 0.55 * Tp, 0.75 * Tp), 0.8 * alarHalf), wFt = CT.wfoot * alarHalf, wWs = CT.wwaist * alarHalf, wLb = Math.max(wWs, CT.vtop * rEnv), vWs = CT.vwaist * vBr;
  function vHalf(v) { return v < vWs ? lerp(wFt, wWs, sm(0, vWs, v)) : lerp(wWs, wLb, sm(vWs, vBr, v)); }
  function lobD(ax, y, z) {
    var v = -(y - ySn) * cC + (z - zSn) * cS, s = (z - zSn) * cC + (y - ySn) * cS - CT.off * mm, h = 0.25 * mm;
    // (the line under the nose from the front, traced as a wave: lowest at the middle (the columella's show under the rims), rising
    // on a cosine to the top of each nostril's arch halfway out to the wing, then falling on a sine to the wing's foot. Both
    // depths are shares of the wing's width, so the wave keeps its shape on any nose.)
    var bA = alarHalf * CT.aw, bE = 1 - CT.wallr * alarHalf / bA, bP = 0.5 * (vHalf(v) / bA + bE), bu = ax / bA, bc = Math.cos(0.5 * Math.PI * Math.min(1, bu / bP)), bt = clamp((bu - bP) / (bE - bP), 0, 1), bs = Math.sqrt(1 - Math.sqrt(1 - bt * bt));      // (the arch's top midway between the columella's edge and the inside of the wing's wall; from there out a quarter of an ellipse, level at the arch and upright at the wall, so the line drops in a short steep turn where the wing comes down to its foot)
    // (in depth the line is the rim's own curve in space, not one section pushed straight back: the wing's foot is low where it
    // stands on the face and the rim climbs as it comes forward to the arch, so only the back of the wing comes down)
    var bR = 1 - sm(CT.rf0 * Tp, CT.rf1 * vBr, v) + 0.8 * sm(CT.rf1 * vBr, vBr, v);
    var bDrop = bu < bP ? (CT.hsh * alarHalf * sm(-0.05 * Tp, 0.3 * Tp, v) - Math.tan(CT.clang * Math.PI / 180) * Math.max(0, v - vBr) * sm(vHalf(v) + 1.6 * mm, vHalf(v) - 0.6 * mm, ax)) * bc * bc : CT.dwall * CT.wallr * alarHalf * bs * bs * bR;
    var sO = s + CT.dwall * CT.wallr * alarHalf * bR;      // (the wing's own outline comes down with its foot, so the whole wall drops, not a thin keel under it)
    var W = lobW(v, sO), Wv = (lobW(v + h, sO) - lobW(v - h, sO)) / (2 * h), Ws = (lobW(v, sO + h) - lobW(v, sO - h)) / (2 * h);
    var f = (ax - W) / Math.min(4, Math.sqrt(1 + Wv * Wv + Ws * Ws));
    var d = -nSmin(-f, s + bDrop, CT.kfl * mm);
    return Math.max(d, v - (CT.vf * Tp - CT.rec * Math.max(0, s - CT.s0 * L)), s - cHs);
  }
  var W4 = {"off": 1.0, "tilt": 3.0, "show": 0.17, "colw": 0.2, "wback": 0.68, "wfront": 1.1, "lean": 0.4, "pf": 1.8, "kball": 0.9, "kbase": 3.0, "top": 0.5, "kjoin": 5.0, "wc": 0.32, "wl": 0.5, "wh": 0.5, "wp": 0.5, "arch": 0.06, "kw": 2.0, "wall": 0.32, "ncol": 0.5, "nb": 0.12, "nh": 1.3, "kwb": 3.0, "nf": 1.0, "goode": 0.55, "showmm": 3.0, "knos": 2.2, "archf": 1, "tear": 0.5, "tback": 1.15, "kcr": 4.2, "wasw": 1, "kflo": 3.2, "tipb": 0, "cbox": 1, "blg": 2.0, "blc": 0.3, "blw": 0.35, "cres": 1, "cf0": 0.0, "cf1": 0.75, "ctp": 0.5, "cwp": 1.2, "chb": 1.8, "chf": 0.6, "cgr": 0.3};
  /* brow arc (apply-brow-arc.py): tip */ Object.assign(W4, {"kball": 0.5, "kjoin": 3.5, "kbase": 3.0, "lean": 0.4, "blg": 5.0, "blc": 0.45, "blw": 0.6, "ctp": 0.3, "chf": 0.9, "chb": 1.4});      // (the tip in planes, carrying on the bridge's chisel: apply-brow-arc.py)
  var hP = zPrn - zSn, tanB = Math.tan(Math.atan2(Math.max(0, hP - rT - 2.0 * mm - W4.off * mm), Tp0 - rT) + W4.tilt * Math.PI / 180);
  var fBr = vBr, uBr = W4.off * mm + fBr * tanB;
  var wC = W4.wc * alarHalf, wRf = W4.wl * alarHalf, wRu = W4.wh * alarHalf, wT = alarHalf - lerp(W4.wback * alarHalf, W4.wfront * rEnv, sm(0, Tp, wC));
  function parts(x, y, z, o) {
    var ax = Math.abs(x);
    // the bridge: its line in profile, a rounded top of half-width w and side walls of slope s either side
    var t = clamp((z - zSup) / (zRad - zSup), -0.6, 1.6), tc = clamp(t, 0, 1);
    var yl = lerp(ySup, yRad, t) - hump * Math.sin(Math.PI * tc) + 4.2 * mm * Math.sin(Math.PI * tc) * Math.pow(tc, 1.5) - 0.6 * mm * Math.exp(-Math.pow((tc - 0.38) / 0.16, 2)) + 0 * mm * Math.exp(-Math.pow((t - 0.04) / 0.08, 2));
    var w = (tc < 0.5 ? lerp(NL.ridge[1], NL.ridge[0], sm(0.5, 1, tc)) : lerp(NL.ridge[1], NL.ridge[0], sm(0.5, 1, tc))) * nw * mm;
    // (the crest fitted to the ball: over the tip its half-width is a set share of the ball's, so a small ball has a slim
    // bridge running into it, and the middle of the bridge is never wider than that)
    var wLo = CT.wr * (0.433 ? 0.433 * alarHalf : rEnv), wMid = Math.min(NL.ridge[1] * nw * mm, CT.wm * wLo);
    w = lerp(lerp(wLo, wMid, sm(0, 0.5, tc)), NL.ridge[0] * nw * mm, sm(0.5, 1, tc));
    /* brow arc (apply-brow-arc.py): flare */ w *= 1 * (1 - 0.15 * sx); var qF = clamp((z - zRad) / Math.max(1e-6, zHB - zRad), 0, 1), wF = 0 * Math.max(0, xHB - w) * (1 - Math.sqrt(Math.max(0, 1 - qF * qF))); w += wF;      // (above the radix the dorsal lines part and curve out into the brows' heads, a quarter ellipse: upright at the radix, level at the brow)
    var sl = lerp(lerp(NL.side[2], NL.side[1], sm(0, 0.5, tc)), NL.side[0], sm(0.5, 1, tc)) / (0.85 + 0.15 * nw) * lerp(0.75, 1, sm(0, 0.6, tc));
    // (past the wings' inner edge the side wall turns back faster, so it meets the cheek instead of running on across it)
    var bk = Math.max(0, ax - lerp(0.6 * alarHalf, 8 * mm, sm(0.2, 0.9, tc)));
    var dD = (yl + browChisel(ax, w, sl, mm) + 0.09 * Math.pow(Math.max(0, bk - wF), 2) / mm - y) / Math.sqrt(1 + sl * sl);      /* brow arc (apply-brow-arc.py): the chisel */
    dD = -nSmin(-dD, -((zPrn - 0.5 * mm) - z), 5.5 * mm);      // (the bridge ends in the tip)
    // ---- the lower nose as a sculptor blocks it: one wedge (its bottom plane tilted up toward the tip, its sides leaning in
    // as they rise, its front the lobule falling from the tip to the columella's break), the ball as the wedge's rounded end,
    // a crescent wing on each side of it whose back runs into the cheek, and the nostrils carved last into the bottom plane.
    // (f forward of the subnasale, u up from it) ----
    var f = ySn - y, u = z - zSn;
    var uB = W4.off * mm + f * tanB;
    /* brow arc (apply-brow-arc.py): gull */ var gC = W4.colw * alarHalf, gT = clamp((ax - gC) / (alarHalf - gC), 0, 1); uB += (3 * Math.sin(Math.PI * Math.pow(gT, 0.6)) - 0 * sm(0.55, 1, gT)) * mm;
    var colW = W4.colw * alarHalf;
    var hang = (W4.showmm ? W4.showmm * mm : W4.show * alarHalf) * sm(-0.05 * Tp, 0.25 * Tp, f) * (1 - sm(fBr, fBr + 0.4 * (Tp - fBr), f)) * sm(colW + 1.2 * mm, colW - 0.6 * mm, ax);
    var ub = uB - hang;
    var Wb = lerp(W4.wback * alarHalf, W4.wfront * rEnv, sm(0, Tp, f)), W = Wb - W4.lean * Math.max(0, u - uB);
    var eS = (ax - W) / Math.sqrt(1 + W4.lean * W4.lean);
    var q = clamp((hP - u) / Math.max(1e-6, hP - uBr), 0, 1.6), fF = Tp - (Tp - fBr) * Math.pow(q, W4.pf);
    var eF = (f - fF) * 0.8, eB = ub - u;
    var dL = -nSmin(-eS, -eF, W4.kball * rEnv);
    dL = -nSmin(-dL, -eB, W4.kbase * mm);
    dL = -nSmin(-dL, -(u - (hP + W4.top * rEnv)), 3 * mm);
    var dN = nSmin(dD, dL, W4.kjoin * mm);
    // the wing: a sail on the wedge's side, its outline an arc from the cheek round to the lobule, thickest at its foot, its
    // lower rim arched up between its two ends
    var ef = (f - wC) / wRf, uBw = uB + W4.arch * alarHalf * Math.max(0, 1 - ef * ef) * (W4.archf ? (1 - sm(0.0, 0.8, ef)) : 1);
    var uw = Math.max(0, u - uBw) / wRu, r2 = ef * ef + uw * uw;
    var X = W + wT * Math.pow(Math.max(0, 1 - r2), W4.wp);
    var dW = -nSmin(-(ax - X) * 0.7, -(Math.sqrt(r2) - 1) * Math.min(wRf, wRu) * 0.6, W4.kw * mm);
    var Tt = 0;
    if (W4.cres) {
      // (the wing as a crescent: thickest at its base by the cheek, tapering forward until it runs into the lobule's side;
      // its height falls from back to front, its cross-section eases off gently, and a shallow groove marks its top edge)
      var cf0 = W4.cf0 * alarHalf, cf1 = W4.cf1 * Tp, tc = clamp((f - cf0) / Math.max(1e-6, cf1 - cf0), 0, 1);
      var Wbc0 = lerp(W4.wback * alarHalf, W4.wfront * rEnv, sm(0, Tp, cf0));
      Tt = (alarHalf - Wbc0) * Math.pow(1 - tc, W4.ctp) * sm(cf0 - 0.4 * alarHalf, cf0, f);
      Tt += W4.blg * mm * Math.exp(-Math.pow((tc - W4.blc) / W4.blw, 2)) * sm(cf0 - 0.4 * alarHalf, cf0, f);   // (the alar lobule: the widest point, al)
      var Hc = wRu * lerp(W4.chb, W4.chf, tc), vc = Math.max(0, u - uBw) / Hc;
      var gv = Math.pow(Math.max(0, 1 - vc * vc), W4.cwp) * lerp(0.65, 1, sm(0, 0.5, vc));
      var gr = W4.cgr * lerp(3, 1, sm(0, 0.7, tc)) * mm * Math.exp(-Math.pow((vc - 1) / 0.22, 2)) * (1 - sm(0.6, 1.0, tc)) * sm(cf0 - 0.4 * alarHalf, cf0, f);
      X = W + Tt * gv - gr;
      dW = -nSmin(-(ax - X) * 0.7, -(W - 0.5 * mm - ax), 1.0 * mm);   // (only the shell outside the wedge's side)
      if (W4.cbox) {      // (and only where the wing is: below its top and behind its front, so where the wedge's sides meet high up
        // the shell's two bounds don't both fall to zero and leave a sheet of near-surface out in front of the bridge)
        dW = -nSmin(-dW, -(u - uBw - Hc), 1.0 * mm); dW = -nSmin(-dW, -(f - cf1 - 1.0 * mm), 1.0 * mm); }
    }
    dW = -nSmin(-dW, -(uBw - u), W4.kbase * mm);
    /* brow arc (apply-brow-arc.py): lobule */ { var aRx = 4.5 * mm, aRf = 8 * mm, aRu = 5 * mm, aF0 = 0.35 * alarHalf, aU0 = W4.off * mm + aF0 * tanB - -2 * mm + aRu, aC = Math.cos(20 * Math.PI / 180), aS = Math.sin(20 * Math.PI / 180), aDf = f - aF0, aDu = u - aU0, aL = aDf * aC + aDu * aS, aH = -aDf * aS + aDu * aC, aX = ax - (alarHalf - aRx - 0.4 * Math.max(-aRf, aL)), aE = Math.sqrt(aX * aX / (aRx * aRx) + aL * aL / (aRf * aRf) + aH * aH / (aRu * aRu)); dW = (aE - 1) * Math.min(aRx, aRf, aRu) * 0.9; }      // (the wing as a solid lobule: apply-brow-arc.py)
    o[0] = dN; o[1] = dW;
    // the nostril: a bean in the bottom plane between the columella and the wing's wall, domed up into the nose
    var fN0 = W4.nb * Tp, fN1 = W4.nf * fBr, hl = 0.5 * (fN1 - fN0), fNc = 0.5 * (fN0 + fN1);
    var Wb1 = W - 0 * mm, Xo = Wb1 + (W4.cres ? Tt : wT * Math.pow(Math.max(0, 1 - ef * ef), W4.wp)) - W4.wall * alarHalf;
    var xi = colW + W4.ncol * mm, hw = Math.max(0.6 * mm, 0.5 * (Xo - xi)), xc = 0.5 * (xi + Xo), ns = u - uB, nHn = nR[2] * W4.nh;
    // (teardrop: wide at the back by the alar base, narrowing toward the tip with its inner edge kept along the columella,
    // so the long axis leans in toward the tip)
    var tN = clamp((f - fN0) / Math.max(1e-6, fN1 - fN0), 0, 1);
    if (W4.tear) { var hwT = hw * lerp(W4.tback, W4.tear, Math.pow(tN, 1.3)); xc = lerp(xc, xi + hwT, tN); hw = Math.max(0.5 * mm, hwT); }
    var nE = Math.sqrt(Math.pow((ax - xc) / hw, 2) + Math.pow((f - fNc) / hl, 2) + Math.pow(Math.max(0, ns) / nHn, 2));
    o[2] = (nE - 1) * Math.min(hw, hl, nHn) * 0.8; o[3] = ns - 0.35 * nHn;
    return o;
  }
  // the whole nose scaled about the face (John: "shrink the whole nose"): across and out from the plain face by NL.scale, its
  // height (nasion to subnasale, measured on the face) unchanged, so every ratio inside it holds
  var sc = NL.scale || 1;
  function partsS(x, y, z, o) {
    if (sc === 1) return parts(x, y, z, o);
    var f0 = faceY(0, z); if (f0 === null) f0 = ySn;
    parts(x / sc, f0 + (y - f0) / sc, z, o); o[0] *= sc; o[1] *= sc; o[2] *= sc;
    // (the underside of the tip runs to the columella along one straight line: the nose is cut by that plane in the middle,
    // where the lobule and columella are, and the cut is pushed away at the sides so the wings keep their own shape)
    if (0) {
      var uA = [Tp, zPrn - zSn + 1.0 * mm], uB = [0.45 * Tp, -2.0 * mm], uD = [uA[0] - uB[0], uA[1] - uB[1]], uL = Math.sqrt(uD[0] * uD[0] + uD[1] * uD[1]);
      var dp = ((ySn - y) - uB[0]) * uD[1] / uL - ((z - zSn) - uB[1]) * uD[0] / uL;
      var uu = clamp(((ySn - y) - uB[0]) / (uA[0] - uB[0]), 0, 1); dp += 0 * mm * 4 * uu * (1 - uu) * uD[0] / uL;
      var gz = sm(-11.0 * mm, -10.0 * mm, z - zSn) * (1 - sm(uA[1] - 1.0 * mm, uA[1] + 3.0 * mm, z - zSn));
      dp -= 12 * mm * (1 - gz) + 12 * mm * sm(1.25 * rEnv, 1.25 * rEnv + 3.0 * mm, Math.abs(x));
      o[0] = -nSmin(-o[0], -dp, 2.0 * mm); o[1] = -nSmin(-o[1], -dp, 2.0 * mm);
    }
    return o;
  }
  var PT = [0, 0, 0, 0];
  function D(x, y, z) {
    var fy = faceY(x, z), dF = fy === null ? 1 : fy - y;
    if (Math.abs(x) > 26 * mm || z < zSn - 12 * mm || z > zN + 12 * mm) return dF;
    partsS(x, y, z, PT);
    /* face flow (apply-face-flow.py): fade */ var upF = Math.max(0, z - (zN + 3 * mm)); PT[0] += 0.35 * upF * upF / mm;      // (the bridge sinks into the glabella: apply-face-flow.py)
    var dN = nSmin(PT[0], PT[1], 3.0 * mm);
    // (onto the face: softly over the bridge, softer still where the columella and the floor meet the lip, crisply in the
    // wing's crease above and behind it)
    var wa = sm(2.5 * mm, -0.5 * mm, PT[1] - PT[0]) * sm(zSn + 0.5 * mm, zSn + 3.0 * mm, z) * 1;
    var kf = lerp(lerp(3.2 * mm, 4 * mm, sm(zSn + 4 * mm, zSn + 12 * mm, z)) * lerp(1, 0.4, sm(zSn + 0.5 * L, zSn + 0.85 * L, z)), 4.2 * mm, wa);      // (and tighter up between the eyes, clear of the inner corners)
    var d = nSmin(dF, dN, kf);
    return -nSmin(-d, PT[2], kNos);
  }
  S.D = D; S.parts = partsS; S.nR = nR;
  return S;
}

function buildNose(pos) {
  function gp(k) { return [pos[k * 3], -pos[k * 3 + 2], pos[k * 3 + 1]]; }       // (x, y toward the back, z up)
  var NL = NOSE_LIFE, mm = HH / NL.head_h, sx = P.sex || 0, mid = NS >> 1, i, j, k;
  // 1. measure the plain face (the head without a nose) along the middle: the subnasale where the face's philtrum starts,
  // the nasion as the deepest point between the eyes
  var zSn = warpInv(0.345) * HH, zEye = 0.525 * HH + EYE_LIFT + (P.socket ? P.lift : 0), prof = [];
  for (j = 0; j < NR; j++) { var q = gp(j * NS + mid); if (q[1] < 0) prof.push(q); }
  function profY(z) { for (var a = 1; a < prof.length; a++) if (prof[a][2] >= z) { var p0 = prof[a - 1], p1 = prof[a], t = (z - p0[2]) / Math.max(1e-9, p1[2] - p0[2]); return lerp(p0[1], p1[1], t); } return prof[prof.length - 1][1]; }
  var zN = zEye + 8 * mm, yDeep = -Infinity;
  for (var z = zEye + 2 * mm; z <= zEye + 22 * mm; z += 0.25 * mm) { var yy = profY(z); if (yy > yDeep) { yDeep = yy; zN = z; } }
  var L = zN - zSn, ySn = profY(zSn), yN = profY(zN);
  // the plain face as a height field y(x, z), rasterised from the grid's triangles round the nose
  var hR = 0.004, X0 = -Math.round(32 * mm / hR) * hR, RW = 2 * Math.round(32 * mm / hR) + 1, Z0 = zSn - 16 * mm, Z1 = zN + 14 * mm, RH = Math.ceil((Z1 - Z0) / hR) + 1;
  var R = new Float32Array(RW * RH).fill(Infinity);
  function tri(a, b, c) {
    var minx = Math.max(0, Math.floor((Math.min(a[0], b[0], c[0]) - X0) / hR)), maxx = Math.min(RW - 1, Math.ceil((Math.max(a[0], b[0], c[0]) - X0) / hR));
    var minz = Math.max(0, Math.floor((Math.min(a[2], b[2], c[2]) - Z0) / hR)), maxz = Math.min(RH - 1, Math.ceil((Math.max(a[2], b[2], c[2]) - Z0) / hR));
    var d = (b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2]); if (Math.abs(d) < 1e-14) return;
    for (var jj = minz; jj <= maxz; jj++) for (var ii = minx; ii <= maxx; ii++) {
      var x = X0 + ii * hR, z = Z0 + jj * hR;
      var w1 = ((x - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (z - a[2])) / d, w2 = ((b[0] - a[0]) * (z - a[2]) - (x - a[0]) * (b[2] - a[2])) / d, w0 = 1 - w1 - w2;
      if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;
      var y = w0 * a[1] + w1 * b[1] + w2 * c[1], kk = jj * RW + ii; if (y < R[kk]) R[kk] = y;
    }
  }
  for (j = 0; j < NR - 1; j++) for (i = 0; i < NS; i++) {
    var a = gp(j * NS + i); if (a[1] > 0 || a[2] < Z0 - 0.1 || a[2] > Z1 + 0.1 || Math.abs(a[0]) > -X0 + 0.1) continue;
    var b = gp(j * NS + (i + 1) % NS), c = gp((j + 1) * NS + i), d = gp((j + 1) * NS + (i + 1) % NS);
    if (b[1] > 0 || c[1] > 0 || d[1] > 0) continue;
    tri(a, b, c); tri(b, d, c);
  }
  function faceY(x, z) {
    x = Math.abs(x);      // (read on one half, so the two sides mirror exactly)
    var fx = (x - X0) / hR, fz = (z - Z0) / hR;
    if (fx < 0 || fz < 0 || fx > RW - 1.001 || fz > RH - 1.001) return null;
    var ii = Math.floor(fx), jj = Math.floor(fz), tx = fx - ii, tz = fz - jj, o = jj * RW + ii;
    var v = R[o] * (1 - tx) * (1 - tz) + R[o + 1] * tx * (1 - tz) + R[o + RW] * (1 - tx) * tz + R[o + RW + 1] * tx * tz;
    return isFinite(v) ? v : null;
  }
  var S = noseSolid(zSn, zN, ySn, yN, faceY), D = S.D, parts = S.parts, nR = S.nR, PT = [0, 0, 0, 0];
  S.raster = { R: R, X0: X0, Z0: Z0, hR: hR, RW: RW, RH: RH };
  // 4. lay the grid on it: along rays from a point inside the nose (behind the face, above the nostrils, so the
  // underside and the nostrils' roofs face it), out to the solid's surface
  var C = [0, ySn + 9 * mm, zSn + 15 * mm], n = NR * NS, moved = new Uint8Array(n), orig = new Float32Array(pos);
  var box = { x: 27 * mm, z0: zSn - 11 * mm, z1: zN + 9 * mm }, cnt = 0;
  for (j = 0; j < NR; j++) for (i = 0; i < NS; i++) {
    k = j * NS + i; var p = gp(k);
    if (p[1] > 0 || Math.abs(p[0]) > box.x || p[2] < box.z0 || p[2] > box.z1) continue;
    // (only where the nose reaches: elsewhere the solid is the face itself, and a ray could only carry the point off it)
    parts(p[0], p[1], p[2], PT); if (nSmin(PT[0], PT[1], 3.6 * mm) > 5.6 * mm) continue;
    var vx = p[0] - C[0], vy = p[1] - C[1], vz = p[2] - C[2], r0 = Math.sqrt(vx * vx + vy * vy + vz * vz); vx /= r0; vy /= r0; vz /= r0;
    // (from the point itself: the nose adds to the face, so a point of the face lies inside the solid, and walking out
    // along the ray it leaves through the nose's surface; where a nostril is cut, the point lies outside and walks in.
    // Walking in from far out instead met the brow first on the steep rays between the eyes.)
    var d0 = D(p[0], p[1], p[2]), r = r0, it = 0, dir = d0 < 0 ? 1 : -1;
    if (Math.abs(d0) < 0.005 * mm) continue;
    var lo = r0, st;
    for (; it < 400; it++) {
      st = Math.min(Math.max(0.6 * Math.abs(D(C[0] + vx * r, C[1] + vy * r, C[2] + vz * r)), 0.01 * mm), 0.6 * mm);
      var r2 = r + dir * st, d2 = D(C[0] + vx * r2, C[1] + vy * r2, C[2] + vz * r2);
      if ((dir > 0 && d2 >= 0) || (dir < 0 && d2 < 0)) { lo = r; r = r2; break; }
      r = r2; if (Math.abs(r - r0) > 28 * mm) break;
    }
    if (it >= 400 || Math.abs(r - r0) > 28 * mm) continue;
    var a1 = lo, b1 = r;      // (bisect between the last step on the point's side and the first past the surface)
    for (var bi = 0; bi < 24; bi++) { var md = (a1 + b1) / 2, dm = D(C[0] + vx * md, C[1] + vy * md, C[2] + vz * md); if ((dm < 0) === (dir > 0)) a1 = md; else b1 = md; }
    r = (a1 + b1) / 2;
    if (Math.abs(r - r0) < 0.05 * mm) continue;
    pos[k * 3] = C[0] + vx * r; pos[k * 3 + 1] = C[2] + vz * r; pos[k * 3 + 2] = -(C[1] + vy * r); moved[k] = 1; cnt++;
  }
  // 5. relax: the points spread over the new surface as they were spread over the face (each neighbour weighted by
  // the grid's own spacing there), held on the surface by a Newton step along the solid's gradient
  var act = new Uint8Array(n);
  for (j = 2; j < NR - 2; j++) for (i = 2; i < NS - 2; i++) {
    var hit = 0; for (var dj = -4; dj <= 4 && !hit; dj++) for (var di = -4; di <= 4; di++) if (moved[(j + dj) * NS + i + di]) { hit = 1; break; }
    if (hit) { var pk = gp(j * NS + i); if (Math.abs(pk[0]) < box.x - 1.5 * mm && pk[2] > box.z0 + 1.5 * mm && pk[2] < box.z1 - 1.5 * mm) act[j * NS + i] = 1; }
  }
  var list = []; for (k = 0; k < n; k++) if (act[k]) list.push(k);
  function od(a2, b2) { var dx = orig[a2 * 3] - orig[b2 * 3], dy = orig[a2 * 3 + 1] - orig[b2 * 3 + 1], dz = orig[a2 * 3 + 2] - orig[b2 * 3 + 2]; return dx * dx + dy * dy + dz * dz; }
  var W = new Float32Array(list.length * 4);
  list.forEach(function (k2, q2) { var nb = [k2 - NS, k2 + NS, k2 - 1, k2 + 1]; for (var e = 0; e < 4; e++) W[q2 * 4 + e] = 1 / Math.max(1e-10, od(k2, nb[e])); });
  var h = 0.02 * mm, tmp = new Float32Array(list.length * 3), L0 = new Float32Array(list.length * 3);
  list.forEach(function (k2, q2) {
    var nb = [k2 - NS, k2 + NS, k2 - 1, k2 + 1], sw = 0, ax = 0, ay = 0, az = 0;
    for (var e = 0; e < 4; e++) { var w2 = W[q2 * 4 + e]; sw += w2; ax += w2 * orig[nb[e] * 3]; ay += w2 * orig[nb[e] * 3 + 1]; az += w2 * orig[nb[e] * 3 + 2]; }
    L0[q2 * 3] = ax / sw - orig[k2 * 3]; L0[q2 * 3 + 1] = ay / sw - orig[k2 * 3 + 1]; L0[q2 * 3 + 2] = az / sw - orig[k2 * 3 + 2];
  });
  for (var itr = 0; itr < (typeof NOSE_ITERS !== "undefined" ? NOSE_ITERS : 14); itr++) {
    list.forEach(function (k2, q2) {
      var nb = [k2 - NS, k2 + NS, k2 - 1, k2 + 1], sw = 0, ax = 0, ay = 0, az = 0;
      for (var e = 0; e < 4; e++) { var w2 = W[q2 * 4 + e]; sw += w2; ax += w2 * pos[nb[e] * 3]; ay += w2 * pos[nb[e] * 3 + 1]; az += w2 * pos[nb[e] * 3 + 2]; }
      // (toward the neighbours' weighted mean less the offset the point had from it on the plain face: where the face is
      // unchanged the point stays put; where the nose stretched it, it spreads out evenly again)
      tmp[q2 * 3] = lerp(pos[k2 * 3], ax / sw - L0[q2 * 3], 0.55); tmp[q2 * 3 + 1] = lerp(pos[k2 * 3 + 1], ay / sw - L0[q2 * 3 + 1], 0.55); tmp[q2 * 3 + 2] = lerp(pos[k2 * 3 + 2], az / sw - L0[q2 * 3 + 2], 0.55);
    });
    list.forEach(function (k2, q2) {
      var x = tmp[q2 * 3], y = -tmp[q2 * 3 + 2], z = tmp[q2 * 3 + 1];
      for (var nt = 0; nt < 2; nt++) {
        var d0 = D(x, y, z), gx = (D(x + h, y, z) - D(x - h, y, z)) / (2 * h), gy = (D(x, y + h, z) - D(x, y - h, z)) / (2 * h), gz = (D(x, y, z + h) - D(x, y, z - h)) / (2 * h), g2 = gx * gx + gy * gy + gz * gz;
        if (g2 < 1e-8) break;
        x -= d0 * gx / g2; y -= d0 * gy / g2; z -= d0 * gz / g2;
      }
      pos[k2 * 3] = x; pos[k2 * 3 + 1] = z; pos[k2 * 3 + 2] = -y;
    });
  }
  // 5b. a last smoothing over the nose (Taubin's: a shrinking step and a growing one, so the form keeps its size), against
  // each point's offset on the plain face as the relaxing above, faded out toward the relaxed region's edge
  var ring = new Float32Array(list.length); list.forEach(function (k2, q2) { var x = gp(k2); ring[q2] = Math.min(1, Math.max(0, (box.x - 1.5 * mm - Math.abs(x[0])) / (5 * mm))) * Math.min(1, Math.max(0, (x[2] - box.z0 - 1.5 * mm) / (4 * mm))) * Math.min(1, Math.max(0, (box.z1 - 1.5 * mm - x[2]) / (4 * mm))); });
  for (var ts = 0; ts < 25; ts++) [0.5, -0.53].forEach(function (lam) {
    list.forEach(function (k2, q2) {
      var nb = [k2 - NS, k2 + NS, k2 - 1, k2 + 1], sw = 0, a3 = [0, 0, 0];
      for (var e = 0; e < 4; e++) { var w2 = W[q2 * 4 + e]; sw += w2; for (var c3 = 0; c3 < 3; c3++) a3[c3] += w2 * pos[nb[e] * 3 + c3]; }
      for (c3 = 0; c3 < 3; c3++) tmp[q2 * 3 + c3] = pos[k2 * 3 + c3] + lam * ring[q2] * (a3[c3] / sw - L0[q2 * 3 + c3] - pos[k2 * 3 + c3]);
    });
    list.forEach(function (k2, q2) { pos[k2 * 3] = tmp[q2 * 3]; pos[k2 * 3 + 1] = tmp[q2 * 3 + 1]; pos[k2 * 3 + 2] = tmp[q2 * 3 + 2]; });
  });
  // 6. the nostrils' depth, for their shade: how far up inside each one a point lies
  var hole = new Float32Array(n);
  list.forEach(function (k2) {
    var x = pos[k2 * 3], y = -pos[k2 * 3 + 2], z = pos[k2 * 3 + 1]; parts(x, y, z, PT);
    if (PT[2] < 0.35 * mm) hole[k2] = sm(0.2 * mm, -0.4 * mm, PT[2]) * sm(-0.5, 0.8, PT[3] / nR[2]);
  });
  S.hole = hole; S.list = list; S.moved = cnt; S.relaxed = list.length; S.C = C; S.plain = orig;
  return S;
}

function buildSockets(pos, eyes, plain) {
  var src = pos;
  function gp(k) { return [src[k * 3], -src[k * 3 + 2], src[k * 3 + 1]]; }
  // the head's front as a height field y(x, z), rasterised from the grid's triangles (the frontmost where two overlap)
  var hR = 0.004, X0 = -Math.round(0.372 * HH / hR) * hR, X1 = -X0, Z0 = 0.29 * HH, Z1 = 0.814 * HH, RW = 2 * Math.round(0.372 * HH / hR) + 1, RH = Math.ceil((Z1 - Z0) / hR) + 1;      // (the lattice mirrors about x = 0, so the two eyes read the same depths and carve alike)
  var R, i, j;
  function raster() {
  R = new Float32Array(RW * RH).fill(Infinity);
  function tri(a, b, c) {
    var minx = Math.max(0, Math.floor((Math.min(a[0], b[0], c[0]) - X0) / hR)), maxx = Math.min(RW - 1, Math.ceil((Math.max(a[0], b[0], c[0]) - X0) / hR));
    var minz = Math.max(0, Math.floor((Math.min(a[2], b[2], c[2]) - Z0) / hR)), maxz = Math.min(RH - 1, Math.ceil((Math.max(a[2], b[2], c[2]) - Z0) / hR));
    var d = (b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2]); if (Math.abs(d) < 1e-14) return;
    for (var jj = minz; jj <= maxz; jj++) for (var ii = minx; ii <= maxx; ii++) {
      var x = X0 + ii * hR, z = Z0 + jj * hR;
      var w1 = ((x - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (z - a[2])) / d, w2 = ((b[0] - a[0]) * (z - a[2]) - (x - a[0]) * (b[2] - a[2])) / d, w0 = 1 - w1 - w2;
      if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;
      var y = w0 * a[1] + w1 * b[1] + w2 * c[1], k = jj * RW + ii; if (y < R[k]) R[k] = y;
    }
  }
  for (j = 0; j < NR - 1; j++) for (i = 0; i < NS; i++) {
    var a = gp(j * NS + i); if (a[1] > 0 || a[2] < Z0 - 0.1 || a[2] > Z1 + 0.1) continue;
    var b = gp(j * NS + (i + 1) % NS), c = gp((j + 1) * NS + i), d = gp((j + 1) * NS + (i + 1) % NS);
    if (b[1] > 0 || c[1] > 0 || d[1] > 0) continue;
    tri(a, b, c); tri(b, d, c);
  }
  return R;
  }
  // (plain: the grid before the nose was laid on it, buildNose; the sockets' span is drawn over that, the nose added back)
  var R0 = null;
  if (plain) { src = plain; R0 = raster(); }
  src = pos; raster();
  function lookup(R, x, z) {
    x = Math.abs(x);      // (read on the x > 0 half for both eyes: the grid's triangles split each quad one way, which does not mirror)
    var fx = Math.min(RW - 1.001, Math.max(0, (x - X0) / hR)), fz = Math.min(RH - 1.001, Math.max(0, (z - Z0) / hR)), ii = Math.floor(fx), jj = Math.floor(fz), tx = fx - ii, tz = fz - jj, o = jj * RW + ii;
    return R[o] * (1 - tx) * (1 - tz) + R[o + 1] * tx * (1 - tz) + R[o + RW] * (1 - tx) * tz + R[o + RW + 1] * tx * tz;
  }
  function headY(x, z) { return lookup(R, x, z); }
  if (R0) headY.base = function (x, z) { return lookup(R0, x, z); };
  // the eye from the head's measure; the opening's shape from the creator's lids (the almond drawn in 2D)
  var px = P.eyeSpacing * HH, S = orbitSpec(HH, 2 * px, 0.525 * HH + EYE_LIFT + P.lift, headY, lidCurve(true), lidCurve(false), { tilt: P.tilt, almond: { liftRatio: P.lift / RX } });
  /* brow arc (apply-brow-arc.py): spec */ S.carve = socketCarve(S);
  // the block of the grid round the eye at x > 0: its middle row on the corner line, an odd number of rows
  var mid = NS >> 1, jc = 0, best = Infinity, dzs = [];
  var rowsOf = plain || pos;
  for (j = 0; j < NR; j++) { var dj = Math.abs(rowsOf[(j * NS + mid) * 3 + 1] - (S.cz - S.lift)); if (dj < best) { best = dj; jc = j; } }
  for (j = Math.max(1, jc - 60); j < Math.min(NR - 1, jc + 60); j++) dzs.push(rowsOf[((j + 1) * NS + mid) * 3 + 1] - rowsOf[(j * NS + mid) * 3 + 1]);
  dzs.sort(function (p, q) { return p - q; });
  var nj2 = Math.ceil(0.82 / dzs[dzs.length >> 1]), j0 = jc - nj2, j1 = jc + nj2, i0 = 0, i1 = 0, b0 = Infinity, b1 = Infinity;
  for (i = 0; i < NS; i++) {
    var p = gp(jc * NS + i); if (p[1] > 0) continue;
    var d0 = Math.abs(p[0] - Math.max(0.06, px - 1.08)), d1 = Math.abs(p[0] - (px + 1.15));
    if (d0 < b0) { b0 = d0; i0 = i; } if (d1 < b1) { b1 = d1; i1 = i; }
  }
  var parts = [1, -1].map(function (side) {
    var blk = side > 0 ? [i0, i1, j0, j1] : [NS - i1, NS - i0, j0, j1];
    return { side: side, i0: blk[0], i1: blk[1], j0: j0, j1: j1, C: orbitCarve(function (jj, ii) { return gp(jj * NS + ii); }, blk, S, headY, side) };
  });
  eyes.forEach(function (E) { E.S = S; E.k = S.a / RX; E.ox = E.s * (S.cx + S.xc); E.oz = S.cz - S.lift + S.tilt * S.xc; });
  return { S: S, parts: parts };
}


/* ---- the mouth as concentric loops (John 2026-11-20: "fix the lips"; the topology check, rq_topo.py, found no edge loop
   round the mouth, the grid's rings and columns running straight through the lips). A block of the grid round the mouth is
   re-laid: the parting line (corner to corner, drawn from the creator's own lip relief) is the middle, and every ring
   round it is one closed loop of the upper and lower lip together, out to the block's border, with a spoke through each
   point. The loops lie on the grid's own surface (each point is placed on the triangles it replaces), so the lips are
   the same shape as before, with their edge flow now round the mouth. The block's own interior points are reused for the
   loops' points, so none is left unused: a block of ni x nj cells has (ni-1)(nj-1) interior points, and the loops need
   (ni+nj+1) + (R-1) 2(ni+nj), the two equal when (ni-2R)(nj-2R) = 4R^2: carveMouth takes the smallest such block that
   covers the mouth. The poles: the block's four corner points have 5 edges, outside the lips; the parting line's ends
   have 2, where the upper and lower lips meet at the corner of the mouth. ---- */
var MOUTH_SIZES = (function () {
  var o = [];
  for (var R = 10; R <= 36; R++) for (var a = 1; a <= 4 * R * R; a++) if ((4 * R * R) % a === 0) {
    var b = 4 * R * R / a, ni = 2 * R + a, nj = 2 * R + b;
    if (ni % 2 === 0 && nj % 2 === 0 && ni < 420 && nj < 200 && ni >= nj) o.push({ R: R, ni: ni, nj: nj });
  }
  return o;
})();
function carveMouth(pos, uv, uv1, front, plain) {
  var src = plain || pos;      // (plain: the grid before the nose, buildNose; the block is measured and looked up on it)
  function gp(k) { return [src[k * 3], -src[k * 3 + 2], src[k * 3 + 1]]; }       // (x, y toward the back, z up: the face looks toward -y)
  var mid = NS >> 1, mw = P.mouthWidth, wHalf = 0.081 * mw * HH, zc = MOUTH_Z * HH, j, i;
  // the grid's rows: the spacing up the head at the mouth, and the row of the parting line at the middle (the deepest point
  // between the lips, within a band round the mouth's height)
  var jm = -1, ym = -Infinity, dzm = 0;
  for (j = 1; j < NR - 1; j++) {
    var pm = gp(j * NS + mid);
    if (Math.abs(pm[2] - zc) < 0.03 * HH && pm[1] > ym) { ym = pm[1]; jm = j; }
  }
  if (jm < 0) return null;
  dzm = gp((jm + 1) * NS + mid)[2] - gp((jm - 1) * NS + mid)[2]; dzm /= 2;
  var dxm = Math.abs(gp(jm * NS + mid + 1)[0] - gp(jm * NS + mid)[0]);
  // the block: the smallest of the exact sizes that covers the mouth with margin for the corners' folds, the philtrum above and the chin's crease below
  var needW = (wHalf + 0.7) / dxm * 2, needH = 2 * 0.85 / dzm, best = null;
  MOUTH_SIZES.forEach(function (sz) { if (sz.ni >= needW && sz.nj >= needH && (!best || sz.ni * sz.nj < best.ni * best.nj)) best = sz; });
  if (!best) return null;
  var R = best.R, ni = best.ni, nj = best.nj, i0 = mid - ni / 2, i1 = mid + ni / 2, j0 = jm - nj / 2, j1 = jm + nj / 2, jc = jm;
  if (j0 < 1 || j1 > NR - 2) return null;
  var cyc = oCycle(i0, i1, j0, j1, jc), nb = cyc.length, nh = nb >> 1;
  var Bk = cyc.map(function (c) { return c[1] * NS + c[0]; }), B = Bk.map(function (k) { var p = gp(k); return [p[0], p[2]]; });
  // the grid's surface over the block, as a raster of its triangles in the front view: for a point (x, z), the three grid points whose triangle holds it
  var xlo = Infinity, xhi = -Infinity, zlo = Infinity, zhi = -Infinity;
  for (j = j0; j <= j1; j++) for (i = i0; i <= i1; i++) { var q = gp(j * NS + i); xlo = Math.min(xlo, q[0]); xhi = Math.max(xhi, q[0]); zlo = Math.min(zlo, q[2]); zhi = Math.max(zhi, q[2]); }
  var hR = 0.003, RW = Math.ceil((xhi - xlo) / hR) + 3, RH = Math.ceil((zhi - zlo) / hR) + 3, TID = new Int32Array(RW * RH).fill(-1), TY = new Float32Array(RW * RH).fill(Infinity), TV = [];
  function addTri(a, b, c) {
    var A = gp(a), Bb = gp(b), C = gp(c), id = TV.length / 3; TV.push(a, b, c);
    var d = (Bb[0] - A[0]) * (C[2] - A[2]) - (C[0] - A[0]) * (Bb[2] - A[2]); if (Math.abs(d) < 1e-14) return;
    var mnx = Math.max(0, Math.floor((Math.min(A[0], Bb[0], C[0]) - xlo) / hR)), mxx = Math.min(RW - 1, Math.ceil((Math.max(A[0], Bb[0], C[0]) - xlo) / hR) + 1);
    var mnz = Math.max(0, Math.floor((Math.min(A[2], Bb[2], C[2]) - zlo) / hR)), mxz = Math.min(RH - 1, Math.ceil((Math.max(A[2], Bb[2], C[2]) - zlo) / hR) + 1);
    for (var jj = mnz; jj <= mxz; jj++) for (var ii = mnx; ii <= mxx; ii++) {
      var x = xlo + ii * hR, z = zlo + jj * hR;
      var w1 = ((x - A[0]) * (C[2] - A[2]) - (C[0] - A[0]) * (z - A[2])) / d, w2 = ((Bb[0] - A[0]) * (z - A[2]) - (x - A[0]) * (Bb[2] - A[2])) / d, w0 = 1 - w1 - w2;
      if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;
      var y = w0 * A[1] + w1 * Bb[1] + w2 * C[1], kk = jj * RW + ii; if (y < TY[kk]) { TY[kk] = y; TID[kk] = id; }
    }
  }
  for (j = j0; j < j1; j++) for (i = i0; i < i1; i++) {
    var a = j * NS + i, b = j * NS + i + 1, c = (j + 1) * NS + i, dd = (j + 1) * NS + i + 1;
    addTri(a, b, c); addTri(b, dd, c);
  }
  var W3 = [0, 0, 0];
  function at(x, z) {        // the triangle's three points and weights at (x, z): W3 and the returned ids
    var fx = Math.round((x - xlo) / hR), fz = Math.round((z - zlo) / hR), id = -1, dj, di, bd = 1e9;
    for (dj = -1; dj <= 1; dj++) for (di = -1; di <= 1; di++) {
      var ii = fx + di, jj = fz + dj; if (ii < 0 || jj < 0 || ii >= RW || jj >= RH) continue;
      var t = TID[jj * RW + ii]; if (t < 0) continue;
      var dd2 = di * di + dj * dj; if (dd2 < bd) { bd = dd2; id = t; }
    }
    if (id < 0) return null;
    var a = TV[id * 3], b = TV[id * 3 + 1], c = TV[id * 3 + 2], A = gp(a), Bb = gp(b), C = gp(c), d = (Bb[0] - A[0]) * (C[2] - A[2]) - (C[0] - A[0]) * (Bb[2] - A[2]);
    var w1 = ((x - A[0]) * (C[2] - A[2]) - (C[0] - A[0]) * (z - A[2])) / d, w2 = ((Bb[0] - A[0]) * (z - A[2]) - (x - A[0]) * (Bb[2] - A[2])) / d, w0 = 1 - w1 - w2;
    // (a point a hair outside its triangle, from the raster's edge: held to it, so no weight is wild)
    w0 = clamp(w0, -0.05, 1.05); w1 = clamp(w1, -0.05, 1.05); w2 = clamp(w2, -0.05, 1.05); var sw = w0 + w1 + w2; W3[0] = w0 / sw; W3[1] = w1 / sw; W3[2] = w2 / sw;
    return [a, b, c];
  }
  function yAt(x, z) { var t = at(x, z); if (!t) return null; return W3[0] * gp(t[0])[1] + W3[1] * gp(t[1])[1] + W3[2] * gp(t[2])[1]; }
  // the parting line: at each x the height where the surface is deepest between the lips (within a band round the mouth), a parabola
  // through those (the corners' lift) so it is smooth; its ends are the mouth's corners, +-wHalf
  var xs = [], zs = [], x, z;
  for (x = -0.8 * wHalf; x <= 0.8 * wHalf + 1e-9; x += 0.02) {
    var bz = null, by = -Infinity;
    for (z = zc - 0.28; z <= zc + 0.28; z += 0.008) { var yy = yAt(x, z); if (yy !== null && yy > by) { by = yy; bz = z; } }
    if (bz !== null) { xs.push(x); zs.push(bz); }
  }
  if (xs.length < 8) return null;
  var s0 = 0, s2 = 0, s4 = 0, t0 = 0, t2 = 0, mq;      // least squares z = a + b x^2
  xs.forEach(function (x2, q2) { var u = x2 * x2; s0++; s2 += u; s4 += u * u; t0 += zs[q2]; t2 += zs[q2] * u; });
  var den = s0 * s4 - s2 * s2, pa = (t0 * s4 - t2 * s2) / den, pb = (s0 * t2 - s2 * t0) / den;
  var SP = [];
  // (spaced by the border's own arc length over the top, corner to corner, so each spoke runs roughly straight in from its border point;
  // spaced by a cosine they bunched at the corners, within a hair of one another)
  var arc = [0];
  for (var s = 1; s <= nh; s++) arc.push(arc[s - 1] + Math.hypot(B[s][0] - B[s - 1][0], B[s][1] - B[s - 1][1]));
  for (s = 0; s <= nh; s++) { var xx = wHalf * (1 - 2 * arc[s] / arc[nh]); SP.push([xx, pa + pb * xx * xx]); }
  // the spine's end must be inside the block, clear of its border
  // the loops' points: ring k (1 .. R-1) = the spine point + (border point - spine point) * f(k); the spine point of the border point t
  var f = []; for (var k = 0; k <= R; k++) f.push(Math.pow(k / R, 1.25));
  var spineOf = function (t) { return t <= nh ? t : nb - t; };
  var slots = []; for (j = j0 + 1; j < j1; j++) for (i = i0 + 1; i < i1; i++) slots.push(j * NS + i);
  var cnt = nh + 1 + (R - 1) * nb;
  if (slots.length !== cnt) throw new Error('mouth block: ' + slots.length + ' interior points, ' + cnt + ' loop points');
  var snap = {}, ids = [];
  // first take every attribute of the grid's points the loops stand on (the slots are about to be overwritten)
  var vals = [];       // per loop point: [x, y, z, u, v, u1, v1, front]
  function sampleAt(x, z) {
    var t = at(x, z); if (!t) return null;
    var o = [0, 0, 0, 0, 0, 0, 0, 0], e;
    for (e = 0; e < 3; e++) { var kk = t[e], w = W3[e]; o[0] += w * pos[kk * 3]; o[1] += w * pos[kk * 3 + 1]; o[2] += w * pos[kk * 3 + 2]; o[3] += w * uv[kk * 2]; o[4] += w * uv[kk * 2 + 1]; o[5] += w * uv1[kk * 2]; o[6] += w * uv1[kk * 2 + 1]; o[7] += w * front[kk]; }
    return o;
  }
  var bad = 0;
  for (var v = 0; v < cnt; v++) {
    var xz;
    if (v <= nh) xz = SP[v];
    else { var r = 1 + Math.floor((v - nh - 1) / nb), t = (v - nh - 1) % nb, sp = SP[spineOf(t)]; xz = [sp[0] + (B[t][0] - sp[0]) * f[r], sp[1] + (B[t][1] - sp[1]) * f[r]]; }
    var o = sampleAt(xz[0], xz[1]); if (!o) { bad++; o = [xz[0], 0, 0, 0, 0, 0, 0, 1]; }
    // (o: x, then the grid's own y and z (pos axes: pos y is the height, pos z the depth), uv, uv1, front)
    if (!plain) { o[0] = xz[0]; o[1] = xz[1]; }      // (over the nose the point stays where the nose-laid grid has it)
    vals.push(o);
  }
  if (bad) { console.warn('carveMouth: ' + bad + ' loop points fell outside the block\'s triangles'); }
  for (v = 0; v < cnt; v++) { var kk2 = slots[v], o2 = vals[v]; pos[kk2 * 3] = o2[0]; pos[kk2 * 3 + 1] = o2[1]; pos[kk2 * 3 + 2] = o2[2]; uv[kk2 * 2] = o2[3]; uv[kk2 * 2 + 1] = o2[4]; uv1[kk2 * 2] = o2[5]; uv1[kk2 * 2 + 1] = o2[6]; front[kk2] = o2[7]; }
  // the loops' quads: ring r to ring r+1 (ring 0 the spine, ring R the block's border: the grid's own points)
  function vid(r, t) {
    t = ((t % nb) + nb) % nb;
    if (r <= 0) return slots[spineOf(t)];
    if (r >= R) return Bk[t];
    return slots[nh + 1 + (r - 1) * nb + t];
  }
  var quads = [];
  for (var r = 0; r < R; r++) for (t = 0; t < nb; t++) quads.push(vid(r, t), vid(r, t + 1), vid(r + 1, t + 1), vid(r + 1, t));
  return { i0: i0, i1: i1, j0: j0, j1: j1, R: R, nb: nb, nh: nh, vid: vid, quads: quads, slots: slots, size: best, bad: bad,
           spine: { a: pa, b: pb, w: wHalf }, rowMid: jm };
}

var POS = null, FRONT = null;
/* the shut-in shade's cavity term, measured in world space (combine thread, 2026-11-21): for each point, the
   area-weighted mean of the surface within a disc of radius r round it, minus the point, along its normal, at each
   [radius, weight]; surfaces facing away are left out. It does not depend on how the mesh is laid out (the nose's
   hybrid grid, the mouth's loops), only on the shape. Radii 0.07 and 0.25 give the old 600-column grid's step-2 and
   step-7 readings (r = 2h). */
function cavityWorld(pos, nrm, idx, scales) {
  var n = pos.length / 3, area = new Float32Array(n), out = new Float32Array(n), q, a, b, c;
  for (q = 0; q < idx.length; q += 3) {
    a = idx[q]; b = idx[q + 1]; c = idx[q + 2];
    var ux = pos[b * 3] - pos[a * 3], uy = pos[b * 3 + 1] - pos[a * 3 + 1], uz = pos[b * 3 + 2] - pos[a * 3 + 2];
    var vx = pos[c * 3] - pos[a * 3], vy = pos[c * 3 + 1] - pos[a * 3 + 1], vz = pos[c * 3 + 2] - pos[a * 3 + 2];
    var ar = 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 3;
    area[a] += ar; area[b] += ar; area[c] += ar;
  }
  var R = 0; scales.forEach(function (s) { R = Math.max(R, s[0]); });
  var cells = new Map(), key = function (x, y, z) { return (x * 73856093) ^ (y * 19349663) ^ (z * 83492791); };
  for (var k = 0; k < n; k++) {
    if (!area[k]) continue;
    var h = key(Math.floor(pos[k * 3] / R), Math.floor(pos[k * 3 + 1] / R), Math.floor(pos[k * 3 + 2] / R)), L = cells.get(h);
    if (!L) cells.set(h, L = []); L.push(k);
  }
  var S = scales.length, sw = new Float64Array(S), sx = new Float64Array(S), sy = new Float64Array(S), sz = new Float64Array(S);
  for (k = 0; k < n; k++) {
    if (!area[k]) continue;
    var px = pos[k * 3], py = pos[k * 3 + 1], pz = pos[k * 3 + 2], nx = nrm[k * 3], ny = nrm[k * 3 + 1], nz = nrm[k * 3 + 2];
    var cx = Math.floor(px / R), cy = Math.floor(py / R), cz = Math.floor(pz / R), e;
    for (e = 0; e < S; e++) { sw[e] = sx[e] = sy[e] = sz[e] = 0; }
    for (var dx = -1; dx <= 1; dx++) for (var dy = -1; dy <= 1; dy++) for (var dz = -1; dz <= 1; dz++) {
      var C = cells.get(key(cx + dx, cy + dy, cz + dz)); if (!C) continue;
      for (var t = 0; t < C.length; t++) {
        var m = C[t];
        if (nrm[m * 3] * nx + nrm[m * 3 + 1] * ny + nrm[m * 3 + 2] * nz <= 0) continue;
        var ox = pos[m * 3] - px, oy = pos[m * 3 + 1] - py, oz = pos[m * 3 + 2] - pz, d2 = ox * ox + oy * oy + oz * oz, w = area[m];
        for (e = 0; e < S; e++) if (d2 <= scales[e][0] * scales[e][0]) { sw[e] += w; sx[e] += w * ox; sy[e] += w * oy; sz[e] += w * oz; }
      }
    }
    var occ = 0;
    for (e = 0; e < S; e++) if (sw[e] > 0) occ += scales[e][1] * (sx[e] * nx + sy[e] * ny + sz[e] * nz) / sw[e];
    out[k] = clamp(occ, 0, 1);
  }
  return out;
}
function buildHeadGeometry() {
  var n = NR * NS, pos = new Float32Array(n * 3), uv = new Float32Array(n * 2), uv1 = new Float32Array(n * 2), front = new Float32Array(n);
  buildFrontGrid();
  var eyes = eyeCentres();
  for (var j = 0; j < NR; j++) {
    var z = ZS[j];
    for (var i = 0; i < NS; i++) {
      headPoint(z, THS[i]);
      var x = OUT[0] * HH, y = OUT[1] * HH, zz = OUT[2] * HH, k = j * NS + i;
      if (y < 0 && OUT[3] > 0.05 && !P.socket) y -= eyeReliefAt(x, zz, eyes);
      pos[k * 3] = x; pos[k * 3 + 1] = zz; pos[k * 3 + 2] = -y;
      /* over the mouth the painting is looked up where the point came from on the unsculpted head, not where the
         sculpt pushed it (down and outward along the normal), so the lips' colour sits on the sculpted lips */
      var lm = y < 0 ? sm(0.15, 0.12, Math.abs(OUT[4])) * sm(0.145, 0.165, z) * sm(0.325, 0.305, z) : 0;
      // (behind the head the front canvas would show the face again on the nape. Behind the ear plane (y > 0) the look-up first
      // runs straight out to the canvas's own side edge (uniform base skin, never across the features), then up that edge to
      // the canvas's top rows, so the two sides meet down the back of the head on plain skin. Both steps are eased, so no two
      // neighbouring points look up far-apart texels: the old fold switched on at y = 0 and jumped the look-up across the lips
      // between two columns, which rendered as a dark line from the earlobe down the jaw, Blender 2026-12-07)
      var ea = y > 0 ? sm(0, 0.6, y) : 0, eb = y > 0 ? sm(0.6, 1.2, y) : 0, xs = x / HH + lm * (OUT[4] - x / HH), vs = (zz / HH + lm * (z - zz / HH) + 0.13) / 1.13;
      var vs0 = vs; xs += ea * ((x < 0 ? -0.48 : 0.48) - xs); vs += eb * (0.995 - vs);      // (the skin layers, uv1, keep the true height: vs0)
      uv[k * 2] = xs + 0.5; uv[k * 2 + 1] = vs; uv1[k * 2] = THS[i] * 0.36 + 0.5; uv1[k * 2 + 1] = vs0;
      front[k] = OUT[3];
    }
  }
  // the sockets: each eye's block of the grid re-laid as concentric loops (orbitCarve). The loops' points are added
  // after the grid's; the cap that closes each socket behind the ball takes the block's own inner grid points, so
  // none is left unused
  // the nose: the grid laid on the solid nose (buildNose), before the sockets and the mouth are carved from it
  var NOSE = P.noseMesh ? buildNose(pos) : null;
  if (NOSE && typeof window !== 'undefined') window.__nose = NOSE;
  // (the painting over the nose: the look-up re-spread so each edge of the grid covers as much of the painting as its
  // length on the nose asks, against its length on the plain face (a Poisson solve, the border held). Kept as it was,
  // the painting stretched over the tip with the grid (the freckles twice their size); looked up where each point now is
  // from the front, it smeared across the underside, which the front view sees edge-on.)
  if (NOSE) (function () {
    var L = NOSE.list, m = L.length, ix = new Int32Array(NR * NS).fill(-1), P0 = NOSE.plain, u0 = new Float32Array(uv.subarray(0, NR * NS * 2)), e, q, it;
    L.forEach(function (k, q2) { ix[k] = q2; });
    var T = new Float32Array(m * 8), NB = new Int32Array(m * 4);
    L.forEach(function (k, q2) {
      var nb = [k - NS, k + NS, k - 1, k + 1];
      for (e = 0; e < 4; e++) {
        var o = nb[e], l1 = Math.hypot(pos[k * 3] - pos[o * 3], pos[k * 3 + 1] - pos[o * 3 + 1], pos[k * 3 + 2] - pos[o * 3 + 2]), l0 = Math.hypot(P0[k * 3] - P0[o * 3], P0[k * 3 + 1] - P0[o * 3 + 1], P0[k * 3 + 2] - P0[o * 3 + 2]);
        var sc = l0 > 1e-9 ? Math.min(4, l1 / l0) : 1; NB[q2 * 4 + e] = o;
        T[q2 * 8 + e * 2] = (u0[k * 2] - u0[o * 2]) * sc; T[q2 * 8 + e * 2 + 1] = (u0[k * 2 + 1] - u0[o * 2 + 1]) * sc;
      }
    });
    for (it = 0; it < 600; it++) for (q = 0; q < m; q++) {
      var k = L[q], su = 0, sv = 0;
      for (e = 0; e < 4; e++) { var o = NB[q * 4 + e]; su += uv[o * 2] + T[q * 8 + e * 2]; sv += uv[o * 2 + 1] + T[q * 8 + e * 2 + 1]; }
      uv[k * 2] += 1.85 * (su / 4 - uv[k * 2]); uv[k * 2 + 1] += 1.85 * (sv / 4 - uv[k * 2 + 1]);
    }
    L.forEach(function (k) { uv1[k * 2] += uv[k * 2] - u0[k * 2]; uv1[k * 2 + 1] += uv[k * 2 + 1] - u0[k * 2 + 1]; });      // (the pores' look-up with it, across as well as up: left as it was across, the pores under the nose drew out into wide dark ovals)
  })();
  var SOCK = P.socket ? buildSockets(pos, eyes, NOSE ? NOSE.plain : null) : null, patch = null;
  if (SOCK) {
    var extra = 0; SOCK.parts.forEach(function (pt) { pt.base = n + extra; extra += pt.C.info.cap; });
    var grow = function (arr, w) { var o2 = new Float32Array((n + extra) * w); o2.set(arr); return o2; };
    pos = grow(pos, 3); uv = grow(uv, 2); uv1 = grow(uv1, 2); front = grow(front, 1); patch = new Float32Array(n + extra);
    SOCK.parts.forEach(function (pt) {
      var Pp = pt.C.P, inf = pt.C.info, m = Pp.length / 3, nb = inf.nb, wi = pt.i1 - pt.i0 - 1, rowJ0 = (pt.i0 + pt.i1) >> 1;
      pt.vi = function (v) { return v < 0 ? pt.C.cyc[-1 - v][1] * NS + pt.C.cyc[-1 - v][0] : v < inf.cap ? pt.base + v : (pt.j0 + 1 + Math.floor((v - inf.cap) / wi)) * NS + pt.i0 + 1 + (v - inf.cap) % wi; };
      function thRow(r, x) {
        var lo = pt.i0, hi = pt.i1;
        while (hi - lo > 1) { var md = (lo + hi) >> 1; if (pos[(r * NS + md) * 3] <= x) lo = md; else hi = md; }
        var xa = pos[(r * NS + lo) * 3], xb = pos[(r * NS + hi) * 3], t = clamp((x - xa) / Math.max(1e-9, xb - xa), 0, 1);
        return lerp(THS[lo], THS[hi], t);
      }
      var zc0 = pos[(pt.j0 * NS + rowJ0) * 3 + 1], zc1 = pos[(pt.j1 * NS + rowJ0) * 3 + 1];
      function thAt(x, z) {      // the angle round the head: from the block's top and foot rows (the grid's own, so the lookup meets the grid's at the border)
        return lerp(thRow(pt.j0, x), thRow(pt.j1, x), clamp((z - zc0) / (zc1 - zc0), 0, 1));
      }
      for (var v = 0; v < m; v++) {
        var kk = pt.vi(v), x = Pp[v * 3], y = Pp[v * 3 + 1], zz = Pp[v * 3 + 2];
        pos[kk * 3] = x; pos[kk * 3 + 1] = zz; pos[kk * 3 + 2] = -y; front[kk] = 1;
        // (the painting is looked up from the front; under the lids, from the wet line back, every point takes its
        // spoke's place on the wet line, so the hidden lining carries the margin's colour and bakes no skin of its own)
        var w = v >= inf.cap ? inf.wet : v >= inf.sac ? inf.wet + v % nb : v, wx = Pp[w * 3], wz = Pp[w * 3 + 2];
        // (and that place is drawn in toward the opening's middle, clear of the lashes' roots: looked up on the wet
        // line itself, each spoke carried its own lash's dark down the lining as a stripe)
        var inw = 0.3 * clamp((v - inf.rim) / (inf.wet - inf.rim), 0, 1); wx += (eyes[0].s * pt.side * eyes[0].ox - wx) * inw; wz += (eyes[0].oz - wz) * inw;
        uv[kk * 2] = wx / HH + 0.5; uv[kk * 2 + 1] = (wz / HH + 0.13) / 1.13; uv1[kk * 2] = thAt(wx, wz) * 0.36 + 0.5; uv1[kk * 2 + 1] = uv[kk * 2 + 1];
        // (_eyepatch: the loops the game's simplifier must keep: two rings of skin outside the lash line, the lash line, the margin, the wet line)
        patch[kk] = v >= (inf.nSkin - 3) * nb && v < inf.sac ? 1 : 0;
      }
    });
    n += extra;
  }
  var MOUTH = P.mouthLoops ? carveMouth(pos, uv, uv1, front, NOSE ? NOSE.plain : null) : null, mpatch = null;
  if (MOUTH) {
    // (_mouthpatch: the loops the game's simplifier must keep, the lips: the parting line and the rings out to the lips' edge and a little beyond)
    mpatch = new Float32Array(n); var Rm = Math.round(MOUTH.R * 0.5);
    for (var v = 0; v < MOUTH.slots.length; v++) { var rr = v <= MOUTH.nh ? 0 : 1 + Math.floor((v - MOUTH.nh - 1) / MOUTH.nb); if (rr <= Rm) mpatch[MOUTH.slots[v]] = 1; }
  }
  // (the rings drawn into a point at the crown and the neck's end, with the near-points before them (under 1e-4
  // HH across): their triangles all meet at one pole point instead, with no triangle of no area; the topology
  // check, rq_topo.py, read the old ends as 600 points piled in one place)
  function ringTiny(r) {
    var o = r * NS * 3, m = 0;
    for (var k = 1; k < NS; k++) m = Math.max(m, Math.abs(pos[o + k * 3] - pos[o]) + Math.abs(pos[o + k * 3 + 1] - pos[o + 1]) + Math.abs(pos[o + k * 3 + 2] - pos[o + 2]));
    if (m < 1e-4 * HH) return true;
    // (a ring pressed flat into a line, as the crown is, also counts: it encloses no area; its points are drawn
    // into their mean so the fan meets one point, not a line of folded triangles)
    var A = 0;
    for (k = 0; k < NS; k++) { var k2 = (k + 1) % NS; A += pos[o + k * 3] * pos[o + k2 * 3 + 2] - pos[o + k2 * 3] * pos[o + k * 3 + 2]; }
    return Math.abs(A) / 2 < 1e-6 * HH * HH;
  }
  function ringToPoint(r) {
    var o = r * NS * 3, c = [0, 0, 0];
    for (var k = 0; k < NS; k++) for (var e = 0; e < 3; e++) c[e] += pos[o + k * 3 + e] / NS;
    for (k = 0; k < NS; k++) for (e = 0; e < 3; e++) pos[o + k * 3 + e] = c[e];
  }
  var jTop = NR - 1, jBot = 0;
  if (ringTiny(NR - 1)) while (jTop - 1 > 1 && ringTiny(jTop - 1)) jTop--;
  if (ringTiny(0)) while (jBot + 1 < jTop - 1 && ringTiny(jBot + 1)) jBot++;
  var poleTop = ringTiny(NR - 1) ? (NR - 1) * NS : -1, poleBot = ringTiny(0) ? 0 : -1;
  for (j = jTop; j < NR; j++) if (poleTop >= 0) ringToPoint(j);
  for (j = 0; j <= jBot; j++) if (poleBot >= 0) ringToPoint(j);
  var idx = new Uint32Array((NR - 1) * NS * 6 + (MOUTH ? MOUTH.quads.length / 4 * 6 : 0) + (SOCK ? SOCK.parts.reduce(function (acc, pt) { return acc + pt.C.quads.length / 4 * 6; }, 0) : 0)), q = 0;
  for (j = 0; j < NR - 1; j++) for (i = 0; i < NS; i++) {
    var a = j * NS + i, b = j * NS + (i + 1) % NS, c = (j + 1) * NS + i, dd = (j + 1) * NS + (i + 1) % NS;
    if (SOCK && SOCK.parts.some(function (pt) { return j >= pt.j0 && j < pt.j1 && i >= pt.i0 && i < pt.i1; })) continue;
    if (MOUTH && j >= MOUTH.j0 && j < MOUTH.j1 && i >= MOUTH.i0 && i < MOUTH.i1) continue;
    if (poleTop >= 0 && j >= jTop) continue;
    if (poleBot >= 0 && j < jBot) continue;
    if (poleTop >= 0 && j === jTop - 1) { idx[q++] = a; idx[q++] = b; idx[q++] = poleTop; continue; }
    if (poleBot >= 0 && j === jBot) { idx[q++] = poleBot; idx[q++] = dd; idx[q++] = c; continue; }
    idx[q++] = a; idx[q++] = b; idx[q++] = c; idx[q++] = b; idx[q++] = dd; idx[q++] = c;
  }
  if (MOUTH) for (var m2 = 0; m2 < MOUTH.quads.length; m2 += 4) {
    var ma = MOUTH.quads[m2], mb = MOUTH.quads[m2 + 1], mc = MOUTH.quads[m2 + 2], md = MOUTH.quads[m2 + 3];
    idx[q++] = ma; idx[q++] = md; idx[q++] = mc; idx[q++] = ma; idx[q++] = mc; idx[q++] = mb;
  }
  if (SOCK) SOCK.parts.forEach(function (pt) {
    var Q = pt.C.quads;
    for (var m = 0; m < Q.length; m += 4) {
      var qa = pt.vi(Q[m]), qb = pt.vi(Q[m + 1]), qc = pt.vi(Q[m + 2]), qd = pt.vi(Q[m + 3]);
      if (pt.side > 0) { idx[q++] = qa; idx[q++] = qb; idx[q++] = qc; idx[q++] = qa; idx[q++] = qc; idx[q++] = qd; }
      else { idx[q++] = qd; idx[q++] = qc; idx[q++] = qb; idx[q++] = qd; idx[q++] = qb; idx[q++] = qa; }
    }
  });
  idx = idx.slice(0, q);
  var geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setAttribute('uv1', new THREE.BufferAttribute(uv1, 2));
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  geo.computeVertexNormals();
  var nrm = geo.attributes.normal.array, probe = (Math.floor(NR * 0.6) * NS + NS / 2) * 3;
  if (nrm[probe + 2] < 0) {      // wound the wrong way round: flip
    for (q = 0; q < idx.length; q += 3) { var t = idx[q + 1]; idx[q + 1] = idx[q + 2]; idx[q + 2] = t; }
    geo.index.needsUpdate = true; geo.computeVertexNormals(); nrm = geo.attributes.normal.array;
  }
  // shut-in shade (the 'skin fx' occlusion, cheaply): how far each point lies below its neighbours, at two sizes,
  // plus the cool shade under the jaw and down the throat; baked into the vertex colour as a multiplier
  var BLK = new Uint8Array(NR * NS);
  var CAV = cavityWorld(pos, nrm, idx, [[0.07, 70], [0.25, 22]]);
  (SOCK ? SOCK.parts : []).concat(MOUTH ? [MOUTH] : []).forEach(function (b) { for (var bj = b.j0 + 1; bj < b.j1; bj++) for (var bi = b.i0 + 1; bi < b.i1; bi++) BLK[bj * NS + bi] = 1; });
  var col = new Float32Array(n * 3), sss = new Float32Array(n), base = hex(P.skinTone), cool = [164 / 207, 138 / 159, 126 / 132];
  for (j = 0; j < NR; j++) for (i = 0; i < NS; i++) {
    k = j * NS + i;
    var occ = CAV[k];      // (world-space discs: see cavityWorld)
    var w = pos[k * 3 + 1] / HH, down = clamp((-nrm[k * 3 + 1] - P.jawShade0) / P.jawShadeRange, 0, 1) * clamp((0.3 - w) / 0.2, 0, 1) * P.jawShadeAmt;
    var cold = clamp(down + clamp((0.02 - w) / 0.1, 0, 1) * 0.7, 0, 1) * 0.5;
    var kk = clamp(occ * 1.3, 0, 1);
    var nwN = FACE_WARP(w), nAx2 = Math.abs(pos[k * 3] / HH) - 0.02 * P.noseWidth, nDz2 = nwN - 0.35 - P.noseLen;
    var nh = (pos[k * 3 + 2] > 0 ? 1 : 0) * Math.min(1, P.nostrils) * Math.exp(-Math.pow(nAx2 / (0.013 * P.noseWidth), 2) - Math.pow(nDz2 / 0.009, 2));
    if (NOSE) nh = NOSE.hole[k];      // (the solid nose: how deep up inside the nostril the point lies)
    sss[k] = nh; kk *= 1 - 0.55 * nh;
    col[k * 3] = lerp(1, cool[0], cold) * (1 - 0.32 * kk * (1 - 0.6 * nh));
    col[k * 3 + 1] = lerp(1, cool[1], cold) * (1 - 0.37 * kk);
    col[k * 3 + 2] = lerp(1, cool[2], cold) * (1 - 0.37 * kk);
  }
  // the sockets' loops: the same shut-in shade from their own neighbours (rings and spokes), and the lining under the
  // lids pinker and darker, from the margin back
  if (SOCK) SOCK.parts.forEach(function (pt) {
    var inf = pt.C.info, nb = inf.nb, m = pt.C.P.length / 3;
    function nbr(r, t) { return pt.vi(r < 0 ? -1 - ((t % nb + nb) % nb) : Math.min(inf.rings - 1, r) * nb + (t % nb + nb) % nb); }
    for (var v = 0; v < m; v++) {
      var kk = pt.vi(v), occ = 1;
      if (v < inf.cap) {
        var r = Math.floor(v / nb), t = v % nb; occ = 0;
        [[2, 70], [7, 22]].forEach(function (st) {
          var s = st[0], ax = 0, ay = 0, az = 0;
          [nbr(r - s, t), nbr(r + s, t), nbr(r, t - s), nbr(r, t + s)].forEach(function (mm) { ax += pos[mm * 3]; ay += pos[mm * 3 + 1]; az += pos[mm * 3 + 2]; });
          ax = ax / 4 - pos[kk * 3]; ay = ay / 4 - pos[kk * 3 + 1]; az = az / 4 - pos[kk * 3 + 2];
          occ += st[1] * (ax * nrm[kk * 3] + ay * nrm[kk * 3 + 1] + az * nrm[kk * 3 + 2]);
        });
        occ = clamp(occ, 0, 1);
      }
      var k2 = clamp(occ * 1.3, 0, 1), tint = v >= inf.sac ? [0.7, 0.42, 0.42] : v >= inf.wet ? [0.95, 0.74, 0.72] : v >= inf.rim ? [0.98, 0.88, 0.86] : [1, 1, 1];
      sss[kk] = 0; col[kk * 3] = tint[0] * (1 - 0.32 * k2); col[kk * 3 + 1] = tint[1] * (1 - 0.37 * k2); col[kk * 3 + 2] = tint[2] * (1 - 0.37 * k2);
    }
  });
  // the mouth's loops: the same shut-in shade from their own neighbours (rings and spokes)
  if (MOUTH) {
    var Rn = MOUTH.R, nbm = MOUTH.nb;
    for (var v = 0; v < MOUTH.slots.length; v++) {
      var kk = MOUTH.slots[v], occ = CAV[kk];      // (the same world-space discs as the grid's)
      var k2 = clamp(occ, 0, 1) * 1.3; k2 = clamp(k2, 0, 1);
      sss[kk] = 0; col[kk * 3] = 1 - 0.32 * k2; col[kk * 3 + 1] = 1 - 0.37 * k2; col[kk * 3 + 2] = 1 - 0.37 * k2;
    }
  }
  // the layered skin's lookups (bakeSkinLayers): each point's place in the figure's rest space (model axes, the chin at
  // HEAD_Z, as Blender's 'rest'), its place round the head (uv1 over the full turn), and where the layers show
  var sRest = new Float32Array(n * 3), sWrap = new Float32Array(n * 2), sZones = new Float32Array(n * 2);
  for (k = 0; k < n; k++) {
    sRest[k * 3] = pos[k * 3]; sRest[k * 3 + 1] = -pos[k * 3 + 2]; sRest[k * 3 + 2] = pos[k * 3 + 1] + SKIN_LAYERS.FIGURE.HEAD_Z;
    sWrap[k * 2] = (uv1[k * 2] - PORE_U0) / (PORE_U1 - PORE_U0); sWrap[k * 2 + 1] = uv1[k * 2 + 1];
    var szn = skinZonesAt(pos[k * 3] / HH, pos[k * 3 + 1] / HH, -nrm[k * 3 + 2], nrm[k * 3 + 1]); sZones[k * 2] = szn[0]; sZones[k * 2 + 1] = szn[1];
  }
  geo.setAttribute('skinRest', new THREE.BufferAttribute(sRest, 3)); geo.setAttribute('skinWrap', new THREE.BufferAttribute(sWrap, 2)); geo.setAttribute('skinZones', new THREE.BufferAttribute(sZones, 2));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  geo.setAttribute('sssMask', new THREE.BufferAttribute(sss, 1));
  if (patch) geo.setAttribute('_eyepatch', new THREE.BufferAttribute(patch, 1));
  if (mpatch) geo.setAttribute('_mouthpatch', new THREE.BufferAttribute(mpatch, 1));
  if (NOSE && NOSE.list) {
    // (_nosepatch: the lower nose's grid points the game's simplifier must keep: the tip's ball, the wings' rims and
    // the nostrils' edges, from the subnasale up to 16 mm; the bridge above is smooth and may be thinned)
    var npatch = new Float32Array(n), zTop = NOSE.zSn + 16 * NOSE.mm;
    NOSE.list.forEach(function (k3) { if (pos[k3 * 3 + 1] < zTop) npatch[k3] = 1; });
    geo.setAttribute('_nosepatch', new THREE.BufferAttribute(npatch, 1));
  }
  geo.computeBoundingSphere();
  return { geo: geo, eyes: eyes };
}

/* ---- the eyes in their sockets: the round eyeball (orbitGlobe) with the caruncle in the inner corner. Its painting is
   the almond ball's (paintEye), looked up from the front in the opening's frame, so the iris sits on the cornea ---- */
function buildGlobeGeometry(E) {
  var S = E.S, s = E.s, G = orbitGlobe(S, s), C = orbitCaruncle(S, s), nG = G.P.length, n = nG + C.P.length;
  var pos = new Float32Array(n * 3), uv = new Float32Array(n * 2), idx = [];
  G.P.concat(C.P).forEach(function (p, o) {
    pos[o * 3] = p[0]; pos[o * 3 + 1] = p[2]; pos[o * 3 + 2] = -p[1];
    var uu = (p[0] - E.ox) * s / (RX * E.k), dz = (p[2] - E.oz) / E.k - uu * RX * P.tilt;
    uv[o * 2] = clamp((uu + 1) / 2, 0, 1); uv[o * 2 + 1] = clamp((dz / (RZ * K) + 1) / 2, 0, 1);
  });
  G.F.forEach(function (f) { idx.push(f[0], f[1], f[2]); });
  C.F.forEach(function (f) { idx.push(nG + f[0], nG + f[1], nG + f[2]); });
  var geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(idx); geo.computeVertexNormals();
  // (orbit's frame to three's mirrors one axis, so the faces wound outward there face inward here: turned back)
  var nr = geo.attributes.normal.array, out = 0;
  for (var q = 0; q < nG * 3; q += 3) out += nr[q] * (pos[q] - s * S.cx) + nr[q + 1] * (pos[q + 1] - S.cz) + nr[q + 2] * (pos[q + 2] + S.cy);
  if (out < 0) { var ia = geo.index.array; for (q = 0; q < ia.length; q += 3) { var t = ia[q + 1]; ia[q + 1] = ia[q + 2]; ia[q + 2] = t; } geo.computeVertexNormals(); }
  return geo;
}
/* ---- the eyes: build_eye's almond ball, bent round the face, tucked under the lids at the corners ---- */
var EW = SW, EH = SH;
function buildEyeGeometry(E) {
  if (E.S) return buildGlobeGeometry(E);
  var s = E.s, x = E.x, ez = E.ez, cy = E.ey + 0.24, RY = 0.36, SEG = 96, RINGS = 56, TILT = P.tilt;
  var n = (RINGS + 1) * (SEG + 1), pos = new Float32Array(n * 3), uv = new Float32Array(n * 2), ca = Math.cos(-s * TILT), sa = Math.sin(-s * TILT);
  for (var r = 0; r <= RINGS; r++) for (var k = 0; k <= SEG; k++) {
    var ph = Math.PI * r / RINGS, az = 2 * Math.PI * k / SEG;
    var vx = RX * Math.sin(ph) * Math.cos(az), vy = RY * Math.sin(ph) * Math.sin(az), vz = RZ * Math.cos(ph);
    var u = clamp(vx / RX, -1, 1) * s, half = RZ * Math.sqrt(Math.max(1e-6, 1 - u * u)), zn = clamp(vz / half, -1, 1);
    vz = zn * (zn > 0 ? lidTop(u) : lidBot(u)) * K;
    if (Math.abs(u) < 0.999) vy *= Math.pow(Math.max(1e-3, 1 - u * u), -0.3);
    var rx = vx * ca + vz * sa, rz = -vx * sa + vz * ca;
    var px = rx + x, py = vy + cy, pz = rz + ez;
    py += frontY(px, pz) - E.ey;
    var uu = (px - x) * s / RX, dz = pz - ez - uu * RX * TILT, lim = dz > 0 ? lidTop(uu) : lidBot(uu), over = Math.abs(dz) / Math.max(lim, 1e-3);
    py -= 0.07 * Math.pow(Math.min(1, over), 2);
    py += 1.1 * Math.pow(sm(0.97, 1.06, over), 1.5);
    py += 0.1 * Math.pow(sm(0.7, 1.0, Math.abs(px - x) / RX), 1.5);      // (tucked further back at the corners)
    var o = r * (SEG + 1) + k;
    pos[o * 3] = px; pos[o * 3 + 1] = pz; pos[o * 3 + 2] = -py;
    uv[o * 2] = (uu + 1) / 2; uv[o * 2 + 1] = (dz / (RZ * K) + 1) / 2;
  }
  var idx = [];
  for (r = 0; r < RINGS; r++) for (k = 0; k < SEG; k++) {
    var a = r * (SEG + 1) + k, b = a + 1, c = a + SEG + 1, d = c + 1;
    if (s > 0) idx.push(a, c, b, b, c, d); else idx.push(a, b, c, b, d, c);
  }
  var geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(idx); geo.computeVertexNormals();
  // keep the normals pointing out of the front
  var nr = geo.attributes.normal.array, mid = (Math.floor(RINGS / 2) * (SEG + 1) + Math.floor(SEG * 0.75)) * 3;
  var front = 0; for (var q = 0; q < nr.length; q += 3) front += nr[q + 2] * (-pos[q + 2] < cy - 0.2 ? 1 : 0);
  if (front < 0) { var ia = geo.index.array; for (q = 0; q < ia.length; q += 3) { var t = ia[q + 1]; ia[q + 1] = ia[q + 2]; ia[q + 2] = t; } geo.computeVertexNormals(); }
  return geo;
}
/* the painted white and iris for one eye (sclera_image and iris_colours, from the eye generator) */
function paintEye(s, canvas, E) {
  var T = cache.sclera, I = cache.iris, c2 = canvas.getContext('2d'), im = c2.createImageData(EW, EH), d = im.data;
  var IR = P.irisSize, icx = P.gazeX, icz = P.lift, gl = P.glint; if (E && E.S) { IR = E.S.iris_r / E.k * (P.irisSize / DEFAULTS.irisSize); icx = P.gazeX - E.S.xc / E.k; icz = P.lift - P.tilt * E.S.xc / E.k; }      // (in a socket the iris is the eyeball's own, centred on its cornea; the slider scales it about that)
  var glx = icx - 0.38 * IR, glz = icz + 0.42 * IR, glr = 0.13 * IR;
  for (var y = 0; y < EH; y++) for (var x = 0; x < EW; x++) {
    var i = y * EW + x, u = (x + 0.5) / EW * 2 - 1, dz = (1 - (y + 0.5) / EH * 2) * RZ * K, uc = clamp(u, -1, 1), Tp = lidTop(uc), Bt = lidBot(uc);
    var sc = [T.base[i * 3], T.base[i * 3 + 1], T.base[i * 3 + 2]];
    var e = dz > 0 ? dz / Math.max(Tp, 0.02) : -dz / Math.max(Bt, 0.02), up = dz > 0 ? e : 0, lo = dz < 0 ? e : 0, ru = Math.abs(u);
    blendTo(sc, [226, 184, 160], 0.75 * sm(0.0, 0.75, up)); blendTo(sc, [168, 114, 94], 0.5 * sm(0.7, 1.0, up));      // (warm shade under the upper lid, not grey: /* @@SCLERA_MILK@@ */)
    blendTo(sc, [222, 196, 180], 0.35 * sm(0.45, 0.85, lo)); blendTo(sc, [196, 128, 120], 0.6 * sm(0.82, 1.0, lo));
    blendTo(sc, [96, 58, 46], 0.45 * sm(0.78, 1.0, up));      // (the upper lid's contact shadow on the eyeball, deepest against the margin)
    blendTo(sc, [250, 236, 230], 0.5 * Math.exp(-Math.pow((lo - 0.93) / 0.025, 2)) * sm(0.97, 0.7, ru));      // (the tear meniscus: a wet bright line along the lower lid)
    var cs = E && E.S ? 0.4 : 1;      // (in a socket the ball really turns back under the lids and is shaded there by the lids themselves: the painted corner shade is eased off)
    blendTo(sc, [212, 146, 134], cs * Math.pow(sm(0.42, 0.88, ru), 0.8)); blendTo(sc, [214, 126, 120], cs * 0.5 * sm(0.75, 0.97, ru) * Math.max(sm(0.5, 1, up), sm(0.5, 1, lo), sm(0.88, 0.97, ru)));      // (pinker into the corners, reddest where the lids meet the eye)
    // the ball turns back into the socket at the corners and the lids close over it: the white falls into a red shade
    // that deepens to the corner. (After the corner tint, which would otherwise paint over it; the visible white ends
    // near 0.82 of the way out, so the shade starts early. It goes on after the vessels, so they fall into shade too.)
    blendTo(sc, [214, 140, 128], P.flush * clamp(T.soft[i] * 2, 0, 1)); blendTo(sc, [180, 62, 60], 0.68 * P.redness * T.mask[i]);
    blendTo(sc, [140, 70, 64], cs * 0.55 * sm(0.42, 0.76, ru)); blendTo(sc, [44, 18, 17], cs * 0.8 * sm(0.6, 0.87, ru));
    var wx = s * u * RX, wz = dz + u * RX * P.tilt, rr = Math.hypot(wx - icx * s, wz - icz), ai = clamp((IR - rr) * 520 + 0.5, 0, 1);
    if (ai > 0) {
      var X = (wx - icx * s) / IR * s, Z = (wz - icz) / IR;
      var ic = bilinear(I.rgb, I.N, I.N, 3, (X + 1) / 2 * I.N - 0.5, (1 - Z) / 2 * I.N - 0.5), sh = 1 - 0.22 * sm(0.55, 1.0, up) - 0.08 * sm(0.7, 1.0, lo);
      ic = [ic[0] * sh, ic[1] * sh, ic[2] * sh];
      var gd = Math.hypot(wx - glx * s, wz - glz); if (gl > 0) blendTo(ic, [255, 255, 255], gl * 0.95 * sm(glr, glr * 0.45, gd));
      blendTo(sc, ic, ai);
    }
    var o = i * 4; d[o] = sc[0]; d[o + 1] = sc[1]; d[o + 2] = sc[2]; d[o + 3] = 255;
  }
  c2.putImageData(im, 0, 0);
}

/* ======================================================================================================
   The face painting: one texture laid over the head from the front, x -0.5..0.5 and z -0.13..1.0 head heights.
   ====================================================================================================== */
var TPX = 1280, TW = TPX, TH = Math.round(TPX * 1.13), PXU = TPX / HH;     // pixels per head height, per model unit
function texX(xm) { return (xm / HH + 0.5) * TPX; }
function texY(zm) { return (1.0 - zm / HH) * TPX; }
var faceCanvas = document.createElement('canvas'); faceCanvas.width = TW; faceCanvas.height = TH;
var fctx = faceCanvas.getContext('2d', { willReadFrequently: false });
var faceImg = fctx.createImageData(TW, TH);
var roughCanvas = document.createElement('canvas'); roughCanvas.width = 320; roughCanvas.height = Math.round(320 * 1.13);
var browLayer = document.createElement('canvas'); browLayer.width = TW; browLayer.height = TH;
var lashLayer = document.createElement('canvas'); lashLayer.width = TW; lashLayer.height = TH;
var FIELDS = null;
/* fixed noise over the skin (in the rest pattern's model units, as skin_surface scales them): blotches, a fine
   speckle, the slow drift redder or sallower, and the freckles. Real freckles (ephelides) are flat 1-2 mm spots with
   irregular, poorly defined edges, light to dark brown, on the sun-exposed skin; they gather in patches and vary a
   lot in size. So each freckle here is a small blob of one to three overlapping lobes, its edge roughened by a fine
   warp and softened by its own amount, its size drawn so that most are small and a few are large, its tone between a
   light tan and a deeper brown. A slow cluster noise ranks them, so the freckle slider fills patches first instead
   of sprinkling evenly. fr: the rank the slider reveals by, fb: strength, ft: tone (0 light, 1 dark). */
function buildFields() {
  var n = TW * TH, blotch = new Float32Array(n), fine = new Float32Array(n), drift = new Float32Array(n), fleck = new Float32Array(n), fr = new Float32Array(n), fb = new Float32Array(n), ft = new Float32Array(n);
  var CELL = 1 / 7, cells = {};
  function cellOf(ci, cj) {
    var key = ci * 7919 + cj; var c = cells[key]; if (c) return c;
    var rr = rng((ci * 73856093) ^ (cj * 19349663) ^ 5), jx = 0.12 + 0.76 * rr(), jz = 0.12 + 0.76 * rr();
    var keep = rr(), sz = rr(), tone = rr(), nl = rr(), rot = rr() * Math.PI * 2, soft = rr(), str = rr(), el = rr();
    var rad = 0.06 + 0.2 * Math.pow(sz, 2.4), lobes = [[jx, jz, rad]];
    var nlobe = nl < 0.45 ? 0 : nl < 0.8 ? 1 : 2;
    for (var q = 0; q < nlobe; q++) {
      var ang = rot + q * 2.3 + rr() * 0.8, dist = rad * (0.45 + 0.35 * rr());
      lobes.push([jx + Math.cos(ang) * dist, jz + Math.sin(ang) * dist, rad * (0.5 + 0.3 * rr())]);
    }
    // the cluster this freckle sits in: patches across the nose and cheeks, gaps between them
    var cx = (ci + jx) * CELL, cz = (cj + jz) * CELL, cl = fbm2(cx * 0.9, cz * 0.9, 331, 3) + 0.4 * noise2(cx * 2.6, cz * 2.6, 337);
    c = cells[key] = { lobes: lobes, rank: clamp(0.42 * keep + 0.58 * (0.5 + 0.95 * cl), 0, 1), tone: tone, soft: 0.3 + 0.55 * soft,
      str: 0.55 + 0.45 * str, ca: Math.cos(rot), sa: Math.sin(rot), el: 1 + 0.45 * el, reach: rad * 2.4 };
    return c;
  }
  for (var y = 0; y < TH; y++) {
    var Z = 1.0 - (y + 0.5) / TPX, zm = Z * HH;
    for (var x = 0; x < TW; x++) {
      var X = (x + 0.5) / TPX - 0.5, xm = X * HH, i = y * TW + x;
      blotch[i] = 0.5 + 0.38 * fbm2(xm * 1.3, zm * 1.3, 301, 3);
      fine[i] = 0.5 + 0.45 * fbm2(xm * 9, zm * 9, 307, 3);
      drift[i] = 0.75 * noise2(xm * 0.75 + 3.1, zm * 0.75 + 7.7, 313);
      if (Z > 0.22 && Z < 0.82 && Math.abs(X) < 0.42) {
        var gx = xm / CELL, gz = zm / CELL;
        // a warp of the point looked up, scaled to each freckle's own size, so the edges wander instead of tracing
        // circles (a fixed warp would shred the small ones and leave the large ones round)
        var n1x = noise2(gx * 6, gz * 6, 341) + 0.4 * noise2(gx * 13, gz * 13, 343), n1z = noise2(gx * 6 + 7.1, gz * 6, 347) + 0.4 * noise2(gx * 13 + 3.3, gz * 13, 349);
        var ci = Math.floor(gx), cj = Math.floor(gz), best = 0, bc = null;
        for (var a = -1; a <= 1; a++) for (var b = -1; b <= 1; b++) {
          var c = cellOf(ci + a, cj + b), e = 9, wr = 0.3 * c.lobes[0][2], wx = gx + wr * n1x, wz = gz + wr * n1z;
          for (var q = 0; q < c.lobes.length; q++) {
            var L = c.lobes[q], dx = ci + a + L[0] - wx, dz = cj + b + L[1] - wz;
            if (Math.abs(dx) > c.reach || Math.abs(dz) > c.reach) continue;
            var lx = (dx * c.ca + dz * c.sa) / c.el, lz = -dx * c.sa + dz * c.ca;
            e = Math.min(e, Math.hypot(lx, lz) / L[2]);
          }
          if (e >= 1) continue;
          var al = sm(1.0, 1.0 - c.soft, e) * c.str;
          if (al > best) { best = al; bc = c; }
        }
        if (bc) {
          // pigment is not even inside a freckle: a light mottle
          fleck[i] = best * (0.82 + 0.18 * noise2(gx * 14, gz * 14, 353)); fr[i] = bc.rank; fb[i] = bc.str; ft[i] = bc.tone;
        }
      }
    }
  }
  FIELDS = { blotch: blotch, fine: fine, drift: drift, fleck: fleck, fr: fr, fb: fb, ft: ft };
}
/* the skin's relief, for the bump map. It is baked in the head's wrap-around coordinates (uv1, the angle round the
   head and the height), so it follows the surface. Two parts:
   - the fine net of creases at two sizes, from a tileable patch, the same everywhere;
   - the pores, laid on a density map instead of a uniform grid. Studies of facial pores (Flament et al. 2015,
     Kim et al. 2018) find them largest and most numerous on the nose and the forehead and far fewer on the outer
     cheeks; sculptors keep them finest round the eyes and on the lips' edge and stretch them along the skin's lines.
     So every site of a fine lattice holds a pore only where the map's density beats its own random value, the
     density and size are broken up by a slow noise (pores come in patches, not as an even field), and on the cheeks
     the pores are drawn out down and outward, the way sagging cheek pores turn into short teardrops. */
var PORE_U0 = 0.5 - 0.36 * Math.PI, PORE_U1 = 0.5 + 0.36 * Math.PI;
/* the pores' scale, measured (pores thread, 2026-11-21). Flament et al. 2015 (Clin Cosmet Investig Dermatol 8:85,
   2,585 women, cheek, pores counted from 250 um across): Caucasian women 18-29 have 64 visible pores per cm2 of
   cheek and a mean pore area of 0.16 mm2 (about 0.45 mm across). The lattice's cell is set so the medial cheek's
   density weight (0.6, poreRegion) gives 64/cm2: cell = sqrt(0.6 / 64) cm = 0.968 mm, a head height being HH = 8.6
   units of 27 mm (skin_layers.py: 1 unit is about 2.7 cm). The radius factor puts the dark part of a
   medial-cheek pore (where the pit is past a tenth of its depth, 0.85 of its radius) at 0.16 mm2. It was 1.86 mm cells
   and pits about 0.95 mm across: four times the measured area at a quarter of the density, read as dark pinpricks.
   The other regions keep their weights relative to the cheek (nose and forehead most, round the eyes least:
   Kim et al. 2018, Skin Res Technol 24:367). */
var PORE_CELL_MM = Math.sqrt(0.6 / 64) * 10, PORE_RAD = 0.29, UNIT_MM = 27;
var PORE = { d: 0, s: 0, k: 0, st: 1, horiz: 0 }, BUMPLIP = null;
/* the lips' relief over the mouth's box of the bump: smooth, slightly full vermilion cut by the furrows, its rolled
   border standing up, and the skin's creases and pores gone where the lip is */
function bakeLips() {
  var L = BUMPLIP; if (!L) return;
  var fam = lipFamily(), d = L.im.data;
  for (var q = 0; q < L.w * L.h; q++) {
    var X = L.X[q], w = FACE_WARP(L.Z[q]); lipAt(X, w, fam);
    var hh = lerp(L.base[q], 0.12 - 1.15 * LIP.groove * lerp(1, LIP_LAYERS.BASE_FURROW, P.lipLayers == null ? 1 : P.lipLayers), LIP.lip) + 0.28 * LIP.edge;
    var o = ((L.y0 + Math.floor(q / L.w)) * L.W + L.x0 + (q % L.w)) * 4, val = clamp(160 + hh * 120, 0, 255);
    d[o] = d[o + 1] = d[o + 2] = val;
  }
  L.c2.putImageData(L.im, 0, 0, L.x0, L.y0, L.w, L.h);
}
function poreRegion(X, Z, fw) {
  function g(v, v0, s) { var t = (v - v0) / s; return Math.exp(-t * t); }
  var ax = Math.abs(X), D = 0.3, S = 0.88, Kd = 0.85, es = P.eyeSpacing;
  function put(w, d, s, k) { w = clamp(w, 0, 1); D += (d - D) * w; S += (s - S) * w; Kd += (k - Kd) * w; }
  put(sm(0.6, 0.68, Z) * sm(0.95, 0.82, Z) * g(X, 0, 0.22), 0.72, 0.92, 0.9);       // forehead
  put(g(X, 0, 0.05) * g(Z, 0.6, 0.05), 0.8, 1.0, 1.0);                              // between the brows
  put(g(ax, 0.11, 0.045) * g(Z, 0.37, 0.06), 0.6, 1.05, 0.95);                       // the cheek beside the nose
  put(g(X, 0, 0.075) * g(Z, 0.1, 0.055), 0.72, 1.05, 0.95);                           // chin
  put(g(X, 0, 0.08) * g(Z, 0.29, 0.03), 0.3, 0.62, 0.7);                           // upper lip
  put(g(X, 0, 0.045) * g(Z, 0.39, 0.085), 1.0, 1.35, 1.15);                           // nose, bridge to tip
  put(g(ax, 0.06, 0.035) * g(Z, 0.345, 0.022), 1.0, 1.4, 1.15);                         // the nose's wings
  put(g(ax, es, 0.12) * g(Z, 0.525, 0.07), 0.05, 0.55, 0.5);                          // round the eyes: almost none, fine
  put(g(X, 0, 0.1) * g(Z, 0.235, 0.03), 0, 0.5, 0);                                   // the lips themselves
  put(1 - fw, 0.26, 0.8, 0.75);                                                      // the sides, the scalp, the neck
  PORE.d = D; PORE.s = S; PORE.k = Kd;
  PORE.st = 1 + 0.6 * sm(0.07, 0.15, ax) * g(Z, 0.33, 0.09) * fw;                     // cheek pores drawn out
  PORE.horiz = 0.18 * sm(0.62, 0.7, Z) * fw;                                          // forehead pores a little wide
}
function buildBumpTile() {
  var kept = PC.get('bump');      // (kept from the last visit: the startup cache)
  if (kept) {
    var kc = document.createElement('canvas'); kc.width = kept.im.width; kc.height = kept.im.height;
    var kx = kc.getContext('2d'); kx.putImageData(kept.im, 0, 0);
    var KB = Object.assign({}, kept.LB); KB.im = kept.im; KB.c2 = kx; KB.W = kept.im.width; BUMPLIP = KB;
    return { canvas: kc, repeat: [1 / (PORE_U1 - PORE_U0), 1], offset: [-PORE_U0 / (PORE_U1 - PORE_U0), 0] };
  }
  // 1. the crease net, a tileable patch (as before, now without pits)
  var N = 512, SPAN = 3.5, net = new Float32Array(N * N);
  function layer(cellsAcross, seed) {
    var pts = [];
    for (var j = 0; j < cellsAcross; j++) for (var i = 0; i < cellsAcross; i++) { var r = rng(seed + j * 977 + i * 13); pts.push([r(), r()]); }
    return function (u, v) {      // F1 and F2 (cell units), wrapping
      var gx = u * cellsAcross, gy = v * cellsAcross, ci = Math.floor(gx), cj = Math.floor(gy), f1 = 9, f2 = 9;
      for (var a = -1; a <= 1; a++) for (var b = -1; b <= 1; b++) {
        var ii = ((ci + a) % cellsAcross + cellsAcross) % cellsAcross, jj = ((cj + b) % cellsAcross + cellsAcross) % cellsAcross, p = pts[jj * cellsAcross + ii];
        var dd = Math.hypot(ci + a + p[0] - gx, cj + b + p[1] - gy);
        if (dd < f1) { f2 = f1; f1 = dd; } else if (dd < f2) f2 = dd;
      }
      return [f1, f2];
    };
  }
  var L1 = layer(Math.round(12 * SPAN), 5), L2 = layer(Math.round(27 * SPAN), 7);
  for (var y = 0; y < N; y++) for (var x = 0; x < N; x++) {
    var u = (x + 0.5) / N, v = (y + 0.5) / N, a1 = L1(u, v), a2 = L2(u, v);
    net[y * N + x] = sm(0, 0.2, (a1[1] - a1[0]) / 2) * 0.3 + sm(0, 0.25, (a2[1] - a2[0]) / 2) * 0.2;
  }
  function netAt(u, v) {        // bilinear, wrapping
    var fx = u * N - 0.5, fy = v * N - 0.5, x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
    var xa = ((x0 % N) + N) % N, xb = (xa + 1) % N, ya = ((y0 % N) + N) % N, yb = (ya + 1) % N;
    return lerp(lerp(net[ya * N + xa], net[ya * N + xb], tx), lerp(net[yb * N + xa], net[yb * N + xb], tx), ty);
  }
  // 2. a coarse grid over uv1: where each point lies on the face (X, Z), how front-facing it is, and the distance
  //    along the surface (A round the head from the front line, B up from the neck), so the pores keep one size
  var GU = 384, GV = 192, GN = (GU + 1) * (GV + 1);
  var gX = new Float32Array(GN), gY = new Float32Array(GN), gA = new Float32Array(GN), gB = new Float32Array(GN), gF = new Float32Array(GN), gO = new Float32Array(GN);
  var gD = new Float32Array(GN), gS = new Float32Array(GN), gK = new Float32Array(GN), gSt = new Float32Array(GN), gH = new Float32Array(GN);
  for (var j = 0; j <= GV; j++) {
    var Zg = clamp((j / GV) * 1.13 - 0.13, NECK, 1);
    for (var i = 0; i <= GU; i++) {
      var th = (PORE_U0 + (PORE_U1 - PORE_U0) * i / GU - 0.5) / 0.36, k = j * (GU + 1) + i;
      headSection(Zg, Math.cos(th), Math.sin(th)); gX[k] = SEC[0]; gY[k] = SEC[1]; gF[k] = sm(0.05, 0.6, Math.cos(th));
    }
  }
  var mid = GU / 2;
  for (j = 0; j <= GV; j++) {
    var r0 = j * (GU + 1); gA[r0 + mid] = 0;
    for (i = mid + 1; i <= GU; i++) gA[r0 + i] = gA[r0 + i - 1] + Math.hypot(gX[r0 + i] - gX[r0 + i - 1], gY[r0 + i] - gY[r0 + i - 1]);
    for (i = mid - 1; i >= 0; i--) gA[r0 + i] = gA[r0 + i + 1] - Math.hypot(gX[r0 + i] - gX[r0 + i + 1], gY[r0 + i] - gY[r0 + i + 1]);
  }
  for (i = 0; i <= GU; i++) {
    gB[i] = 0;
    for (j = 1; j <= GV; j++) { var k1 = j * (GU + 1) + i, k0 = k1 - (GU + 1); gB[k1] = gB[k0] + Math.hypot(gX[k1] - gX[k0], gY[k1] - gY[k0], 1.13 / GV); }
  }
  for (j = 0; j <= GV; j++) for (i = 0; i <= GU; i++) {
    var kk = j * (GU + 1) + i, ii2 = Math.min(i + 1, GU), ii1 = Math.max(i - 1, 0);
    poreRegion(gX[kk], clamp((j / GV) * 1.13 - 0.13, NECK, 1), gF[kk]);
    // patches with more pores and patches with fewer, and a slow swell in their size (on the surface, A and B)
    gD[kk] = PORE.d * clamp(1 + 1.15 * fbm2(gA[kk] * 8, gB[kk] * 8, 401, 3), 0.2, 1.6); gS[kk] = PORE.s * (1 + 0.3 * fbm2(gA[kk] * 14 + 3.3, gB[kk] * 14, 409, 2)); gK[kk] = PORE.k; gSt[kk] = PORE.st; gH[kk] = PORE.horiz;
    // which way along A is "outward" (away from the nose), for the cheek pores' tilt
    gO[kk] = Math.sign(gX[kk]) * Math.sign((gX[j * (GU + 1) + ii2] - gX[j * (GU + 1) + ii1]) || 1);
  }
  // 3. bake: crease net plus pores, 3072 x 1536 over uv1 (u PORE_U0..PORE_U1, v 0..1)
  var W = 4096, H = 2048, cv = document.createElement('canvas');      // (0.14 mm a texel: a cheek pore is about 3 texels across)
   cv.width = W; cv.height = H;
  var c2 = cv.getContext('2d'), im = c2.createImageData(W, H), d = im.data;
  var C0 = PORE_CELL_MM / (HH * UNIT_MM), TILT = 0.35, ct = Math.cos(TILT), st0 = Math.sin(TILT);
  function at(arr, k00, tx, ty) { return lerp(lerp(arr[k00], arr[k00 + 1], tx), lerp(arr[k00 + GU + 1], arr[k00 + GU + 2], tx), ty); }
  // the mouth's box (|X| < 0.16, Z 0.14..0.36): its skin relief is kept, so the lips can be laid over it again
  var jm = Math.round((0.25 + 0.13) / 1.13 * GV) * (GU + 1), im0 = GU, im1 = 0;
  for (var ii = 0; ii <= GU; ii++) if (Math.abs(gX[jm + ii]) < 0.16 && gF[jm + ii] > 0.5) { im0 = Math.min(im0, ii); im1 = Math.max(im1, ii); }
  var LB = { x0: Math.floor(im0 / GU * W), x1: Math.ceil((im1 + 1) / GU * W), y0: Math.floor((1 - (0.36 + 0.13) / 1.13) * H), y1: Math.ceil((1 - (0.14 + 0.13) / 1.13) * H) };
  LB.w = LB.x1 - LB.x0; LB.h = LB.y1 - LB.y0; LB.base = new Float32Array(LB.w * LB.h); LB.X = new Float32Array(LB.w * LB.h); LB.Z = new Float32Array(LB.w * LB.h);
  for (var py = 0; py < H; py++) {
    var v = 1 - (py + 0.5) / H, gj = v * GV, j0 = Math.min(GV - 1, Math.floor(gj)), ty = gj - j0;
    for (var px = 0; px < W; px++) {
      var fu = (px + 0.5) / W, gi = fu * GU, i0 = Math.min(GU - 1, Math.floor(gi)), tx = gi - i0, k00 = j0 * (GU + 1) + i0;
      var A = at(gA, k00, tx, ty), B = at(gB, k00, tx, ty), Dn = at(gD, k00, tx, ty), Sz = at(gS, k00, tx, ty), Kd = at(gK, k00, tx, ty);
      var stc = at(gSt, k00, tx, ty), hz = at(gH, k00, tx, ty), out = gO[k00] || 1;
      // the long axis: down and outward on the cheek (stretch stc), across on the forehead (1 + hz)
      var la = out * st0, lb = -ct, sx = stc, sy = 1;
      if (hz > stc - 1) { la = 1; lb = 0; sx = 1 + hz; }
      var a = A / C0, b = B / C0, ci = Math.floor(a), cj = Math.floor(b), pit = 0;
      for (var oa = -1; oa <= 1; oa++) for (var ob = -1; ob <= 1; ob++) {
        var ca = ci + oa, cb = cj + ob, rk = hash(ca, cb, 23) * 0.5 + 0.5;
        if (Dn <= rk) continue;
        var amp = sm(rk, rk + 0.08, Dn);
        var dx = ca + 0.15 + 0.7 * (hash(ca, cb, 29) * 0.5 + 0.5) - a, dy = cb + 0.15 + 0.7 * (hash(ca, cb, 31) * 0.5 + 0.5) - b;
        var l = dx * la + dy * lb, t2 = -dx * lb + dy * la, dd = Math.hypot(l / sx, t2 / sy);
        var r2 = hash(ca, cb, 37) * 0.5 + 0.5, r3 = hash(ca, cb, 41) * 0.5 + 0.5, rad = PORE_RAD * Sz * (0.7 + 0.6 * r2 * r2);
        if (dd >= rad) continue;
        pit = Math.max(pit, sm(rad, 0.2 * rad, dd) * amp * Kd * (0.7 + 0.6 * r3));
      }
      var uu = PORE_U0 + (PORE_U1 - PORE_U0) * fu;
      var h = netAt(uu * HH / SPAN, v * 1.13 * HH / SPAN) - pit * 1.45;
      var val = clamp(160 + h * 120, 0, 255), o = (py * W + px) * 4;
      d[o] = d[o + 1] = d[o + 2] = val; d[o + 3] = 255;
      if (py >= LB.y0 && py < LB.y1 && px >= LB.x0 && px < LB.x1) {
        var lq = (py - LB.y0) * LB.w + (px - LB.x0); LB.base[lq] = h; LB.X[lq] = at(gX, k00, tx, ty); LB.Z[lq] = v * 1.13 - 0.13;
      }
    }
  }
  c2.putImageData(im, 0, 0);
  PC.put('bump', { im: im, LB: Object.assign({}, LB) });
  LB.im = im; LB.c2 = c2; LB.W = W; BUMPLIP = LB;
  return { canvas: cv, repeat: [1 / (PORE_U1 - PORE_U0), 1], offset: [-PORE_U0 / (PORE_U1 - PORE_U0), 0] };
}
/* ---- the eyeshadow wash, per pixel round one eye (eyeshadow_image), and the rosier lid margin ---- */
function washAt(u, dz, base, dark, low) {
  var uc = clamp(u, -1, 1), T = lidTop(uc), B = lidBot(uc), above = dz - T, below = -B - dz;
  var tall = 0.46 + 0.16 * sm(-0.2, 0.9, u);
  // (shadowInner: how far the wash runs in past the inner corner toward the nose; at 0 it starts on the lid itself)
  var across = lerp(sm(-0.92, -0.35, u), sm(-1.3, -0.7, u) * sm(-1.55, -1.3, u), P.shadowInner) * (0.85 + 0.15 * sm(-0.2, 0.8, u)) * sm(1.5, 1.0, u);
  var ext = 0.05 * sm(0.95, 1.1, u), lid = sm(-0.012 - ext, 0.012, above) * (1 - sm(0.3 * tall, tall, above));
  var deep = sm(0.1, 1.0, u) * (1 - sm(0, 0.5 * tall, above)) * sm(-0.005, 0.02, above);
  var vwedge = sm(0.55, 1.05, u) * (1 - sm(0.3 * tall, 1.1 * tall, Math.abs(dz - (T + 0.07 + 0.2 * Math.max(0, u - 0.9)))));
  deep = clamp(Math.max(deep * 0.8, 0.6 * vwedge * sm(1.5, 0.95, u)), 0, 1);
  var col = mix3(base, dark, deep), a = 0.8 * lid * across + 0.1 * deep * lid * across;
  var lw = clamp(sm(-0.01 - ext, 0.015, below) * (1 - sm(0.06, 0.3, below)) * sm(-1.0, -0.5, u) * sm(1.35, 1.0, u) * P.lower, 0, 1);
  col = mix3(col, low, lw);
  a = Math.max(a, 0.5 * lw * (0.7 + 0.3 * sm(0, 0.9, u)));
  var hollow = P.shadowInner * Math.exp(-(Math.pow((u + 1.02) / 0.26, 2) + Math.pow((dz - 0.04) / 0.3, 2)));
  col = mix3(col, base, clamp(hollow, 0, 1) * (1 - lw) * 0.6);
  a = Math.max(a, 0.2 * hollow);
  a *= 1 - 0.45 * sm(0.85, 1.35, u) - 0.4 * sm(-0.85, -1.35, u);
  var smoke = warpedFbm(u * 2.2, dz * 2.6, 9, 2.5);
  a *= lerp(1, clamp(0.95 + 0.6 * smoke, 0.55, 1.3), P.smoke) * P.shadowStrength * 0.78;
  if (Math.abs(u) < 1 && above < 0 && below < 0) a = 0;
  WASH.c = col; WASH.a = clamp(a, 0, 0.97);
  // the soft lid margin just outside the opening, a little rosier
  var sd = Math.abs(u) < 1 ? Math.min(T - dz, dz + B) : -1;
  WASH.m = (sd < 0 && sd > -0.05) ? 0.3 * sm(-0.05, -0.004, sd) * sm(0.9, 0.5, Math.abs(u)) : 0; WASH.up = dz > 0;
  // the lid margin itself, as it is: its inner face turns in toward the eyeball (shaded, the upper lid's most, as it
  // faces down and is shut in by the lashes), and its back edge is the waterline, moist and pinker, meeting the eye
  // in a wet line. Graded across the margin, so lid and eyeball meet softly instead of at a pale, evenly lit band.
  WASH.sd2 = sd; var cf = Math.abs(u) < 1 ? sm(1.04, 0.9, Math.abs(u)) : 0; WASH.cr = sm(0.55, 0.95, Math.abs(u));      // (cr: toward the corners, where the inner lid shows most and is reddest)
  // (sd > 0 is inside the opening line: the margin's visible skin runs about 0.05 in before the eyeball takes over)
  WASH.wl = sd > 0 ? sm(WASH.up ? 0.022 : 0.014, WASH.up ? 0.04 : 0.03, sd) * cf : 0;
  WASH.sh = sd > -0.012 ? sm(-0.012, 0.03, sd) * cf : 0;
}
var WASH = { c: null, a: 0, m: 0, up: true, wl: 0, sh: 0, cr: 0, sd2: 0 };

/* @@LIP_LAYERS@@ */
/* ---- the lips in two layers (John 2026-11-20: "a smoother pink under layer and a more rough layer on top") ----
   What a lip is: the red of the lip (the vermilion) is a thin, lightly keratinised epithelium, a few cell layers of
   stratum corneum against the dozen or more of the face's skin, with no hair, no sweat glands and almost no sebum,
   over tall dermal papillae whose capillary loops come close to the surface and almost no melanin. So it is red
   because the blood shows through it, it holds little water (its loss of water through the surface is several times
   the cheek's, Kobayashi and Tagami 2004), and it is wettest where the tongue and the inner mucosa keep it wet, at
   the parting, drying toward the border. Its surface is cut by the fine grooves of the lip print, mostly vertical in
   women (Tsuchihashi type I), and where it dries the cornified layer lifts in fine flakes.
   How production shaders draw it: a lip mask over the one skin shader (NVIDIA's digital human: the skin's micro
   normal taken off the lips, more specular, a coat added for the wet with its roughness lowered; Unreal's digital
   humans: the most scatter on the lips, its own boundary bleed at the mouth), and a dual lobe. So here, under the
   lips' own mask:
   - the under layer: the painted lip colour, a little pinker and more saturated (the blood under a thin epithelium),
     scattered redder than the skin (LIP_LAYERS.WRAP scales the skin's wrapped light per channel: red as the skin,
     green absorbed soonest, blue a little less, so the shadowed edge stays rose, not orange), its relief keeping only BASE_FURROW of the grooves, and a smooth, low specular
     (BASE_ROUGH, dry to wet);
   - the top layer: three.js's clearcoat, as a second lobe with its own normal. It carries the grooves at full depth
     and the dry flakes, its roughness from COAT_ROUGH (dry at the border, wet at the parting) and its weight from
     COAT; where it is dry it whitens the colour a little (DRY_VEIL), as dry, flaking lips look paler at their edge.
   Measured from the head: HEAD_MM is the head's height (HH model units of 27 mm, skin_layers' scale), so the mouth
   (0.164 heads) is about 38 mm and each lip's red about 9 mm high. The grooves are PITCH_MM apart at the parting
   (fanning wider toward the border), about 0.2 mm wide, and the flakes FLAKE_MM across. */
var LIP_LAYERS = { HEAD_MM: HH * 27, PITCH_MM: 1.1, FLAKE_MM: 0.45, BASE_FURROW: 0.35, BASE_ROUGH: [0.36, 0.24],
  COAT: [0.6, 0.9], COAT_ROUGH: [0.46, 0.22], WRAP: [1.0, 0.55, 0.65], ROSE: 0.06, SATURATE: 0.12, DRY_VEIL: 0.05, FLAKE: 0.12, COAT_BUMP: 1.6, BASE_SPEC: 0.35 };
var LIP_PITCH = LIP_LAYERS.PITCH_MM / LIP_LAYERS.HEAD_MM, LIP_FLAKE = LIP_LAYERS.FLAKE_MM / LIP_LAYERS.HEAD_MM;      // (in head heights)
var LIPMAP = null;      // (the lips' own map beside the face (its planar uv): red, the lip; green, how wet; blue, the top layer's relief: grooves and flakes)
function lipMapCanvas() {
  if (!LIPMAP) { var c = document.createElement('canvas'); c.width = TW; c.height = TH; LIPMAP = { c: c, x: c.getContext('2d') }; LIPMAP.img = LIPMAP.x.createImageData(TW, TH); }
  return LIPMAP;
}
/* ---- the lips' colour (lip_painting), per pixel; returns colour and alpha into LIP ---- */
var LIP = { c: [0, 0, 0], a: 0, gloss: 0, lip: 0, groove: 0, moist: 0, edge: 0 };
/* ---- the lips' micro-surface: the furrows of the vermilion ----
   The red of the lips is crossed by fine grooves that run from the parting out to the border (the "lip print";
   Tsuchihashi's types). In women the most common pattern is clear vertical grooves across the lip (type I), some
   stopping part way (I') or branching (II); toward the border of the lower lip they break into an intersecting,
   net-like pattern (types III and IV). The grooves fan slightly, wider apart at the border than at the parting, fade
   out on the wet inner lip and at the border, and each has its own depth. They are what breaks the lips' highlight
   into fine vertical streaks. x: across the mouth (head heights / mouth width), t: 0 at the parting, 1 at the
   border, up: the upper lip. Returns the groove depth, 0..1. */
function lipFurrow(x, t, up) {
  var u = up ? 1 : 0, s = x / (1 + 0.45 * t), SP = LIP_PITCH;      // (LIP_LAYERS: 1.1 mm at the parting)
  var ph = s / SP + 0.35 * fbm2(x * 40 + 3 * u, t * 1.6, 61 + u, 2) + 0.07 * noise2(x * 260, t * 6, 63 + u), k = Math.floor(ph), f = ph - k;
  var r1 = hash(k, u, 71) * 0.5 + 0.5, r2 = hash(k, u, 73) * 0.5 + 0.5, r3 = hash(k, u, 75) * 0.5 + 0.5;
  var t0 = 0.06 + 0.35 * r2 * r2, t1 = 0.72 + 0.28 * r3;
  var g = Math.exp(-Math.pow((f - 0.5 - 0.28 * (r3 - 0.5)) / (0.15 + 0.07 * r1), 2)) * (0.2 + 0.8 * r1 * r1) * sm(t0, t0 + 0.12, t) * sm(t1, t1 - 0.15, t);
  // a branch now and then: a shallower groove splitting off part way out
  var fb = ph + 0.5 + 0.6 * (t - 0.5), kb = Math.floor(fb), gb = Math.exp(-Math.pow((fb - kb - 0.5) / 0.09, 2)) * sm(0.45, 0.65, t) * (hash(kb, u, 77) > 0.55 ? 0.5 : 0);
  g = Math.max(g, gb);
  if (!up) {
    // the outer third of the lower lip: grooves crossing into a net
    var nx = x / 0.0075, nt = t / 0.11 + 0.6 * nx, ci = Math.floor(nx), cj = Math.floor(nt), f1 = 9, f2 = 9;
    for (var a = -1; a <= 1; a++) for (var b = -1; b <= 1; b++) {
      var px = ci + a + 0.5 + 0.4 * hash(ci + a, cj + b, 79), py = cj + b + 0.5 + 0.4 * hash(ci + a, cj + b, 81), dd = Math.hypot(px - nx, py - nt);
      if (dd < f1) { f2 = f1; f1 = dd; } else if (dd < f2) f2 = dd;
    }
    var net = sm(0.12, 0.0, f2 - f1) * 0.4, wnet = sm(0.5, 0.8, t) * sm(1.0, 0.85, t);
    g = lerp(g, Math.max(0.55 * g, net), wnet);
  }
  return clamp(g, 0, 1);
}
function lipAt(X, w, fam) {
  var x = X / P.mouthWidth, ax = Math.abs(x), hl = lipHeights();
  var zl = 0.258 + 0.007 * P.smile * Math.pow(ax / 0.082, 2);
  var bow = 0.006 * Math.exp(-Math.pow((ax - 0.019) / 0.011, 2));
  var top = 0.258 + (0.038 + bow - 0.012 * Math.pow(ax / 0.082, 2)) * hl[0];
  var pinch = Math.sqrt(clamp(1 - Math.pow(ax / 0.081, 2), 0, 1));
  top = zl + (top - zl) * Math.pow(pinch, 0.8);
  var bot = zl - 0.039 * Math.pow(pinch, 1.4) * hl[1];
  var upper = sm(top + 0.0022, top - 0.0022, w) * sm(zl - 0.002, zl + 0.001, w);
  var lower = sm(bot - 0.007, bot + 0.005, w) * sm(zl + 0.002, zl - 0.001, w);
  upper *= sm(0.084, 0.076, ax); lower *= sm(0.084, 0.076, ax);
  var lip = Math.max(upper, lower);
  var tu = clamp((w - zl) / Math.max(top - zl, 1e-4), 0, 1), tl = clamp((zl - w) / Math.max(zl - bot, 1e-4), 0, 1);
  var col = fam.MID.slice();
  if (upper > lower) col = mix3(col, fam.UP, 0.7 * sm(0, 0.35, tu));
  var full = Math.exp(-Math.pow((tl - 0.5) / 0.28, 2)) * Math.exp(-Math.pow(x / 0.045, 2)) * (lower >= upper ? 1 : 0);
  col = mix3(col, fam.HI, 0.75 * full);
  var tub = Math.exp(-Math.pow((tu - 0.5) / 0.3, 2)) * Math.exp(-Math.pow(x / 0.05, 2)) * (upper > lower ? 1 : 0);
  col = mix3(col, fam.HI, 0.4 * tub);
  var inner = upper > lower ? sm(0.35, 0, tu) : sm(0.3, 0, tl), corner = sm(0.045, 0.078, ax);
  col = mix3(col, fam.DEEP, clamp(0.3 * inner + 0.12 * corner, 0, 1));
  var part = Math.exp(-Math.pow((w - zl) / 0.0015, 2)) * sm(0.078, 0.05, ax);
  col = mix3(col, fam.PART, clamp(0.8 * part, 0, 1));
  // the furrows (lipFurrow): a shade darker and a little deeper red in each groove, a touch lighter on the ridges
  var gF = lip > 0.01 ? lipFurrow(x, upper > lower ? tu : tl, upper > lower) : 0;
  col = [col[0] * (1 - 0.08 * gF + 0.02), col[1] * (1 - 0.14 * gF + 0.02), col[2] * (1 - 0.12 * gF + 0.02)];
  // how wet the surface is: most on the lower lip's middle and along the parting, drying out toward the border
  var moist = Math.max(upper > lower ? 0.6 * sm(0.45, 0.1, tu) : sm(0.85, 0.35, tl), 0) * sm(0.075, 0.03, ax);
  moist = clamp(moist * (P.lipMoist == null ? 1 : P.lipMoist), 0, 1);
  // (the two layers: the under layer pinker and more saturated, the blood under a thin epithelium; the top layer's dry
  // flakes, toward the border where it is driest, and its pale veil where it is dry)
  var LL = LIP_LAYERS, lay = P.lipLayers == null ? 1 : P.lipLayers, tt = upper > lower ? tu : tl, dry = 1 - moist;
  var fn = noise2(X / LIP_FLAKE, w / (0.7 * LIP_FLAKE), 91) * 0.6 + noise2(X / (0.5 * LIP_FLAKE), w / (0.4 * LIP_FLAKE), 93) * 0.4;
  var flake = lip > 0.01 ? sm(0.15, 0.55, fn) * sm(0.45, 0.95, tt) * dry * lay : 0;
  if (lay > 0 && lip > 0.01) {
    var gy = (col[0] + col[1] + col[2]) / 3, sat = 1 + LL.SATURATE * lay * (1 - P.lipstickAmt);
    col = [gy + (col[0] - gy) * sat, gy + (col[1] - gy) * sat, gy + (col[2] - gy) * sat];
    var rose = LL.ROSE * lay * (1 - P.lipstickAmt); col = [col[0], col[1] * (1 - 0.5 * rose), col[2] * (1 + rose)];      // (toward the rose of oxygenated blood: a little less green, a little more blue)
    var veil = lay * (LL.DRY_VEIL * dry * sm(0.3, 1.0, tt) + 0.12 * flake) * (1 - 0.7 * P.lipstickAmt);
    col = mix3(col, [Math.min(255, gy * 1.28 + 30), Math.min(255, gy * 1.18 + 22), Math.min(255, gy * 1.16 + 20)], clamp(veil, 0, 1));
  }
  var a = lip * (0.9 - 0.18 * corner);
  if (P.lipstickAmt > 0) {     // lipstick: the colour carried over the same forms, fuller to the edge
    var shade = (col[0] + col[1] + col[2]) / (fam.MID[0] + fam.MID[1] + fam.MID[2]);
    col = mix3(col, [fam.LS[0] * shade, fam.LS[1] * shade, fam.LS[2] * shade], P.lipstickAmt * (1 - 0.6 * part));
    a = lerp(a, Math.min(0.97, lip * (1 - 0.35 * corner)), P.lipstickAmt);
  }
  a = Math.max(a, part * 0.75);
  var rim = Math.exp(-Math.pow((w - top - 0.005) / 0.0028, 2)) * sm(0.065, 0.03, ax) * (1 - upper) * P.lipLine;
  col = mix3(col, fam.RIM, clamp(rim * (1 - lip), 0, 1));
  a = Math.max(a, 0.07 * rim);
  // the vermilion border stands up as a fine rolled edge (the 'white roll') above the upper lip and below the lower
  var edge = Math.max(Math.exp(-Math.pow((w - top - 0.0015) / 0.003, 2)), 0.6 * Math.exp(-Math.pow((w - bot + 0.002) / 0.0035, 2))) * sm(0.075, 0.04, ax);
  LIP.c = col; LIP.a = clamp(a, 0, 1); LIP.lip = lip; LIP.groove = gF; LIP.moist = moist; LIP.edge = edge; LIP.flake = flake;
}
function lipFamily() {
  var m = hex(P.lipTone), d0 = [178, 104, 96];
  return { MID: m, UP: scale3(m, ratio(d0, [168, 92, 90])), HI: scale3(m, ratio(d0, [194, 124, 114])), DEEP: scale3(m, ratio(d0, [134, 62, 66])),
    PART: scale3(m, ratio(d0, [98, 40, 46])), RIM: mix3(hex(P.skinTone), [255, 240, 228], 0.45), LS: hex(P.lipstick) };
}

/* ---- the brows (brow_image): Poisson-disk roots, hairs that follow the brow's growth, a powder under them ---- */
/* brow arc (apply-brow-arc.py) */
var BROW_ARC = { t: [0, 0.03, 0.25, 0.47, 0.63, 0.8, 1], top: [25.8, 26.9, 29.6, 30.9, 29.4, 26.4, 21.8], thick: [8.4, 9.6, 0.5, 1.4] };      // (mm over the inner corners' line: the upper margin Park 2017's; the height eased out along the brow, apply-brow-arc.py)
/* the brow's height (mm) along it: full through the head and body, then easing out on a cosine to a fine tail with no
   slope left at the end, so it thins softly instead of ending in a blunt rod (John: "soft easeout in thickness") */
function browThickMM(t) { var T = BROW_ARC.thick; return (T[2] + (T[1] - T[2]) * (0.5 + 0.5 * Math.cos(Math.PI * Math.pow(t, T[3])))) * lerp(T[0] / T[1], 1, sm(0, 0.08, t)); }      // (T: the head's height, the body's, the tail's, the ease's power)
function browTab(tab, t) {      // (a cubic through the table's points)
  var T = BROW_ARC.t, n = T.length, i = 0; t = clamp(t, 0, 1);
  while (i < n - 2 && t > T[i + 1]) i++;
  function m(j) { return j <= 0 ? (tab[1] - tab[0]) / (T[1] - T[0]) : j >= n - 1 ? (tab[n - 1] - tab[n - 2]) / (T[n - 1] - T[n - 2]) : (tab[j + 1] - tab[j - 1]) / (T[j + 1] - T[j - 1]); }
  var h = T[i + 1] - T[i], s = (t - T[i]) / h, s2 = s * s, s3 = s2 * s;
  return (2 * s3 - 3 * s2 + 1) * tab[i] + (s3 - 2 * s2 + s) * h * m(i) + (-2 * s3 + 3 * s2) * tab[i + 1] + (s3 - s2) * h * m(i + 1);
}
/* the brow's middle line and half-height at u (the eye's units out from the pupil), in mm over the corner line, the arch
   applied, before browHeight and browThick */
function browArcMM(u) {
  var Kb = RX / 1.1, us0 = -0.6, us1 = 1.1 * P.browLen, t = (clamp(u * Kb, us0, us1) - us0) / (us1 - us0), sxb = P.sex || 0;
  var top = browTab(BROW_ARC.top, t), bot = top - browThickMM(t), c0 = BROW_ARC.top[0] - 0.5 * browThickMM(0);
  return [c0 + P.browArch * (1 - 0.6 * sxb) * (0.5 * (top + bot) - c0), 0.5 * (top - bot)];
}
function browCentre(u) {
  var sxb = P.sex || 0, mmu = HH / 219, a = browArcMM(u);
  var zc = a[0] * mmu + P.browHeight - 0.06 * sxb, r = a[1] * mmu * P.browThick * (1 + 0.15 * sxb);      // (sex: his brows sit lower on the ridge, flatter, heavier)
  return [zc - u * RX * P.tilt, r];
}
/* the brow ridge's crest raised and lowered with the brow's middle line (head heights; the eye's side, x > 0) */
function browRidgeArc(x, z, es) {
  var u = (x - P.eyeSpacing) * HH / RX, dz = 0.8 * (browArcMM(u)[0] - 22.0) / 219;
  return gauss(x, z, 0.15 * es, 0.62 + dz, x < 0.15 * es ? 0.075 : 0.12, 0.052, 0.03 * P.browRidge) - gauss(x, z, 0.15 * es, 0.62, x < 0.15 * es ? 0.075 : 0.12, 0.052, 0.03 * P.browRidge);
}
/* the bridge chiselled (apply-brow-arc.py): a front plane, barely rounded (radius 4 crest half-widths), turning into the
   side wall over a 0.7 mm shoulder, instead of one hyperbola from the middle to the wall. The shoulder is the dorsal
   line, the light's edge on the nose. Depth back from the crest at ax out (model units) */
function browChisel(ax, w, sl, mm) {
  var Rf = 4 * w, k = 0.7 * mm, v = ax - w, fs = w / Rf, front = ax <= w ? ax * ax / (2 * Rf) : w * w / (2 * Rf) + fs * v;
  var sr = 0.5 * (v + Math.sqrt(v * v + k * k)) - 0.5 * k, fa = 0, fv = 2 * mm, fj = 6 * mm;
  // (the side wall in a concave flare when fa > 0: steeper just after the dorsal line, flatter out toward the cheek, at
  // the same depth fj out, so its base stays put. plane_breaks.py: the photo's side is darkest just past the corner)
  if (fa > 0) sr = (1 - fa * fv * (1 - Math.exp(-fj / fv)) / fj) * sr + fa * fv * (1 - Math.exp(-sr / fv));
  // (the roof: the nasal bones meet at 105-112 degrees (pyramidal angle, CT: Alharethy 2017, Moon 2013), so the wall first
  // falls at about 36 degrees for the bones' width, then steepens down the maxilla's frontal process)
  var rs = 0, rw = 6 * mm, rk = 3 * mm;
  if (rs > 0 && sl > rs) { var v2 = v - rw; return front + Math.max(0, rs - fs) * sr + (sl - rs) * (0.5 * (v2 + Math.sqrt(v2 * v2 + rk * rk)) - 0.5 * (-rw + Math.sqrt(rw * rw + rk * rk))); }
  return front + Math.max(0, sl - fs) * sr;
}
/* the socket carved under the brow's arc (S.carve, the skin field's span): a hollow inside the orbit's rim, deepest in its
   upper inner quarter where the socket's wall runs into the nose's side. xl, zl from the pupil (model units, x lateral);
   returns depth (y back) */
function socketCarve(S) {
  var mm = S.mm, sx = P.sex || 0, aMed = (S.cx - 8 * mm) / 1.05, aLat = 20 * mm, bLo = 15 * mm, gap = 2.5 * (1 - sx) * mm;
  return function (xl, zl) {
    var u = xl / RX, a = browArcMM(u), bUp = Math.max(8 * mm, (a[0] - a[1]) * mm + (P.browHeight - 0.06 * sx) - gap - (S.cz - (0.525 * HH + EYE_LIFT)));
    var ax = xl < 0 ? aMed : aLat, bz = zl > 0 ? bUp : bLo, pw = xl < 0 && zl > 0 ? 2 : 2, rho = Math.pow(Math.pow(Math.abs(xl / ax), pw) + Math.pow(Math.abs(zl / bz), pw), 1 / pw);      // (squarer in the upper inner quarter: the rim runs on under the brow's head, then turns down the nose's side)
    // (the valley beside the bridge, from under the brow's head down to the inner corner, where the nose's side takes
    // the shade on: the photo's shade line runs there, 10.9 mm out at the brow's head, 8.3 at the eyes; ours ran out
    // into the socket instead: shadow_trace.py)
    var xm = S.cx + xl, zm = zl / mm, xc = (8.3 + 0.087 * zm + 0.003 * zm * zm) * mm;
    var vl = 2 * mm * Math.exp(-Math.pow((xm - xc) / (3.5 * mm), 2)) * osm(26, 26 - 6, zm) * osm(-16, -8, zm);
    if (rho > 1.12) return vl;
    var th = Math.atan2(zl / bz, -xl / ax) * 180 / Math.PI, w = Math.max(0.25 + 0.75 * Math.exp(-Math.pow((th - 45) / 50, 2)), 0.7 * Math.exp(-Math.pow((th + 35) / 35, 2)));      // (and in its lower inner quarter, down the nose's side past the inner corner)
    return 3.6 * mm * P.sockets * w * osm(1.1, 0.75, rho) + vl;
  };
}
function paintBrows(eyes) {
  var c2 = browLayer.getContext('2d'); c2.clearTabs = 0; c2.clearRect(0, 0, TW, TH);
  var Kb = RX / 1.1, UIN = -0.6 / Kb, UOUT = 1.1 * P.browLen / Kb;
  var TIP = hex(P.browColor), ROOT = scale3(TIP, [40 / 116, 24 / 66, 17 / 36]), SHEEN = TIP.map(function (v, i) { return Math.min(255, v * [156 / 116, 104 / 66, 68 / 36][i]); }), POWDER = scale3(TIP, [104 / 116, 62 / 66, 38 / 36]);
  eyes.forEach(function (E) {
    var s = E.s;
    function px(u, dz) { var xm = E.x + s * u * RX, zm = E.ez + dz + u * RX * P.tilt; return [texX(xm), texY(zm)]; }
    // powder: the brow's shape, soft at the top and the head, smoked with warped fBm
    var xa = texX(E.x + s * (UIN - 0.15) * RX), xb = texX(E.x + s * (UOUT + 0.15) * RX), x0 = Math.floor(Math.min(xa, xb)), x1 = Math.ceil(Math.max(xa, xb));
    var ztop = texY(E.ez + 2.2), zbot = texY(E.ez + 0.4), y0 = Math.max(0, Math.floor(ztop)), y1 = Math.min(TH, Math.ceil(zbot));
    var im = c2.getImageData(x0, y0, x1 - x0, y1 - y0), d = im.data, Wd = x1 - x0;
    for (var yy = y0; yy < y1; yy++) for (var xx = x0; xx < x1; xx++) {
      var xm = (xx + 0.5) / PXU - HH / 2, zm = (TPX - (yy + 0.5)) / PXU, u = (xm - E.x) * s / RX, dz = zm - E.ez - u * RX * P.tilt;
      var cr = browCentre(u), sd = (dz - cr[0]) / Math.max(cr[1], 1e-3), ub = u * Kb;
      var eT = 0.3 * fbm2(u * 4.5, 3 + s, 131, 3), eB = 0.13 * fbm2(u * 6, 9 + s, 137, 2), shape = sm(-1.3, -0.65, sd - eB) * sm(1.3, 0.25, sd + eT) * sm(-0.68, -0.35, ub - 0.18 * sd * sd) * sm(1.1 * P.browLen + 0.05, 1.1 * P.browLen - 0.25, ub);
      if (shape <= 0) continue;
      var powder = shape * lerp(1, 0.3, sm(-0.3, 1.0, sd)) * (0.42 + 0.28 * warpedFbm(u * 7, dz * 7, 113, 2)) * sm(-0.85, -0.55, ub - 0.12 * Math.pow(Math.max(0, sd), 2)) * (0.6 + 0.4 * sm(-0.75, -0.3, ub));
      var o = ((yy - y0) * Wd + (xx - x0)) * 4;
      d[o] = POWDER[0]; d[o + 1] = POWDER[1]; d[o + 2] = POWDER[2]; d[o + 3] = clamp(powder * 255 * 0.8, 0, 255);
    }
    c2.putImageData(im, x0, y0);
    // the hairs
    var r = rng(17 + (s > 0 ? 1 : 0)), dmin = 0.022 / Math.sqrt(P.browDensity), cell = dmin / Math.SQRT2, grid = {}, roots = [], tries = 0;
    while (tries < 60000 && roots.length < 2000 * P.browDensity) {
      tries++;
      var u = UIN - 0.05 + (UOUT - UIN + 0.05) * r(), cr = browCentre(u), dz = cr[0] + (r() * 2 - 1) * cr[1] * 1.4, ub = u * Kb, side0 = (dz - cr[0]) / Math.max(cr[1], 1e-3) + 0.3 * fbm2(u * 4.5, 3 + s, 131, 3);
      var keep = (0.3 + 0.7 * sm(-0.72, -0.3, ub)) * sm(-0.74, -0.55, ub - 0.12 * Math.pow(Math.max(0, side0), 2));
      keep *= 1 - 0.5 * sm(0.75 * P.browLen, 1.08 * P.browLen, ub); keep *= side0 > 0 ? 1 - 0.93 * sm(0.35, 1.4, side0) : 1 - 0.85 * sm(-0.55, -1.4, side0);
      if (r() > keep) continue;
      var gi = Math.floor(u / cell), gj = Math.floor(dz / cell), ok = true;
      for (var di = -2; di <= 2 && ok; di++) for (var dj = -2; dj <= 2; dj++) { var q = grid[(gi + di) + ',' + (gj + dj)]; if (q && (q[0] - u) * (q[0] - u) + (q[1] - dz) * (q[1] - dz) < dmin * dmin) { ok = false; break; } }
      if (ok) { grid[gi + ',' + gj] = [u, dz]; roots.push([u, dz]); }
    }
    roots.sort(function (a, b) { return b[1] - a[1]; });
    function slope(u) { var e = 0.02; return (browCentre(u + e)[0] - browCentre(u - e)[0]) / (2 * e); }
    function flow(u, dz) {
      var cr = browCentre(u), ub = u * Kb, tang = Math.atan(slope(u)), side = (dz - (cr[0] + 0.15 * cr[1])) / Math.max(cr[1], 1e-3);
      var body = tang + 0.419 * sm(0.2, -0.9, side) - 0.279 * sm(-0.1, 0.9, side), head = (62 - 12 * sm(-0.7, -0.35, ub)) * Math.PI / 180;
      var w = sm(-0.3, -0.55, ub), tail = sm(0.7, 1.0, ub / P.browLen), a = body * (1 - w) + head * w;
      return a * (1 - tail) + tang * tail;
    }
    c2.lineCap = 'round';
    roots.forEach(function (rt) {
      var u0 = rt[0], z0 = rt[1], cr = browCentre(u0), ub = u0 * Kb, side = (z0 - cr[0]) / Math.max(cr[1], 1e-3);
      var lenN = fbm2(u0 * 4, z0 * 4, 71, 3), angN = fbm2(u0 * 3, z0 * 3 + 7, 81, 3), tone = 0.5 + 0.5 * noise2(u0 * 11, z0 * 11, 91);
      var length = (0.14 + 0.05 * sm(-0.6, 0.3, ub) - 0.06 * sm(0.65, 1.08, ub / P.browLen)) * (1 + 0.35 * sm(0, 1, side)) * (1 + 0.3 * lenN) * (0.85 + 0.3 * r()) * (ub < -0.35 ? 0.8 : 1);
      var wid = 0.0078 * (1 - 0.35 * sm(0.65, 1.08, ub / P.browLen)) * RX * PXU * 1.25;
      var val = (0.7 + 0.3 * sm(0.8, -0.4, side)) * (0.55 + 0.45 * sm(-0.75, -0.35, ub));
      var steps = 8, u = u0, z = z0, p = px(u, z), jit = 0.18 * angN + 0.24 * (r() - 0.5);
      for (var k = 0; k < steps; k++) {
        var t = (k + 1) / steps, a = flow(u, z) + jit, e = 0.01;
        var pu = (noise2(u * 6, (z + e) * 6, 101) - noise2(u * 6, (z - e) * 6, 101)) / (2 * e), pz = -(noise2((u + e) * 6, z * 6, 101) - noise2((u - e) * 6, z * 6, 101)) / (2 * e);
        var du = Math.cos(a) + 0.01 * pu * t, dv = Math.sin(a) + 0.01 * pz * t, nn = Math.hypot(du, dv) || 1;
        u += du / nn * length / steps; z += dv / nn * length / steps;
        var qq = px(u, z), c = mix3(ROOT, TIP, Math.min(1, Math.pow(t, 1.5) * (0.65 + 0.6 * tone)));
        var lit = 0.35 * Math.exp(-Math.pow((t - 0.5) / 0.18, 2)) * (0.4 + 0.6 * sm(-0.6, 0.6, side)) * (0.5 + 0.5 * tone);
        c = mix3(c, SHEEN, lit); var dk = 0.86 + 0.14 * sm(-1.0, 0.2, side);
        c2.strokeStyle = 'rgba(' + (c[0] * dk | 0) + ',' + (c[1] * dk | 0) + ',' + (c[2] * dk | 0) + ',' + (val * (1 - 0.45 * t)).toFixed(3) + ')';
        c2.lineWidth = Math.max(0.55, wid * (1 - 0.75 * t));
        c2.beginPath(); c2.moveTo(p[0], p[1]); c2.lineTo(qq[0], qq[1]); c2.stroke(); p = qq;
      }
    });
  });
}

/* ---- lashes and liner (lash_image, from the eye generator's strokes) ---- */
function paintLashes(eyes) {
  var lc = lashLayer.getContext('2d'); lc.clearRect(0, 0, TW, TH); lc.lineCap = 'round'; lc.lineJoin = 'round';
  var tmp = document.createElement('canvas'); tmp.width = TW; tmp.height = TH; var tc = tmp.getContext('2d'); tc.lineCap = 'round'; tc.lineJoin = 'round';
  eyes.forEach(function (E) {
    var s = E.s, r = rng(P.seed * 977 + 5 + (s > 0 ? 3 : 0));
    function pt(u, dz) { return [texX(E.ox + s * u * RX * E.k), texY(E.oz + (dz + u * RX * P.tilt) * E.k)]; }      // (the opening's own frame: on a carved socket the lashes and liner follow its lids)
    function stroke(u0, z0, ang, len, curl, wid, top, alpha, steps) {
      var sign = top ? 1 : -1, u = u0, z = z0, p = pt(u, z);
      for (var k = 0; k < steps; k++) {
        var t = (k + 1) / steps, a = top ? ang - curl * t : ang + 0.25 * curl * t;
        u += Math.sin(a) * len / steps / RX; z += sign * Math.cos(a) * len / steps;
        var q = pt(u, z); tc.lineWidth = Math.max(0.5, wid * PXU * E.k * (1 - 0.82 * t)); tc.strokeStyle = 'rgba(20,13,14,' + alpha + ')';
        tc.beginPath(); tc.moveTo(p[0], p[1]); tc.lineTo(q[0], q[1]); tc.stroke(); p = q;
      }
    }
    var sd = P.seed * 31, clumpSeed = sd + 41;
    [[true, P.lashUp], [false, P.lashLow]].forEach(function (pair) {
      var top = pair[0];
      for (var n = 0; n < pair[1]; n++) {
        var f = r(), u0 = top ? -0.88 + 1.95 * f : -0.3 + 1.35 * f, edge = top ? lidTop(clamp(u0, -1, 1)) : -lidBot(clamp(u0, -1, 1));
        var outer = sm(-0.9, 1.0, u0), lenN = fbm1(u0 * 1.6 + 5, sd + 21, 4), leanN = fbm1(u0 * 1.2 + 9, sd + 31, 4), clump = noise2(u0 * 3.3, 0.5, clumpSeed);
        var length = (0.07 + 0.12 * Math.pow(outer, 1.2) - 0.05 * sm(0.95, 1.1, u0)) * (1 + 0.3 * lenN) * (0.8 + 0.4 * r()) * (top ? 1 : 0.45) * P.lashLen;
        var lean = (-0.05 + 0.85 * Math.pow(outer, 1.3) * P.lashLean + 0.28 * leanN + 0.22 * clump) + 0.12 * (r() - 0.5);
        stroke(clamp(u0, -1, 1), edge - (top ? 0.005 : -0.005), lean, length, P.lashCurl * (0.7 + 0.6 * r()), (top ? 0.0075 : 0.005) * P.lashThick, top, 0.82 + 0.16 * r(), 10);
      }
    });
    for (var j = 0; j < P.lashFuzz; j++) {
      var top2 = j < P.lashFuzz * 0.7, u1 = top2 ? -0.9 + 2.0 * r() : -0.35 + 1.45 * r(), ed = top2 ? lidTop(clamp(u1, -1, 1)) : -lidBot(clamp(u1, -1, 1));
      stroke(clamp(u1, -1, 1), ed + (r() - 0.3) * 0.02 * (top2 ? 1 : -1), 0.35 * sm(-0.9, 1.0, u1) + 0.55 * normal(r), (0.02 + 0.05 * r()) * (top2 ? 1 : 0.6) * P.lashLen, 0.5, 0.003 * P.lashThick, top2, 0.18 + 0.12 * r(), 5);
    }
    // the smoky liner along the upper lid, and an optional wing past the outer corner
    // (a band along the upper lash line, tapered: 0.8 mm in the inner third to 2.4 mm at the outer corner at liner 1,
    // fading in from the inner corner; the eye's units are about 20 mm, so 1 mm is 0.05: apply-eye-makeup.py)
    if (P.liner > 0) {
      var lt = hex(P.linerTone || '#140d0e'), la = clamp(0.45 + 0.6 * P.liner, 0, 0.92);
      tc.fillStyle = 'rgba(' + lt[0] + ',' + lt[1] + ',' + lt[2] + ',' + la.toFixed(3) + ')';
      var lw = function (uu) { return Math.max(0.006, P.liner * (0.04 + 0.08 * sm(-0.3, 1.0, uu)) * sm(-1.0, -0.7, uu)); };
      tc.beginPath();
      for (var k2 = 0; k2 <= 80; k2++) { var uu = -0.97 + 1.97 * k2 / 80, p2 = pt(uu, lidTop(uu) - 0.004); if (k2 === 0) tc.moveTo(p2[0], p2[1]); else tc.lineTo(p2[0], p2[1]); }
      for (k2 = 80; k2 >= 0; k2--) { var uq = -0.97 + 1.97 * k2 / 80, p3 = pt(uq, lidTop(uq) + lw(uq)); tc.lineTo(p3[0], p3[1]); }
      tc.closePath(); tc.fill();
    }
    if (P.wing > 0) {
      var L = 0.32 * P.wing, ang = 0.42, w0 = 0.03 * (0.5 + P.liner);
      var wt = hex(P.linerTone || '#140d0e'); tc.fillStyle = 'rgba(' + wt[0] + ',' + wt[1] + ',' + wt[2] + ',0.9)'; tc.beginPath();
      var a0 = pt(0.72, lidTop(0.72) + w0 * 0.8); tc.moveTo(a0[0], a0[1]);
      for (k2 = 0; k2 <= 16; k2++) { var t2 = k2 / 16, uu2 = 0.72 + (1.0 - 0.72) * t2; var q2 = pt(uu2, lidTop(uu2) + w0 * (0.8 + 0.4 * t2)); tc.lineTo(q2[0], q2[1]); }
      var tipp = pt(1.0 + L * Math.cos(ang) / RX, L * Math.sin(ang) + 0.02); tc.lineTo(tipp[0], tipp[1]);
      var base0 = pt(1.0, 0.0); tc.lineTo(base0[0], base0[1]);
      for (k2 = 16; k2 >= 0; k2--) { var t3 = k2 / 16, uu3 = 0.72 + (1.0 - 0.72) * t3; var q3 = pt(uu3, lidTop(uu3)); tc.lineTo(q3[0], q3[1]); }
      tc.closePath(); tc.fill();
    }
  });
  if ('filter' in lc) { lc.save(); lc.globalAlpha = 0.45; lc.filter = 'blur(2px)'; lc.drawImage(tmp, 0, 0); lc.restore(); }
  lc.drawImage(tmp, 0, 0);
}

/* ---- the whole painting: skin_tones' colours, skin_surface's texture, makeup, then brows and lashes over it ---- */
var LAYER_KEYS = {};
function keyFor(names, extra) { return names.map(function (n) { return P[n]; }).join('|') + '|' + (extra || ''); }
function paintFace(eyes, geoVersion) {
  var F = FIELDS, d = faceImg.data, base = hex(P.skinTone), b0 = [207, 159, 132], rt = ratio(b0, base);
  var MK = skinMaskImg.data;      // (the layered skin's mask: red, the freckles; green, what is not skin)
  var rtw = warmRatio(rt), flc = hex(P.flushTone), cool = scale3([164, 138, 126], rtw), red = scale3([206, 124, 110], rtw), sallow = scale3([212, 176, 128], rt), frc = scale3([150, 96, 66], rt), frcL = scale3([172, 118, 82], rt), frcD = scale3([122, 72, 48], rt);
  // on fair skin: the flush and red blotches are blood seen through the skin (haemoglobin takes green and blue), the
  // shade under the eyes is violet-red rather than grey, and freckles are an orange-brown melanin spot
  var fair = skinFair(base), bloodC = [base[0] * 0.97, base[1] * 0.72, base[2] * 0.75];
  flc = mix3(flc, bloodC, 0.6 * fair); red = mix3(red, [base[0] * 0.97, base[1] * 0.76, base[2] * 0.79], fair);
  cool = mix3(cool, [base[0] * 0.87, base[1] * 0.8, base[2] * 0.86], 0.6 * fair);
  frcL = mix3(frcL, [base[0] * 0.87, base[1] * 0.67, base[2] * 0.5], fair); frcD = mix3(frcD, [base[0] * 0.7, base[1] * 0.47, base[2] * 0.33], fair);
  var blushC = hex(P.blushTone), contC = scale3(base, [0.72, 0.66, 0.66]), hiC = mix3(base, [255, 246, 236], 0.75), es = P.eyeSpacing / 0.14;
  var fam = lipFamily(), shadowBase = hex(P.shadow), shadowDark = shadowBase.map(function (v) { return v * 0.49; }), shadowLow = shadowBase.map(function (v) { return Math.min(255, v * 1.32); });
  var rough = roughCanvas.getContext('2d'), RW = roughCanvas.width, RHh = roughCanvas.height, rim = rough.createImageData(RW, RHh), rd = rim.data;
  var RGH = new Float32Array(TW * TH / 16 + TW);
  // per-column x factors for the gaussians (they separate into an x part and a z part)
  function colG(x0, sx) { var a = new Float32Array(TW); for (var x = 0; x < TW; x++) { var X = (x + 0.5) / TPX - 0.5, t = (X - x0) / sx; a[x] = Math.exp(-t * t); } return a; }
  var gFl = colG(-0.2, 0.105), gFr = colG(0.2, 0.105), gNose = colG(0, 0.05), gChin = colG(0, 0.07), gBrow = colG(0, 0.12), gCl = colG(-0.14 * es, 0.065), gCr = colG(0.14 * es, 0.065);
  var gNb = colG(0, 0.045), gCkL = colG(-0.13, 0.075), gCkR = colG(0.13, 0.075), gFh = colG(0, 0.22), gTl = colG(-0.3, 0.09), gTr = colG(0.3, 0.09), gUl = colG(-0.14 * es, 0.085), gUr = colG(0.14 * es, 0.085), gAl = colG(-0.055, 0.03), gAr = colG(0.055, 0.03);
  var gGn = colG(0, 0.04), gGc = colG(0, 0.06), gGb = colG(0, 0.15), gFk = colG(0, 0.3), gFk2 = colG(0, 0.2);
  var gBl = colG(-0.2, 0.085), gBr = colG(0.2, 0.085), gHl = colG(-0.22, 0.07), gHr = colG(0.22, 0.07), gHn = colG(0, 0.014), gHb = colG(0, 0.016);
  for (var y = 0; y < TH; y++) {
    var Z = 1.0 - (y + 0.5) / TPX, wz = headW(Z), wN = FACE_WARP(Z);
    function zg(z0, sz) { var t = (Z - z0) / sz; return Math.exp(-t * t); }
    var zFl = zg(0.365, 0.06), zNose = zg(0.35, 0.045), zChin = zg(0.085, 0.05), zBrow = zg(0.66, 0.05), zC = zg(0.47, 0.025);
    var zNb = zg(0.43, 0.06), zCk = zg(0.405, 0.05), zFh = zg(0.76, 0.11), zT = zg(0.66, 0.08), zU = zg(0.493, 0.036), zNt = zg(0.37, 0.06), zAl = zg(0.335, 0.03);
    var zGn = zg(0.43, 0.15), zGc = zg(0.085, 0.05), zGb = zg(0.66, 0.06), zFk = zg(0.42, 0.075), zFk2 = zg(0.68, 0.06);
    var zBl = zg(0.375, 0.055), zH = zg(0.44, 0.03), zHn = zg(0.5, 0.08), zHb = zg(0.305, 0.006);
    for (var x = 0; x < TW; x++) {
      var X = (x + 0.5) / TPX - 0.5, i = y * TW + x;
      var tq = Math.abs(X) / Math.max(wz, 0.05), front = clamp(1.5 * Math.sqrt(Math.max(0, 1 - tq * tq)), 0, 1);
      var flush = front * (0.95 * (gFl[x] + gFr[x]) * zFl + 0.8 * gNose[x] * zNose + 0.35 * gChin[x] * zChin + 0.3 * gBrow[x] * zBrow);
      // fair skin: the forehead carries the blood's pink too (thin skin over bone, most in the middle and at the
      // temples), so it does not sit plain white above a flushed face
      // fair skin: the nose is one of the reddest parts of the face (the tip and the wings over their cartilage,
      // fading up the bridge)
      flush += fair * front * P.noseFlush * (0.75 * gNose[x] * zNt + 0.7 * (gAl[x] + gAr[x]) * zAl);
      flush += fair * (0.2 * gFh[x] * zFh + 0.15 * (gTl[x] + gTr[x]) * zT + 0.08 * gBrow[x] * zBrow) * Math.max(front, 0.5 * sm(0.55, 0.75, Z));
      var cold = front * 0.8 * (gCl[x] + gCr[x]) * zC;
      // inside the nostrils: a deep warm shade (the cavity's own colour; the cut in the sculpt gives the rest)
      var nAx = Math.abs(X) - 0.02 * P.noseWidth, nDz = wN - 0.35 - P.noseLen, hole = P.noseMesh ? 0 : Math.min(1, P.nostrils) * Math.exp(-Math.pow(nAx / (0.0085 * P.noseWidth), 2) - Math.pow(nDz / 0.0055, 2));      // (the solid nose's nostrils are cut and shaded in the mesh)
      var gloss = front * (gGn[x] * zGn + 0.7 * gGc[x] * zGc + 0.5 * gGb[x] * zGb);
      // where the sun falls: the bridge of the nose and the tops of the cheeks most, the brow and the rest of the face
      // less, the hollow under the eyes least
      var fmask = front * clamp(0.55 * gFk[x] * zFk + gNb[x] * zNb + 0.85 * (gCkL[x] + gCkR[x]) * zCk + 0.35 * gFk2[x] * zFk2, 0, 1) * (1 - 0.55 * clamp(cold, 0, 1));
      var r0 = base[0], g0 = base[1], b0_ = base[2], t, frT = 0;
      if (hole > 0.01) { var ring = hole * (1 - hole) * 4; t = 0.5 * hole; r0 = lerp(r0, base[0] * 0.66, t); g0 = lerp(g0, base[1] * 0.38, t); b0_ = lerp(b0_, base[2] * 0.36, t);
        t = 0.25 * ring; r0 = lerp(r0, base[0] * 0.95, t); g0 = lerp(g0, base[1] * 0.62, t); b0_ = lerp(b0_, base[2] * 0.6, t); }
      t = clamp(0.6 * flush * P.flushAmt * (1 + 0.15 * fair) + 0.2 * fair * Math.max(front, 0.6) * P.flushAmt, 0, 1); r0 += (flc[0] - r0) * t; g0 += (flc[1] - g0) * t; b0_ += (flc[2] - b0_) * t;
      t = clamp(0.5 * cold * P.coolUnder, 0, 1); r0 += (cool[0] - r0) * t; g0 += (cool[1] - g0) * t; b0_ += (cool[2] - b0_) * t;
      // fair skin: the thin skin under the eyes shows the vessels beneath, a soft rose-violet from the lash line down
      // into the hollow, never the plain white of the base tone
      if (fair > 0) { t = clamp(0.62 * fair * front * (gUl[x] + gUr[x]) * zU * P.coolUnder, 0, 1); r0 += (base[0] * 0.93 - r0) * t; g0 += (base[1] * 0.78 - g0) * t; b0_ += (base[2] * 0.84 - b0_) * t; }
      var dr = F.drift[i] * P.blotch;
      if (dr > 0) { t = clamp(dr, 0, 1) * 0.3 * (1 + 0.3 * fair); r0 += (red[0] - r0) * t; g0 += (red[1] - g0) * t; b0_ += (red[2] - b0_) * t; }
      else { t = clamp(-dr, 0, 1) * 0.3 * (1 - 0.65 * fair); r0 += (sallow[0] - r0) * t; g0 += (sallow[1] - g0) * t; b0_ += (sallow[2] - b0_) * t; }
      var bl = F.blotch[i];
      t = sm(0.52, 0.8, bl) * 0.22 * P.blotch * (1 + 0.35 * fair); r0 += (red[0] - r0) * t; g0 += (red[1] - g0) * t; b0_ += (red[2] - b0_) * t;
      t = sm(0.48, 0.2, bl) * 0.2 * P.blotch * (1 - 0.65 * fair); r0 += (sallow[0] - r0) * t; g0 += (sallow[1] - g0) * t; b0_ += (sallow[2] - b0_) * t;
      var k = lerp(1, lerp(0.92, 1.06, clamp((F.fine[i] - 0.25) / 0.5, 0, 1)), P.texture * Math.min(1, front * 1.4));
      // the fine mottle: on fair skin it is capillary red coming and going, so green and blue move more than red
      r0 *= lerp(k, 1 - (1 - k) * 0.6, fair); g0 *= lerp(k, 1 - (1 - k) * 1.05, fair); b0_ *= lerp(k, 1 - (1 - k) * 1.0, fair);
      if (F.fleck[i] > 0 && P.freckles > 0) {
        // the slider reveals freckles by rank (whole patches first); fewer where the sun falls less
        var thr = 0.75 - 0.45 * Math.min(P.freckles, 1.6), some = sm(thr, thr + 0.1, F.fr[i] - 0.35 * (1 - fmask)), ftn = F.ft[i];
        t = clamp(F.fleck[i] * some * Math.sqrt(fmask) * Math.min(1, 0.45 + 0.6 * P.freckles), 0, 1); frT = t;
        var fcr = frcL[0] + (frcD[0] - frcL[0]) * ftn, fcg = frcL[1] + (frcD[1] - frcL[1]) * ftn, fcb = frcL[2] + (frcD[2] - frcL[2]) * ftn;
        r0 += (fcr - r0) * t; g0 += (fcg - g0) * t; b0_ += (fcb - b0_) * t;
      }
      if (P.blush > 0) { t = clamp(0.55 * P.blush * front * (gBl[x] + gBr[x]) * zBl, 0, 1); r0 += (blushC[0] - r0) * t; g0 += (blushC[1] - g0) * t; b0_ += (blushC[2] - b0_) * t; }
      var hiAmt = 0;
      if (P.contour > 0 || P.highlight > 0) {
        var ax = Math.abs(X), cline = Math.exp(-Math.pow((Z - (0.255 + 0.42 * (ax - 0.15))) / 0.022, 2)) * sm(0.15, 0.22, ax) * sm(0.34, 0.27, ax);
        var jaw = sm(0.2, 0.26, ax) * sm(0.22, 0.08, Z) * sm(-0.02, 0.05, Z), nose = Math.exp(-Math.pow((ax - 0.03) / 0.008, 2)) * sm(0.36, 0.42, Z) * sm(0.6, 0.52, Z);
        t = clamp(0.45 * P.contour * front * (cline + 0.6 * jaw + 0.5 * nose), 0, 1); r0 += (contC[0] - r0) * t; g0 += (contC[1] - g0) * t; b0_ += (contC[2] - b0_) * t;
        hiAmt = clamp(P.highlight * front * ((gHl[x] + gHr[x]) * zH + 0.7 * gHn[x] * zHn * sm(0.38, 0.44, Z) + 0.6 * gHb[x] * zHb), 0, 1);
        t = 0.45 * hiAmt; r0 += (hiC[0] - r0) * t; g0 += (hiC[1] - g0) * t; b0_ += (hiC[2] - b0_) * t;
      }
      var o = i * 4; d[o] = r0; d[o + 1] = g0; d[o + 2] = b0_; d[o + 3] = 255; MK[o] = frT * 255; MK[o + 1] = 0; MK[o + 2] = 0; MK[o + 3] = 255;
      if ((x & 3) === 0 && (y & 3) === 0) { var ri = (y >> 2) * RW + (x >> 2); RGH[ri] = 0.56 - 0.18 * clamp(gloss, 0, 1) * P.oil - 0.16 * hiAmt; }
    }
  }
  // eyeshadow and the lid margins, round each eye
  eyes.forEach(function (E) {
    var x0 = Math.max(0, Math.floor(texX(E.ox - 1.8 * RX * E.k))), x1 = Math.min(TW, Math.ceil(texX(E.ox + 1.8 * RX * E.k))), y0 = Math.max(0, Math.floor(texY(E.oz + 1.1 * E.k))), y1 = Math.min(TH, Math.ceil(texY(E.oz - 0.6 * E.k)));
    for (var yy = y0; yy < y1; yy++) for (var xx = x0; xx < x1; xx++) {
      var xm = (xx + 0.5) / PXU - HH / 2, zm = (TPX - (yy + 0.5)) / PXU, u = (xm - E.ox) * E.s / (RX * E.k), dz = (zm - E.oz) / E.k - u * RX * P.tilt;
      washAt(u, dz, shadowBase, shadowDark, shadowLow);
      var o = (yy * TW + xx) * 4;
      if (WASH.m > 0) { var mc = WASH.up ? [150, 96, 84] : [200, 140, 126]; mc = scale3(mc, rt); d[o] += (mc[0] - d[o]) * WASH.m; d[o + 1] += (mc[1] - d[o + 1]) * WASH.m; d[o + 2] += (mc[2] - d[o + 2]) * WASH.m; }
      var a = WASH.a; if (a > 0) { d[o] += (WASH.c[0] - d[o]) * a; d[o + 1] += (WASH.c[1] - d[o + 1]) * a; d[o + 2] += (WASH.c[2] - d[o + 2]) * a; }
      if (WASH.sh > 0) {      // (the margin's inner face, turning away into shade; deeper under the upper lid)
        var ks = WASH.sh * (WASH.up ? 0.6 : 0.5), sc2 = scale3(WASH.up ? [128, 70, 62] : [184, 104, 96], rt); sc2 = mix3(sc2, scale3(mix3([188, 92, 88], [92, 44, 42], sm(0.004, 0.034, WASH.sd2)), rt), 0.75 * WASH.cr); ks = Math.max(ks, (0.55 + 0.35 * sm(0.004, 0.034, WASH.sd2)) * WASH.sh * WASH.cr);      // (at the corners the red deepens to a dark red-brown the further in it lies: the flesh turns away into the socket there)
        d[o] += (sc2[0] - d[o]) * ks; d[o + 1] += (sc2[1] - d[o + 1]) * ks; d[o + 2] += (sc2[2] - d[o + 2]) * ks;
      }
      if (WASH.wl > 0) {      // (the waterline: moist, pinker, and glossy)
        MK[o + 1] = Math.max(MK[o + 1], 255 * WASH.wl);
        var kw = WASH.wl * (WASH.up ? 0.75 : 0.9) * (1 - 0.7 * sm(0.75, 0.97, WASH.cr)), wc = scale3(WASH.up ? [168, 84, 80] : [206, 104, 100], rt);
        d[o] += (wc[0] - d[o]) * kw; d[o + 1] += (wc[1] - d[o + 1]) * kw; d[o + 2] += (wc[2] - d[o + 2]) * kw;
        if ((xx & 3) === 0 && (yy & 3) === 0) { var rw = (yy >> 2) * RW + (xx >> 2); RGH[rw] = lerp(RGH[rw], 0.18, WASH.wl); }
      }
    }
  });
  // lips
  var lx0 = Math.floor(texX(-0.12 * P.mouthWidth * HH)), lx1 = Math.ceil(texX(0.12 * P.mouthWidth * HH)), ly0 = Math.floor(texY(0.32 * HH)), ly1 = Math.ceil(texY(0.16 * HH));
  var LM = lipMapCanvas(), lmd = LM.img.data, LLy = P.lipLayers == null ? 1 : P.lipLayers; lmd.fill(0);
  for (var yy = ly0; yy < ly1; yy++) {
    var Zr = 1.0 - (yy + 0.5) / TPX, w = FACE_WARP(Zr);
    for (var xx = lx0; xx < lx1; xx++) {
      var Xl = (xx + 0.5) / TPX - 0.5; lipAt(Xl, w, fam);
      var a = LIP.a, o = (yy * TW + xx) * 4;
      if (a > 0) { d[o] += (LIP.c[0] - d[o]) * a; d[o + 1] += (LIP.c[1] - d[o + 1]) * a; d[o + 2] += (LIP.c[2] - d[o + 2]) * a; MK[o + 1] = Math.max(MK[o + 1], 255 * a); }
      var lr0 = 0.55 - 0.3 * LIP.moist - 0.4 * P.lipGloss - 0.1 * P.lipstickAmt, lr1 = lerp(LIP_LAYERS.BASE_ROUGH[0], LIP_LAYERS.BASE_ROUGH[1], LIP.moist) - 0.12 * P.lipGloss;
      if ((xx & 3) === 0 && (yy & 3) === 0) { var ri = (yy >> 2) * RW + (xx >> 2); RGH[ri] = lerp(RGH[ri], lerp(lr0, lr1, LLy), LIP.lip); }
      lmd[o] = 255 * LIP.lip; lmd[o + 1] = 255 * LIP.moist; lmd[o + 2] = 255 * clamp(LIP.groove * 0.8 * P.lipLines * (1 - 0.4 * P.lipstickAmt) + LIP_LAYERS.FLAKE * LIP.flake, 0, 1); lmd[o + 3] = 255;
    }
  }
  fctx.putImageData(faceImg, 0, 0); LM.x.putImageData(LM.img, 0, 0);
  var bk = keyFor(['browColor', 'browThick', 'browArch', 'browHeight', 'browLen', 'browDensity', 'tilt'], geoVersion);
  if (LAYER_KEYS.brow !== bk) { paintBrows(eyes); LAYER_KEYS.brow = bk; }
  var lk = keyFor(['lashUp', 'lashLen', 'lashLean', 'lashCurl', 'lashFuzz', 'lashThick', 'lashLow', 'liner', 'linerTone', 'wing', 'seed'], geoVersion);
  if (LAYER_KEYS.lash !== lk) { paintLashes(eyes); LAYER_KEYS.lash = lk; }
  fctx.drawImage(browLayer, 0, 0);
  fctx.drawImage(lashLayer, 0, 0);
  skinMaskCtx.putImageData(skinMaskImg, 0, 0); skinMaskOver(browLayer); skinMaskOver(lashLayer);
  for (var q = 0; q < RW * RHh; q++) { var v = clamp(RGH[q], 0.05, 1) * 255; rd[q * 4] = rd[q * 4 + 1] = rd[q * 4 + 2] = v; rd[q * 4 + 3] = 255; }
  rough.putImageData(rim, 0, 0);
}

/* ======================================================================================================
   The scene
   ====================================================================================================== */
var canvas = document.getElementById('gl'), viewEl = document.getElementById('view'), busyEl = document.getElementById('busy'), hudEl = document.getElementById('hud');
var renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: true });
renderer.setClearColor(0x000000, 0);
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;      // (PCF: the radius below sets the penumbra; PCFSoft ignores it)
renderer.localClippingEnabled = true;
var scene = new THREE.Scene();
var camera = new THREE.PerspectiveCamera(20, 1.25, 1, 200);
var controls = new OrbitControls(camera, canvas);
controls.enableDamping = true; controls.dampingFactor = 0.12; controls.minDistance = 7; controls.maxDistance = 60;
controls.target.set(0, 0.5 * HH, 0);
var pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.background = null;
var hemi = new THREE.HemisphereLight(0xf5ebe2, 0x6b5148, 0.55); scene.add(hemi);
var key = new THREE.DirectionalLight(0xfff1e4, 2.6); key.position.set(-9, 12, 16); key.castShadow = true;
key.shadow.mapSize.set(2048, 2048); key.shadow.camera.left = -7; key.shadow.camera.right = 7; key.shadow.camera.top = 7; key.shadow.camera.bottom = -7;
key.shadow.camera.near = 1; key.shadow.camera.far = 60; key.shadow.bias = -0.0004; key.shadow.normalBias = 0.03; key.shadow.radius = 4;      // (penumbra 2 x 4 texels = 1.5 mm: the figure's key, 24 across at 64, is 0.375 of its distance across; the nose's shadow lies 3-5 mm below the wing (Fernando 2005, PCSS))
key.target.position.set(0, 0.5 * HH, 0); scene.add(key); scene.add(key.target);
var rim = new THREE.DirectionalLight(0xf4f0ea, 0.6); rim.position.set(4, 14, -20); scene.add(rim);
var fill = new THREE.DirectionalLight(0xffe2d2, 0.9); fill.position.set(10, 2, 12); scene.add(fill);

/* ======================================================================================================
   The layered skin (blender/base/skin_layers.py, PRs #41 and #42), drawn here as Blender draws it.
   Three layers, as a painter builds skin: 1 a deep, mottled red and brown flesh; 2 the veins over it, seen only where
   the skin is thin; 3 the epidermis, this creator's painted skin (tone, flush, shade, freckles), laid over both at
   EPIDERMIS_OPACITY, more opaque where it is pigmented, with sun spots, moles and blemishes in it. Then a slow drift in
   the tone, a patchy roughness, a thin oil film, a soft down, and light that spreads under the skin.
   - Every number is skin_layers.py's own (SKIN_LAYERS below is generated from it by tools/face-creator/skin-params.mjs).
   - The patterns are Blender's own procedural textures, rebuilt bit for bit (its Perlin noise and fBm, its Voronoi F1 and
     distance to edge, on Bob Jenkins's hash as Blender uses it), read at the same point of the figure's rest space
     (model units, the chin at HEAD_Z), so a vein or a mole sits where Blender puts it. They are baked once, at a
     first visit, into three maps over the head's wrap-around coordinates (uv1), kept between visits, so the face
     costs three texture reads and a shape slider costs nothing more.
   - Where they show is skin_tones' (female.py) thin-skin and freckle maps on the head, the same gaussians in head
     heights, with paint_face's hold of the face's thin skin to 0.3.
   - The pores and freckles stay this creator's own (its pore relief and its ranked freckle patches, which the sliders
     drive), sized from measurement (PORE_CELL_MM), and laid in the layers they belong to: their relief in the surface,
     whole for the specular and softened per colour for the diffuse, their shade an occlusion of the light rather than
     paint in the epidermis (skinPoreGlsl). poreTint is used only with the layers off.
   - What three.js cannot do: subsurface scattering. Its closest cheap equivalent is normalised wrapped diffuse light per
     channel (red wrapping furthest, in Blender's radius ratio 1 : 0.36 : 0.18: light moved from the lit side past the
     terminator, none added), held back where pigment and pores sit, as Blender holds them out of the scatter. Blender's bounce light (views.py look_3d) is added to the skin alone, so the hair's
     look and its exported lights do not change.
   ====================================================================================================== */
/* @@SKIN_LAYERS@@ generated from blender/base/skin_layers.py by tools/face-creator/skin-params.mjs: do not edit */
var SKIN_LAYERS = {"EPIDERMIS_OPACITY":0.7,"MUSCLE_RED":[162,56,50],"MUSCLE_BROWN":[150,82,64],"VEIN_BLUE":[120,150,240],"VEIN_PURPLE":[190,130,215],"VEIN_GREEN":[140,215,160],"VEIN_SEEN_BLUE":[205,234,250],"VEIN_SEEN_PURPLE":[222,222,248],"VEIN_SEEN_GREEN":[212,242,236],"VEIN_SEEN":0.9,"VEIN_BEND":[0.35,1.6],"VEIN_WIGGLE":[1.7,0.22],"VEIN_TRUNK_SCALE":0.5,"VEIN_TRUNK_WIDTH":0.085,"VEIN_BRANCH_SCALE":1.5,"VEIN_BRANCH_WIDTH":0.05,"VEIN_BRANCH_REACH":0.55,"VEIN_BRANCH_STRENGTH":0.6,"SPECULAR":0.4,"ROUGH":[0.52,0.7],"COAT":[0.03,0.45],"SHEEN":[0.2,0.45],"SSS_SCALE":0.2,"GRAIN":0,"PORE_SCALE":27,"PORE_SIZE":[0.14,0.34],"PORES":1,"FURROWS":0.3,"PORE_SHADE":0.3,"PORE_HOLD":0.8,"PORE_BUMP":[0.8,0.012],"TONE_RED":[226,150,136],"TONE_YELLOW":[232,200,160],"TONE_DRIFT":0.3,"FRECKLES":1,"SUNSPOTS":1,"MOLES":1,"PIGMENT_HOLD":0.9,"SUNSPOT":[186,138,104],"MOLE":[88,54,40],"FRECKLE":[150,96,66],"BLEMISH":[168,98,84],"FOOT_TONE":[0.8,0.47,0.42],"FIGURE":{"HEAD_H":8.6,"HEAD_Z":54.2},"LIGHTS":{"Key":{"loc":[-40,-48,80],"energy":52000,"size":24,"colour":[1,0.96,0.9],"aim":[0,0,40]},"Bounce":{"loc":[-15,-70,-60],"energy":30000,"size":120,"colour":[1,0.72,0.6],"aim":[0,0,20]}}};
/* @@SKIN_LAYERS_END@@ */
var SKIN_WRAP_RADIUS = 0.8;      // (model units: the curvature the scatter is measured against, the nose's and the cheek's)
var SKIN_BAKE_W = 1024, SKIN_BAKE_H = 512;
function skinLin(c) { return c.map(function (v) { v /= 255; return v > 0.04045 ? Math.pow((v + 0.055) / 1.055, 2.4) : v / 12.92; }); }
/* Which layer a pore belongs to (pores thread, 2026-11-21).
   - A pore is a depression in the stratum corneum, the skin's topmost layer, lined with keratin (Maia Campos et al.
     2019, Front Physiol 10:254: "a depression in the stratum corneum layer, presenting a keratinized coating"; Flament
     et al. 2015: "slight depressions of the skin surface"). It carries no pigment of its own, so nothing of it is
     painted into the epidermis's colour (it was: poreTint, about 15% darker, in layer 3).
   - Its relief belongs to the surface. The specular reflection sees it whole; the diffuse light, which has travelled
     under the skin, sees it softened, red most (Ma et al. 2007, EGSR, hybrid normals: one normal for the specular and
     one for each diffuse colour; Graham et al. 2013, Comput Graph Forum 32: the pore-scale microgeometry is used for
     the specular alone, the subsurface normals stay at the scan's coarser scale). How much of a pit each diffuse colour
     keeps is the share of skin's diffusion profile that stays within a pore's radius (0.25 mm): d'Eon and Luebke 2007
     (GPU Gems 3, ch. 14, fig. 14-13) give skin's profile as six Gaussians; each keeps 1 - exp(-r^2 / 2v) of its light
     within r. That is SK_DW, about 0.31 red, 0.64 green, 0.81 blue.
   - The pit's shade is occlusion, not paint: the floor of a pit about 0.45 mm across and 0.13 mm deep (Maia Campos
     2019: a pore's lumen still seen at 126 um under the surface) sees the sky through a cone of half-angle
     atan(0.225 / 0.13) = 60 degrees, sin^2 of which is 0.75 of the cosine-weighted hemisphere: SK_AO = 0.25 is what it
     loses. The specular loses all of it; the diffuse only its local part (SK_DW), the rest arriving from under the
     surrounding skin, so a pit reads warmer than the skin round it, red filling it (Jimenez et al. 2015, colour bleeding
     into shadowed regions), without a tint chosen by eye.
   - The scatter's hold (Blender's PORE_HOLD) and the rougher pit (+0.18) are gone: they kept pits from blurring away
     under Blender's scatter, which the per-colour normals now handle as the skin does. */
var SK_GAUSS = [[0.0064, 0.233, 0.455, 0.649], [0.0484, 0.100, 0.336, 0.344], [0.187, 0.118, 0.198, 0], [0.567, 0.113, 0.007, 0.007], [1.99, 0.358, 0.004, 0], [7.41, 0.078, 0, 0]];
var SK_PORE_R_MM = 0.25, SK_PIT = { r: 0.225, d: 0.13 };
var SK_DW = [1, 2, 3].map(function (c) { return SK_GAUSS.reduce(function (a, g) { return a + g[c] * (1 - Math.exp(-SK_PORE_R_MM * SK_PORE_R_MM / (2 * g[0]))); }, 0); });
var SK_AO = 1 - Math.pow(Math.sin(Math.atan(SK_PIT.r / SK_PIT.d)), 2);
function skinPoreGlsl() { return 'const vec3 SK_DW = vec3(' + SK_DW.map(function (v) { return v.toFixed(4); }).join(', ') + ');\nconst float SK_AO = ' + SK_AO.toFixed(4) + ';\n'; }
function skinGlslConsts() {
  var S = SKIN_LAYERS, out = [];
  function f(v) { var s = String(+v); return s.indexOf('.') < 0 && s.indexOf('e') < 0 ? s + '.0' : s; }
  function v3(c) { return 'vec3(' + c.map(f).join(', ') + ')'; }
  Object.keys(S).forEach(function (k) {
    var v = S[k];
    if (typeof v === 'number') out.push('#define SL_' + k + ' ' + f(v));
    else if (Array.isArray(v) && v.length === 3 && v.some(function (q) { return q > 1; })) out.push('#define SL_' + k + ' ' + v3(skinLin(v)));
    else if (Array.isArray(v) && v.length === 2) { out.push('#define SL_' + k + '_0 ' + f(v[0])); out.push('#define SL_' + k + '_1 ' + f(v[1])); }
  });
  return out.join('\n') + '\n';
}
/* Blender's procedural textures (intern/cycles/kernel/svm and gpu_shader_material_*.glsl), as GLSL ES 3.0 */
var SKIN_NOISE_GLSL = [
  'uint sl_rot(uint x, uint k) { return (x << k) | (x >> (32u - k)); }',
  '#define SL_FINAL(a, b, c) { c ^= b; c -= sl_rot(b, 14u); a ^= c; a -= sl_rot(c, 11u); b ^= a; b -= sl_rot(a, 25u); c ^= b; c -= sl_rot(b, 16u); a ^= c; a -= sl_rot(c, 4u); b ^= a; b -= sl_rot(a, 14u); c ^= b; c -= sl_rot(b, 24u); }',
  '#define SL_MIX(a, b, c) { a -= c; a ^= sl_rot(c, 4u); c += b; b -= a; b ^= sl_rot(a, 6u); a += c; c -= b; c ^= sl_rot(b, 8u); b += a; a -= c; a ^= sl_rot(c, 16u); c += b; b -= a; b ^= sl_rot(a, 19u); a += c; c -= b; c ^= sl_rot(b, 4u); b += a; }',
  'uint sl_h2(uint kx, uint ky) { uint a, b, c; a = b = c = 0xdeadbeefu + (2u << 2u) + 13u; b += ky; a += kx; SL_FINAL(a, b, c); return c; }',
  'uint sl_h3(uint kx, uint ky, uint kz) { uint a, b, c; a = b = c = 0xdeadbeefu + (3u << 2u) + 13u; c += kz; b += ky; a += kx; SL_FINAL(a, b, c); return c; }',
  'uint sl_h4(uint kx, uint ky, uint kz, uint kw) { uint a, b, c; a = b = c = 0xdeadbeefu + (4u << 2u) + 13u; a += kx; b += ky; c += kz; SL_MIX(a, b, c); a += kw; SL_FINAL(a, b, c); return c; }',
  'float sl_uf(uint h) { return float(h) / float(0xFFFFFFFFu); }',
  'uint sl_iu(int x) { return x >= 0 ? uint(x) : ~uint(-x - 1); }',      // (an int's own bits, as C's cast keeps them)
  'vec3 sl_hash33i(ivec3 v) {',      // (Voronoi hashes the cell's integer coordinates with PCG3D, hash_pcg3d_i)
  '  v = v * 1664525 + 1013904223;',
  '  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;',
  '  v ^= (v >> 16);',
  '  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;',
  '  return vec3(v & 0x7FFFFFFF) * (1.0 / float(0x7FFFFFFF));',
  '}',
  'float sl_grad(uint hash, float x, float y, float z) {',
  '  uint h = hash & 15u; float u = h < 8u ? x : y; float vt = (h == 12u || h == 14u) ? x : z; float v = h < 4u ? y : vt;',
  '  return ((h & 1u) != 0u ? -u : u) + ((h & 2u) != 0u ? -v : v);',
  '}',
  'float sl_fade(float t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }',
  'float sl_perlin(vec3 p) {',
  '  vec3 fl = floor(p), f = p - fl; int X = int(fl.x), Y = int(fl.y), Z = int(fl.z);',
  '  uint x0 = sl_iu(X), x1 = sl_iu(X + 1), y0 = sl_iu(Y), y1 = sl_iu(Y + 1), z0 = sl_iu(Z), z1 = sl_iu(Z + 1);',
  '  float u = sl_fade(f.x), v = sl_fade(f.y), w = sl_fade(f.z);',
  '  float a = mix(sl_grad(sl_h3(x0, y0, z0), f.x, f.y, f.z), sl_grad(sl_h3(x1, y0, z0), f.x - 1.0, f.y, f.z), u);',
  '  float b = mix(sl_grad(sl_h3(x0, y1, z0), f.x, f.y - 1.0, f.z), sl_grad(sl_h3(x1, y1, z0), f.x - 1.0, f.y - 1.0, f.z), u);',
  '  float c = mix(sl_grad(sl_h3(x0, y0, z1), f.x, f.y, f.z - 1.0), sl_grad(sl_h3(x1, y0, z1), f.x - 1.0, f.y, f.z - 1.0), u);',
  '  float d = mix(sl_grad(sl_h3(x0, y1, z1), f.x, f.y - 1.0, f.z - 1.0), sl_grad(sl_h3(x1, y1, z1), f.x - 1.0, f.y - 1.0, f.z - 1.0), u);',
  '  return mix(mix(a, b, v), mix(c, d, v), w);',
  '}',
  'float sl_snoise(vec3 p) { return 0.9820 * sl_perlin(p); }',
  'float sl_fbm(vec3 p, float detail, float rough) {',      // (the Noise texture's fBm, normalized, lacunarity 2)
  '  float fs = 1.0, amp = 1.0, maxamp = 0.0, sum = 0.0; int n = int(detail);',
  '  for (int i = 0; i <= 15; i++) { if (i > n) break; sum += sl_snoise(fs * p) * amp; maxamp += amp; amp *= rough; fs *= 2.0; }',
  '  float rmd = detail - floor(detail);',
  '  if (rmd != 0.0) { float sum2 = sum + sl_snoise(fs * p) * amp; return mix(0.5 * sum / maxamp + 0.5, 0.5 * sum2 / (maxamp + amp) + 0.5, rmd); }',
  '  return 0.5 * sum / maxamp + 0.5;',
  '}',
  'vec3 sl_off(float seed) { uint s = floatBitsToUint(seed); return vec3(100.0 + sl_uf(sl_h2(s, floatBitsToUint(0.0))) * 100.0, 100.0 + sl_uf(sl_h2(s, floatBitsToUint(1.0))) * 100.0, 100.0 + sl_uf(sl_h2(s, floatBitsToUint(2.0))) * 100.0); }',
  'float sl_noise(vec3 co, float scale, float detail, float rough) { return sl_fbm(co * scale, detail, rough); }',
  'vec3 sl_noiseColor(vec3 co, float scale, float detail, float rough) { vec3 p = co * scale; return vec3(sl_fbm(p, detail, rough), sl_fbm(p + sl_off(3.0), detail, rough), sl_fbm(p + sl_off(4.0), detail, rough)); }',
  'vec4 sl_voronoiF1(vec3 co, float scale) {',      // (distance, then the cell's colour)
  '  vec3 p = co * scale, cf = floor(p), loc = p - cf; ivec3 cell = ivec3(cf), tOff = ivec3(0); float md = 3.4e38;',
  '  for (int k = -1; k <= 1; k++) for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {',
  '    ivec3 o = ivec3(i, j, k); vec3 pp = vec3(o) + sl_hash33i(cell + o); float d = distance(pp, loc);',
  '    if (d < md) { md = d; tOff = o; }',
  '  }',
  '  return vec4(md, sl_hash33i(cell + tOff));',
  '}',
  'float sl_voronoiEdge(vec3 co, float scale) {',
  '  vec3 p = co * scale, cf = floor(p), loc = p - cf, vc = vec3(0.0); ivec3 cell = ivec3(cf); float md = 3.4e38;',
  '  for (int k = -1; k <= 1; k++) for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {',
  '    ivec3 o = ivec3(i, j, k); vec3 v = vec3(o) + sl_hash33i(cell + o) - loc; float d = dot(v, v);',
  '    if (d < md) { md = d; vc = v; }',
  '  }',
  '  md = 3.4e38;',
  '  for (int k = -1; k <= 1; k++) for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {',
  '    ivec3 o = ivec3(i, j, k); vec3 v = vec3(o) + sl_hash33i(cell + o) - loc; vec3 pe = v - vc;',
  '    if (dot(pe, pe) > 0.0001) md = min(md, dot((vc + v) / 2.0, normalize(pe)));',
  '  }',
  '  return md;',
  '}',
  // Map Range, smooth step and linear (both clamped), and Blender's safe divide
  'float sl_ms(float v, float a, float b, float lo, float hi) { float t = b != a ? clamp((v - a) / (b - a), 0.0, 1.0) : 0.0; t = (3.0 - 2.0 * t) * t * t; return lo + t * (hi - lo); }',
  'float sl_ml(float v, float a, float b, float lo, float hi) { float t = b != a ? clamp((v - a) / (b - a), 0.0, 1.0) : 0.0; return lo + t * (hi - lo); }',
  'float sl_div(float a, float b) { return b != 0.0 ? a / b : 0.0; }',
  'vec3 sl_warped(vec3 co, float scale, float amount) { return co + (sl_noiseColor(co, scale, 2.0, 0.5) - 0.5) * amount; }'
].join('\n') + '\n';
/* the bake: the head drawn flat over uv1, each point working out skin_layers' patterns at its rest position.
   Out: 0 layer 1's colour (sRGB-encoded) and the veins; 1 the veins' two hue ramps and the tone's red and yellow
   drift; 2 the sun spot, mole and blemish shapes, and the roughness noise */
var SKIN_BAKE_FRAG = [
  'precision highp float; precision highp int;',
  'in vec3 vRest;',
  'layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1; layout(location = 2) out vec4 o2;',
  'void main() {',
  '  vec3 R = vRest;',
  // layer 1: deep red and brown in broad mottled patches, and a fine speckle of capillaries
  '  vec3 c1 = mix(SL_MUSCLE_RED, SL_MUSCLE_BROWN, sl_ms(sl_noise(R, 1.5, 4.0, 0.6), 0.4, 0.6, 0.0, 1.0));',
  '  vec3 layer1 = c1 * sl_ml(sl_noise(R, 14.0, 3.0, 0.5), 0.3, 0.7, 0.88, 1.1);',
  // layer 2: wandering trunks and the thin branches springing off them, on twice-warped coordinates
  '  vec3 wv = sl_warped(sl_warped(R, SL_VEIN_BEND_0, SL_VEIN_BEND_1), SL_VEIN_WIGGLE_0, SL_VEIN_WIGGLE_1);',
  '  float td = sl_voronoiEdge(wv, SL_VEIN_TRUNK_SCALE), bd = sl_voronoiEdge(wv, SL_VEIN_BRANCH_SCALE);',
  '  float trunk = sl_ms(td, 0.0, SL_VEIN_TRUNK_WIDTH, 1.0, 0.0); trunk *= trunk;',
  '  float branch = sl_ms(bd, 0.0, SL_VEIN_BRANCH_WIDTH, 1.0, 0.0); branch *= branch;',
  '  float gate = sl_ms(sl_noise(R, 1.1, 1.0, 0.5), 0.4, 0.6, 0.0, 1.0);',
  '  trunk *= gate;',
  '  float near = sl_ms(td, 0.0, SL_VEIN_BRANCH_REACH, 1.0, 0.0) * gate;',
  '  branch = branch * near * (SL_VEIN_BRANCH_STRENGTH * sl_ms(sl_noise(R, 2.7, 2.0, 0.5), 0.45, 0.6, 0.0, 1.0));',
  '  float veins = max(trunk, branch) * sl_ms(sl_noise(R, 0.9, 2.0, 0.5), 0.3, 0.6, 0.45, 1.0);',
  '  float hue = sl_ms(sl_noise(R, 0.6, 1.0, 0.5), 0.45, 0.65, 0.0, 1.0), hue2 = sl_ms(sl_noise(R, 0.45, 2.0, 0.5), 0.55, 0.75, 0.0, 0.8);',
  // the melanin of layer 3 that this creator does not paint itself: sun spots, moles, blemishes
  '  vec3 bent = sl_warped(R, 9.0, 0.06);',
  '  vec4 sv = sl_voronoiF1(bent, 2.3);',
  '  float spot = sl_ms(sl_div(sv.x, sv.z * 0.2 + 0.25), 0.3, 1.0, 1.0, 0.0) * sl_ms(sv.y, 0.7, 0.8, 0.0, 1.0);',
  '  vec4 mv = sl_voronoiF1(R, 0.55);',
  '  float mole = sl_ms(sl_div(mv.x, mv.z * 0.035 + 0.03), 0.75, 1.0, 1.0, 0.0) * sl_ms(mv.y, 0.5, 0.55, 0.0, 1.0);',
  '  vec4 bv = sl_voronoiF1(R, 1.3);',
  '  float blem = sl_ms(sl_div(bv.x, 0.16), 0.4, 1.0, 1.0, 0.0) * sl_ms(bv.y, 0.82, 0.9, 0.0, 1.0);',
  // the tone's slow drift redder and yellower, and the patchy roughness
  '  vec3 dn = sl_noiseColor(R, 0.35, 3.0, 0.6);',
  '  float dR = sl_ms(dn.x, 0.45, 0.75, 0.0, SL_TONE_DRIFT), dY = sl_ms(dn.y, 0.5, 0.8, 0.0, SL_TONE_DRIFT * 0.7);',
  '  float rn = sl_ml(sl_noise(R, 2.2, 4.0, 0.5), 0.3, 0.7, 0.0, 1.0);',
  '  o0 = vec4(pow(clamp(layer1, 0.0, 1.0), vec3(1.0 / 2.2)), veins);',
  '  o1 = vec4(hue, hue2 / 0.8, dR / max(SL_TONE_DRIFT, 1e-4), dY / max(SL_TONE_DRIFT * 0.7, 1e-4));',
  '  o2 = vec4(spot, mole, blem, rn);',
  '}'
].join('\n');
var SKIN_BAKE = { done: false, pending: false, ref: null, ms: 0, cached: false };
/* bake the patterns once, and keep them: in the browser between visits (the startup cache, PC, when there is one), and
   across every shape slider and preset. The maps are over uv1, which every head shape shares, so the patterns ride on
   the skin as the face is reshaped, as a painted skin does, instead of the head moving through a fixed field. A first
   bake waits until the layers are on, and runs off the load: its shader compiles in the background (compileAsync), the
   head shows the creator's own skin meanwhile, and the layers come in when it is done. ref keeps the rest position the
   patterns were read at (the head as it was then, at a first visit the default head), for the Blender bench. */
function bakeSkinLayers(geo) {
  var B = SKIN_BAKE;
  if (B.done || B.pending) return;
  var t0 = performance.now(), key = 'skin|' + SKIN_BAKE_W + 'x' + SKIN_BAKE_H, PCs = typeof PC !== 'undefined' ? PC : null;
  var hit = PCs && PCs.get(key);
  if (hit && hit.px && hit.ref && hit.ref.length === geo.attributes.skinRest.array.length) { B.ref = hit.ref; B.cached = true; skinBakeUse(hit.px, t0); return; }
  var busy = document.getElementById('busy');
  if (!(P.skinLayers > 0) || (busy && !busy.hidden)) return;
  B.pending = true; B.ref = geo.attributes.skinRest.array.slice();
  var rt = new THREE.WebGLMultipleRenderTargets(SKIN_BAKE_W, SKIN_BAKE_H, 3, { depthBuffer: false });
  var mat = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, side: THREE.DoubleSide, depthTest: false, depthWrite: false,
    vertexShader: 'precision highp float;\nin vec3 position;\nin vec2 skinWrap;\nout vec3 vRest;\nvoid main() { vRest = position; gl_Position = vec4(skinWrap * 2.0 - 1.0, 0.0, 1.0); }',
    fragmentShader: 'precision highp float; precision highp int;\n' + skinGlslConsts() + SKIN_NOISE_GLSL + SKIN_BAKE_FRAG.replace('precision highp float; precision highp int;', '') });
  // (flat over the wrap-around coordinates: a triangle across the seam at the back is drawn twice, once each side,
  // so the maps, which repeat round the head, have no gap there)
  var R = B.ref, W = geo.attributes.skinWrap.array, I = geo.index.array, P_ = [], U_ = [];
  for (var t = 0; t < I.length; t += 3) {
    var a = I[t], b = I[t + 1], c = I[t + 2], ua = W[a * 2], ub = W[b * 2], uc = W[c * 2];
    var seam = Math.max(ua, ub, uc) - Math.min(ua, ub, uc) > 0.5;
    for (var side = 0; side < (seam ? 2 : 1); side++) [a, b, c].forEach(function (v) {
      var u = W[v * 2]; if (seam) u += side === 0 ? (u < 0.5 ? 1 : 0) : (u > 0.5 ? -1 : 0);
      P_.push(R[v * 3], R[v * 3 + 1], R[v * 3 + 2]); U_.push(u, W[v * 2 + 1]);
    });
  }
  var bg = new THREE.BufferGeometry();
  bg.setAttribute('position', new THREE.Float32BufferAttribute(P_, 3)); bg.setAttribute('skinWrap', new THREE.Float32BufferAttribute(U_, 2));
  var sc = new THREE.Scene(), cam = new THREE.Camera(), ms = new THREE.Mesh(bg, mat); ms.frustumCulled = false; sc.add(ms);
  function draw() {
    var prev = renderer.getRenderTarget(), cc = new THREE.Color(), ca = renderer.getClearAlpha(); renderer.getClearColor(cc);
    renderer.setRenderTarget(rt); renderer.setClearColor(0x000000, 0); renderer.clear(); renderer.render(sc, cam);
    // (read the three maps back: they become plain textures, and the startup cache keeps them)
    var gl = renderer.getContext(), n = SKIN_BAKE_W * SKIN_BAKE_H * 4, px = new Uint8Array(n * 3);
    for (var k = 0; k < 3; k++) { gl.readBuffer(gl.COLOR_ATTACHMENT0 + k); gl.readPixels(0, 0, SKIN_BAKE_W, SKIN_BAKE_H, gl.RGBA, gl.UNSIGNED_BYTE, px.subarray(n * k, n * (k + 1))); }
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    renderer.setRenderTarget(prev); renderer.setClearColor(cc, ca);
    rt.dispose(); mat.dispose(); bg.dispose();
    if (PCs) PCs.put(key, { px: px, ref: B.ref });
    B.pending = false; skinBakeUse(px, t0);
    if (typeof requestRender === 'function') requestRender();
  }
  var go = function () { setTimeout(draw, 0); };
  if (renderer.compileAsync) renderer.compileAsync(sc, cam).then(go, go); else go();
}
function skinBakeUse(px, t0) {
  var n = SKIN_BAKE_W * SKIN_BAKE_H * 4;
  [0, 1, 2].forEach(function (k) {
    var tx = new THREE.DataTexture(px.subarray(n * k, n * (k + 1)), SKIN_BAKE_W, SKIN_BAKE_H, THREE.RGBAFormat, THREE.UnsignedByteType);
    tx.wrapS = THREE.RepeatWrapping; tx.wrapT = THREE.ClampToEdgeWrapping; tx.magFilter = THREE.LinearFilter; tx.minFilter = THREE.LinearMipmapLinearFilter;
    tx.generateMipmaps = true; tx.anisotropy = 4; tx.needsUpdate = true;
    skinU['skinT' + k].value = tx;
  });
  SKIN_BAKE.done = true; SKIN_BAKE.ms = performance.now() - t0; skinU.skinBaked.value = 1;
}
/* called as the head is drawn: once the layers are on and the creator has finished loading (its busy sign is down),
   start the bake, half a second on, so the face is up and answering first */
function skinBakeTick(geo) {
  var busy = document.getElementById('busy');
  if (SKIN_BAKE.done || SKIN_BAKE.pending || SKIN_BAKE.sched || !(P.skinLayers > 0) || !geo.attributes.skinRest || (busy && !busy.hidden)) return;
  SKIN_BAKE.sched = true; setTimeout(function () { SKIN_BAKE.sched = false; bakeSkinLayers(geo); }, 500);
}
/* where the layers show on the head: skin_tones' (female.py, 'Head shape') thin skin and freckle maps, from each point
   (in head heights) and its normal, in model axes; paint_face's hold of the face's thin skin to 0.3 */
function skinZonesAt(u, w, ny, nz) {
  function g(a, b, a0, b0, sa, sb) { var p = (a - a0) / sa, q = (b - b0) / sb; return Math.exp(-p * p - q * q); }
  var front = clamp(-ny * 1.5, 0, 1);
  var cold = front * 0.8 * (g(u, w, -0.14, 0.47, 0.065, 0.025) + g(u, w, 0.14, 0.47, 0.065, 0.025));
  cold += clamp(-nz - 0.25, 0, 1) * clamp((0.3 - w) / 0.2, 0, 1) * 1.1 + clamp((0.02 - w) / 0.1, 0, 1) * 0.7;
  var thin = front * clamp(0.9 * (g(u, w, -0.215, 0.5, 0.045, 0.075) + g(u, w, 0.215, 0.5, 0.045, 0.075)) + 0.7 * g(u, w, 0, 0.5, 0.03, 0.06) + 0.8 * cold, 0, 1);
  var freck = front * clamp(g(u, w, 0, 0.42, 0.3, 0.075) + 0.3 * g(u, w, 0, 0.68, 0.2, 0.06), 0, 1);
  return [freck, Math.min(thin, 0.3)];
}
/* the mask the creator paints beside the face (its planar uv): red, its own freckles (layer 3 is opaque there and
   holds them out of the scatter); green, what is not skin (the lips, the waterline, brows and lashes) */
var skinMaskCanvas = document.createElement('canvas'); skinMaskCanvas.width = TW; skinMaskCanvas.height = TH;
var skinMaskCtx = skinMaskCanvas.getContext('2d'), skinMaskImg = skinMaskCtx.createImageData(TW, TH);
var skinMaskTmp = document.createElement('canvas'); skinMaskTmp.width = TW; skinMaskTmp.height = TH;
function skinMaskOver(layer) {      // (a brow or lash layer's coverage, added to the mask's green)
  var c = skinMaskTmp.getContext('2d'); c.globalCompositeOperation = 'copy'; c.drawImage(layer, 0, 0);
  c.globalCompositeOperation = 'source-in'; c.fillStyle = '#00ff00'; c.fillRect(0, 0, TW, TH); c.globalCompositeOperation = 'source-over';
  skinMaskCtx.globalCompositeOperation = 'lighter'; skinMaskCtx.drawImage(skinMaskTmp, 0, 0); skinMaskCtx.globalCompositeOperation = 'source-over';
}
var skinMaskTex = new THREE.CanvasTexture(skinMaskCanvas); skinMaskTex.anisotropy = 4;
var skinU = { skinT0: { value: null }, skinT1: { value: null }, skinT2: { value: null }, skinMask: { value: skinMaskTex }, skinBaked: { value: 0 },
  skinLayers: { value: 1 }, skinDebug: { value: 0 }, skinVeins: { value: 1 }, skinSpots: { value: 1 }, skinMoles: { value: 1 }, skinPores: { value: 1 },
  skinWrapRGB: { value: new THREE.Vector3() }, skinBounceDir: { value: new THREE.Vector3(0, -1, 0) }, skinBounceCol: { value: new THREE.Vector3() },
  lipMap: { value: null }, lipWrap: { value: new THREE.Vector3(1, 1, 1) }, lipCoat: { value: new THREE.Vector4() }, lipCoatBump: { value: 0 }, lipBaseSpec: { value: 1 } };
/* the bounce: views.py's warm area light from below, at its share of the key's light on the head (energy over the
   distance squared, from the figure's head) times this creator's key */
var SKIN_BOUNCE_W = new THREE.Vector3();
(function () {
  var L = SKIN_LAYERS.LIGHTS, F = SKIN_LAYERS.FIGURE, hc = [0, 0, F.HEAD_Z + 0.5 * F.HEAD_H];
  function d2(p) { return Math.pow(p[0] - hc[0], 2) + Math.pow(p[1] - hc[1], 2) + Math.pow(p[2] - hc[2], 2); }
  var share = (L.Bounce.energy / d2(L.Bounce.loc)) / (L.Key.energy / d2(L.Key.loc));
  SKIN_BOUNCE_W.set(L.Bounce.loc[0] - L.Bounce.aim[0], L.Bounce.loc[2] - L.Bounce.aim[2], -(L.Bounce.loc[1] - L.Bounce.aim[1])).normalize();      // (toward the light, in three.js axes)
  SKIN_BOUNCE_W.share = share; SKIN_BOUNCE_W.col = L.Bounce.colour;
})();
function skinLayersShader(sh) {
  Object.keys(skinU).forEach(function (k) { sh.uniforms[k] = skinU[k]; });
  sh.vertexShader = 'attribute vec2 skinWrap;\nattribute vec2 skinZones;\nvarying vec2 vSkinWrap;\nvarying vec2 vSkinZones;\n' +
    sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n  vSkinWrap = skinWrap; vSkinZones = skinZones;');
  var pre = skinGlslConsts() + 'uniform sampler2D skinT0, skinT1, skinT2, skinMask;\nuniform float skinBaked, skinLayers, skinVeins, skinSpots, skinMoles, skinPores;\n' +
    'uniform vec3 skinWrapRGB, skinBounceDir, skinBounceCol;\nvarying vec2 vSkinWrap;\nvarying vec2 vSkinZones;\nfloat skHeld = 0.0, skPit = 0.0, skRough = 0.0, skLay = 0.0, skSh = 1.0;\n' +
    'uniform float skinDebug;\nvec3 skN0 = vec3(0.0, 0.0, 1.0); float skCav = 0.0;\n' + skinPoreGlsl() +
    'uniform sampler2D lipMap;\nuniform vec3 lipWrap;\nuniform vec4 lipCoat;\nuniform float lipCoatBump, lipBaseSpec;\nfloat skLip = 0.0, skMoist = 0.0;\n' +
    'float sk_ms(float v, float a, float b) { float t = clamp((v - a) / (b - a), 0.0, 1.0); return (3.0 - 2.0 * t) * t * t; }\n';
  var body = [
    '#include <color_fragment>',
    '  {',
    '    vec4 mk = texture2D(skinMask, vMapUv);',
    '    vec4 lm = texture2D(lipMap, vMapUv); skLip = lm.r; skMoist = lm.g;',
    '    skLay = skinLayers * skinBaked * (1.0 - mk.g);',
    '    if (skinDebug > 1.5) diffuseColor.rgb = vec3(0.42);',      // (clay: one grey albedo, the layers' lighting kept)
    '    if (skLay > 0.0) {',      // (none of it when the layers are off or not baked yet)
    '    vec4 t0 = texture2D(skinT0, vSkinWrap), t1 = texture2D(skinT1, vSkinWrap), t2 = texture2D(skinT2, vSkinWrap);',
    '    vec3 ep = diffuseColor.rgb;',
    '#ifdef USE_BUMPMAP',
    '    skPit = clamp((0.6 - texture2D(bumpMap, vBumpMapUv).r) * 3.0, 0.0, 1.0);',      // (the creator's own pits, already shaded by poreTint)
    '#endif',
    '    vec3 layer1 = pow(t0.rgb, vec3(2.2)) * skinGain;',
    '    float shown = sk_ms(vSkinZones.y, 0.15, 0.6);',
    '    float veins = t0.a * shown * skinVeins;',
    '    vec3 vs = mix(SL_VEIN_SEEN_BLUE, SL_VEIN_SEEN_PURPLE, t1.r); vs = mix(vs, SL_VEIN_SEEN_GREEN, t1.g * 0.8);',
    '    float spot = t2.r * (vSkinZones.x * 0.8 + 0.2) * SL_SUNSPOTS * skinSpots, mole = t2.g * SL_MOLES * skinMoles, blem = t2.b, fr = mk.r;',
    '    vec3 c3 = mix(ep, SL_SUNSPOT, clamp(spot * 0.5, 0.0, 1.0));',
    '    c3 = mix(c3, SL_MOLE, clamp(mole * 0.92, 0.0, 1.0));',
    '    c3 = mix(c3, SL_BLEMISH, clamp(blem * 0.55, 0.0, 1.0));',
    '    float op = clamp(SL_EPIDERMIS_OPACITY + max(max(fr, max(spot * 0.6, mole)), blem * 0.7) * (1.0 - SL_EPIDERMIS_OPACITY), 0.0, 1.0);',
    '    vec3 comb = mix(layer1, c3, op);',
    '    comb = mix(comb, comb * vs, clamp(veins * SL_VEIN_SEEN, 0.0, 1.0));',
    '    comb = mix(comb, SL_TONE_RED, t1.b * SL_TONE_DRIFT);',
    '    comb = mix(comb, SL_TONE_YELLOW, t1.a * SL_TONE_DRIFT * 0.7);',
    '    diffuseColor.rgb = mix(diffuseColor.rgb, comb, skLay * (skinDebug > 1.5 ? 0.0 : 1.0));',
    '    float pig = max(fr, max(spot * 0.5, mole));',
    '    skHeld = skLay * min(1.0, pig * SL_PIGMENT_HOLD);',      // (the pores are no longer held out of the scatter: see skinPoreGlsl)
    '    skCav = skLay * skPit * SL_PORES * skinPores;',
    '    skRough = mix(SL_ROUGH_0, SL_ROUGH_1, t2.a);',      // (the pit's specular is occluded instead of roughened)
    '    }',
    '  }'
  ].join('\n');
  var fs = sh.fragmentShader.replace('#include <color_fragment>', body);
  fs = fs.replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\n  skN0 = nonPerturbedNormal;');
  // the roughness: Blender's patches plus the pits, keeping this creator's own zones (the oil on the nose, the lips' and
  // the waterline's wet) as their difference from its plain skin (0.56)
  fs = fs.replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\n  roughnessFactor = mix(roughnessFactor, clamp(skRough + roughnessFactor - 0.56, 0.05, 1.0), skLay);');
  // the scatter's stand-in: wrapped diffuse light, red furthest; none where the skin holds pigment or a pit
  // (the shadow map's self-shadow starts at the terminator: a convex cheek shadows itself where it turns from the light.
  // The plain light is zero there, but the scatter's is not, and the shadow cut it into a hard edge across the cheek. So
  // the key's shadow is kept apart (skSh): the specular takes it whole, the diffuse lets it go as the surface turns away,
  // where only self-shadow can sit. A cast shadow (the nose's) falls on skin that faces the light and stays.)
  fs = fs.replace('#include <lights_physical_pars_fragment>', THREE.ShaderChunk.lights_physical_pars_fragment
    .replace('irradiance = dotNL * directLight.color;', 'irradiance = dotNL * directLight.color * skSh;')
    .replace('ccIrradiance = dotNLcc * directLight.color;', 'ccIrradiance = dotNLcc * directLight.color * skSh;')
    .replace('reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );',
    'float skNL = dot( geometryNormal, directLight.direction ); vec3 skW = skinWrapRGB * mix( vec3( 1.0 ), lipWrap, skLip ) * ( 1.0 - skHeld );\n' +
    '\tvec3 skNLc = mix( vec3( skNL ), vec3( dot( normalize( mix( skN0, geometryNormal, SK_DW.r ) ), directLight.direction ), dot( normalize( mix( skN0, geometryNormal, SK_DW.g ) ), directLight.direction ), dot( normalize( mix( skN0, geometryNormal, SK_DW.b ) ), directLight.direction ) ), skLay );\n' +
    '\tfloat skVis = mix( skSh, mix( 1.0, skSh, smoothstep( 0.0, 0.3, skNL ) ), skLay );\n' +
    '\treflectedLight.directDiffuse += clamp( ( skNLc + skW ) / ( 1.0 + skW ), 0.0, 1.0 ) / ( 1.0 + skW ) * skVis * ( vec3( 1.0 ) - skCav * SK_AO * SK_DW ) * directLight.color * BRDF_Lambert( material.diffuseColor );')
    .replace('reflectedLight.directSpecular += irradiance * BRDF_GGX(', 'reflectedLight.directSpecular += irradiance * ( 1.0 - skCav * SK_AO ) * BRDF_GGX('));
  var LFB = THREE.ShaderChunk.lights_fragment_begin, SHL = 'directLight.color *= ( directLight.visible && receiveShadow ) ? getShadow( directionalShadowMap[ i ]';
  if (LFB.indexOf(SHL) < 0) throw new Error('skin layers: three.js shadow chunk changed');
  fs = fs.replace('#include <lights_fragment_begin>', LFB
    .replace('getDirectionalLightInfo( directionalLight, directLight );', 'getDirectionalLightInfo( directionalLight, directLight ); skSh = 1.0;')
    .replace(SHL, 'skSh = ( directLight.visible && receiveShadow ) ? getShadow( directionalShadowMap[ i ]'));      // (normalised: the red that reaches past the terminator is taken from the lit side, as the scatter moves it, not added)
  // the lips' top layer: the clearcoat lobe, its normal the lip's own with the grooves and flakes at full depth
  fs = fs.replace('#include <clearcoat_normal_fragment_maps>', '#include <clearcoat_normal_fragment_maps>\n#if defined( USE_CLEARCOAT ) && defined( USE_BUMPMAP )\n' +
    '  if ( skLip > 0.0 ) { vec2 ldx = dFdx( vMapUv ), ldy = dFdy( vMapUv ); float lh = texture2D( lipMap, vMapUv ).b;\n' +
    '    vec2 ldH = clamp( -lipCoatBump * skLip * vec2( texture2D( lipMap, vMapUv + ldx ).b - lh, texture2D( lipMap, vMapUv + ldy ).b - lh ), -0.25, 0.25 );\n' +
    '    clearcoatNormal = perturbNormalArb( - vViewPosition, normalize( mix( clearcoatNormal, normal, skLip ) ), ldH, faceDirection ); }\n#endif');
  fs = fs.replace('#include <lights_physical_fragment>', '#include <lights_physical_fragment>\n#ifdef USE_CLEARCOAT\n' +
    '  if ( skLip > 0.0 ) { float lf = texture2D( lipMap, vMapUv ).b;\n' +
    '    material.clearcoat = mix( material.clearcoat, mix( lipCoat.x, lipCoat.y, skMoist ), skLip );\n' +
    '    material.clearcoatRoughness = mix( material.clearcoatRoughness, clamp( mix( lipCoat.z, lipCoat.w, skMoist ) + 0.3 * lf, 0.06, 1.0 ), skLip );\n' +
    '    material.specularColor *= mix( 1.0, lipBaseSpec, skLip ); }\n#endif');
  // the bounce from below (the skin alone)
  fs = fs.replace('#include <lights_fragment_maps>', '#include <lights_fragment_maps>\n  reflectedLight.indirectDiffuse += skinBounceCol * clamp((dot(normal, skinBounceDir) + 0.5) / 1.5, 0.0, 1.0) * BRDF_Lambert(material.diffuseColor);');
  fs = fs.replace('#include <lights_fragment_end>', '#include <lights_fragment_end>\n  reflectedLight.indirectDiffuse *= vec3( 1.0 ) - skCav * SK_AO * SK_DW;\n  reflectedLight.indirectSpecular *= 1.0 - skCav * SK_AO;');
  fs = fs.replace('#include <opaque_fragment>', '#include <opaque_fragment>\n  if ( skinDebug > 0.5 && skinDebug < 1.5 ) {\n' +
    '    float dbH = 0.5;\n#ifdef USE_BUMPMAP\n    dbH = texture2D( bumpMap, vBumpMapUv ).r;\n#endif\n    float dbCrease = clamp( ( dbH - 0.627 ) / 0.236, 0.0, 1.0 ), dbL = 0.45 + 0.55 * max( dot( skN0, normalize( vec3( 0.3, 0.5, 1.0 ) ) ), 0.0 );\n' +
    '    vec3 dbC = mix( vec3( 0.78 ), vec3( 0.1, 0.75, 0.85 ), dbCrease * 0.8 );\n' +
    '    dbC = mix( dbC, vec3( 0.85, 0.1, 0.65 ), clamp( skPit * 1.5, 0.0, 1.0 ) );\n' +
    '    dbC = mix( dbC, vec3( 0.95, 0.8, 0.1 ), skLip );\n' +
    '    dbC = mix( dbC, vec3( 0.15, 0.2, 0.45 ), 1.0 - step( 0.001, skLay ) );\n' +
    '    gl_FragColor = vec4( pow( dbC * dbL, vec3( 1.0 / 2.2 ) ), 1.0 );\n  }');
  sh.fragmentShader = pre + fs;
}

var faceTex = new THREE.CanvasTexture(faceCanvas); faceTex.colorSpace = THREE.SRGBColorSpace; faceTex.anisotropy = renderer.capabilities.getMaxAnisotropy();
var roughTex = new THREE.CanvasTexture(roughCanvas);
var bump = null, bumpTex = null;
var skinMat = new THREE.MeshPhysicalMaterial({ map: faceTex, vertexColors: true, roughness: 1, roughnessMap: roughTex, ior: 1.4, specularIntensity: 0.55,
  sheen: 0.35, sheenRoughness: 0.55, sheenColor: new THREE.Color(1.0, 0.42, 0.32), envMapIntensity: 0.5 });
/* the pores' own colour: light scattered under the skin fills small pits and creases with red (Jimenez et al. 2015,
   'colour bleeding into the shadowed region'), so a bump alone, which only shades them a neutral grey, reads as dirt
   on light skin. Where the bump map dips, the skin colour is multiplied by poreTint (warmer, and redder when fair). */
var poreTint = { value: new THREE.Vector3(1, 1, 1) }, skinGain = { value: 1 };
skinMat.onBeforeCompile = function (sh) {
  sh.uniforms.poreTint = poreTint; sh.uniforms.skinGain = skinGain;
  sh.vertexShader = 'attribute float sssMask;\nvarying float vSss;\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n  vSss = sssMask;');
  sh.fragmentShader = sh.fragmentShader.replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\n  totalEmissiveRadiance += diffuseColor.rgb * vec3(0.11, 0.035, 0.028) * vSss;');
  sh.fragmentShader = 'uniform vec3 poreTint;\nuniform float skinGain;\nvarying float vSss;\n' + sh.fragmentShader.replace('#include <map_fragment>', '#include <map_fragment>\n  diffuseColor.rgb *= skinGain;\n#ifdef USE_BUMPMAP\n  float poreCav = clamp((0.6 - texture2D(bumpMap, vBumpMapUv).r) * 3.0, 0.0, 1.0) * (1.0 - skinLayers * skinBaked);\n  diffuseColor.rgb *= mix(vec3(1.0), poreTint, poreCav);\n#endif');
};
(function () { var obc = skinMat.onBeforeCompile; skinMat.onBeforeCompile = function (sh) { obc(sh); skinLayersShader(sh); }; })();      // (the layered skin over this creator's own skin shader)
var eyeCanvases = [document.createElement('canvas'), document.createElement('canvas')];
var eyeTexs = eyeCanvases.map(function (c) { c.width = EW; c.height = EH; var t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; });
var eyeMats = eyeTexs.map(function (t) { return new THREE.MeshPhysicalMaterial({ map: t, roughness: 0.22, clearcoat: 1, clearcoatRoughness: 0.04, ior: 1.38, specularIntensity: 0.6, envMapIntensity: 1.0 }); });
/* the white's milky glow: light scattered inside the sclera comes back out warm, which three.js has no scatter for. A warm
   self-glow of the paint's own colour, only where the paint is light (the white, not the iris or the lids' shade) */
var eyeGlow = { value: 1 };
eyeMats.forEach(function (m) {
  m.onBeforeCompile = function (sh) {
    sh.uniforms.eyeGlow = eyeGlow;
    sh.fragmentShader = 'uniform float eyeGlow;\n' + sh.fragmentShader.replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\n  float egl = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));\n  totalEmissiveRadiance += diffuseColor.rgb * vec3(0.2, 0.15, 0.1) * smoothstep(0.22, 0.6, egl) * eyeGlow;');
  };
});
var head = new THREE.Mesh(new THREE.BufferGeometry(), skinMat); head.castShadow = true; head.receiveShadow = true; scene.add(head);
head.onBeforeRender = function (r, s, cam) { skinU.skinBounceDir.value.copy(SKIN_BOUNCE_W).transformDirection(cam.matrixWorldInverse); skinBakeTick(head.geometry); };      // (the bounce's direction in view space)
var eyeMeshes = eyeMats.map(function (m) { var e = new THREE.Mesh(new THREE.BufferGeometry(), m); e.receiveShadow = true; scene.add(e); return e; });
/* ======================================================================================================
   The ears (blender/shared/ear.py, line for line) and the hair, both built on whatever head the sliders make
   ====================================================================================================== */
var EAR = (function () {
  var TOP = 0.60, BOTTOM = 0.365, SU = 0.92, SV = 0.78, TILT = 15 * Math.PI / 180, FLARE = 10 * Math.PI / 180, EY = 0.035;
  var OUTLINE = [[0.000, 0.105], [0.030, 0.135], [0.075, 0.150], [0.115, 0.138], [0.140, 0.105], [0.150, 0.055],
    [0.145, 0.000], [0.130, -0.055], [0.107, -0.097], [0.084, -0.130], [0.055, -0.154], [0.022, -0.163],
    [-0.002, -0.152], [-0.012, -0.125], [-0.008, -0.095], [-0.012, -0.040], [-0.020, 0.020], [-0.014, 0.070]];
  var C = [0.055, -0.005];
  var ANTIHELIX = [[0.040, -0.115], [0.075, -0.080], [0.098, -0.030], [0.100, 0.020], [0.090, 0.060]];
  var CRUS_UPPER = [[0.090, 0.060], [0.080, 0.095], [0.060, 0.112]];
  var CRUS_LOWER = [[0.090, 0.060], [0.055, 0.070], [0.022, 0.068]];
  var HELIX_CRUS = [[-0.005, 0.040], [0.025, 0.030], [0.050, 0.020]];
  function spline(pts, n) {
    var m = pts.length, out = [];
    for (var k = 0; k < n; k++) {
      var t = k / n * m, i = Math.floor(t), f = t - i, r = [0, 0];
      for (var c = 0; c < 2; c++) {
        var p0 = pts[(i - 1 + m) % m][c], p1 = pts[i % m][c], p2 = pts[(i + 1) % m][c], p3 = pts[(i + 2) % m][c];
        r[c] = 0.5 * (2 * p1 + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (-p0 + 3 * p1 - 3 * p2 + p3) * f * f * f);
      }
      out.push(r);
    }
    return out;
  }
  function g(d, w) { return Math.exp(-(d / w) * (d / w)); }
  function segDist(u, v, pts) {
    var best = 1e9;
    for (var i = 0; i < pts.length - 1; i++) {
      var ax = pts[i][0], ay = pts[i][1], bx = pts[i + 1][0] - ax, by = pts[i + 1][1] - ay;
      var t = clamp(((u - ax) * bx + (v - ay) * by) / (bx * bx + by * by), 0, 1);
      best = Math.min(best, Math.hypot(u - ax - t * bx, v - ay - t * by));
    }
    return best;
  }
  function relief(u, v, edge, ot) {
    var front = sm(0.80, 0.9, ot) + sm(0.06, 0.0, ot), lobe = sm(-0.10, -0.13, v), rimmed = (1 - front) * (1 - lobe), h = 0;
    h += 0.016 * g(edge - 0.010, 0.010) * rimmed;
    h -= 0.006 * g(edge - 0.028, 0.012) * rimmed;
    var a = segDist(u, v, ANTIHELIX), c1 = segDist(u, v, CRUS_UPPER), c2 = segDist(u, v, CRUS_LOWER);
    h += 0.007 * g(a, 0.017) * (1 - lobe);
    h += 0.0045 * g(Math.min(c1, c2 * 1.2), 0.016) * (1 - lobe);
    h -= 0.003 * g(Math.hypot(u - 0.070, v - 0.088), 0.018);
    h -= 0.019 * g(Math.hypot((u - 0.040) / 1.1, (v + 0.02) / 1.25), 0.042) * (1 - lobe);
    h -= 0.008 * g(Math.hypot(u - 0.006, v + 0.005), 0.016);
    h += 0.004 * g(segDist(u, v, HELIX_CRUS), 0.013);
    h += 0.012 * g(Math.hypot((u + 0.006) / 0.8, v + 0.012), 0.016);
    h += 0.009 * g(Math.hypot(u - 0.052, v + 0.078), 0.015);
    h += 0.006 * lobe * g(edge - 0.03, 0.04);
    return h;
  }
  /* side_x_finder: the plain head's half-width (with the jaw) at height z and depth y */
  function sideX(z, y) {
    var lo = 0.15, hi = Math.PI - 0.15;
    for (var k = 0; k < 26; k++) { var mid = 0.5 * (lo + hi); headSection(z, Math.cos(mid), Math.sin(mid)); if (SEC[1] < y) lo = mid; else hi = mid; }
    headSection(z, Math.cos(lo), Math.sin(lo)); var xm = SEC[0], ym = SEC[1];
    return xm + jawRelief(ym, z);
  }
  /* both ears as grids in head heights: rows round the outline (wrapping), columns from the bowl's centre out to
     the rim and back under the flap; with each point's (flush, shade) from ear_tones */
  function grids(NT, NF, NB) {
    var ring = spline(OUTLINE, NT), ct = Math.cos(TILT), st = Math.sin(TILT);
    var vmax = -1, vmin = 1; OUTLINE.forEach(function (p) { vmax = Math.max(vmax, p[1]); vmin = Math.min(vmin, p[1]); });
    var zc = 0.5 * (TOP + BOTTOM) - 0.5 * SV * (vmax + vmin), NC = NF + NB;
    var sf = [], sb = [];
    for (var j = 0; j < NF; j++) sf.push(Math.pow(j / (NF - 1), 0.8));
    for (j = 1; j <= NB; j++) sb.push(1 - j / NB);
    var out = [];
    [-1, 1].forEach(function (side) {
      var P = new Float32Array(NT * NC * 3), FL = new Float32Array(NT * NC), SH = new Float32Array(NT * NC);
      for (var i = 0; i < NT; i++) {
        var O = ring[i], L = Math.hypot(O[0] - C[0], O[1] - C[1]), ts = i / NT, wf = new Float64Array(NF), hs = new Float64Array(NF);
        var uu = [], vv = [], ww = [], ed = [], rr = [];
        for (j = 0; j < NF; j++) {
          var u = C[0] + sf[j] * (O[0] - C[0]), v = C[1] + sf[j] * (O[1] - C[1]), edge = (1 - sf[j]) * L;
          var h = relief(u, v, edge, ts);
          var w = Math.max(0, u + 0.01) * Math.tan(FLARE) + h + 0.004 + 0.011 * sm(-0.015, 0.04, u);
          w = 0.003 + Math.log1p(Math.exp((w - 0.003) / 0.003)) * 0.003;
          wf[j] = w; hs[j] = h; uu.push(u); vv.push(v); ww.push(w); ed.push(edge); rr.push(0);
        }
        for (j = 0; j < NB; j++) {
          var s = sb[j], ub = C[0] + s * (O[0] - C[0]), vb = C[1] + s * (O[1] - C[1]);
          var thick = 0.010 + 0.010 * sm(-0.10, -0.15, vb);
          var wb = (Math.max(0, ub + 0.01) * Math.tan(FLARE) + 0.011 - thick) * Math.pow(s, 0.6) - 0.014 * Math.pow(1 - s, 3);
          var k = 0; while (k < NF - 2 && sf[k + 1] < s) k++;
          var wfi = lerp(wf[k], wf[k + 1], clamp((s - sf[k]) / Math.max(1e-9, sf[k + 1] - sf[k]), 0, 1));
          wb = Math.min(wb, wfi - thick);
          uu.push(ub); vv.push(vb); ww.push(wb); ed.push((1 - s) * L); rr.push(1 - s);
        }
        for (j = 0; j < NC; j++) {
          var y = EY + SU * uu[j] * ct + SV * vv[j] * st, z = zc + (-SU * uu[j] * st + SV * vv[j] * ct);
          var att = (sm(0.74, 0.88, ts) + sm(0.07, 0.0, ts)) * (j < NF ? sm(0.86, 1.0, sf[j]) : 1);
          var wj = ww[j] * (1 - att) - 0.02 * att, q = i * NC + j;
          P[q * 3] = side * (sideX(z, y) + wj); P[q * 3 + 1] = y; P[q * 3 + 2] = z;
          var lobe = sm(-0.10, -0.13, vv[j]), rim = Math.exp(-Math.pow(ed[j] / 0.02, 2)) * (1 - rr[j]), hh = j < NF ? hs[j] : 0;
          FL[q] = clamp(0.18 + 0.35 * rim + 0.25 * lobe, 0, 1) * (1 - att) * (1 - sm(0.4, 1.0, rr[j]));
          SH[q] = clamp((clamp(-hh / 0.03, 0, 1) + 0.2 * sm(0.6, 1.0, rr[j])) * (1 - 0.7 * att), 0, 1);
        }
      }
      out.push({ side: side, P: P, FL: FL, SH: SH, NT: NT, NC: NC });
    });
    return out;
  }
  return { grids: grids };
})();

/* the ears as meshes: the bowl's centre one point, the rest a grid wrapping round the outline; skin-coloured, rosier
   round the rim and the lobe, shut in and darker in the bowl (vertex colours over the skin tone) */
var earMat = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.62, ior: 1.4, specularIntensity: 0.45, sheen: 0.35,
  sheenRoughness: 0.55, sheenColor: new THREE.Color(1.0, 0.42, 0.32), envMapIntensity: 0.5, side: THREE.DoubleSide });
var earMeshes = [0, 1].map(function () { var m = new THREE.Mesh(new THREE.BufferGeometry(), earMat); m.castShadow = true; m.receiveShadow = true; scene.add(m); return m; });
var EARS = null;
function buildEars() {
  EARS = EAR.grids(200, 44, 16);
  EARS.forEach(function (e, k) {
    var NT = e.NT, NC = e.NC, n = 1 + NT * (NC - 1), pos = new Float32Array(n * 3);
    var cx = 0, cy = 0, cz = 0;
    for (var i = 0; i < NT; i++) { cx += e.P[(i * NC) * 3]; cy += e.P[(i * NC) * 3 + 1]; cz += e.P[(i * NC) * 3 + 2]; }
    pos[0] = cx / NT * HH; pos[1] = cz / NT * HH; pos[2] = -cy / NT * HH;
    for (i = 0; i < NT; i++) for (var j = 1; j < NC; j++) {
      var q = i * NC + j, v = 1 + i * (NC - 1) + (j - 1);
      pos[v * 3] = e.P[q * 3] * HH; pos[v * 3 + 1] = e.P[q * 3 + 2] * HH; pos[v * 3 + 2] = -e.P[q * 3 + 1] * HH;
    }
    var idx = [];
    for (i = 0; i < NT; i++) {
      var a0 = 1 + i * (NC - 1), b0 = 1 + ((i + 1) % NT) * (NC - 1);
      idx.push(0, a0, b0);
      for (j = 0; j < NC - 2; j++) idx.push(a0 + j, b0 + j, b0 + j + 1, a0 + j, b0 + j + 1, a0 + j + 1);
    }
    // (outward: the outer face looks away from the head)
    var jj = Math.floor(NC / 4), wind = 0;
    for (i = 0; i < NT; i++) {
      var p = 1 + i * (NC - 1) + jj - 1, pn = 1 + ((i + 1) % NT) * (NC - 1) + jj - 1, po = p + 1;
      var ax = pos[pn * 3] - pos[p * 3], ay = pos[pn * 3 + 1] - pos[p * 3 + 1], az = pos[pn * 3 + 2] - pos[p * 3 + 2];
      var bx = pos[po * 3] - pos[p * 3], by = pos[po * 3 + 1] - pos[p * 3 + 1], bz = pos[po * 3 + 2] - pos[p * 3 + 2];
      wind += ay * bz - az * by;
    }
    if (wind * e.side < 0) for (i = 0; i < idx.length; i += 3) { var t = idx[i + 1]; idx[i + 1] = idx[i + 2]; idx[i + 2] = t; }
    var geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    geo.setIndex(idx); geo.computeVertexNormals();
    earMeshes[k].geometry = geo;      // (the old one may be a cached preset's: disposed when it leaves the cache)
  });
  colourEars();
}
function colourEars() {
  if (!EARS) return;
  var base = new THREE.Color(P.skinTone), fl = new THREE.Color(P.flushTone), deep = new THREE.Color('#964e40');
  EARS.forEach(function (e, k) {
    var col = earMeshes[k].geometry.attributes.color, NC = e.NC, NT = e.NT;
    function put(v, q) {
      var f = 0.6 * e.FL[q] * P.flushAmt, s = clamp(e.SH[q] * 1.3, 0, 1);
      var r = base.r + (fl.r - base.r) * f, g = base.g + (fl.g - base.g) * f, b = base.b + (fl.b - base.b) * f;
      col.setXYZ(v, r * (1 - 0.45 * s) + deep.r * 0.18 * s, g * (1 - 0.45 * s) + deep.g * 0.18 * s, b * (1 - 0.45 * s) + deep.b * 0.18 * s);
    }
    put(0, 0);
    for (var i = 0; i < NT; i++) for (var j = 1; j < NC; j++) put(1 + i * (NC - 1) + j - 1, i * NC + j);
    col.needsUpdate = true;
  });
}

/* ---- the hair: the ranger's style (a cap from a centre parting, curtain bangs, locks framing the face, tucked
   behind the ears, and the long fall down the back), built from the head the sliders make rather than placed
   at fixed sizes. Every point of it is the scalp's own point at that height and angle, lifted off along the
   radius by the hair's depth; below the widest part of the skull it hangs straight down instead of following
   the head back in (hair falls, it does not cling), and it always clears the ears. ---- */
var HAIR_NT = 260, HAIR_NV = 150, HAIR_END = -0.62;
/* where the hair ends at each angle round the head (th 0 the front, head heights): the fringe over the brow, open
   at the parting; the locks in front of the ears down to the jaw; arched over the ears; the long fall behind */
function hairEdge(th) {
  var a = Math.abs(th);
  var fringe = 0.70 + 0.065 * Math.exp(-Math.pow(th / 0.16, 2)) - 0.07 * sm(0.25, 0.75, a);       // curtain bangs: high at the parting, sweeping down to the temples
  // the sides: the hair comes down past the temple and over the ear in one sweep (as on the ranger in Blender, whose
  // ears are under her hair), its front edge the lock that frames the face, ending below the collarbone
  var side = -0.5 - 0.25 * sm(1.0, 1.5, a);
  var e = lerp(fringe, side, sm(0.86, 1.08, a));
  // the long fall down the back, its end uneven: a few locks longer than the rest
  var u = clamp((a - 1.7) / (Math.PI - 1.7), 0, 1), lk = u * 3 + (th < 0 ? 0 : 0.5), f = Math.abs(lk - Math.round(lk)) * 2;
  var back = -1.42 - 0.1 * Math.pow(u, 1.5) - (0.05 + 0.04 * Math.sin(Math.round(lk) * 2.1)) * (1 - f * f);
  return lerp(e, back, sm(1.5, 2.1, a));
}
/* how deep the hair lies at each place (head heights): thin at the hairline and the locks' ends, full over the
   crown and the back of the head */
function hairDepth(z, th, edge) {
  var a = Math.abs(th), back = sm(1.2, 2.6, a);
  back = lerp(back, 0.5, sm(0.86, 0.97, z));                                                        // (the same depth all round at the crown, so it closes smoothly)
  var d = 0.011 + 0.016 * sm(0.55, 0.85, z) + 0.018 * back * sm(0.35, 0.8, z);
  return d * (0.4 + 0.6 * sm(edge, edge + 0.07, z));
}
/* the ears' outward reach (radius from the head's axis) in bins of (height, angle), so the hair can clear them */
function earClearance() {
  var NZ = 160, NA = 120, R = new Float32Array(NZ * NA);
  if (!EARS) return { at: function () { return 0; } };
  EARS.forEach(function (e) {
    for (var q = 0; q < e.P.length / 3; q++) {
      var x = e.P[q * 3], y = e.P[q * 3 + 1], z = e.P[q * 3 + 2], r = Math.hypot(x, y - 0.04), th = Math.atan2(x, -(y - 0.04));
      var iz = Math.round((z - 0.1) / 0.8 * (NZ - 1)), ia = Math.round((th + Math.PI) / (2 * Math.PI) * (NA - 1));
      if (iz < -3 || iz > NZ + 2) continue;
      headPoint(z, th); var ex = r - Math.hypot(OUT[0], OUT[1] - 0.04);      // the ear's reach past the scalp there
      for (var dz = -3; dz <= 3; dz++) for (var da = -3; da <= 3; da++) {
        var jz = iz + dz, ja = ia + da;
        if (jz >= 0 && jz < NZ && ja >= 0 && ja < NA) R[jz * NA + ja] = Math.max(R[jz * NA + ja], ex);
      }
    }
  });
  /* (kept as the reach past the scalp, not as a radius, then widened and softened: the hair swells smoothly over
     the ear instead of stepping out where the ear begins) */
  for (var pass = 0; pass < 5; pass++) {
    var T = new Float32Array(NZ * NA);
    for (var iz = 0; iz < NZ; iz++) for (var ia = 0; ia < NA; ia++) {
      var sum = 0, n = 0;
      for (var dz = -1; dz <= 1; dz++) for (var da = -1; da <= 1; da++) {
        var jz = iz + dz, ja = ia + da;
        if (jz >= 0 && jz < NZ && ja >= 0 && ja < NA) { sum += R[jz * NA + ja]; n++; }
      }
      T[iz * NA + ia] = sum / n;
    }
    R = T;
  }
  // a much wider swell on top of that (above the ear above all), so the hair rises over it in a long slope, not a ledge
  var W = Float32Array.from(R), Rmax = 0;
  for (var q2 = 0; q2 < R.length; q2++) Rmax = Math.max(Rmax, R[q2]);
  function blur1(A, rad, alongZ) {
    var B = new Float32Array(NZ * NA);
    for (var iz = 0; iz < NZ; iz++) for (var ia = 0; ia < NA; ia++) {
      var sum = 0, n = 0;
      for (var k = -rad; k <= rad; k++) {
        var jz = alongZ ? iz + k : iz, ja = alongZ ? ia : ia + k;
        if (jz >= 0 && jz < NZ && ja >= 0 && ja < NA) { sum += A[jz * NA + ja]; n++; }
      }
      B[iz * NA + ia] = sum / n;
    }
    return B;
  }
  for (pass = 0; pass < 4; pass++) W = blur1(W, 10, true);
  for (pass = 0; pass < 2; pass++) W = blur1(W, 4, false);
  for (q2 = 0; q2 < R.length; q2++) R[q2] = Math.max(R[q2], Math.min(1.7 * W[q2], Rmax));
  return { at: function (z, th) {
    var fz = (z - 0.1) / 0.8 * (NZ - 1), fa = (th + Math.PI) / (2 * Math.PI) * (NA - 1);
    if (fz < 0 || fz > NZ - 1 || fa < 0 || fa > NA - 1) return 0;
    var iz = Math.min(NZ - 2, Math.floor(fz)), ia = Math.min(NA - 2, Math.floor(fa)), tz = fz - iz, ta = fa - ia;
    var e = lerp(lerp(R[iz * NA + ia], R[iz * NA + ia + 1], ta), lerp(R[(iz + 1) * NA + ia], R[(iz + 1) * NA + ia + 1], ta), tz);
    e *= sm(0.1, 0.2, z) * sm(0.9, 0.8, z);        // (the swell dies away well inside the grid, so its edge leaves no step)
    if (e <= 0) return 0;
    // (a radius again: the scalp's there plus the reach; with no reach it is 0.012 in, so the caller's margin cancels)
    headPoint(z, th); var h = Math.hypot(OUT[0], OUT[1] - 0.04);
    return h + 1.25 * e - 0.012 * (1 - sm(0, 0.012, e));
  } };
}
/* The hair's surface, as in ranger.py (the hair material and strand_colours): matte, each strand its own tone. The
   tones are a mix of the darker, middle and lighter colours of the hair's ramp, streaked along the fall of the hair
   at three widths (single strands, small locks, broad bands), with a few single strands that catch the light; and
   the strands are in the surface too (a bump of broad clumps and finer strands). Both are painted in the hair's own
   coordinates (hair_flow: round the head across, height along), so the strands fall straight down the sides and back. */
var HT_W = 2048, HT_H = 512;
var hairCanvas = document.createElement('canvas'), hairBumpCanvas = document.createElement('canvas');
hairCanvas.width = hairBumpCanvas.width = HT_W; hairCanvas.height = hairBumpCanvas.height = HT_H;
var hairTex = new THREE.CanvasTexture(hairCanvas), hairBump = new THREE.CanvasTexture(hairBumpCanvas);
hairTex.colorSpace = THREE.SRGBColorSpace;
[hairTex, hairBump].forEach(function (t) { t.wrapS = THREE.RepeatWrapping; t.wrapT = THREE.ClampToEdgeWrapping; t.anisotropy = 8; });
/* smooth noise in -1..1, periodic across (nx cells round the head), ny cells down */
function strandNoise(u, v, nx, ny, seed) {
  var x = u * nx, y = v * ny, x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
  fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
  function h(i, j) { var n = Math.sin((((i % nx) + nx) % nx) * 127.1 + j * 311.7 + seed * 74.7) * 43758.5453; return 2 * (n - Math.floor(n)) - 1; }
  return lerp(lerp(h(x0, y0), h(x0 + 1, y0), fx), lerp(h(x0, y0 + 1), h(x0 + 1, y0 + 1), fx), fy);
}
var HAIR_FIELD = null;      // the strands' tone (-1 dark .. 1 light) and which catch the light, painted once
function hairField() {
  /* The hair as clumps, not one even sheet of strands: round the head it is cut into locks of uneven width whose edges
     wander, split and merge down the hair; each lock has its own tone (which drifts along it), its strands are offset
     and a little slanted against its neighbours' so they never run straight on across, a dark parting lies between
     two locks, and each lock is rounded in the bump, so the light catches its middle and falls off at its edges. */
  if (HAIR_FIELD) return HAIR_FIELD;
  var kept = PC.get('hairfield');      // (kept from the last visit: the startup cache)
  if (kept) { hairBumpCanvas.getContext('2d').putImageData(kept.bd, 0, 0); hairBump.needsUpdate = true; return (HAIR_FIELD = { T: kept.T, G: kept.G }); }
  var NC = 44, T = new Float32Array(HT_W * HT_H), G = new Uint8Array(HT_W * HT_H), bd = hairBumpCanvas.getContext('2d').createImageData(HT_W, HT_H);
  function hsh(n, k) { var h = Math.sin(n * 91.7 + k * 47.3) * 43758.5453; return 2 * (h - Math.floor(h)) - 1; }
  for (var y = 0; y < HT_H; y++) for (var x = 0; x < HT_W; x++) {
    var u = x / HT_W, v = y / HT_H, q = y * HT_W + x;
    // which lock: the boundaries wander down the hair and the widths vary (some locks twice their neighbours')
    var w = u * NC + 0.85 * strandNoise(u, v, 22, 3, 11) + 0.35 * strandNoise(u, v, 88, 5, 12);
    var n = Math.floor(w), fr = w - n, nn = ((n % NC) + NC) % NC, f = Math.abs(fr - 0.5) * 2;
    // the lock's own strands: shifted and slanted against the next lock's
    var us = u + 0.013 * hsh(nn, 1) + (v - 0.5) * 0.006 * hsh(nn, 2);
    var fine = 0.5 * strandNoise(us, v, 330, 5, 5) + 0.45 * strandNoise(us, v, 150, 4, 1);
    // the lock's tone, changing slowly along it
    var tone = 0.7 * hsh(nn, 3) + 0.35 * strandNoise(nn / NC, v + 0.3 * hsh(nn, 4), NC, 3, 13);
    var broad = 0.3 * strandNoise(u, v, 14, 2, 3);
    // the parting between two locks: only some locks part from their neighbours, and only along stretches of
    // the hair (elsewhere two locks run together and only their tones tell them apart)
    var bn = (((fr < 0.5 ? n : n + 1) % NC) + NC) % NC;
    var pw = clamp(0.5 + 0.9 * hsh(bn, 5) + 0.8 * strandNoise(bn / NC, v, NC, 4, 14), 0, 1);
    var part = pw * Math.pow(sm(0.8, 1.0, f), 1.5);
    var t = tone + fine + broad + 0.15 * (1 - f * f) - 0.85 * part;
    T[q] = clamp(t + 0.1, -1, 1);
    G[q] = strandNoise(us, v, 316, 4, 4) > 0.46 && f < 0.7 ? 1 : 0;
    var hgt = 0.5 + 0.3 * (1 - f * f) * (0.4 + 0.6 * pw) - 0.3 * part + 0.12 * strandNoise(us, v, 300, 5, 8);
    bd.data[q * 4] = bd.data[q * 4 + 1] = bd.data[q * 4 + 2] = 255 * clamp(hgt, 0, 1); bd.data[q * 4 + 3] = 255;
  }
  hairBumpCanvas.getContext('2d').putImageData(bd, 0, 0); hairBump.needsUpdate = true;
  PC.put('hairfield', { T: T, G: G, bd: bd });
  return (HAIR_FIELD = { T: T, G: G });
}
/* the hair's ramp from its colour (ramp() in ranger.py): darker and cooler below, lighter and warmer above */
function hairRamp(hexv) {
  var c = new THREE.Color(hexv), hsl = {}; c.getHSL(hsl, THREE.SRGBColorSpace);
  function tone(dl, dh) { var o = new THREE.Color(); o.setHSL(hsl.h + dh, Math.min(hsl.s, 0.46) * 0.92, clamp(hsl.l + dl, 0.06, 0.9), THREE.SRGBColorSpace); return [o.r, o.g, o.b]; }
  return { dark: tone(-0.086, -0.012), mid: [c.r, c.g, c.b], light: tone(0.069, 0.006) };       // (linear)
}
var hairTexKey = null;
function paintHair() {
  if (hairTexKey === P.hairTone) return; hairTexKey = P.hairTone;
  var F = hairField(), R = hairRamp(P.hairTone), ctx = hairCanvas.getContext('2d'), img = ctx.createImageData(HT_W, HT_H), d = img.data;
  function enc(v) { v = clamp(v, 0, 1); return 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055); }
  for (var q = 0; q < HT_W * HT_H; q++) {
    var t = F.T[q], lo = t > 0 ? R.mid : R.dark, hi = t > 0 ? R.light : R.mid, k = t > 0 ? t : 1 + t;
    for (var c = 0; c < 3; c++) {
      var val = lo[c] + (hi[c] - lo[c]) * k;
      if (F.G[q]) val += (R.light[c] - val) * 0.5;
      d[q * 4 + c] = enc(val);
    }
    d[q * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0); hairTex.needsUpdate = true;
}
// (the tied pieces, the braids and tails, keep the plain material: they carry their own strand colours)
var hairMat = new THREE.MeshStandardMaterial({ color: 0x7e4c34, roughness: 1, metalness: 0, side: THREE.DoubleSide, envMapIntensity: 0.25, vertexColors: true });
var hairShellMat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: hairTex, bumpMap: hairBump, bumpScale: 1.6, roughness: 1, metalness: 0,
  side: THREE.DoubleSide, envMapIntensity: 0.25, vertexColors: true });
/* The tied pieces (tails, knots, plaits, side locks) take the same even shade as the head of hair, in place of the
   shadow map: in its shadow they went near-black where the head covered them and lighter where they hung clear of it,
   with a hard line between. (The head of hair's own material, hairCapMat, sets its shade in its cut-out code.) */
var HAIR_SHADE = 0.8;
[hairMat, hairShellMat].forEach(function (m) {
  m.onBeforeCompile = function (sh) { sh.fragmentShader = sh.fragmentShader.replace('#include <color_fragment>', '#include <color_fragment>\n\tdiffuseColor.rgb *= ' + HAIR_SHADE.toFixed(3) + ';'); };
});
/* The hair's ends, as hair cards end: not the mesh's own edge (one smooth line) but strands cut out of it. The last
   stretch of the hair carries a cut-out map laid across the strands and up from the edge: each clump ends at its own
   length in a point, single strands run on past it, and gaps open up between the clumps toward the tips. (uv1: across
   the same as the strand texture, up 0 at the edge .. 1 where the hair is whole.) */
var TIP_W = 4096, TIP_H = 512, tipCanvas = document.createElement('canvas'); tipCanvas.width = TIP_W; tipCanvas.height = TIP_H;
function drawTips(tipCanvas, WS) {      // (WS: how wide the hairs are drawn, against the top layer's)
  /* How hair really ends: not in shapes but strand by strand. The map is drawn hair by hair (across: round the head;
     up: 0 at the hair's edge .. 1 where it is whole). The upper part is solid, its lower border gently uneven; out of
     it run single hairs, each a little curved, wide at its root and tapering to nothing at its tip, most of them long
     and a good many short, so the hair thins toward the tips; neighbours lean together into wisps, as the ends of
     hair gather, and a few strays cross the others. */
  var ctx = tipCanvas.getContext('2d'), W = TIP_W, H = TIP_H;
  function hsh(n, k) { var h = Math.sin(n * 127.1 + k * 311.7) * 43758.5453; return h - Math.floor(h); }
  /* Two things in one map, so the cut-out strands and the painted hair above them are one head of hair and not two
     textures meeting on a line. Green is the cut-out. Red is each hair's own tone (128 leaves the painted colour as
     it is), and the hairs do not start at the border of the solid part: each is rooted well up inside it, at its own
     height, so going down the hair single strands come up out of the painted surface one by one, the hair between
     them darkens as it thins, slits open between the wisps, and only then do the strands run on alone. */
  ctx.fillStyle = 'rgb(128,0,0)'; ctx.fillRect(0, 0, W, H);
  function solidY(x) { var u = x / W; return H * (0.66 + 0.04 * strandNoise(u, 0, 26, 1, 31) + 0.025 * strandNoise(u, 0, 90, 1, 32) + 0.07 * strandNoise(u, 0, 260, 1, 33)); }   // (canvas y: 0 the whole hair, H the edge)
  var gr = ctx.createLinearGradient(0, 0, 0, 0.72 * H); gr.addColorStop(0, 'rgb(128,255,0)'); gr.addColorStop(0.3, 'rgb(128,255,0)'); gr.addColorStop(1, 'rgb(124,255,0)');
  ctx.fillStyle = gr;
  ctx.beginPath(); ctx.moveTo(0, 0);
  for (var x = 0; x <= W; x += 4) ctx.lineTo(x, solidY(x % W));
  ctx.lineTo(W, 0); ctx.closePath(); ctx.fill();
  // one hair: from (x0, y0) inside the solid part to its tip, leaning by dx at the tip along a curve, w wide at the root
  function hair(x0, yb, y1, dx, w, curl, id) {
    var N = 22, L = [], R = [];
    // (rooted above the border by its own amount; its tone its own, the short ones a little darker, as underneath)
    var y0 = lerp(yb, 0.1 * H, Math.pow(hsh(id, 21), 1.6)), tb = (yb - y0) / (y1 - y0);
    ctx.fillStyle = 'rgb(' + Math.round(clamp(124 + 34 * (hsh(id, 22) - 0.5) + 10 * (hsh(id, 23) - 0.5), 40, 230)) + ',255,0)';
    for (var i = 0; i <= N; i++) {
      var t = i / N, y = y0 + (y1 - y0) * t, tt = clamp((t - tb) / (1 - tb), 0, 1);
      var x = x0 + dx * tt * tt + curl * Math.sin(tt * Math.PI), hw = (0.5 * w * Math.pow(1 - tt, 0.7) + 0.15) * (0.25 + 0.75 * sm(0, 0.12, t));
      L.push([x - hw, y]); R.push([x + hw, y]);
    }
    for (var o = -W; o <= W; o += W) {                      // (drawn three times over, so it wraps round the head)
      if (x0 + o < -120 || x0 + o > W + 120) continue;
      ctx.beginPath(); ctx.moveTo(L[0][0] + o, L[0][1]);
      for (i = 1; i <= N; i++) ctx.lineTo(L[i][0] + o, L[i][1]);
      for (i = N; i >= 0; i--) ctx.lineTo(R[i][0] + o, R[i][1]);
      ctx.closePath(); ctx.fill();
    }
  }
  var n = 0, xs = 0, slits = [];
  while (xs < W) {
    n++;
    // a wisp: a handful of hairs leaning toward one tip; its length its own
    var wispW = 26 + 46 * hsh(n, 1), cx = xs + wispW / 2, wispLen = 0.55 + 0.43 * hsh(n, 2), lean = (hsh(n, 3) - 0.5) * 26, count = Math.max(3, Math.round(wispW / 7.5));
    for (var k = 0; k < count; k++) {
      var x0 = xs + wispW * (k + hsh(n * 53 + k, 4)) / count, y0 = solidY(((x0 % W) + W) % W) - 6;
      var r = hsh(n * 53 + k, 5), len = wispLen * (r < 0.3 ? 0.25 + 1.6 * r : 0.75 + 0.25 * hsh(n * 53 + k, 6));      // a third of them short
      var y1 = y0 + 6 + (H - y0 - 8) * clamp(len, 0.08, 1);
      var dx = (cx - x0) * 0.75 * len + lean * len + (hsh(n * 53 + k, 7) - 0.5) * 6;
      hair(x0, y0, y1, dx, WS * (2.6 + 2.4 * hsh(n * 53 + k, 8)), (hsh(n * 53 + k, 9) - 0.5) * 5, n * 53 + k);
    }
    // a stray or two that goes its own way, finer and longer
    if (hsh(n, 10) > 0.75) { var sx = xs + wispW * hsh(n, 11); hair(sx, solidY(((sx % W) + W) % W) - 6, H - 3 - 20 * hsh(n, 12), (hsh(n, 13) - 0.5) * 60, 2.0, (hsh(n, 14) - 0.5) * 14, n * 53 + 51); }
    xs += wispW * (0.82 + 0.3 * hsh(n, 15));
    slits.push(xs);
  }
  // slits between the wisps, running up into the solid part: narrow, pointed, each its own height
  ctx.fillStyle = 'rgb(100,0,0)';
  slits.forEach(function (sx, m) {
    if (hsh(m, 31) < 0.25) return;
    var yb = solidY(((sx % W) + W) % W) + 3, up = H * (0.04 + 0.2 * Math.pow(hsh(m, 32), 2)), hw = 1.2 + 2.2 * hsh(m, 33), ln = (hsh(m, 34) - 0.5) * 14;
    for (var o = -W; o <= W; o += W) { ctx.beginPath(); ctx.moveTo(sx - hw + o, yb); ctx.lineTo(sx + ln + o, yb - up); ctx.lineTo(sx + hw + o, yb); ctx.closePath(); ctx.fill(); }
  });
}
/* The top layer's strands are fine (green). The layers under it are the body of the hair, and are drawn from the same
   hairs made wider (blue), so they fill in behind without the top layer's strands having to be thick. */
(function () {
  var ctx = tipCanvas.getContext('2d'), kept = PC.get('tips');      // (kept from the last visit: the startup cache)
  if (kept) { ctx.putImageData(kept, 0, 0); return; }
  drawTips(tipCanvas, 1);
  var tc = document.createElement('canvas'); tc.width = TIP_W; tc.height = TIP_H; drawTips(tc, 1.9);
  var a = ctx.getImageData(0, 0, TIP_W, TIP_H), b = tc.getContext('2d').getImageData(0, 0, TIP_W, TIP_H);
  for (var q = 0; q < TIP_W * TIP_H; q++) a.data[q * 4 + 2] = b.data[q * 4 + 1];
  ctx.putImageData(a, 0, 0); PC.put('tips', a);
})();
var tipTex = new THREE.CanvasTexture(tipCanvas); tipTex.wrapS = THREE.RepeatWrapping; tipTex.wrapT = THREE.ClampToEdgeWrapping; tipTex.minFilter = THREE.LinearMipmapLinearFilter; tipTex.generateMipmaps = true; tipTex.anisotropy = 4;   // (seen small, the strands average into wisps: the cut-out is then the wisps' outline, not a comb of sub-pixel hairs)    // (linear between strands: each strand tapers to its tip)
// (the head of hair itself wears the cut-out; the tied pieces keep hairShellMat, as they have no such edge)
var hairCapMat = hairShellMat.clone(); hairCapMat.alphaMap = tipTex; hairCapMat.alphaTest = 0.5;   // (a hard cut: with alpha to coverage, strands seen small went half see-through and the skin showed pale through them)
var HAIRLINE = { value: 0 };     // (1 for hair that ends on a hairline: see tipLen)
hairCapMat.onBeforeCompile = function (sh) {
  sh.uniforms.hairline = HAIRLINE;
  sh.fragmentShader = 'uniform float hairline;\n' + sh.fragmentShader.replace('#include <alphamap_fragment>',
    '#ifdef USE_COLOR_ALPHA\n' +
    /* Hair is not one sheet with a fringe cut into it: it is layers. Game hair is built the same way (a dense base
       layer, then thinner layers over it, each ending in its own strands), and that layering is what joins the
       single strands to the mass: through a gap between two strands of the top layer you see the hair of the layer
       under it, in shade, not the skin. So the cut-out is read three times: the top layer; a second layer shifted
       round the head and ending a little higher, darker (it lies in the top layer's shade); a third, higher and
       darker again. Skin shows only where all three have run out, which is only toward the very tips. */
    '\tfloat tipPx = max( fwidth( vAlphaMapUv.x ) * 4096.0, fwidth( vColor.a ) * 512.0 );\n' +
    '\tfloat tipFar = smoothstep( 1.5, 6.0, tipPx );\n' +
    '\tfloat tipGain = 0.5 / mix( 0.5, 0.2, tipFar );\n' +
    '\tfloat tipIn = ( 1.0 - smoothstep( 0.68, 1.0, vColor.a ) ) * ( 1.0 - 0.8 * tipFar );\n' +
    '\tvec4 tipS = texture2D( alphaMap, vec2( vAlphaMapUv.x, vColor.a ) );\n' +
    /* (a hairline: the hairs grow back from it, so its edge is not the points of hairs hanging down over the skin but
       a soft, uneven line where they come out of it; the same map read softened gives that line) */
    '\tvec4 tipS2 = texture2D( alphaMap, vec2( vAlphaMapUv.x + 0.3713, max( vColor.a - 0.035, 0.0 ) ) );\n' +
    '\tvec4 tipS3 = texture2D( alphaMap, vec2( vAlphaMapUv.x + 0.7129, max( vColor.a - 0.08, 0.0 ) ) );\n' +
    '\tdiffuseColor.rgb *= ' + HAIR_SHADE.toFixed(3) + ';\n' +
    '\tfloat tipA = tipS.g * tipGain, tipA2 = tipS2.b * tipGain, tipA3 = tipS3.b * tipGain;\n' +
    '\tif ( hairline > 0.5 ) { tipA = texture2D( alphaMap, vec2( vAlphaMapUv.x, vColor.a ), 4.0 ).b * 1.15; tipA2 = 0.0; tipA3 = 0.0; }\n' +
    '\tif ( tipA >= 0.5 ) {\n' +
    '\t\tdiffuseColor.a = tipA; diffuseColor.rgb *= mix( 1.0, tipS.r * 1.992, tipIn );\n' +
    '\t} else if ( tipA2 >= 0.5 ) {\n' +
    '\t\tdiffuseColor.a = tipA2; diffuseColor.rgb *= 0.97;\n' +
    '\t} else {\n' +
    '\t\tdiffuseColor.a = tipA3; diffuseColor.rgb *= 0.94;\n' +
    '\t}\n' +
    '#endif');
};
var hairDepthMat = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, alphaMap: tipTex, alphaTest: 0.5, side: THREE.DoubleSide, vertexColors: true });
hairDepthMat.onBeforeCompile = function (sh) {
  sh.vertexShader = 'varying float vTip;\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n#ifdef USE_COLOR_ALPHA\n\tvTip = color.a;\n#else\n\tvTip = 1.0;\n#endif');
  sh.fragmentShader = 'varying float vTip;\n' + sh.fragmentShader.replace('#include <alphamap_fragment>',
    /* the shadow is cast by all three layers together, and a little generously: the whole head of hair lies in its own
       soft shade, and wherever the cast shadow was thinner than the hair drawn, that hair stood out lighter */
    'diffuseColor.a = 1.7 * max( texture2D( alphaMap, vec2( vAlphaMapUv.x, vTip ) ).g, max( texture2D( alphaMap, vec2( vAlphaMapUv.x + 0.3713, max( vTip - 0.035, 0.0 ) ) ).b, texture2D( alphaMap, vec2( vAlphaMapUv.x + 0.7129, max( vTip - 0.08, 0.0 ) ) ).b ) );');
};
var hairMesh = new THREE.Mesh(new THREE.BufferGeometry(), hairCapMat);
hairMesh.customDepthMaterial = hairDepthMat; hairMesh.castShadow = true; scene.add(hairMesh);
/* The head of hair takes no shadow from the shadow map. It used to lie in its own shadow, unevenly: most of it half
   shaded (which is the brown it has always had), the strands at the ends either unshaded (a light band) or fully
   shaded (near-black strands among the others). Its shade is now one even factor in the material instead. */
hairMesh.receiveShadow = false;
/* hairstyles: each one says where the hair ends round the head (edge), how deep it lies (depth), and how fast hanging
   hair may come back in per head height it falls (drift); extras(hairMat) may return further meshes (a bun, a tail) */
var HAIR_STYLES = {
  ranger: { name: 'Ranger (curtain bangs, long)', edge: hairEdge, depth: hairDepth,
    drift: function (th) { return lerp(0.22, 0.08, sm(1.4, 2.3, Math.abs(th))); } }
};
/* ---- the fabric solver (the game's: src/world/fabric-core.js, copied here as it is; keep the two the same) ----
   A sheet of points held together by its threads: warp threads that keep their length, weft threads with slack (hair
   strands slide past each other), diagonals, ties two points along that make it roll over an edge in a curve, and
   friction where it lies on the body. The cape in the game runs on it every frame; here it runs once, to rest, to
   drape a hairstyle on the body that will wear it (see makeDrape). */
var FABRIC_DEFAULTS = {
  gravity: [0, -450, 0],     // units / s^2
  damping: 0.02,             // share of each point's speed lost per 1/60 s
  iterations: 2,             // walks over the constraints per step
  stretch: 0,                // compliance of the threads (0: they keep their length)
  shear: 2e-5,               // compliance of the diagonals
  bend: 2e-4,                // compliance of the ties two points along
  friction: 0.5,             // how well the body holds what lies on it: the slide it stops, as a share of its push
  lead: 0.9,                 // held chains: the share of a point's correction the point above takes the other way
};

class Fabric {
  // n: the number of points; pos: Float64Array of 3n (taken over, not copied)
  constructor(pos, settings = {}) {
    this.n = pos.length / 3;
    this.pos = pos;
    this.prev = Float64Array.from(pos);
    this.w = new Float64Array(this.n).fill(1);       // inverse mass: 0 pins a point
    this.settings = { ...FABRIC_DEFAULTS, ...settings };
    this.ci = []; this.cj = []; this.rest = []; this.comp = []; this.slack = []; this.lambda = null;
    this.chains = [];        // lists of point indices whose segments keep their length exactly (see `hold`)
    this.touch = new Uint8Array(this.n);
  }
  pin(i) { this.w[i] = 0; }
  // tie points i and j at the distance they are at now (or `rest`); compliance 0 is rigid; slack: the share of
  // the rest length the distance may change freely
  tie(i, j, compliance = 0, slack = 0, rest = null) {
    if (this.w[i] === 0 && this.w[j] === 0) return;
    const p = this.pos;
    this.ci.push(i); this.cj.push(j); this.comp.push(compliance); this.slack.push(slack);
    this.rest.push(rest ?? Math.hypot(p[3 * i] - p[3 * j], p[3 * i + 1] - p[3 * j + 1], p[3 * i + 2] - p[3 * j + 2]));
    this.lambda = null;
  }
  // A sheet from a grid of point indices, at(c, r) for column c (a thread from the top down) and row r, giving -1
  // where there is no point. Ties the warp (down each column), the weft (across), the diagonals and the bend
  // ties, with the settings' compliances; o: { weftSlack, wrap (the last column meets the first), weft, shear,
  // bend, warpBend, hold (keep each column's segments at their exact length after every step: bones, hair) }
  sheet(cols, rows, at, o = {}) {
    const s = this.settings, ok = (c, r) => (r >= 0 && r < rows && (o.wrap || (c >= 0 && c < cols)) ? at(((c % cols) + cols) % cols, r) : -1);
    const link = (a, b, k, slack) => { if (a >= 0 && b >= 0 && k != null) this.tie(a, b, k, slack); };
    const weft = o.weft === undefined ? s.stretch : o.weft, shear = o.shear === undefined ? s.shear : o.shear;
    const bend = o.bend === undefined ? s.bend : o.bend, warpBend = o.warpBend === undefined ? bend : o.warpBend;
    for (let c = 0; c < cols; c++) {
      const chain = [];
      for (let r = 0; r < rows; r++) {
        const p = ok(c, r);
        if (p < 0) continue;
        chain.push(p);
        link(p, ok(c, r + 1), s.stretch, 0);
        link(p, ok(c + 1, r), weft, o.weftSlack || 0);
        link(p, ok(c + 1, r + 1), shear, o.weftSlack || 0);
        link(ok(c + 1, r), ok(c, r + 1), shear, o.weftSlack || 0);
        link(p, ok(c, r + 2), warpBend, 0);
        link(p, ok(c + 2, r), bend, o.weftSlack || 0);
      }
      if (o.hold && chain.length > 1) {
        const x = this.pos;
        chain.len = chain.slice(1).map((i, k) => Math.hypot(x[3 * i] - x[3 * chain[k]], x[3 * i + 1] - x[3 * chain[k] + 1], x[3 * i + 2] - x[3 * chain[k] + 2]));
        this.chains.push(chain);
      }
    }
  }
  // One step of h seconds. body(p, i): pushes the point p ([x, y, z], changed in place) out of whatever it must
  // stay out of and returns true if it moved it; o.neutral: a push by the body is not kept as speed (the cloth
  // comes to rest on the body instead of bouncing off it)
  step(h, body = null, o = {}) {
    const s = this.settings, n = this.n, x = this.pos, pv = this.prev, w = this.w, g = s.gravity;
    const keep = Math.pow(1 - s.damping, h * 60), m = this.ci.length;
    for (let i = 0; i < n; i++) {
      if (w[i] === 0) continue;
      const a = 3 * i;
      for (let c = 0; c < 3; c++) {
        const v = (x[a + c] - pv[a + c]) * keep;
        pv[a + c] = x[a + c];
        x[a + c] += v + g[c] * h * h;
      }
    }
    if (!this.lambda || this.lambda.length !== m) this.lambda = new Float64Array(m);
    const lam = this.lambda.fill(0), ci = this.ci, cj = this.cj, rest = this.rest, comp = this.comp, slack = this.slack;
    // (the walk runs forward one time and backward the next: always the same way, the points solved last get the
    // last word, and the whole sheet creeps that way. Every step walks in the same order, though: two steps that
    // walk differently come to two different answers, and the sheet flickers between them)
    for (let it = 0; it < s.iterations; it++) {
      const back = it & 1;
      for (let kk = 0; kk < m; kk++) {
        const k = back ? m - 1 - kk : kk;
        const i = ci[k], j = cj[k], a = 3 * i, b = 3 * j, wi = w[i], wj = w[j];
        const dx = x[b] - x[a], dy = x[b + 1] - x[a + 1], dz = x[b + 2] - x[a + 2], len = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (len < 1e-9) continue;
        let target = rest[k];
        if (slack[k]) { target = Math.min(rest[k] * (1 + slack[k]), Math.max(rest[k] * (1 - slack[k]), len)); if (target === len) continue; }
        const alpha = comp[k] / (h * h), C = len - target;
        const dl = (-C - alpha * lam[k]) / (wi + wj + alpha);
        lam[k] += dl;
        const q = dl / len;
        x[a] -= wi * q * dx; x[a + 1] -= wi * q * dy; x[a + 2] -= wi * q * dz;
        x[b] += wj * q * dx; x[b + 1] += wj * q * dy; x[b + 2] += wj * q * dz;
      }
    }
    this.hold();
    if (body) {
      const p = [0, 0, 0], mu = s.friction, touch = this.touch;
      for (let i = 0; i < n; i++) {
        if (w[i] === 0) continue;
        const a = 3 * i;
        p[0] = x[a]; p[1] = x[a + 1]; p[2] = x[a + 2];
        touch[i] = body(p, i) ? 1 : 0;
        if (!touch[i]) continue;
        // the push, and along the body the slide this step: part of the slide is lost
        const nx = p[0] - x[a], ny = p[1] - x[a + 1], nz = p[2] - x[a + 2], nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (o.neutral) { pv[a] += nx; pv[a + 1] += ny; pv[a + 2] += nz; }
        if (mu && nl > 1e-12) {
          const ux = nx / nl, uy = ny / nl, uz = nz / nl;
          let sx = p[0] - pv[a], sy = p[1] - pv[a + 1], sz = p[2] - pv[a + 2];
          const sn = sx * ux + sy * uy + sz * uz;
          sx -= sn * ux; sy -= sn * uy; sz -= sn * uz;
          // (Coulomb: a slide smaller than the push times the friction is stopped outright, so cloth lies still on
          // a slope; a larger one loses that much)
          const hold = mu * nl;
          const sl = Math.sqrt(sx * sx + sy * sy + sz * sz), k = sl <= hold ? 1 : hold / sl;
          p[0] -= k * sx; p[1] -= k * sy; p[2] -= k * sz;
        }
        x[a] = p[0]; x[a + 1] = p[1]; x[a + 2] = p[2];
      }
      if (this.chains.length) this.hold(body, o.neutral);
    }
  }
  // put every held chain's points back at their segment lengths, from the top down (follow the leader), so a
  // bone or a strand is exactly its length whatever the constraints left; where the body is given, out of it again;
  // still: the moves are not kept as speed (after the caller has moved points itself)
  hold(body = null, neutral = false, still = false) {
    const x = this.pos, pv = this.prev, w = this.w, p = [0, 0, 0], lead = this.settings.lead;
    for (const ch of this.chains) {
      for (let k = 1; k < ch.length; k++) {
        const i = ch[k], a = 3 * i, b = 3 * ch[k - 1];
        if (w[i] === 0) continue;
        const dx = x[a] - x[b], dy = x[a + 1] - x[b + 1], dz = x[a + 2] - x[b + 2], len = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1, q = ch.len[k - 1] / len;
        p[0] = x[b] + dx * q; p[1] = x[b + 1] + dy * q; p[2] = x[b + 2] + dz * q;
        // (the move becomes this point's speed, as any constraint's does, and the point above takes most of it
        // the other way: follow the leader alone moves only the lower point, as if the upper one had no end of
        // mass, and that feeds the chain energy. Mueller et al. 2012, "Fast simulation of inextensible hair and fur")
        if (still) { pv[a] += p[0] - x[a]; pv[a + 1] += p[1] - x[a + 1]; pv[a + 2] += p[2] - x[a + 2]; }
        else if (w[ch[k - 1]] !== 0) { pv[b] += lead * (p[0] - x[a]); pv[b + 1] += lead * (p[1] - x[a + 1]); pv[b + 2] += lead * (p[2] - x[a + 2]); }
        if (body) { const bx = p[0], by = p[1], bz = p[2]; if (body(p, i) && neutral) { pv[a] += p[0] - bx; pv[a + 1] += p[1] - by; pv[a + 2] += p[2] - bz; } }
        x[a] = p[0]; x[a + 1] = p[1]; x[a + 2] = p[2];
      }
    }
  }
  // Drape: run to rest. Steps until the fastest point moves less than `tol` a step (or `max` steps), with the
  // speed damped hard so it settles instead of swinging. Returns the steps taken.
  settle(body, o = {}) {
    const h = o.h || 1 / 120, max = o.max || 600, tol = o.tol || 1e-4, s = this.settings, was = s.damping;
    s.damping = o.damping ?? 0.35;
    let k = 0;
    for (; k < max; k++) {
      this.step(h, body, { neutral: true });
      if (k % 10 === 9) {
        let far = 0;
        const x = this.pos, pv = this.prev;
        for (let a = 0; a < x.length; a++) far = Math.max(far, Math.abs(x[a] - pv[a]));
        if (far < tol) break;
      }
    }
    s.damping = was;
    this.prev.set(this.pos);
    return k;
  }
  // move a point without giving it speed
  shift(i, dx, dy, dz) {
    const a = 3 * i;
    this.pos[a] += dx; this.pos[a + 1] += dy; this.pos[a + 2] += dz;
    this.prev[a] += dx; this.prev[a + 1] += dy; this.prev[a + 2] += dz;
  }
}

/* The one mannequin (tools/mannequin: written by apply_creator_table.py; the one skin, MakeHuman's whole body wrapped
   onto this head above the occiput and onto the Blender body below the neck base, face-sculpt-study/wrap/whole-body),
   as the hair meets it: how far its
   surface reaches from the body's axis (x 0, y 0.04) at each height and angle, in thousandths of a head height. Rows
   from z 0.075 (just over the chin) down every 0.025 to -2.4; 96 angles from the back (th -pi) round. */
var MANNEQUIN = { z0: 0.075, dz: 0.025, na: 96, r: [207,211,215,220,225,231,236,241,245,246,246,244,238,231,223,214,207,201,196,192,188,185,181,178,175,173,170,168,166,164,164,164,163,161,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,159,161,163,165,165,166,167,170,172,175,178,181,184,188,192,195,200,205,211,219,227,235,242,245,246,246,244,240,234,229,223,218,214,210,207,204,207,211,217,222,228,234,239,244,246,246,244,239,232,224,216,209,202,198,193,190,185,182,178,175,172,169,166,163,161,159,158,157,157,158,157,156,158,160,160,160,160,160,160,160,160,160,160,160,160,160,160,160,160,159,159,159,159,157,155,157,158,157,157,158,160,163,166,170,173,175,179,182,186,189,193,197,202,207,213,221,230,237,243,246,246,246,243,238,232,227,221,216,211,207,204,202,205,209,215,220,226,232,238,243,245,245,245,241,235,227,218,210,205,199,195,191,187,183,180,176,173,170,167,163,160,157,154,151,149,147,147,148,152,153,153,153,154,154,154,154,154,154,154,154,154,154,154,154,154,154,154,154,154,152,149,148,147,149,153,156,160,164,168,172,174,178,180,184,187,191,195,199,203,209,217,224,232,240,245,247,246,245,241,236,230,225,219,213,209,205,201,200,204,208,213,219,225,231,237,242,245,246,245,242,237,229,221,213,207,202,197,193,189,185,181,178,175,172,169,165,161,158,154,151,149,146,144,144,145,146,149,152,155,157,159,160,166,171,181,182,173,166,160,159,158,156,153,151,149,146,146,147,150,153,156,159,163,167,171,175,178,180,183,186,190,193,197,202,207,213,219,228,235,242,246,247,247,245,240,235,229,223,217,212,207,203,200,200,203,207,213,218,224,230,236,242,246,247,247,244,239,233,224,217,211,205,200,195,191,188,184,181,178,174,171,168,165,161,159,157,154,153,151,151,151,152,153,156,158,161,163,165,167,171,179,180,173,168,166,163,162,160,158,156,154,154,154,156,157,160,163,166,169,173,175,179,182,184,187,190,193,196,200,205,210,216,224,232,240,245,248,249,248,245,240,234,228,222,217,211,207,202,199,200,203,208,213,219,224,230,236,242,246,248,248,246,242,236,228,222,215,209,204,199,195,191,187,184,181,178,175,172,170,167,165,164,163,161,160,159,158,159,160,162,163,166,168,170,172,173,175,175,174,173,171,170,168,166,165,163,163,163,163,166,168,169,171,174,177,179,182,184,187,189,192,194,197,201,205,209,214,221,228,236,243,248,250,250,249,245,240,234,228,222,217,212,207,203,200,200,204,209,214,220,225,230,236,242,246,249,250,249,245,241,233,226,219,214,209,205,200,197,192,189,186,183,181,179,176,174,173,172,172,170,170,169,169,167,168,169,170,172,175,176,178,179,180,180,180,179,178,177,175,174,172,172,172,173,174,177,179,180,181,184,186,187,189,191,193,196,198,200,204,206,210,214,220,227,233,241,248,252,253,253,250,245,240,234,228,223,218,213,208,204,200,201,205,210,216,221,226,230,236,242,247,251,252,252,249,245,238,231,225,221,216,210,207,201,198,194,191,189,187,185,183,183,182,182,181,181,181,181,178,178,179,179,178,180,182,184,186,187,187,187,188,187,186,185,184,182,181,183,184,185,186,190,192,193,193,194,195,197,199,200,202,204,206,208,210,214,216,220,226,233,239,246,252,256,256,255,251,246,240,234,229,225,220,215,210,205,202,203,206,211,217,223,227,232,237,243,249,252,254,254,254,250,244,239,233,228,223,219,213,209,204,201,198,197,195,193,192,192,191,192,193,194,194,192,192,192,192,192,190,191,191,193,194,196,196,195,196,196,195,194,194,194,194,197,199,200,202,203,204,206,206,206,206,207,208,209,210,212,215,217,220,221,225,227,233,239,245,253,257,260,260,257,253,247,241,235,230,226,222,217,211,206,203,205,208,213,218,224,229,233,238,244,250,254,257,258,258,256,250,246,241,238,233,227,222,217,212,210,207,204,202,201,200,201,202,204,206,208,207,207,207,207,207,204,204,203,202,203,204,205,206,205,206,206,206,206,207,208,209,211,212,214,218,219,220,219,219,218,220,220,220,220,220,222,225,226,228,233,234,238,242,246,252,259,264,264,264,260,255,248,242,236,232,228,224,219,213,208,205,208,210,215,220,226,231,235,240,245,251,257,261,263,264,262,259,254,252,248,243,237,232,226,223,219,216,214,213,212,212,213,215,218,220,221,223,224,224,222,222,221,220,216,215,216,216,216,215,216,216,218,217,218,220,224,227,228,230,232,233,237,237,236,236,234,233,232,232,232,233,234,236,238,241,243,246,247,251,256,259,265,269,269,268,263,256,250,243,238,233,230,226,220,214,211,208,212,213,216,221,227,233,237,241,246,254,260,265,268,270,270,267,265,261,258,256,247,242,237,233,230,229,227,225,225,226,228,230,233,234,237,240,240,240,240,240,240,235,234,232,228,229,227,228,228,228,231,231,235,237,240,242,245,250,251,252,252,252,254,253,252,251,250,249,248,248,247,250,252,254,258,258,260,260,265,269,272,275,275,272,266,259,252,246,240,236,232,227,222,216,213,212,215,216,220,223,228,234,238,243,249,256,263,268,274,278,277,277,274,274,272,266,260,255,251,248,246,244,242,241,241,242,244,247,250,252,255,256,258,260,260,257,257,256,253,247,245,244,241,242,242,242,243,247,249,256,259,263,266,267,268,272,272,272,271,274,273,272,271,269,268,267,265,267,268,270,273,275,275,274,276,277,281,283,282,277,270,262,255,248,243,238,233,229,223,220,216,215,220,221,223,226,230,235,240,245,251,258,266,272,279,284,287,286,285,287,285,280,276,272,270,269,267,265,263,262,263,265,266,268,272,273,278,277,280,280,279,279,279,274,271,268,264,258,257,258,258,258,259,265,269,273,277,281,284,290,290,290,295,295,295,294,298,298,296,294,292,290,289,290,289,289,291,292,292,289,287,289,289,290,287,281,274,266,258,251,245,239,235,231,226,223,220,220,223,224,227,230,233,237,242,247,254,260,269,277,283,291,296,297,298,301,302,300,297,297,300,300,298,296,294,294,295,293,295,297,297,300,303,304,306,303,304,304,299,297,294,289,282,278,275,276,276,277,278,282,291,295,300,305,309,310,316,316,317,323,323,324,330,329,330,330,326,327,325,323,320,318,315,314,311,307,301,300,300,298,294,286,277,269,261,254,247,242,237,233,230,227,225,223,233,234,236,239,241,246,251,256,263,271,279,287,295,302,308,313,317,321,329,338,344,340,347,350,349,348,347,343,339,337,334,334,333,334,336,337,336,333,332,327,325,322,318,310,305,297,293,292,293,294,300,305,311,320,325,331,335,338,339,346,348,355,363,364,370,370,373,374,374,372,373,375,374,369,359,350,337,330,322,317,312,306,302,296,288,280,272,263,256,251,246,241,238,236,234,233,240,242,243,246,249,253,259,264,271,279,289,297,305,314,321,328,338,347,359,372,388,406,426,440,451,458,459,455,442,417,400,388,384,377,375,374,373,369,362,359,351,347,342,333,328,319,315,314,314,316,319,327,333,343,349,355,360,368,372,380,388,391,404,411,417,423,428,438,459,459,458,452,441,424,407,389,373,358,346,336,328,322,314,306,299,289,280,272,264,258,253,249,246,243,241,241,247,248,249,252,256,259,265,273,280,287,297,305,314,323,332,342,353,367,382,404,424,451,475,497,512,513,517,514,509,497,486,470,461,448,436,423,412,404,395,387,379,370,364,355,347,342,335,333,334,335,342,346,355,361,372,378,388,398,408,418,428,437,448,459,471,486,497,507,516,519,517,510,495,476,450,424,402,382,366,351,341,333,324,315,306,297,287,279,272,265,260,256,252,249,247,246,252,254,256,258,262,267,272,279,286,295,305,315,323,333,343,354,367,385,405,430,459,496,525,550,565,572,573,569,557,542,523,509,488,472,455,441,427,418,410,403,394,387,379,370,364,357,352,350,350,353,356,364,371,378,385,395,403,411,420,430,441,457,471,489,507,526,545,556,570,575,574,569,551,528,494,460,430,403,384,366,354,344,334,324,314,303,295,287,280,272,267,262,258,255,253,252,258,260,262,264,269,273,279,286,293,302,313,322,332,342,354,366,382,404,430,461,498,544,585,607,623,626,627,621,606,587,566,540,515,493,473,453,439,426,416,407,399,391,384,377,372,367,363,360,361,363,366,372,378,384,392,400,408,417,427,439,453,472,491,516,541,564,589,604,622,628,626,625,607,583,542,498,459,429,402,381,367,355,342,333,321,312,303,293,285,280,273,268,264,261,259,258,265,266,268,270,275,279,286,292,299,309,318,330,341,351,366,381,399,425,459,499,545,596,641,662,671,678,677,671,659,632,603,572,541,514,489,466,448,434,421,412,403,394,387,380,375,371,368,366,366,368,371,375,381,387,395,403,413,423,433,447,465,488,512,539,570,601,630,656,671,677,675,672,662,642,599,546,498,455,425,399,381,365,353,340,329,319,309,300,292,286,279,275,271,267,266,265,271,272,274,277,280,285,292,299,306,316,325,337,350,362,376,397,421,452,488,543,597,659,695,710,715,719,721,717,703,674,633,598,564,532,500,477,456,439,427,416,406,398,390,384,378,374,371,370,370,371,375,379,384,390,398,407,415,427,439,455,478,500,530,561,600,636,674,701,717,718,717,714,711,697,656,601,542,492,451,419,395,378,362,348,338,326,315,306,299,291,285,281,277,274,272,271,276,277,279,282,286,291,297,304,312,321,333,344,357,371,390,414,442,478,528,586,648,705,736,747,751,755,755,752,738,708,666,625,582,546,513,486,464,446,432,419,409,400,393,387,381,377,374,373,373,374,378,381,387,393,401,409,419,431,445,464,486,514,546,583,623,663,706,736,750,752,752,751,747,739,707,650,585,528,479,441,411,390,371,358,344,333,322,313,304,296,291,286,282,279,277,276,280,282,284,287,291,296,303,309,318,327,338,351,364,380,401,428,463,506,561,620,683,737,766,775,779,781,783,778,762,729,686,640,595,553,520,491,470,451,435,422,412,403,395,389,384,380,377,375,376,377,380,384,389,396,403,412,422,435,451,469,492,521,554,595,638,685,727,761,779,782,782,779,776,768,742,689,627,563,505,462,427,402,382,364,351,338,327,318,310,302,296,291,287,284,281,280,284,286,288,291,295,300,306,313,322,331,344,356,371,389,412,441,476,526,580,643,708,761,788,797,802,804,804,801,779,743,698,649,601,557,523,495,472,455,440,426,416,406,399,392,387,383,380,379,379,380,383,387,392,398,407,417,427,440,455,472,495,523,559,600,647,696,741,777,800,803,803,802,798,791,765,712,647,584,525,478,440,411,388,371,356,344,332,322,314,307,300,295,290,287,286,284,288,289,291,295,299,303,310,317,327,337,347,361,376,395,418,447,486,535,590,656,722,776,805,816,821,823,821,816,793,752,704,652,603,558,523,496,475,457,443,431,420,411,402,396,391,387,384,382,382,384,387,391,396,403,411,420,431,443,457,475,496,524,559,602,650,701,748,789,814,820,820,820,817,809,782,730,661,593,536,487,449,418,394,376,361,348,336,327,317,310,303,298,295,291,289,288,291,292,295,297,302,307,313,321,328,339,350,364,379,398,421,451,489,535,592,660,733,787,818,830,835,837,836,828,798,755,705,653,602,558,523,496,477,460,447,435,425,415,407,400,395,391,388,386,387,388,391,395,401,407,415,425,435,447,460,476,497,523,557,601,650,701,751,794,823,833,835,834,832,823,794,740,667,595,539,490,451,422,398,379,364,351,339,329,320,313,306,301,298,294,292,291,294,295,297,300,304,309,316,322,331,341,353,367,382,400,423,451,488,535,590,661,736,792,826,839,845,846,844,832,800,755,703,649,598,555,522,497,479,464,451,439,429,420,412,406,400,396,393,391,391,393,396,400,406,413,420,429,440,451,464,478,497,521,554,596,647,699,750,795,828,842,846,845,842,830,799,746,667,592,537,489,451,423,400,382,366,353,342,332,323,315,309,304,300,297,295,294,296,297,299,302,307,311,318,325,333,343,355,368,383,401,422,450,483,528,580,655,737,795,830,844,851,851,848,833,800,752,697,641,589,550,520,499,482,467,455,445,435,427,418,412,406,401,398,396,397,398,401,406,411,418,427,435,446,456,468,482,498,520,548,587,639,692,747,794,829,847,852,853,848,835,802,749,665,582,529,484,449,423,401,383,368,355,343,334,325,317,311,306,302,299,297,296,297,299,301,304,308,313,319,326,335,345,356,369,384,401,421,444,474,514,564,642,734,796,832,847,854,854,851,832,797,744,686,626,575,542,518,500,486,473,462,452,442,434,425,418,412,407,404,403,403,404,408,412,417,425,433,443,452,461,474,486,500,518,542,576,626,683,739,790,828,848,855,855,851,836,805,751,658,567,514,474,445,421,401,384,369,356,344,335,327,320,313,308,304,301,299,297,298,300,302,305,309,315,321,328,336,346,357,370,384,400,418,440,462,492,540,622,735,795,832,849,854,855,851,830,791,734,666,601,555,532,516,502,491,480,470,460,452,443,434,425,419,414,411,409,410,411,415,419,425,432,442,452,461,470,480,490,503,516,534,556,600,662,723,783,823,847,855,856,851,837,806,754,643,542,493,462,439,418,400,384,370,357,346,335,328,321,314,309,305,302,300,299,299,300,302,305,310,315,321,328,337,346,358,371,385,399,416,433,449,469,506,582,735,794,831,848,854,854,850,828,784,718,630,561,534,524,514,504,496,488,479,470,462,453,445,434,427,423,419,416,417,419,423,428,434,443,453,463,470,479,488,496,506,514,526,537,564,626,705,773,819,845,855,855,851,837,806,755,621,504,472,451,433,416,399,385,370,358,346,337,328,321,315,310,306,303,300,299,299,300,302,306,310,315,322,329,337,348,360,372,386,399,413,428,440,453,470,499,733,794,828,846,852,852,847,822,778,702,567,522,519,517,512,507,502,496,489,481,472,464,456,447,438,431,427,425,425,427,432,438,446,455,465,474,482,489,497,502,509,514,518,520,525,565,679,763,814,842,852,853,849,835,804,756,499,472,455,441,428,413,399,387,372,359,348,338,329,322,315,310,306,303,300,299,299,300,303,306,311,316,322,331,339,350,361,374,386,400,413,425,434,444,452,462,732,790,825,843,848,848,842,818,771,685,504,508,511,511,511,510,509,505,501,495,487,479,469,460,450,442,437,434,434,437,442,450,458,469,479,488,495,501,506,509,512,512,513,512,509,504,639,754,808,837,848,849,846,831,803,756,462,454,445,435,425,413,400,387,374,362,350,340,331,323,316,310,307,303,300,299,299,300,303,307,312,318,324,331,341,352,364,376,388,402,414,425,433,441,446,451,731,787,820,838,844,843,837,811,764,665,496,504,509,512,514,514,514,514,511,508,502,495,485,473,462,453,448,444,444,447,453,463,472,484,495,503,508,512,514,515,516,515,513,510,504,496,487,743,800,831,843,844,841,827,801,755,452,447,441,433,425,414,402,388,377,364,353,342,333,325,318,312,307,303,301,299,299,301,304,307,312,318,325,333,342,353,365,377,388,403,414,425,433,441,449,453,729,784,816,833,838,838,832,805,759,489,497,504,510,515,518,519,521,521,520,519,515,509,500,487,474,465,459,454,453,459,465,475,486,499,509,515,519,521,522,521,521,519,515,511,505,498,489,736,793,825,837,838,835,822,797,754,651,448,442,433,425,414,402,388,377,365,354,343,334,326,319,313,308,303,301,299,299,301,304,307,312,318,325,334,344,354,366,377,388,403,414,426,435,443,450,456,726,779,810,828,833,833,826,800,752,493,499,507,512,518,522,524,526,527,528,528,526,522,513,499,487,476,468,463,464,469,475,486,499,512,521,526,528,529,528,527,525,522,518,514,507,500,493,727,786,820,832,833,830,818,793,752,658,451,442,434,425,414,402,388,378,366,355,344,335,326,319,313,308,303,301,299,298,300,302,306,312,318,324,334,343,354,366,376,386,402,413,425,434,443,451,457,724,775,805,822,827,827,821,795,748,495,502,509,515,520,524,528,530,532,534,534,534,531,525,511,497,486,477,472,473,478,485,497,510,524,532,535,535,535,533,531,528,525,521,516,510,504,496,717,779,813,826,827,825,814,790,752,662,451,442,434,424,414,399,388,378,365,355,344,334,325,317,311,307,302,300,298,296,297,300,304,309,316,323,332,341,353,363,374,384,399,412,422,432,442,450,457,721,771,801,818,823,823,817,791,744,499,505,511,517,522,526,530,533,536,538,539,540,539,534,521,507,494,485,480,480,485,493,506,520,532,539,541,541,539,537,533,531,527,522,518,512,506,500,708,773,807,821,823,821,809,788,749,663,451,443,433,423,411,397,386,376,363,352,341,331,322,315,309,304,300,297,296,292,293,296,301,306,312,320,328,338,348,359,371,381,395,408,420,430,440,450,457,717,768,797,814,819,819,812,786,740,502,507,512,518,523,527,531,535,537,540,542,543,543,540,528,515,501,491,485,486,492,501,514,527,538,544,545,544,542,539,535,532,528,524,518,513,507,502,703,768,803,817,818,817,807,786,749,661,450,441,431,422,408,394,383,370,358,347,337,328,318,311,305,300,296,293,292,288,289,292,296,301,308,314,322,332,342,354,366,377,391,404,416,427,438,447,456,716,765,794,810,815,815,808,783,738,504,508,513,518,523,528,531,535,538,541,543,544,545,543,532,520,506,496,490,489,496,506,518,531,542,547,547,545,542,539,535,532,528,524,519,514,508,504,695,765,798,813,815,813,803,783,747,658,448,440,429,417,403,391,378,365,353,341,332,322,313,306,300,295,292,289,287,283,285,288,291,296,302,308,317,326,336,347,359,372,386,398,412,423,435,446,455,711,763,791,807,812,812,805,781,736,504,509,513,518,522,527,531,534,537,540,542,544,545,544,534,522,508,498,492,491,498,508,520,534,544,548,547,545,542,538,534,531,527,523,519,514,509,504,687,760,795,809,811,810,801,781,745,652,446,436,425,412,398,385,372,359,347,335,325,316,308,302,295,291,287,285,283,279,280,282,287,290,296,303,310,319,329,340,352,366,379,392,406,419,431,442,452,708,759,788,805,810,809,802,778,735,504,508,512,517,520,525,528,532,535,538,541,543,545,543,534,522,508,498,492,491,498,508,520,534,543,549,546,543,539,536,532,529,525,522,517,513,509,504,678,757,790,807,809,808,800,779,744,452,442,432,420,406,393,378,366,352,340,329,319,311,302,295,291,286,282,280,279,273,275,277,280,286,291,297,304,312,323,333,345,358,371,385,399,413,427,438,449,702,758,787,803,808,807,800,778,733,504,507,510,514,518,521,525,528,530,534,537,540,544,540,532,520,507,497,491,490,497,507,519,532,541,550,542,539,535,531,528,525,522,519,515,512,507,504,669,755,788,804,807,807,798,778,743,449,439,429,414,400,385,371,358,346,332,323,313,304,297,291,285,281,277,275,273,269,271,272,276,279,285,291,298,307,315,326,337,351,363,378,393,407,421,433,445,697,756,785,802,806,806,799,777,732,502,505,508,511,515,517,520,522,525,528,531,535,542,535,527,515,504,493,487,487,493,503,514,527,535,550,537,534,529,526,523,520,518,515,512,509,505,503,648,751,786,803,806,806,798,778,741,445,434,422,407,392,376,364,350,338,327,315,306,299,291,285,279,276,272,270,269,263,265,267,270,274,279,285,292,299,309,319,329,342,354,370,385,400,416,429,441,691,753,784,801,806,805,798,776,730,500,502,504,507,509,512,513,516,517,521,525,528,531,526,519,508,496,487,482,482,487,496,507,518,526,538,531,527,522,518,516,514,513,510,508,506,503,500,498,749,784,802,806,805,797,778,741,442,429,416,400,386,370,355,343,329,319,308,300,291,285,279,274,270,267,265,263,259,259,262,264,268,273,279,285,293,301,311,322,334,346,362,376,393,408,425,438,682,751,784,801,805,805,797,775,730,497,499,500,502,503,505,506,509,510,512,516,519,518,514,506,496,486,479,474,474,479,485,496,506,514,518,519,518,513,510,508,507,506,505,504,502,500,497,495,748,784,801,805,805,797,777,738,438,425,409,393,377,362,348,335,323,311,302,292,285,279,273,268,264,262,260,259,253,254,257,259,262,268,273,280,286,295,305,315,326,339,353,368,384,403,418,433,673,750,783,800,805,804,797,775,728,493,495,495,496,497,498,499,500,502,504,506,506,504,499,492,483,474,468,464,464,468,474,483,492,499,504,506,506,505,502,501,499,499,499,498,498,496,495,493,743,782,800,805,805,797,777,737,434,418,401,385,368,352,340,328,316,305,296,286,279,273,267,263,259,256,254,253,248,249,251,253,257,262,267,273,280,289,298,309,318,331,346,361,378,394,411,427,654,748,782,800,805,804,797,774,725,491,491,491,491,491,491,491,492,492,494,494,493,489,484,477,469,462,457,453,453,457,462,468,476,484,488,492,495,495,493,492,492,492,493,493,493,492,492,491,741,781,800,805,805,798,776,736,428,411,395,377,361,346,331,320,307,298,288,280,272,267,261,257,254,251,249,248,243,244,246,249,252,256,262,267,274,281,292,302,314,325,338,354,371,388,406,421,437,745,782,800,805,804,797,774,723,487,488,488,486,486,484,484,483,483,483,483,478,473,468,462,455,449,445,441,441,444,450,455,461,467,473,477,482,484,484,484,484,486,486,488,488,489,489,489,738,779,799,805,805,798,776,735,423,404,388,369,354,339,325,313,302,292,283,274,267,262,256,251,248,246,244,243,238,239,241,244,246,251,256,261,268,277,286,295,307,318,333,347,362,380,398,416,432,744,780,800,805,805,796,773,719,484,485,484,482,480,478,476,475,474,473,472,463,458,452,447,441,437,432,430,430,433,437,442,447,453,458,463,469,474,474,475,478,479,481,483,485,486,487,486,735,779,799,805,805,798,776,734,416,397,380,363,347,333,319,307,295,284,275,269,262,256,251,246,243,241,239,238,233,234,236,238,242,245,251,256,263,271,279,290,300,314,326,341,357,374,391,410,426,741,780,800,805,805,797,773,715,482,481,480,479,475,471,469,467,465,463,457,451,445,439,434,430,425,421,419,419,421,426,430,435,439,445,451,455,465,465,468,470,473,475,478,480,483,484,484,730,777,799,805,805,798,777,733,410,391,374,356,341,326,313,300,289,279,271,264,257,251,246,241,238,236,234,233,228,230,232,233,236,240,245,251,258,266,274,284,296,307,321,335,351,367,385,403,419,741,780,800,805,805,797,771,711,479,478,476,473,469,466,462,459,456,453,444,439,433,427,422,418,413,410,408,408,411,413,417,423,428,433,439,444,451,456,459,463,466,470,474,477,479,480,481,726,777,799,806,806,799,778,732,404,385,368,351,336,320,306,295,283,273,265,258,251,245,240,236,234,231,229,228,224,225,227,229,232,236,241,246,252,261,269,279,290,301,316,330,346,362,379,396,415,738,780,801,806,806,798,771,704,477,474,472,468,465,460,456,451,448,442,433,426,423,417,412,408,403,401,400,398,400,403,409,412,417,422,427,433,442,448,451,456,460,464,468,472,475,478,478,719,775,799,807,807,800,780,731,398,379,362,345,330,316,302,289,278,269,261,253,246,241,236,232,228,226,224,223,220,221,222,225,228,232,236,242,248,255,263,275,285,298,310,325,341,356,375,390,408,737,781,802,808,807,798,769,695,474,471,467,464,458,453,449,443,438,433,424,416,411,407,402,398,394,391,389,390,392,394,398,401,407,412,417,422,431,438,443,448,454,459,463,468,471,474,476,709,774,799,808,809,802,780,731,392,373,357,341,324,311,298,285,274,264,256,248,241,237,232,227,224,222,221,220,216,217,219,221,224,228,232,237,244,252,260,270,279,293,305,320,336,352,368,385,404,736,783,803,809,809,799,769,682,471,467,463,458,452,447,441,436,430,423,415,408,403,397,393,389,386,383,382,382,382,386,389,393,398,402,408,414,422,428,435,442,447,453,459,463,468,472,473,698,772,800,810,811,805,783,732,386,369,351,336,320,306,292,281,270,260,252,244,238,232,228,224,221,218,217,216,213,214,215,218,221,224,229,234,240,247,255,265,275,287,302,316,332,347,363,379,396,737,784,806,811,811,799,767,468,468,464,458,452,447,440,435,429,421,414,405,400,393,390,385,380,378,376,374,374,374,378,381,385,390,394,401,407,412,421,428,435,441,447,454,459,463,468,469,674,770,800,812,813,808,786,736,382,365,348,331,315,302,288,277,265,255,247,240,234,228,224,220,217,215,213,213,210,210,212,214,217,221,225,230,237,245,253,261,273,284,296,311,326,343,358,374,391,738,786,808,813,813,800,766,465,464,460,455,449,442,436,429,421,413,407,400,393,386,381,378,372,371,369,367,367,367,370,374,377,382,387,393,400,405,414,421,428,435,442,448,455,460,464,466,466,768,800,814,816,811,789,737,376,360,343,326,311,296,284,271,261,253,244,237,231,225,221,217,214,211,210,209,206,207,210,211,215,218,222,228,233,241,249,259,268,280,293,308,322,338,353,371,387,740,789,810,815,815,801,764,461,460,456,450,444,437,430,422,415,407,400,393,387,380,376,371,366,364,362,361,361,363,364,367,370,376,380,387,393,399,407,415,423,430,437,444,451,456,460,462,461,766,802,817,818,815,793,742,371,355,339,322,307,292,280,269,259,248,240,234,227,222,217,214,211,208,207,206,204,205,207,209,212,215,220,224,231,237,245,256,265,276,289,303,318,335,350,366,383,742,793,814,818,817,801,762,456,455,451,446,439,432,424,418,410,402,394,387,381,376,370,365,361,359,357,355,355,357,358,361,365,370,374,381,387,395,402,410,418,426,431,439,447,452,456,457,457,763,802,819,821,818,798,747,368,352,334,319,303,290,278,265,255,246,238,231,225,220,215,212,209,206,205,204,202,203,205,207,210,213,218,223,228,236,244,253,262,274,287,300,315,330,345,362,378,746,796,818,821,819,802,759,452,451,447,442,435,428,421,414,406,398,390,383,376,370,365,360,356,354,352,351,352,352,354,356,359,365,369,376,382,390,397,406,414,421,428,435,442,448,452,453,453,757,802,822,824,822,801,755,363,348,332,315,300,287,274,263,253,244,236,229,223,218,213,210,207,204,203,202,201,202,204,206,209,212,216,222,227,233,242,250,261,271,285,298,312,328,343,359,374,749,799,821,824,823,803,761,448,447,444,438,431,425,418,411,403,393,386,379,373,366,360,356,352,350,349,348,348,349,350,353,356,360,366,373,379,386,394,403,411,418,426,432,438,444,448,448,448,749,802,825,828,825,806,758,360,344,328,312,298,284,273,262,251,242,234,228,221,216,212,208,205,203,202,201,200,201,203,205,208,212,216,221,227,233,241,250,259,271,283,296,311,326,342,357,373,752,803,824,828,826,807,765,444,444,441,435,429,423,416,409,401,392,384,376,370,363,358,353,350,348,346,345,345,347,348,350,353,357,363,369,376,384,392,400,408,417,424,430,436,442,445,445,445,744,804,828,831,830,809,761,358,342,326,311,297,284,271,259,249,241,234,226,221,215,211,208,205,202,201,200,200,201,203,205,208,212,216,221,227,234,242,250,259,271,283,296,309,325,341,357,373,752,804,827,833,832,815,769,444,443,440,435,429,422,415,407,398,390,382,374,367,361,356,351,348,346,345,344,344,345,346,348,351,355,360,368,375,382,390,399,407,415,423,430,436,442,445,445,445,743,809,832,835,833,812,763,357,342,326,311,297,283,271,260,250,242,234,227,221,215,211,208,205,202,201,200,201,202,203,206,208,212,216,222,227,234,242,251,260,271,284,297,311,326,342,358,375,750,805,830,838,837,824,779,446,446,442,437,430,423,415,407,398,389,381,373,366,360,355,351,348,346,344,343,343,344,346,348,351,355,360,366,373,381,389,398,407,415,424,431,437,443,447,448,447,752,817,838,840,836,813,763,359,343,327,312,297,284,272,261,251,242,235,227,221,216,212,208,205,203,202,201,202,203,205,207,210,214,218,223,229,236,243,253,263,273,285,299,313,328,345,362,379,745,804,832,844,844,835,798,451,450,446,440,433,425,416,408,398,389,381,373,367,361,356,352,349,346,345,344,344,345,347,349,352,356,361,367,374,381,390,399,407,416,425,434,440,447,450,452,451,768,826,844,845,839,814,763,363,344,329,314,301,286,274,263,253,244,236,228,223,217,213,210,207,204,203,202,204,205,206,209,212,216,220,225,231,238,246,256,265,277,290,303,318,333,350,367,384,736,803,834,849,851,845,814,719,456,451,444,436,428,418,409,400,391,383,375,369,363,359,354,351,348,346,345,345,346,348,351,354,358,363,369,376,383,392,400,409,418,428,437,444,451,455,457,457,786,836,850,850,843,815,759,366,349,334,318,302,290,277,265,255,246,238,231,226,220,215,212,209,206,205,204,207,207,209,211,215,218,223,228,234,242,249,259,269,281,292,308,323,338,355,372,391,718,799,835,854,857,854,831,764,462,457,449,441,432,422,413,403,394,386,378,371,366,361,357,354,351,349,348,348,349,351,353,356,361,366,371,379,386,395,403,412,422,432,442,449,457,462,464,464,801,845,856,856,845,816,752,373,354,339,322,308,294,281,269,258,249,241,234,228,223,219,214,211,209,208,207,210,211,212,215,217,222,226,231,238,245,253,263,273,285,298,312,327,345,361,381,397,415,794,836,858,863,861,843,789,469,464,456,448,438,428,417,408,398,390,382,375,369,364,360,356,354,352,350,350,352,354,356,360,364,369,375,382,390,399,408,417,427,438,448,456,463,470,472,472,814,851,861,861,848,815,741,380,362,345,328,312,299,286,273,263,252,244,238,231,225,222,218,214,212,211,210,213,214,216,218,221,225,230,236,241,249,257,268,277,289,304,318,335,351,370,386,406,424,786,835,861,868,868,854,807,477,471,464,455,445,433,423,413,404,394,386,380,373,368,363,360,357,355,354,354,355,357,360,363,368,373,379,386,394,403,413,422,433,444,454,464,472,478,481,481,824,859,866,865,851,815,727,387,369,351,334,318,304,290,278,267,257,249,242,235,230,225,221,218,216,214,213,217,218,220,222,225,229,234,240,245,253,263,272,283,296,310,324,341,358,377,396,416,432,776,834,863,873,873,861,821,487,480,472,461,451,440,429,418,409,399,391,383,377,372,368,364,360,359,358,358,359,361,363,367,372,378,383,391,398,409,418,428,439,451,461,471,480,487,491,730,832,863,870,869,853,813,414,395,378,359,341,325,310,296,284,272,263,254,246,239,233,228,225,222,219,218,217,221,222,224,226,229,234,239,245,250,258,268,278,289,301,316,332,349,366,384,404,423,442,761,831,864,877,877,869,835,496,489,480,469,458,446,434,424,414,405,396,389,382,376,371,368,365,362,362,362,363,365,368,371,376,382,389,396,404,414,424,435,446,458,470,479,489,496,500,758,840,869,873,872,854,810,425,405,385,366,348,332,316,302,289,278,267,259,252,244,238,233,229,226,224,222,221,226,227,229,231,234,238,244,249,256,265,274,284,296,309,324,340,356,376,394,414,435,453,738,827,865,880,881,876,846,765,498,488,477,466,453,442,430,419,409,401,394,387,381,376,372,369,367,366,366,367,369,372,376,381,386,393,401,409,419,430,440,453,465,478,488,498,506,510,775,846,872,876,873,854,806,434,414,395,375,357,339,323,309,295,285,274,265,256,250,243,239,234,231,229,227,226,231,232,234,237,240,244,250,255,263,271,280,291,303,316,331,348,364,384,403,424,444,465,482,821,864,881,885,880,855,789,509,497,485,473,460,448,436,425,415,405,398,392,385,380,376,373,371,370,370,371,373,376,381,385,391,398,406,415,425,436,447,459,472,485,497,507,515,522,786,852,876,879,875,854,801,446,426,404,384,365,348,331,315,302,290,280,271,263,255,249,244,240,237,234,232,231,236,237,240,242,245,250,256,262,268,278,286,298,310,323,339,355,374,394,415,436,456,478,495,814,862,883,888,886,865,806,519,507,495,481,467,454,442,430,420,411,403,396,390,385,381,377,375,374,375,376,377,381,385,390,396,403,411,420,430,442,454,467,479,493,506,517,526,533,799,858,879,881,876,852,792,457,435,415,394,375,357,340,324,309,298,287,276,268,262,255,250,246,242,239,237,236,242,243,245,248,252,256,261,268,275,285,294,305,318,332,348,364,384,404,425,447,470,490,509,802,860,883,891,890,872,820,528,516,502,488,475,460,448,437,425,417,408,400,394,390,385,382,380,379,379,380,382,385,389,394,401,408,416,425,436,447,460,474,487,502,516,527,538,545,806,862,882,882,877,851,786,471,447,426,405,383,365,348,332,318,304,294,284,276,269,262,255,252,248,245,243,242,248,249,251,254,257,263,268,275,283,292,301,312,325,339,357,374,393,414,436,458,480,501,521,781,856,884,894,894,879,833,539,525,512,496,481,468,454,441,431,422,413,405,400,394,390,387,384,384,384,385,387,390,394,400,405,413,421,431,441,454,467,481,495,511,526,540,550,557,815,867,884,884,877,849,772,483,459,436,415,394,376,356,340,326,313,301,291,282,274,269,263,258,254,251,249,248,255,256,258,261,264,270,276,281,288,299,308,319,334,348,366,383,403,423,448,471,494,513,532,752,850,883,896,896,885,844,549,536,520,503,488,474,460,447,437,427,418,411,404,399,395,391,389,388,388,389,391,394,399,404,411,418,427,437,448,460,473,487,503,519,534,549,560,568,820,871,886,886,877,845,751,494,472,448,424,403,384,364,348,334,321,309,298,289,281,275,269,264,260,258,256,255,261,262,264,267,271,276,282,289,297,307,317,328,343,357,375,392,414,435,458,481,505,525,542,561,842,882,898,899,891,854,560,544,528,511,495,480,466,452,442,432,423,416,409,403,399,396,394,393,393,394,396,400,404,409,416,423,432,441,453,466,479,494,512,528,544,559,572,581,828,874,887,888,877,840,529,506,482,458,436,413,393,375,358,342,329,317,306,297,289,281,275,272,266,264,262,261,268,269,271,274,278,282,289,295,304,313,325,337,351,366,382,403,423,447,469,493,517,536,557,572,831,881,900,902,896,864,569,553,536,518,501,486,471,458,447,437,428,421,414,408,404,401,398,398,398,399,401,404,408,413,421,428,436,447,459,471,486,501,518,537,553,568,582,593,835,879,889,889,876,837,540,517,493,471,446,425,402,383,366,350,337,324,313,303,295,289,283,278,274,270,268,267,274,276,278,281,284,289,296,303,312,320,332,345,358,375,393,412,433,457,480,502,527,549,566,584,820,878,900,905,901,873,577,563,544,526,510,493,477,463,453,442,433,425,418,413,408,405,403,402,402,404,405,408,413,418,425,432,442,452,464,477,492,508,525,543,562,579,593,604,841,882,890,890,876,829,551,530,506,480,457,432,413,392,376,359,345,332,321,311,303,295,290,285,281,277,275,274,281,283,283,288,291,297,302,310,318,329,340,352,367,383,402,422,443,465,491,514,538,558,578,597,792,875,900,907,906,882,805,570,551,535,515,499,483,470,457,446,437,430,423,418,413,409,407,407,407,408,409,414,417,423,430,437,446,457,469,482,499,515,533,551,571,587,603,614,847,884,891,891,874,823,564,541,516,492,466,443,421,403,384,368,354,340,328,318,310,302,296,291,288,285,282,281,288,289,291,294,298,304,311,318,326,336,348,361,376,392,411,432,453,476,500,524,547,569,591,607,620,868,900,910,909,890,826,578,558,540,522,504,489,475,462,452,443,435,427,422,417,413,411,411,411,412,414,417,422,427,435,442,451,463,475,488,504,521,540,560,578,597,612,624,851,886,892,892,872,811,575,552,529,503,475,452,432,411,391,376,362,348,336,326,318,311,304,298,294,291,289,287,295,295,299,301,306,311,318,325,334,344,355,369,384,402,421,439,462,485,509,537,558,582,600,619,630,862,899,912,912,898,846,586,567,546,527,509,494,480,468,456,447,438,432,425,421,417,415,414,415,415,417,421,426,432,438,446,456,467,480,494,510,527,547,566,587,605,622,634,857,889,894,892,869,795,587,562,539,512,488,463,440,421,403,384,370,355,344,334,325,318,311,306,301,298,295,294,301,303,305,308,312,318,325,332,341,352,363,377,394,410,429,450,473,497,521,547,570,589,608,627,641,851,898,914,915,905,860,596,575,553,534,516,499,485,472,460,450,442,436,430,425,421,418,418,418,419,421,425,430,435,443,451,460,470,484,499,515,533,553,574,594,614,631,645,862,891,895,892,866,766,596,573,546,522,498,473,448,428,409,393,376,365,352,341,332,324,318,313,308,304,303,301,308,310,312,315,320,326,331,340,349,360,371,384,401,417,437,458,481,505,531,554,576,601,620,637,649,834,896,916,918,911,872,602,580,558,539,521,505,489,476,464,454,446,439,433,428,424,421,420,421,422,425,428,433,439,446,454,464,475,489,504,521,539,560,581,601,622,638,653,867,893,896,892,862,625,603,581,555,530,506,482,457,436,417,400,384,371,361,349,339,331,325,319,315,312,310,308,315,316,318,323,326,332,338,347,355,367,379,393,409,427,445,467,490,515,537,564,588,608,627,646,656,803,893,916,920,916,885,609,587,564,543,525,507,493,479,467,457,449,441,436,431,427,424,423,423,424,427,431,435,442,449,457,467,479,493,507,525,544,563,585,608,628,646,661,872,895,897,892,858,635,614,590,567,539,515,490,465,444,424,409,393,379,366,355,347,338,332,326,322,319,316,314,321,323,325,329,333,339,345,354,362,373,386,400,416,435,453,475,498,520,547,570,594,615,637,652,663,670,889,917,923,920,894,613,590,569,548,528,510,495,482,471,460,450,444,438,433,429,426,425,425,427,429,433,438,443,451,460,470,481,494,511,529,548,568,590,612,635,654,666,875,896,898,891,852,640,622,597,573,551,522,498,476,455,435,416,399,387,374,362,353,345,339,333,328,325,323,321,328,329,331,335,339,346,351,360,370,382,393,407,423,440,460,483,503,529,555,579,600,624,643,659,670,677,882,917,925,925,904,617,594,572,552,531,514,498,484,472,462,452,445,439,434,430,427,426,426,428,430,434,439,445,452,461,472,484,497,514,531,550,572,595,617,640,659,799,880,898,898,890,847,646,628,603,583,556,530,506,484,463,442,423,408,393,381,369,361,353,346,340,335,332,329,327,334,335,338,341,345,352,358,366,376,388,399,414,431,447,468,491,512,537,561,585,610,630,649,665,674,681,873,916,928,928,912,620,597,574,555,534,517,500,487,473,463,453,446,439,435,431,428,427,427,428,431,435,439,446,453,463,474,485,499,516,533,553,574,597,621,643,662,818,884,899,899,889,837,653,634,614,589,564,538,514,492,471,450,431,415,401,387,377,366,359,351,345,341,337,335,334,340,341,343,347,351,358,364,372,383,393,406,421,437,455,476,496,520,546,569,590,615,636,655,667,678,685,861,915,930,931,920,623,600,577,555,535,517,501,486,474,464,453,446,440,435,431,428,427,427,428,431,435,439,446,454,463,475,487,500,518,535,555,577,599,624,647,666,831,887,900,900,887,826,659,640,617,595,570,547,522,500,476,458,438,420,406,393,382,373,365,358,352,347,343,341,339,345,347,349,352,357,363,370,378,388,400,414,429,443,463,482,505,529,551,575,596,621,641,657,671,683,689,838,913,932,934,926,869,603,579,557,537,519,502,488,475,464,453,446,440,434,431,428,427,427,428,431,435,439,446,454,464,475,488,502,517,537,557,579,602,626,649,669,839,891,901,901,885,806,664,643,623,601,576,553,530,506,484,463,446,428,414,400,388,378,371,364,357,353,350,347,345,351,352,354,358,362,368,376,383,395,408,419,435,451,470,491,514,535,557,581,605,626,646,660,675,686,693,694,910,934,937,933,890,605,582,559,538,519,503,488,475,463,453,446,439,434,430,427,426,426,428,430,434,439,446,454,464,476,488,502,518,538,557,581,603,628,653,672,848,894,902,901,882,679,667,649,629,607,583,563,537,514,492,471,451,436,419,405,395,384,376,368,363,358,354,352,351,356,357,360,363,367,373,381,389,401,413,428,440,461,479,501,520,545,567,588,609,629,648,665,677,688,695,697,907,935,940,938,904,607,582,559,538,519,503,488,475,463,453,445,439,433,429,427,425,425,427,429,433,439,445,454,464,476,489,503,519,537,559,583,606,633,655,676,857,897,903,901,880,684,672,655,636,615,591,570,547,521,499,478,460,442,426,412,400,390,382,374,368,363,360,358,356,361,362,365,367,372,378,387,396,407,419,435,450,468,489,508,532,553,576,596,616,634,652,666,681,692,698,698,903,936,944,943,916,609,584,561,539,520,504,488,475,463,453,445,438,432,429,425,424,424,425,428,432,438,445,454,464,475,490,504,521,539,561,586,608,635,659,677,864,899,904,902,878,688,675,659,640,620,599,578,554,531,509,488,467,450,432,418,407,395,386,379,373,368,365,362,360,365,366,369,372,377,383,392,402,413,426,442,458,477,498,519,540,562,584,604,623,640,655,670,682,693,700,700,896,936,947,946,925,611,585,560,539,520,503,489,476,464,453,444,437,431,427,424,423,423,424,427,431,437,445,453,465,476,491,506,522,541,563,588,613,640,662,681,871,902,905,902,875,692,679,663,647,628,607,586,563,540,518,496,477,457,441,427,413,401,391,385,377,373,369,366,365,370,371,373,377,381,388,397,407,419,433,450,466,488,509,532,549,571,591,610,627,643,660,672,685,696,701,701,887,936,949,949,932,613,587,562,540,521,504,488,476,464,453,444,436,430,426,423,421,421,423,425,430,436,444,453,465,477,493,508,524,546,566,591,617,643,666,684,876,904,906,902,871,696,683,669,652,634,618,597,577,553,530,507,485,464,448,433,419,406,396,389,382,377,373,370,370,373,374,377,381,386,393,402,412,425,440,457,474,496,518,541,562,582,601,619,634,648,662,676,687,697,702,702,866,935,951,952,938,615,589,564,542,523,506,490,476,465,453,443,436,430,424,421,419,419,421,424,429,435,443,453,466,479,495,510,529,548,572,594,623,649,671,688,880,906,907,902,867,700,687,675,659,642,624,607,586,563,539,517,494,475,455,440,425,412,400,393,386,381,377,375,373,377,379,382,385,390,398,407,418,431,447,464,485,507,530,551,568,588,607,625,640,653,665,678,690,699,703,703,700,935,953,953,942,618,592,565,543,525,507,491,477,465,453,443,434,428,423,419,418,418,419,422,428,435,443,454,468,483,498,516,532,554,575,602,630,655,676,692,883,907,907,901,863,704,691,679,666,650,633,618,597,577,553,529,505,483,462,446,430,417,407,397,390,384,381,378,377,380,382,385,389,394,401,411,423,439,453,471,494,516,540,560,579,598,613,630,644,658,667,680,691,700,704,704,701,934,953,954,945,621,594,570,546,527,509,493,481,466,453,442,434,427,422,417,416,416,417,421,427,434,444,456,472,487,504,519,538,559,582,610,638,663,682,698,885,907,908,902,860,708,695,684,671,655,641,624,607,586,567,539,515,491,470,452,435,421,410,400,393,388,384,382,380] };
function mannequinR(z, th) {
  var M = MANNEQUIN, nz = M.r.length / M.na, fz = (M.z0 - z) / M.dz, top = 1;
  if (fz < 0) { top = sm(-4, 0, fz); fz = 0; }      // (above it the neck runs up into the head, which the hair's own cap covers)
  fz = Math.min(fz, nz - 1.001);
  var r0 = Math.floor(fz), v = fz - r0, fa = (th + Math.PI) / (2 * Math.PI) * M.na, a0 = Math.floor(fa), u = fa - a0;
  a0 = ((a0 % M.na) + M.na) % M.na; var a1 = (a0 + 1) % M.na;
  return top * 0.001 * lerp(lerp(M.r[r0 * M.na + a0], M.r[r0 * M.na + a1], u), lerp(M.r[(r0 + 1) * M.na + a0], M.r[(r0 + 1) * M.na + a1], u), v);
}
// which body long hair is draped on: 'outfit' (each character's clothes, as makeDrape is given them) or 'mannequin'
var DRAPE_ON = 'outfit';
window.__drapeOn = function (k) { DRAPE_ON = k === 'mannequin' ? 'mannequin' : 'outfit'; buildHair(); if (DRAPE_SHOWN) window.__drapeBody(true); };
/* ---- drape: long hair settling on the body under its own weight (the Ranger's fall) ----
   Researched after the Ranger's long hair read as plastic: one smooth sheet hanging straight down, cut flat at the
   bottom, with no weight. Groom tools settle hair the same way before they render (Houdini's guide simulation,
   Unreal's groom physics): each strand is a chain of fixed-length segments, pulled down by gravity, kept to its
   length and pushed out of a body collider, run until it rests. Here the whole hanging head of hair is one sheet of
   fabric (the solver above, the one the cape runs on in the game): every strand keeps its length, neighbouring
   strands hold together loosely, the sheet rolls over an edge in a curve, and it is run to rest on the body (see
   sheetFor). The settled hair lies over what holds it out (the back of the head, the shoulders, the mantle's edge)
   and hangs straight below it, which is how a heavy fall of hair looks.
   Then the weight is broken into locks, as groomers clump guides (XGen and Houdini's clump: strands in a lock come
   together toward the tip along a clump profile; each lock its own length and a little off its neighbours), each
   lock with one lit band down its middle, a dark crease at its edges and a pointed end, so the bottom of the hair is
   a row of points at different heights, not a cut line.
   The body is the Ranger's (blender/ranger/ranger.py: the mantle's rings, her back under it, the torso below), in head
   heights from the chin, face toward -y; the face creator shows no body, so the hair takes the shape it has worn. */
/* BODY: (z, half-width, front depth, back depth) sections of what the hair rests on, from the top down. opt.locks: break
   the cap's fall into shaded, pointed locks (the Ranger's straight hair); without it the drape only moves the hair
   (the Warden's waves are locks of their own), settling a smoothed copy of each column or lock and carrying its waves
   along, so the weight bends the hair without pulling the waves straight. */
function makeDrape(BODY, opt) {
  opt = opt || {};
  var CY = 0.04, THICK = 0.032;      // (the body's axis; how far the hair's outer surface stands off what it rests on)
  function dims(z) {
    var B = BODY;
    if (z >= B[0][0]) return null;
    for (var k = 0; k < B.length - 1; k++) if (z >= B[k + 1][0]) {
      var t = (B[k][0] - z) / (B[k][0] - B[k + 1][0]); t = t * t * (3 - 2 * t);
      return [lerp(B[k][1], B[k + 1][1], t), lerp(B[k][2], B[k + 1][2], t), lerp(B[k][3], B[k + 1][3], t)];
    }
    return B[B.length - 1].slice(1);
  }
  // how far inside the body a point is: < 0 inside, a rounded-box section (squarer than an ellipse, as shoulders are)
  function F(x, y, z) {
    if (DRAPE_ON === 'mannequin') return (Math.hypot(x, y - CY) - mannequinR(z, Math.atan2(x, -(y - CY))) - THICK) / 0.3;
    var D = dims(z); if (!D) return 1;
    var ax = Math.abs(x) / (D[0] + THICK), ay = Math.abs(y - CY) / ((y < CY ? D[1] : D[2]) + THICK);
    return Math.pow(Math.pow(ax, 3) + Math.pow(ay, 3), 1 / 3) - 1;
  }
  // push a point out of the body to its surface, along the field's gradient (so on the shoulder's slope it moves up
  // and out onto it, not only sideways)
  function collide(p) {
    for (var it = 0; it < 6; it++) {
      var f = F(p[0], p[1], p[2]); if (f >= 0) return it > 0;
      var e = 0.004, gx = (F(p[0] + e, p[1], p[2]) - F(p[0] - e, p[1], p[2])) / (2 * e), gy = (F(p[0], p[1] + e, p[2]) - F(p[0], p[1] - e, p[2])) / (2 * e), gz = (F(p[0], p[1], p[2] + e) - F(p[0], p[1], p[2] - e)) / (2 * e);
      var g2 = gx * gx + gy * gy + gz * gz || 1, s = (-f + 0.002) / g2;
      p[0] += gx * s; p[1] += gy * s; p[2] += gz * s;
    }
    return true;
  }
  function hash(n) { var h = Math.sin(n * 127.1 + 311.7) * 43758.5453; return h - Math.floor(h); }
  // the locks round the hanging hair: uneven widths, each with its own length, tone, lift and sway. Angle round the
  // head from the front; |th| below about 0.9 is bangs and face, which do not hang.
  var LOCKS = (function () {
    var L = [], a = -Math.PI, k = 0;
    while (a < Math.PI - 1e-6) {
      var w = 0.17 + 0.12 * hash(k * 3.1);
      L.push({ a0: a, a1: Math.min(Math.PI, a + w), k: k, len: 0.09 * (hash(k * 7.7) - 0.5) - 0.05 * hash(k * 2.3 + 9), tone: 0.93 + 0.13 * hash(k * 5.3),
        lift: 0.012 * hash(k * 11.9), sway: (hash(k * 13.7) - 0.5), ph: 6.3 * hash(k * 17.3) });
      a += w; k++;
    }
    // (the last lock runs into the first across the back's seam: join a sliver onto it instead of a lock of its own)
    var last = L[L.length - 1]; if (last.a1 - last.a0 < 0.12) { L.pop(); L[L.length - 1].a1 = Math.PI; }
    return L;
  })();
  function lockAt(th) { for (var q = 0; q < LOCKS.length; q++) if (th < LOCKS[q].a1 || q === LOCKS.length - 1) return LOCKS[q]; }
  var D = { CLUMP: 0.55, GAP: 1, CREASE: 0.3, BAND: 0.08, ROUND: 0.016 };
  // which way the hair goes past the shoulder (-1 to the front, +1 behind): the side hair in front of the ear falls in
  // front onto the collarbone, everything from behind the ear down the back
  function fallSide(th) { var a = Math.abs(th); return lerp(-1, 1, sm(1.25, 1.75, a)); }
  /* The hanging hair as one sheet of fabric (Fabric, above), solved once to rest and kept until the hair changes.
     Each of S.NC columns round the head is a thread from where the hair leaves the head (below the ear) to its end,
     a point every S.DS along it, started from a smoothed copy of the modelled column. Threads keep their length; the
     hair across them is slack (strands part and gather, they are not woven), and bend ties roll it over the
     shoulder. The hair in front of the ear and the hair behind it are separate sheets (S.SPLIT): one falls in front
     of the shoulder and one behind, as a head of hair parts over a shoulder. Where the modelled column hangs through
     the body it starts in front of or behind it, on its own side, and falls onto it from there.
     What is kept is how far each point moved (the field): the cap's columns and the locks laid over them are moved by
     it, so their own waves ride along and cap and locks stay together. */
  var S = { NC: 96, DS: 0.03, G: 10, BEND: 1.5e-5, ROUND: 40, SHEAR: 4e-4, WEFT: 2e-4, SLACK: 0.35, MU: 0.05, STEPS: 1800, SPLIT: 1.5 };
  var SHEET = null, BUILDING = false;
  function smoothPath(Q) {
    var n = Q.length, T = Q.map(function (p) { return p.slice(); });
    for (var pass = 0; pass < 60; pass++) for (var q = 1; q < n - 1; q++) for (var c = 0; c < 3; c++) T[q][c] = 0.25 * T[q - 1][c] + 0.5 * T[q][c] + 0.25 * T[q + 1][c];
    return T;
  }
  function arcOf(Q) { var a = [0]; for (var q = 1; q < Q.length; q++) a.push(a[q - 1] + Math.hypot(Q[q][0] - Q[q - 1][0], Q[q][1] - Q[q - 1][1], Q[q][2] - Q[q - 1][2])); return a; }
  function sideOf(th) { return Math.abs(th) >= S.SPLIT ? 1 : -1; }
  function sheetFor(ST, ear) {
    var key = DRAPE_ON + JSON.stringify(P);
    if (SHEET && SHEET.key === key) return SHEET;
    var cols = [], ths = [], c, q, r, n = 0, sig = DRAPE_ON.length;
    BUILDING = true;
    for (c = 0; c < S.NC; c++) {
      var th = -Math.PI + 2 * Math.PI * c / S.NC, C = capColumn(ST, th, ear, 0, 1), NV = C.V.length, Pp = C.P, jr = 0;
      cols.push(null); ths.push(th);
      if (C.edge > 0.2) continue;
      while (jr < NV - 1 && Pp[jr * 3 + 2] > 0.42) jr++;
      if (jr >= NV - 3) continue;
      var raw = []; for (q = jr; q < NV; q++) raw.push([Pp[q * 3], Pp[q * 3 + 1], Pp[q * 3 + 2]]);
      var sm0 = smoothPath(raw), arc = arcOf(sm0), pts = [], k = 0;
      for (var d = 0; d <= arc[arc.length - 1]; d += S.DS) {
        while (k < arc.length - 2 && arc[k + 1] < d) k++;
        var u = (d - arc[k]) / ((arc[k + 1] - arc[k]) || 1);
        pts.push([lerp(sm0[k][0], sm0[k + 1][0], u), lerp(sm0[k][1], sm0[k + 1][1], u), lerp(sm0[k][2], sm0[k + 1][2], u)]);
      }
      if (pts.length < 4) continue;
      cols[c] = { first: n, len: pts.length, pts: pts }; n += pts.length;
      for (q = 0; q < pts.length; q += 5) sig += pts[q][0] * 3.1 + pts[q][1] * 5.7 + pts[q][2] * 7.3 + q;
    }
    BUILDING = false;
    // (the same hair as last time, on the same body: only something else about the face changed)
    if (SHEET && Math.abs(SHEET.sig - sig) < 1e-9) { SHEET.key = key; return SHEET; }
    var pos = new Float64Array(3 * n), rows = 0;
    cols.forEach(function (K) { if (!K) return; rows = Math.max(rows, K.len); K.pts.forEach(function (p, i) { pos.set(p, 3 * (K.first + i)); }); });
    var start = Float64Array.from(pos);
    var f = new Fabric(pos, { gravity: [0, 0, -S.G], iterations: 2, stretch: 0, shear: S.SHEAR, bend: S.BEND, friction: S.MU });
    // (the first two points of each thread stay: the hair leaves the head the way it lies on it)
    cols.forEach(function (K) { if (K) { f.pin(K.first); f.pin(K.first + 1); } });
    // (round the head in order, with a gap of two empty columns where front and back hair part, so no thread or bend
    // tie crosses it)
    var order = [];
    for (c = 0; c < S.NC; c++) { order.push(c); if (sideOf(ths[c]) !== sideOf(ths[(c + 1) % S.NC])) order.push(-1, -1); }
    f.sheet(order.length, rows, function (c, r) { var K = order[c] < 0 ? null : cols[order[c]]; return K && r < K.len ? K.first + r : -1; },
      { wrap: true, hold: true, weft: S.WEFT, weftSlack: S.SLACK });
    // (the settled sheet is kept between visits, by the hair laid out and the body it falls on: the startup cache)
    var dk = 'drape|' + DRAPE_ON + '|' + sig.toPrecision(17) + '|' + n + '|' + JSON.stringify(BODY) + (DRAPE_ON === 'mannequin' ? JSON.stringify(P) : ''), dc = PC.get(dk), t0 = performance.now(), steps;
    if (dc && dc.pos.length === pos.length) { pos.set(dc.pos); steps = dc.steps; }
    else {
    cols.forEach(function (K, c) {
      if (!K) return;
      var sg = fallSide(ths[c]) >= 0 ? 1 : -1;
      for (r = 2; r < K.len; r++) {
        var a = 3 * (K.first + r), dy = 0;
        while (dy < 1.6 && F(pos[a], pos[a + 1] + sg * dy, pos[a + 2]) < 0) dy += 0.02;
        if (dy) f.shift(K.first + r, 0, sg * dy, 0);
      }
    });
    f.hold(null, false, true);
    steps = f.settle(function (p) { return collide(p); }, { h: 1 / 120, max: S.STEPS, tol: 2e-5, damping: 0.35 });
    // (the bend where it meets the body rounded off: hair has some stiffness, so it rolls over an edge in a curve,
    // never folds at a point; and out of the body again, as rounding a bend over an edge cuts into it)
    var pt = [0, 0, 0];
    cols.forEach(function (K) {
      if (!K) return;
      for (var pass = 0; pass < S.ROUND; pass++) {
        for (r = 2; r < K.len - 1; r++) { var a = 3 * (K.first + r); for (q = 0; q < 3; q++) pos[a + q] = 0.25 * pos[a - 3 + q] + 0.5 * pos[a + q] + 0.25 * pos[a + 3 + q]; }
        var e = 3 * (K.first + K.len - 1); for (q = 0; q < 3; q++) pos[e + q] = 0.5 * pos[e + q] + 0.5 * (2 * pos[e - 3 + q] - pos[e - 6 + q]);      // (the end carries straight on)
        for (r = 2; r < K.len; r++) { var b = 3 * (K.first + r); pt[0] = pos[b]; pt[1] = pos[b + 1]; pt[2] = pos[b + 2]; if (collide(pt)) { pos[b] = pt[0]; pos[b + 1] = pt[1]; pos[b + 2] = pt[2]; } }
      }
    });
    PC.put(dk, { pos: pos, steps: steps });
    }
    // the field: how far each point moved, eased in over the first stretch below the ear so the hair over the head
    // runs into the fall with no corner
    var mv = new Float64Array(3 * n);
    cols.forEach(function (K) { if (!K) return; for (r = 0; r < K.len; r++) { var e = sm(0, 0.15, r * S.DS), a = 3 * (K.first + r); for (q = 0; q < 3; q++) mv[a + q] = (pos[a + q] - start[a + q]) * e; } });
    SHEET = { key: key, sig: sig, cols: cols, ths: ths, start: start, mv: mv, n: n, steps: steps, ms: performance.now() - t0, fabric: f };
    return SHEET;
  }
  // the field at angle th round the head and length s down the hair (into out)
  function fieldAt(Sh, th, s, out) {
    var fc = (th + Math.PI) / (2 * Math.PI) * S.NC, c0 = Math.floor(fc), u = fc - c0, sd = sideOf(th);
    c0 = ((c0 % S.NC) + S.NC) % S.NC; var c1 = (c0 + 1) % S.NC;
    var K0 = sideOf(Sh.ths[c0]) === sd ? Sh.cols[c0] : null, K1 = sideOf(Sh.ths[c1]) === sd ? Sh.cols[c1] : null;
    out[0] = out[1] = out[2] = 0;
    if (!K0 && !K1) return out;
    if (!K0) u = 1; if (!K1) u = 0;
    [[K0, 1 - u], [K1, u]].forEach(function (e) {
      var K = e[0]; if (!K || !e[1]) return;
      var fr = Math.min(s / S.DS, K.len - 1), r0 = Math.min(Math.floor(fr), K.len - 2), v = fr - r0, a = 3 * (K.first + r0);
      for (var q = 0; q < 3; q++) out[q] += e[1] * lerp(Sh.mv[a + q], Sh.mv[a + 3 + q], v);
    });
    return out;
  }
  // the field at a point of the hair as modelled (for a lock laid over the cap): from the sheet's points nearest it
  function fieldNear(Sh, p, out) {
    var best = [], st = Sh.start, q, k;
    for (var i = 0; i < Sh.n; i++) {
      var d2 = (st[3 * i] - p[0]) * (st[3 * i] - p[0]) + (st[3 * i + 1] - p[1]) * (st[3 * i + 1] - p[1]) + (st[3 * i + 2] - p[2]) * (st[3 * i + 2] - p[2]);
      if (best.length < 4 || d2 < best[3][0]) { best.push([d2, i]); best.sort(function (a, b) { return a[0] - b[0]; }); if (best.length > 4) best.pop(); }
    }
    out[0] = out[1] = out[2] = 0;
    if (!best.length) return out;
    // (only from its own side of the shoulder: a lock is not carried half to the front and half behind)
    var sideAt = function (i) { return sideOf(Math.atan2(st[3 * i], -(st[3 * i + 1] - CY))); }, sd = sideAt(best[0][1]), wsum = 0;
    for (k = 0; k < best.length; k++) {
      if (sideAt(best[k][1]) !== sd) continue;
      var w = 1 / (best[k][0] + 1e-5); wsum += w;
      for (q = 0; q < 3; q++) out[q] += w * Sh.mv[3 * best[k][1] + q];
    }
    for (q = 0; q < 3; q++) out[q] /= wsum;
    return out;
  }
  // drape a path (head heights) whose waves ride on it: its smoothed copy says where on the sheet each point is, and
  // the path moves by as much as the sheet moved there
  function carry(P3) {
    var Sh = sheetFor(HAIR_STYLES[P.hairStyle], earClearance()), T = smoothPath(P3), o = [0, 0, 0];
    var M = T.map(function (t) { return fieldNear(Sh, t, o).slice(); }), n = M.length;
    // (evened out along the lock: taken point by point from the sheet's nearest points it steps, and a step is a kink)
    for (var pass = 0; pass < 40; pass++) {
      for (var q = 1; q < n - 1; q++) for (var c = 0; c < 3; c++) M[q][c] = 0.25 * M[q - 1][c] + 0.5 * M[q][c] + 0.25 * M[q + 1][c];
      if (n > 1) for (c = 0; c < 3; c++) M[n - 1][c] = 0.5 * (M[n - 1][c] + M[n - 2][c]);
    }
    return { pts: P3.map(function (p, q) { return [p[0] + M[q][0], p[1] + M[q][1], p[2] + M[q][2]]; }) };
  }
  // a lock laid over the hair (a list of [x, y, z]): its free part below the ear draped as the cap's
  function drapePath(pth) {
    var jr = 0, n = pth.length; while (jr < n - 1 && pth[jr][2] > 0.42) jr++;
    if (jr >= n - 3) return pth;
    var free = pth.slice(jr), k = Math.min(free.length - 1, Math.floor(free.length * 0.3)), p = free[k];
    var r = carry(free), pts = r.pts;
    // (a short lock that ends on the top of the shoulder lies out flat along it, its tip a stray spike off the cape:
    // it ends where it comes down onto the shoulder instead, its tip resting there)
    var m = pts.length;
    // (and a lock that rolls off the outside of the shoulder hangs out past the arm as a spike: it ends on the
    // shoulder too, where it would have gone over)
    for (var q = 8; q < m; q++) if (pts[q][2] < -0.1 && Math.abs(pts[q][0]) > 0.62) { m = q; break; }
    while (m > 8) {
      var a = pts[m - 4], b = pts[m - 1], dl = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) || 1;
      if (F(b[0], b[1], b[2]) < 0.1 && Math.abs(b[2] - a[2]) < 0.85 * dl && b[2] > -0.75) m--; else break;
    }
    return pth.slice(0, jr).concat(pts.slice(0, m));
  }
  function drape(th, C, ST, ear) {
    var a = Math.abs(th), NV = C.V.length, Pp = C.P;
    if (BUILDING || C.edge > 0.2) return;          // (bangs and face: they do not reach the body)
    // the free part: from where the hair leaves the head below the ear, down to its end
    var jr = 0; while (jr < NV - 1 && Pp[jr * 3 + 2] > 0.42) jr++;
    if (jr >= NV - 3) return;
    var n = NV - jr, X = [], L0 = [], R0 = [], arc = [0];
    for (var q = 0; q < n; q++) { var j = jr + q; X.push([Pp[j * 3], Pp[j * 3 + 1], Pp[j * 3 + 2]]); R0.push(X[q].slice()); }
    for (q = 1; q < n; q++) { L0.push(Math.hypot(X[q][0] - X[q - 1][0], X[q][1] - X[q - 1][1], X[q][2] - X[q - 1][2])); arc.push(arc[q - 1] + L0[q - 1]); }
    var total = arc[n - 1];
    // moved as the sheet moved at this angle and this far down it (the column's own waves ride along)
    var Sh = sheetFor(ST || HAIR_STYLES[P.hairStyle], ear || earClearance()), sArc = arcOf(smoothPath(X)), o = [0, 0, 0];
    // (where front and back hair part over the shoulder the cap is open: a gap, as between two locks)
    var part = sm(0.075, 0.03, Math.abs(a - S.SPLIT));
    for (q = 0; q < n; q++) { fieldAt(Sh, th, sArc[q], o); X[q][0] += o[0]; X[q][1] += o[1]; X[q][2] += o[2]; }
    if (!opt.locks) {
      // (moved only: the strands run along its length, the end cut out along it)
      for (q = 0; q < n; q++) {
        var jj = jr + q; Pp[jj * 3] = X[q][0]; Pp[jj * 3 + 1] = X[q][1]; Pp[jj * 3 + 2] = X[q][2];
        if (q > 0) C.U[jj * 2 + 1] = C.U[jr * 2 + 1] - arc[q] / 3.0;
        C.A[jj] = Math.min(C.A[jj], clamp((total - arc[q]) / C.tipLen, 0, 1)) * (1 - part * sm(0.1, 0.3, arc[q]));
      }
      return;
    }
    // the locks: strands come together toward the tip (the clump profile), the lock is lifted a little off its
    // neighbours and sways off the straight; each ends at its own length in a point
    var Lk = lockAt(th), f = (th - Lk.a0) / (Lk.a1 - Lk.a0), xc = 2 * f - 1, mid = 0.5 * (Lk.a0 + Lk.a1);
    var hangK = sm(0.9, 1.4, a);      // (the side hair in front of the ear clumps less: its locks are the framing locks over it)
    var endArc = total + Lk.len * hangK - 0.07 * Math.pow(Math.abs(xc), 1.6) * hangK;      // the lock's end: its middle longest
    var tipLen = C.tipLen;
    for (q = 0; q < n; q++) {
      var j2 = jr + q, s = arc[q] / total, cl = D.CLUMP * Math.pow(sm(0.2, 1, s), 1.3) * hangK;
      // turn the point round the body's axis toward the lock's middle (the strands gather), and lift the lock
      var rx = X[q][0], ry = X[q][1] - CY, rr = Math.hypot(rx, ry), an = Math.atan2(rx, -ry);
      var dA = (mid - th) * cl, out = (Lk.lift + 0.004 * Math.sin(Lk.ph) + D.ROUND * (0.4 - xc * xc)) * sm(0, 0.4, s) * hangK;      // (each lock rounded across, so the light rolls over it)
      an += dA + 0.025 * Lk.sway * Math.sin(Math.PI * s + Lk.ph) * sm(0, 0.3, s) * hangK;
      rr += out;
      X[q][0] = Math.sin(an) * rr; X[q][1] = CY - Math.cos(an) * rr;
      Pp[j2 * 3] = X[q][0]; Pp[j2 * 3 + 1] = X[q][1]; Pp[j2 * 3 + 2] = X[q][2];
      // the strands run down the hair along its length, not its height, so they do not stretch over the shoulder
      if (q > 0) C.U[j2 * 2 + 1] = C.U[jr * 2 + 1] - arc[q] / 3.0;
      // light: one lit band down each lock, a dark crease where two locks meet (deeper toward the ends, where they
      // part), and each lock its own tone
      var ax = Math.abs(xc), sIn = sm(0, 0.15, s), crease = D.CREASE * sm(0.55, 1, ax) * (0.4 + 0.6 * sm(0.1, 0.7, s)) * hangK * sIn;
      C.V[j2] *= lerp(1, Lk.tone, hangK * sIn) * (1 + D.BAND * (1 - ax * ax) * hangK * sIn) * (1 - crease);
      // its end: cut out along the length from the lock's own end, and toward the tip the lock's edges open into a
      // narrow V between it and the next (the gap where two clumps part)
      var aEnd = clamp((endArc - arc[q]) / tipLen, 0, 1), gap = D.GAP * sm(0.7, 1, ax) * sm(0.55, 1, s) * hangK;
      C.A[j2] = aEnd * (1 - gap) * (1 - part * sm(0.1, 0.3, arc[q]));
    }
  }
  // (a check view only: the body the hair rests on, in flat green)
  function bodyMesh() {
    var NA = DRAPE_ON === 'mannequin' ? 96 : 64, zs = [], Pp = [], I = [];
    for (var z = (DRAPE_ON === 'mannequin' ? 0.14 : BODY[0][0] - 0.001); z > (DRAPE_ON === 'mannequin' ? -2.39 : -1.8); z -= 0.02) zs.push(z);
    zs.forEach(function (z) { var Dm = dims(z); for (var a = 0; a < NA; a++) { var t = 2 * Math.PI * a / NA, cs = Math.cos(t), sn = Math.sin(t);
      if (DRAPE_ON === 'mannequin') { var rm = mannequinR(z, t); Pp.push(sn * rm * HH, z * HH, -(CY - cs * rm) * HH); continue; }
      var k = Math.pow(Math.pow(Math.abs(sn), 3) + Math.pow(Math.abs(cs), 3), -1 / 3), x = sn * k * Dm[0], y = CY - cs * k * (cs > 0 ? Dm[1] : Dm[2]);
      Pp.push(x * HH, z * HH, -y * HH); } });
    for (var r = 0; r < zs.length - 1; r++) for (var a2 = 0; a2 < NA; a2++) { var i0 = r * NA + a2, i1 = r * NA + (a2 + 1) % NA; I.push(i0, i1, i0 + NA, i1, i1 + NA, i0 + NA); }
    var g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(Pp, 3)); g.setIndex(I); g.computeVertexNormals();
    return new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: 0x4a5a3c, roughness: 0.9, side: THREE.DoubleSide }));
  }
  return { drape: drape, drapePath: drapePath, D: D, S: S, F: F, LOCKS: LOCKS, collide: collide, bodyMesh: bodyMesh, sheet: function () { return SHEET; } };
}
// the Ranger (blender/ranger/ranger.py): the neck under the jaw, the mantle from the collar to its hem, her back and
// sides below it (arms and all, as the hair hangs past them)
var RANGER_DRAPE = makeDrape([[0.06, 0.15, 0.13, 0.17], [-0.04, 0.2, 0.17, 0.22], [-0.093, 0.27, 0.27, 0.34], [-0.209, 0.43, 0.36, 0.41],
  [-0.337, 0.645, 0.44, 0.41], [-0.453, 0.814, 0.494, 0.41], [-0.57, 0.93, 0.53, 0.43], [-0.674, 0.994, 0.547, 0.44],
  [-0.767, 1.017, 0.552, 0.45], [-0.80, 0.98, 0.5, 0.39], [-1.1, 0.9, 0.48, 0.38], [-1.7, 0.82, 0.44, 0.33], [-2.4, 0.8, 0.44, 0.33]], { locks: true });
// the Warden (blender/warden/warden.py): the standing steel collar round her neck (its top under the jaw, highest
// at the nape), the cape over the shoulders from CAPE_RINGS, close behind her back (CAPE_BACK) down to the knees
var WARDEN_DRAPE = makeDrape([[0.14, 0.37, 0.33, 0.4], [0.05, 0.375, 0.35, 0.39], [-0.08, 0.37, 0.35, 0.38], [-0.209, 0.43, 0.36, 0.41],
  [-0.337, 0.645, 0.44, 0.41], [-0.453, 0.814, 0.494, 0.41], [-0.57, 0.93, 0.53, 0.42], [-0.674, 0.994, 0.547, 0.43],
  [-0.837, 1.035, 0.558, 0.43], [-1.07, 1.047, 0.564, 0.455], [-1.88, 1.06, 0.58, 0.48], [-3.0, 1.1, 0.6, 0.53]], {});
HAIR_STYLES.ranger.drape = RANGER_DRAPE.drape;
HAIR_STYLES.ranger.drapeBody = RANGER_DRAPE;
var DRAPE_SHOWN = null;
// (a check: the current style's sheet as last solved: its points, the steps it took to rest and the time)
window.__sheetInfo = function () { var ST = HAIR_STYLES[P.hairStyle], Sh = ST && ST.drapeBody && ST.drapeBody.sheet(); return Sh ? { points: Sh.n, steps: Sh.steps, ms: Math.round(Sh.ms), on: DRAPE_ON } : null; };
// (a check view only: the body the current style's hair rests on; window.__drapeBody(true) shows it)
window.__drapeBody = function (on) {
  if (DRAPE_SHOWN) { scene.remove(DRAPE_SHOWN); DRAPE_SHOWN = null; }
  var ST = HAIR_STYLES[P.hairStyle];
  if (on && ST && ST.drapeBody) { DRAPE_SHOWN = ST.drapeBody.bodyMesh(); scene.add(DRAPE_SHOWN); }
};
/* The Warden's long wavy hair (blender/warden/warden.py: hair_cap, cap_grooves, side_lock, drape_fall, fuse_hair):
   a centre parting with combed grooves over the cap, the side hair falling behind the cheeks over the ears to just
   above the shoulder, and the long back fall to -1.9 heads in seven uneven locks, waving below the jaw. */
(function () {
  var HL = [[0, 0.5], [0.2, 0.52], [0.48, 0.56], [0.72, 0.36], [1.0, 0.08], [1.25, -0.2]];
  function hairline(a) {        // the hairline's elevation from the skull centre (0, 0.06, 0.56), by |th|, as a height
    var k = 0; while (k < HL.length - 2 && HL[k + 1][0] < a) k++;
    var t = clamp((a - HL[k][0]) / (HL[k + 1][0] - HL[k][0]), 0, 1); t = t * t * (3 - 2 * t);
    return 0.56 + 0.42 * Math.sin(lerp(HL[k][1], HL[k + 1][1], t));
  }
  function edge(th) {
    var a = Math.abs(th);
    var e = lerp(hairline(Math.min(a, 1.25)), -0.49, sm(0.86, 1.12, a));                 // the face's opening, then the side hair
    var u = clamp((a - 1.75) / (Math.PI - 1.75), 0, 1);                                    // across the back fall, 0 its edge .. 1 the middle
    var lk = u * 3.5 + (th < 0 ? 0 : 0.5), f = Math.abs(lk - Math.round(lk)) * 2;       // seven locks across the fall
    var back = -1.75 - 0.15 * Math.pow(u, 1.5) - (0.1 + 0.05 * Math.sin(Math.round(lk) * 2.1)) * (1 - f * f);
    return lerp(e, back, sm(1.6, 2.15, a));
  }
  function depth(z, th, edge) {
    var a = Math.abs(th), d = 0.016 + 0.014 * sm(0.56, 0.95, z) + 0.04 * sm(0.6, 2.2, a) * sm(0.2, 0.6, z);
    d *= 0.5 + 0.5 * sm(edge, edge + 0.06, z);
    // the parting, fading out by the top of the head
    d -= 0.015 * Math.exp(-Math.pow(th / 0.085, 2)) * sm(0.93, 0.8, z) * sm(0.45, 0.65, z);
    // combed grooves round the front-to-back axis, gone over the ears and at the back
    var psi = Math.atan2(Math.sin(th), Math.max(0.05, z - 0.56) * 2.4);
    var g = (0.006 * Math.sin(10 * psi + 0.6) + 0.003 * Math.sin(24 * psi + 1.3)) * sm(0.62, 0.8, z);
    return Math.max(0.004, d + g * (1 - sm(1.2, 1.7, a) * sm(0.85, 0.7, z)) * sm(2.85, 2.6, a));
  }
  HAIR_STYLES.wavy = { name: 'Warden, wavy locks (straight fall)', edge: edge, depth: depth,
    drift: function (th) { return lerp(0.12, 0.035, sm(1.3, 2.3, Math.abs(th))); },
    // the waves, below the jaw only, out along the radius (model units for the period, as in fuse_hair)
    wave: function (z, th, rr) {
      var zm = z * HH, am = rr * th * HH;
      var w = 0.02 * Math.sin(0.95 * zm + 0.5 * am + 0.7 * Math.sin(0.33 * am)) + 0.005 * Math.sin(2.3 * zm - 0.8 * am + 1.1);
      return w * sm(0.17, -0.29, z);
    } };
})();
/* ---- the sprite bench's hairstyles (src/shared/presets/female-head.js HAIRSTYLES): Bob, Pixie, Ponytail, Bun, Braid
   and Princess, as HAIR_STYLES entries. Each one keeps the shell's build (every point is the scalp's own point,
   lifted by the style's depth, clamped clear of the ears, hanging below the skull) and changes only where the hair
   ends, how deep it lies and how fast it comes back in as it falls; the tied styles add their tail, knot or plaits as
   meshes laid on the hair's own surface, so all of it follows the face sliders. Bench heights are in sprite pixels
   above HEAD; one head height is 17 of them (the bangs' eye clearance, HEAD + 0.7, lands just over the creator's
   eye line). Paste after the ranger entry; it uses headPoint, OUT, earClearance, HAIR_NV, NECK, HH, sm, lerp, clamp,
   noise2 and THREE from the creator. ---- */
(function () {
  var TAU = Math.PI * 2;
  function Zpx(px) { return 0.5 + px / 17; }                     // bench pixels above HEAD -> head heights

  /* -- where the hair ends -- */
  // The bench's bang shapes (BANGS), in bench pixels: edge(t, s) the fringe's edge across the brow (t 0 at the middle
  // to 1 at the temple, s 0 on the parting side to 1 across), freq locks per radian, tip how deep the notches between
  // them are cut, jag how much the locks' lengths vary. The notches are cut at 0.4 of the bench's depth and every lock
  // ends in a rounded tip, so no lock comes to a point.
  var BANGS = {
    swept: { edge: function (t, s) { return 3.3 - 1.5 * s - 0.6 * t * t; }, freq: 7.5, tip: 0.9, jag: 0.7 },
    curtain: { edge: function (t) { return 4.3 - 2.3 * Math.pow(t, 0.8) + 0.8 * Math.max(0, 1 - t / 0.12); }, freq: 6, tip: 0.5, jag: 0.35 },
    choppy: { edge: function (t, s) { return 3.2 - 0.6 * s - 0.4 * t * t; }, freq: 6.5, tip: 1.9, jag: 1.3 },
    soft: { edge: function (t) { return 3.7 - 1.7 * Math.pow(t, 1.3) + 0.6 * Math.max(0, 1 - t / 0.12); }, freq: 6, tip: 0.55, jag: 0.3 },
    wispy: { edge: function (t, s) { return 3.6 - 0.4 * s - 0.6 * t * t; }, freq: 4.5, tip: 2.6, jag: 0.6 }
  };
  var FW = 0.95, EYE_CLEAR = Zpx(0.7);
  function fringe(th, b) {
    var t = Math.min(1, Math.abs(th) / FW), s = clamp((th + FW) / (2 * FW), 0, 1);
    var u = th * b.freq + 0.3, n = Math.round(u), f = Math.abs(u - n) * 2;                // f 0 at a lock's middle, 1 between two
    var len = 0.5 + 0.5 * Math.sin(n * 2.3);
    var px = b.edge(t, s) - 0.8 - 1.1 * Math.pow(t, 1.6) + 0.4 * (b.tip * f * f * (3 - 2 * f) - len * b.jag) * (1 - 0.7 * t);
    var z = Zpx(px);
    // over the eyes the tips may brush the brows but never reach the eyes
    return t < 0.8 && z < EYE_CLEAR ? EYE_CLEAR + (z - EYE_CLEAR) * 0.25 : z;
  }
  // tied back and the short crop: pulled up off the face, over the top of the ear (the ears reach z 0.585 and round
  // to th 1.94, so the arch stays above and behind them), then down behind the ear to the nape
  function tucked(th, b, arch, nape, front) {
    var a = Math.abs(th), e = fringe(th, b);
    e = lerp(e, front, sm(0.8, 1.15, a));                                    // the temples, in front of the ear
    e = lerp(e, arch, sm(1.2, 1.42, a));                                     // over the ear
    return lerp(e, nape, sm(2.05, 2.45, a));                                 // down behind it to the nape
  }
  // the hair's depth for the tied and cropped styles: thin and sleek, a little fuller over the crown and the back
  function sleek(top, back) {
    return function (z, th, edge) {
      var a = Math.abs(th), d = 0.009 + top * sm(0.5, 0.88, z) + back * sm(1.3, 2.6, a) * sm(0.3, 0.7, z);
      return d * (0.45 + 0.55 * sm(edge, edge + 0.05, z));
    };
  }

  // Hair that falls over the ears: the shell lifts any point that would cut into an ear to just outside it and then
  // adds the depth on top, which leaves a step round the ear. A style that covers the ears passes its depth through
  // this, so the hair's outside stays scalp + depth wherever that already clears the ear, and only just covers the
  // ear where it does not: the hair flows over the ear on its own volume.
  var EAR_C = { ears: null, c: null };
  function overEars(z, th, d) {
    if (EAR_C.ears !== EARS) { EAR_C.ears = EARS; EAR_C.c = earClearance(); }
    var zs = Math.max(z, NECK + 0.03); headPoint(zs, th);
    var r = Math.hypot(OUT[0], OUT[1] - 0.04), lifted = Math.max(r, EAR_C.c.at(OUT[2], th) + 0.012);
    return Math.max(0.006, r + d - lifted);
  }

  /* -- the hair's own surface, for laying the extras on it: buildHair's column at angle th, step for step -- */
  function Shell(ST) {
    var ear = earClearance(), cols = {};
    function column(th) {
      var key = Math.round(th * 400); if (cols[key]) return cols[key];
      th = key / 400;
      var NV = HAIR_NV, cx = 0.04, edge = ST.edge(th), drift = ST.drift(th), rmax = 0, zmax = 1, out = [], angHang = th;
      for (var j = 0; j < NV; j++) {
        var t = j / (NV - 1), z = 1.0 - (1.0 - edge) * (1 - Math.pow(1 - t, 1.4)), zs = Math.max(z, NECK + 0.03);
        headPoint(zs, th);
        var x = OUT[0], y = OUT[1], zz = OUT[2], r = Math.hypot(x, y - cx);
        r = Math.max(r, ear.at(zz, th) + 0.012);
        var d = ST.depth(z, th, edge), rr = r + d;
        if (z < 0.72) rr = Math.max(rr, rmax - drift * (zmax - z));
        if (rr >= rmax - drift * (zmax - z)) { rmax = rr; zmax = z; }
        if (ST.wave) rr += ST.wave(z, th, rr);
        var up = 0.7 * d * sm(0.8, 0.98, z), ang = r < 1e-6 ? th : Math.atan2(x, -(y - cx));
        if (z > 0.3) angHang = ang; else ang = angHang;
        var px = Math.sin(ang) * rr, py = cx - Math.cos(ang) * rr, pz = (z < NECK + 0.03 ? z : zz) + up;
        var endT = sm(edge + 0.12, edge, z) * sm(1.9, 2.2, Math.abs(th));
        px *= 1 - 0.12 * endT; py = cx + (py - cx) * (1 - 0.12 * endT);
        out.push([px, py, pz]);
      }
      return (cols[key] = out);
    }
    // the point of the hair's outside at angle th and height z (head units); below the hair's end, its end
    function at(th, z) {
      var c = column(th), i = 0;
      while (i < c.length - 2 && c[i + 1][2] > z) i++;
      var a = c[i], b = c[i + 1], k = clamp((a[2] - z) / Math.max(1e-6, a[2] - b[2]), 0, 1);
      return [lerp(a[0], b[0], k), lerp(a[1], b[1], k), lerp(a[2], b[2], k)];
    }
    // the outward normal there
    function normal(th, z) {
      var e = 0.01, p0 = at(th - e, z), p1 = at(th + e, z), q0 = at(th, z - e), q1 = at(th, z + e);
      var u = sub(p1, p0), v = sub(q1, q0), n = norm(cross(u, v)), p = at(th, z);
      if (n[0] * p[0] + n[1] * (p[1] - 0.04) < 0) n = scl(n, -1);
      return n;
    }
    return { at: at, normal: normal };
  }

  /* -- small vector helpers (head units: x across, y back, z up) -- */
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function scl(a, k) { return [a[0] * k, a[1] * k, a[2] * k]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function mixv(a, b, t) { return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]; }

  /* -- a tube along a path, its section an ellipse (rx across, ry out from the head), closed with rounded ends;
     out[i] is the way 'out' at each point (it sets which way the section's ry points) -- */
  /* The tube's UVs lay the shell's strand texture (hairTex: u once round the head, about 2.4 head heights of it; v
     three head heights down) along it: v runs down the tube, so its strands run the way the hair falls, and u round
     it at the same scale, each piece starting at its own place across the texture (seed). Its colours stay near 1,
     as the shell's do, with only the shade under it and at its ends. */
  var UV_ACROSS = 1 / 2.4, UV_DOWN = 1 / 3;
  function tube(pts, out, rx, ry, seed, sides) {
    var n = pts.length, S = sides || 14, S1 = S + 1, pos = [], col = [], uv = [], idx = [], al = [];
    // rounded ends: the section shrinks over the first and last few points
    function capK(i) { var e = Math.min(i, n - 1 - i), m = Math.min(4, Math.floor(n / 4)); return e >= m ? 1 : Math.sqrt(Math.max(0.04, 1 - Math.pow(1 - e / m, 2))); }
    var len = 0, u0 = (seed * 0.6180339) % 1;
    for (var i = 0; i < n; i++) {
      var T = norm(sub(pts[Math.min(n - 1, i + 1)], pts[Math.max(0, i - 1)]));
      var B = norm(sub(out[i], scl(T, dot(out[i], T)))), N = cross(T, B), k = capK(i);
      if (i) len += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]);
      var circ = Math.PI * (rx[i] + ry[i]);
      for (var s = 0; s < S1; s++) {          // (the last column repeats the first, so the texture closes round it)
        var w = TAU * s / S, p = add(pts[i], add(scl(N, Math.cos(w) * rx[i] * k), scl(B, Math.sin(w) * ry[i] * k)));
        pos.push(p[0] * HH, p[2] * HH, -p[1] * HH);
        var v = (0.9 + 0.1 * Math.sin(w)) * (0.84 + 0.16 * k);
        col.push(v, v, v); al.push(len);
        uv.push(u0 + (s / S) * Math.max(circ, 0.02) * UV_ACROSS * 3, 1 - clamp(len * UV_DOWN, 0, 1));
      }
    }
    for (i = 0; i < n - 1; i++) for (s = 0; s < S; s++) {
      var a = i * S1 + s, b = a + 1;
      idx.push(a, b, a + S1, b, b + S1, a + S1);
    }
    // the two ends, closed on their middle points
    [0, n - 1].forEach(function (i0, e) {
      var c = pos.length / 3; pos.push(pts[i0][0] * HH, pts[i0][2] * HH, -pts[i0][1] * HH); col.push(0.8, 0.8, 0.8); al.push(e ? len : 0); uv.push(u0, uv[i0 * S1 * 2 + 1]);
      for (var s2 = 0; s2 < S; s2++) { var a2 = i0 * S1 + s2, b2 = a2 + 1; if (e) idx.push(a2, c, b2); else idx.push(a2, b2, c); }
    });
    var geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.userData.along = al; geo.userData.len = len;      // (how far along the tube each point is: the creator cuts its end into strands)
    geo.setIndex(idx); geo.computeVertexNormals();
    return geo;
  }
  // every hair piece wears the shell's own material (strand texture and bump, from the hair tone); the leather is its own
  function mesh(geo, mat) {
    if (mat !== LEATHER && typeof hairShellMat !== 'undefined') mat = hairShellMat;
    var m = new THREE.Mesh(geo, mat); m.castShadow = true; m.receiveShadow = true; return m;
  }
  // resample a path evenly, with its 'out' directions and a width at each point
  function resample(pts, out, wid, step) {
    var L = [0], i; for (i = 1; i < pts.length; i++) L.push(L[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]));
    var total = L[L.length - 1], n = Math.max(2, Math.ceil(total / step) + 1), P = [], O = [], W = [], S = [];
    for (var k = 0, j = 0; k < n; k++) {
      var s = total * k / (n - 1); while (j < pts.length - 2 && L[j + 1] < s) j++;
      var t = clamp((s - L[j]) / Math.max(1e-9, L[j + 1] - L[j]), 0, 1);
      P.push(mixv(pts[j], pts[j + 1], t)); O.push(norm(mixv(out[j], out[j + 1], t))); W.push(lerp(wid[j], wid[j + 1], t)); S.push(s);
    }
    return { P: P, O: O, W: W, S: S, L: total };
  }
  /* -- a three-strand plait along a path: each strand weaves from side to side across the plait and over and under the
     others (sin of its phase across, sin of twice it in and out), so from any side it shows plump lobes crossing
     alternately, as a real plait does -- */
  function plait(pts, out, wid, mat, seed) {
    var R = resample(pts, out, wid, 0.004), meshes = [];
    for (var k = 0; k < 3; k++) {
      var P = [], O = [], rx = [], ry = [], ph = 0;
      for (var i = 0; i < R.P.length; i++) {
        var T = norm(sub(R.P[Math.min(R.P.length - 1, i + 1)], R.P[Math.max(0, i - 1)]));
        var B = norm(sub(R.O[i], scl(T, dot(R.O[i], T)))), N = cross(T, B), w = R.W[i];
        if (i) ph += (R.S[i] - R.S[i - 1]) / (1.7 * w) * TAU;                    // one full weave every 1.7 widths
        var q = ph + TAU * k / 3;
        P.push(add(R.P[i], add(scl(N, 0.27 * w * Math.sin(q)), scl(B, 0.15 * w * Math.sin(2 * q)))));
        O.push(B); rx.push(0.25 * w); ry.push(0.18 * w);
      }
      meshes.push(mesh(tube(P, O, rx, ry, seed + k * 5, 12), mat));
    }
    return meshes;
  }
  // a band tied round the hair: a short ring of hair-coloured cord about the path's direction at point c
  function tieBand(c, dir, out, r, mat) {
    var T = norm(dir), B = norm(sub(out, scl(T, dot(out, T)))), N = cross(T, B), P = [], O = [], rr = [];
    for (var i = 0; i <= 40; i++) { var w = TAU * i / 40; P.push(add(c, add(scl(N, Math.cos(w) * r), scl(B, Math.sin(w) * r)))); O.push(T); rr.push(0.017); }
    var geo = tube(P, O, rr, rr, 41, 8), col = geo.attributes.color;
    for (i = 0; i < col.count; i++) col.setXYZ(i, col.getX(i) * 0.55, col.getY(i) * 0.55, col.getZ(i) * 0.55);   // a darker cord
    return mesh(geo, mat);
  }
  // loose tufts at a tail's end: a few short strands of different lengths, splaying a little
  function tufts(end, down, across, out, w, mat, seed) {
    var meshes = [];
    [[-0.6, 0.07], [-0.2, 0.11], [0.2, 0.09], [0.55, 0.12], [0.85, 0.06]].forEach(function (d, i) {
      var p0 = add(end, scl(across, d[0] * w * 0.6)), P = [], O = [], rx = [], ry = [];
      for (var k = 0; k <= 10; k++) {
        var t = k / 10; P.push(add(p0, add(scl(down, d[1] * t), scl(across, d[0] * w * 0.25 * t * t))));
        O.push(out); rx.push(w * 0.2 * (1 - 0.8 * t)); ry.push(w * 0.14 * (1 - 0.8 * t));
      }
      meshes.push(mesh(tube(P, O, rx, ry, seed + i, 8), mat));
    });
    return meshes;
  }

  /* ============================== the styles ============================== */
  var back = function (lo, hi) { return function (th) { return lerp(lo, hi, sm(1.4, 2.3, Math.abs(th))); }; };

  /* Bob: chin length, a soft wave, and long side-swept bangs from a deep side part (the reference: a chin-length
     bob whose ends turn softly under and kick out, the bangs sliding across the forehead from the part and merging
     into the side hair at the cheek). Built in layers (docs/hair-building-guide.md): the cap is the opaque base, with
     a groove along the part and the hair lifted away from it; over it every lock is one piece from its root on the
     part line (or the crown, at the back) to its end, combed away from the part at right angles, hanging straight
     past the ears and waving gently from there down, a little under, then out at the tip. The bangs are two
     staggered layers of locks rooted along the front of the part, lifting off it in a C, sliding down across the
     forehead to the far brow and on down the temple onto the side hair. The part is on the left of the screen
     (th < 0), as on the bench. */
  var BOB = { PX: -0.33 };      // the part line: where the scalp's direction from the skull's centre has this x
  function bobLen(th) { var a = Math.abs(th); return lerp(-0.1, -0.035, sm(1.1, 2.6, a)) + 0.006 * Math.sin(th * 5 + 0.5); }      // where the locks end (a touch longer in front)
  function bobHairline(a) { return 0.77 - 0.06 * sm(0.2, 0.6, a) - 0.1 * sm(0.6, 0.95, a); }
  function bobEdge(th) { var a = Math.abs(th); return lerp(bobHairline(Math.min(a, 1)), bobLen(th) + 0.07, sm(0.78, 1.0, a)); }      // (the cap ends above the locks, so the outline is theirs)
  // the bell of the sides (the reference's flow lines): close at the temple, flaring out below the cheekbone to its
  // widest at about mouth height, then curving back in over the last stretch so the ends turn under toward the jaw.
  // Fullest at the sides, a little less at the back; none over the face.
  function bobFlare(z, th) {
    var a = Math.abs(th), e = bobLen(th), k = sm(0.95, 1.3, a) * lerp(1, 0.6, sm(1.9, 2.6, a));
    return k * (0.065 * sm(e + 0.66, e + 0.34, z) - 0.115 * Math.pow(sm(e + 0.32, e - 0.02, z), 1.4));
  }
  HAIR_STYLES.bob = { name: 'Bob (side-swept bangs, soft wave)',
    edge: bobEdge, wave: function (z, th) { return bobFlare(z, th); },
    depth: function (z, th, edge) {
      var a = Math.abs(th), full = lerp(0.035, 0.055, sm(0.9, 1.4, a));
      var d = 0.01 + 0.012 * sm(0.55, 0.85, z) + full * sm(0.92, 0.5, z);
      // the part: a narrow groove along the line, and the hair lifted away from it on both sides (more on the far side,
      // where it is combed over the top)
      headPoint(Math.max(z, NECK + 0.03), th);
      var v = norm(sub([OUT[0], OUT[1], OUT[2]], RG.HC)), dx = v[0] - BOB.PX, on = sm(0.72, 0.84, z) * (1 - sm(0.15, 0.45, v[1]));
      d += on * (-0.008 * Math.exp(-Math.pow(dx / 0.03, 2)) + 0.012 * sm(0.0, 0.08, dx) * Math.exp(-Math.pow((dx - 0.25) / 0.25, 2)) + 0.005 * sm(0.0, -0.08, dx));
      d *= 0.55 + 0.45 * sm(edge, edge + 0.06, z);
      return overEars(z, th, Math.max(0.004, d));
    },
    drift: back(0.12, 0.08) };
  HAIR_STYLES.bob.extras = function (mat) { return bobLocks(mat); };
  function bobLocks(mat) {
    var ST = HAIR_STYLES.bob, list = [];
    // the hair's outside, carried on below the cap's end (the locks hang past it)
    var sh = Shell({ edge: function (th) { return Math.min(ST.edge(th), bobLen(th) - 0.12); }, depth: ST.depth, drift: ST.drift, wave: ST.wave });
    function hash1(k) { var r = Math.sin(k * 127.1 + 311.7) * 43758.5453; return r - Math.floor(r); }
    // (th, el) on the part line, psi along it from the front (0) over the top (pi/2) toward the back
    function partAt(psi) { var R = Math.sqrt(1 - BOB.PX * BOB.PX), dy = -Math.cos(psi) * R, dz = Math.sin(psi) * R; return [Math.atan2(BOB.PX, -dy), Math.asin(dz)]; }
    function zth(th, el) { var p = onScalp(rgDir(th, el), 0); return [Math.atan2(p[0], -(p[1] - 0.04)), p[2]]; }
    // a knot: { s: [th, el, lift] } on the scalp (the cap's depth added over the cap, none over the skin), or
    // { c: [th, z, lift] } on the hair's outside; lifts in rogue units
    function knot(k) {
      if (k.s) {
        var d = rgDir(k.s[0], k.s[1]), p0 = onScalp(d, 0), th = Math.atan2(p0[0], -(p0[1] - 0.04)), e = ST.edge(th);
        return onScalp(d, (p0[2] >= e ? ST.depth(Math.min(1, p0[2]), th, e) : 0) + k.s[2] / 8.6);
      }
      return add(sh.at(k.c[0], k.c[1]), scl(sh.normal(k.c[0], k.c[1]), k.c[2] / 8.6));
    }
    // (catmull gives each knot span the same number of points, so a run of close knots crowds them: even them out
    // along the length, so the strands' fades and the check's thirds are measured along the hair)
    function even(pth, N) {
      var L = [0];
      for (var q = 1; q < pth.length; q++) L.push(L[q - 1] + Math.hypot(pth[q][0] - pth[q - 1][0], pth[q][1] - pth[q - 1][1], pth[q][2] - pth[q - 1][2]));
      var out = [], j = 0, tot = L[L.length - 1];
      for (var i = 0; i < N; i++) {
        var l = tot * i / (N - 1); while (j < L.length - 2 && L[j + 1] < l) j++;
        out.push(mixv(pth[j], pth[j + 1], clamp((l - L[j]) / Math.max(1e-9, L[j + 1] - L[j]), 0, 1)));
      }
      return out;
    }
    function smooth(pth, passes) {      // (rounds the joints between the run over the head and the hang: no kink at the turn)
      for (var k = 0; k < passes; k++) for (var q = 1; q < pth.length - 1; q++) pth[q] = scl(add(add(pth[q - 1], pth[q + 1]), scl(pth[q], 2)), 0.25);
      return pth;
    }
    function axes(pth) {
      var O = [];
      for (var q = 0; q < pth.length; q++) {
        var Tq = norm(sub(pth[Math.min(pth.length - 1, q + 1)], pth[Math.max(0, q - 1)])), nr = norm(sub(pth[q], RG.HC));
        O.push(norm(cross(norm(cross(Tq, nr)), Tq)));
      }
      return O;
    }
    // one hanging lock: knots from its root, then down its column th to its end; o: { end, w, tone, seed, ns, phase, flick, lift }
    function lock(lead, th, o) {
      var lift = o.lift, K = lead.slice();
      [0.5, 0.3, 0.12, o.end + 0.05, o.end].forEach(function (z, i) { if (z < K[K.length - 1].c[1] - 0.06 || !K[K.length - 1].c) K.push({ c: [th, z, lift * (i < 3 ? 1 : 0.85)] }); });
      var pth = even(smooth(even(catmull(K.map(knot), 160), 90), 12), 90), band = [], n = pth.length;
      // the wave below the ears (out-and-in a quarter turn behind the side to side, so the lock winds a little), and
      // the ends: a little under, then kicking out and up at the tip
      var lam = 0.55 * (0.9 + 0.2 * hash1(o.seed + 3));
      for (var q = 0; q < n; q++) {
        var p = pth[q], z = p[2], W = sm(0.4, 0.12, z), ph = 2 * Math.PI * (0.4 - z) / lam + o.phase;
        var rad = norm([p[0], p[1] - 0.04, 0]), lat = [-rad[1], rad[0], 0];
        var s = clamp((z - o.end) / 0.24, 0, 1), fk = o.flick;
        var dR = 0.018 * W * Math.cos(ph) + 0.014 * (fk - 0.9) * Math.pow(sm(0.4, 0.0, s), 1.5);      // (the ends follow the bell's turn under; a few kick out a little, most tuck in)
        var dL = 0.035 * W * Math.sin(ph) + 0.02 * (o.kick || 0) * sm(0.45, 0.0, s);
        pth[q] = [p[0] + rad[0] * dR + lat[0] * dL, p[1] + rad[1] * dR + lat[1] * dL, z + 0.016 * fk * Math.pow(sm(0.4, 0.0, s), 2)];
        band.push(Math.cos(ph) * W);
      }
      var O = axes(pth), w0 = o.w;
      function wAt(u) { return w0 * (0.5 + 0.5 * sm(0, 0.18, u)) * (1 - 0.7 * sm(0.75, 1, u)); }      // (every lock starts narrow and fans out, so the part and the crown read as a line and a whorl, not a row of blocks; started as points they stood up as tufts along the part)
      var k0 = list.length;
      hairClump(pth, O, wAt, o.ns, o.seed, o.tone, mat, list, { tipLen: 0.22, rootLen: 0.2, stagger: 0.18, spread: 0.2 });
      // light over the crests of the wave, darker in its troughs and where the end turns under
      for (var m = k0; m < list.length; m++) {
        var g = list[m].geometry, c = g.attributes.color;
        for (var v2 = 0; v2 < c.count; v2++) {
          var i = Math.min(band.length - 1, Math.floor(v2 / 9)), b = band[i], kk = b > 0 ? 1 + 0.18 * b : 1 + 0.32 * b;
          c.setXYZ(v2, c.getX(v2) * kk, c.getY(v2) * kk, c.getZ(v2) * kk);
        }
      }
    }
    // the run from a root r (th, z) over the head and down the column th: a curve from the root that arrives at the
    // column going straight down (through a control point above it on the column), laid back onto the hair. (Paths
    // interpolated in angle and height bend sharply near the crown; a straight line across the back turns down in a kink.)
    function leadIn(r, th, lift, ly) {
      var A = sh.at(r[0], r[1]), zc = Math.min(r[1] - 0.04, 0.88), C = sh.at(th, zc), B = sh.at(th, 0.55), out = [];
      for (var q = 0; q <= 8; q++) {
        var u = q / 8, p = add(add(scl(A, (1 - u) * (1 - u)), scl(C, 2 * u * (1 - u))), scl(B, u * u)), lf = 0.05 + (lift - 0.05) * sm(0.1, 0.6, u);      // (flat to the head over the top: lifted there, the locks stood up in tufts along the part)
        // (laid back onto the hair along its direction from the skull's centre, which holds over the crown; lower
        // down, onto the hair's own outside, which clears the ears)
        var d = norm(sub(p, RG.HC)), el = Math.asin(clamp(d[2], -1, 1)), tq = Math.atan2(d[0], -d[1]), sp = onScalp(d, 0);
        if (q < 8 && sp[2] > 0.74) out.push({ s: [tq, el, lf] });
        else out.push({ c: [q === 8 ? th : Math.atan2(sp[0], -(sp[1] - 0.04)), q === 8 ? 0.55 : sp[2], lf] });
      }
      return out;
    }
    // the head of hair: a darker under layer and a top layer in its gaps, out of step with it; the side locks rooted
    // on the part line and combed away from it at right angles, the back ones from the crown
    for (var ly = 0; ly < 2; ly++) {
      var NT = ly ? 20 : 26;
      for (var i = 0; i < NT; i++) {
        var f = (i + (ly ? 0 : 0.5)) / NT, k = i + 40 * ly, th = -2 * Math.PI * f + Math.PI * 0.68 + 0.04 * (hash1(k) - 0.5);      // (round from the near side of the face, past the back, to the far side)
        th = Math.atan2(Math.sin(th), Math.cos(th));
        var a = Math.abs(th);
        if (a < 0.98) continue;
        var lift = ly ? 0.07 : 0.12, lead;
        if (a < 1.85) {
          // rooted on the part: the front ones near the hairline, those further round further back along it
          var pr = partAt(lerp(th < 0 ? 0.88 : 1.0, 1.55, sm(0.98, 1.85, a))), r = zth(pr[0], pr[1]);
          lead = leadIn(r, th, lift, ly);
        } else {
          // (the back: from the crown, where the part ends, radiating down; rooted on the cap a little apart)
          var cr = zth(-2.75 + 0.35 * (hash1(k + 9) - 0.5), 1.2 - 0.06 * hash1(k + 21));      // (the crown, just behind where the part ends)
          lead = leadIn(cr, th, lift, 1);
        }
        lock(lead, th, { end: bobLen(th) + 0.06 * (hash1(k + 7) - 0.5) + (ly ? 0.02 : 0), lift: lift, w: (ly ? 0.11 : 0.075) * (0.9 + 0.2 * hash1(k + 5)),
          tone: (ly ? 0.74 : 1) * (0.95 + 0.1 * hash1(k + 19)), seed: 1600 + k * 3, ns: ly ? 7 : 8,
          phase: i * 0.8 + ly * 2.4 + 1.4 * hash1(k + 13), flick: 0.6 + 0.7 * hash1(k + 11), kick: (hash1(k + 17) - 0.5) * 1.6 });
      }
    }
    // the bangs: rooted along the front of the part, lifting off it, sliding down across the forehead (high over the
    // near brow, down to the far brow), down the far temple and onto the side hair at the cheek. Two staggered layers,
    // the lower locks shorter and lower; each lock a clump over a sheer layer, so no skin shows between them.
    // (elevations from the skull's centre: the brow is at about 0.05, the hairline at about 0.45)
    function elFull(th) { return th < 0 ? lerp(0.14, 0.4, sm(0, -0.32, th)) : lerp(0.14, 0.05, sm(0, 0.5, th)) - 0.16 * sm(0.66, 0.9, th); }      // (the full-depth fringe's lower edge, over the far brow)
    // (the fringe cut to half its depth: the lower edge halfway up the old band, so the brows and more of the forehead
    // show, and the bangs still come down the far temple to the side hair)
    function elLow(th) { return lerp(elFull(th), elHigh(th), 0.5) - 0.1 * sm(0.6, 0.9, th); }
    function elHigh(th) { return th < 0 ? lerp(0.5, 0.78, sm(0, -0.45, th)) : lerp(0.5, 0.22, sm(0, 0.9, th)); }
    var NB = 5;      // (fewer locks across the shallower band)
    for (var lb = 0; lb < 2; lb++) for (var j = 0; j < NB; j++) {
      var t = (j + 0.5 * lb) / (NB - 0.5), jit = 0.025 * (hash1(j * 7 + lb * 31) - 0.5), pr2 = partAt(lerp(0.8, 1.2, t)), th0 = pr2[0];
      var hl = function (th) { return lerp(elLow(th), elHigh(th), t) + jit; }, up = 0.08 * t + (lb ? 0 : 0.06);
      // (lift at the root, rising over the first stretch: a jump straight off the part is a kink)
      var K = [{ s: [th0, pr2[1], 0.05] }, { s: [th0 + 0.07, lerp(pr2[1], hl(th0 + 0.07), 0.3), 0.1 + 0.5 * up] }, { s: [th0 + 0.17, lerp(pr2[1], hl(th0 + 0.17), 0.65), 0.26 + up] }];
      [-0.15, 0.1, 0.42, 0.74].forEach(function (x, q) { if (x > th0 + 0.26) K.push({ s: [x, hl(x), [0.5, 0.48, 0.32, 0.1][q] + up * 0.6] }); });
      // (then onto the side hair, where it lies on the hair's own surface; ended on the cheek in front of it, it stood off the face)
      var thE = lerp(1.14, 1.4, t) + 0.03 * (hash1(j + 3 + lb * 11) - 0.5), zE = lerp(0.2, 0.34, t) + 0.05 * (hash1(j + 5 + lb * 13) - 0.5);
      K.push({ c: [lerp(1.0, 1.2, t), lerp(0.46, 0.52, t), 0.2] }, { c: [lerp(1.08, 1.3, t), lerp(0.34, 0.43, t), 0.18] }, { c: [thE, zE, 0.14] });
      var pth = even(smooth(even(catmull(K.map(knot), 128), 64), 6), 64), O = axes(pth), w0 = lerp(0.48, 0.4, t), tone = 1.03 - 0.03 * ((j * 3 + lb) % 3);
      if (window.DBG && DBG.flat) tone = lb ? 1.8 : 0.45;
      list.push(hairVeil(pth.slice(Math.round(0.15 * pth.length), Math.round(0.62 * pth.length)), function (u) { return w0 * 1.3 / 8.6; }, tone, 0.3 + 0.05 * j, 0.6));      // (over the forehead only: over the hair it shows as a smooth band)
      hairClump(pth, O, function (u) { return w0 * (0.2 + 0.8 * sm(0, 0.25, u)) * (1 - 0.5 * sm(0.7, 1, u)) / 8.6; }, 9, 2700 + j * 4 + lb * 2, tone, mat, list, { tipLen: 0.26, stagger: 0.22, rootLen: 0.06, spread: 0.6 });
    }
    return list;
  }

  /* Pixie: a short crop with choppy bangs, full and textured on top, close at the sides and nape, a sideburn in
     front of the ear and the ear left clear. */
  HAIR_STYLES.pixie = { name: 'Pixie (choppy bangs)',
    edge: function (th) {
      var a = Math.abs(th), e = fringe(th, BANGS.choppy);
      e = lerp(e, 0.43 + 0.04 * sm(1.1, 1.3, a), sm(0.8, 1.12, a));          // down to a sideburn before the ear
      e = lerp(e, 0.625, sm(1.28, 1.44, a));                                 // up over the ear
      e = lerp(e, 0.09 - 0.022 * (0.5 + 0.5 * Math.sin(a * 15)), sm(2.0, 2.4, a)); // the nape, cut in short clumps
      return e;
    },
    depth: function (z, th, edge) {
      var d = 0.01 + 0.03 * sm(0.5, 0.92, z) * (1 + 0.3 * noise2(th * 5, z * 6, 11));
      return d * (0.5 + 0.5 * sm(edge, edge + 0.05, z));
    },
    drift: function () { return 0.55; } };

  /* Ponytail: the rogue's (blender/rogue/rogue.py, PR 22), rebuilt on the creator's shell. Pulled back from the face
     with no fringe: a natural hairline (a little lower at the middle of the brow, receding at the temple corners,
     down in front of the ear), parted at PART and swept back to a high tie at the back of the crown, where the hair
     is gathered into a mound so the tail grows out of the head. Combed grooves at frequencies 6, 15 and 33 run from
     the hairline back to the tie; the edge thins into the skin with no rim; single strands leave the skin along the
     hairline, with a few fine baby hairs below it. The tail is a bundle of nine clumps, each with its own tone, over
     a slimmer body, twisting a little as it falls and parting toward the end; a leather thong is wound three times
     round its root; three side locks slip out at each temple and fall in front of the ear to the cheekbone. Over
     the ear the hairline arches clear of it (the rogue's base head has no ears; the creator's do).
     Rogue units are model units (the head is 8.6 of them), so lengths below are its numbers / 8.6. */
  var RG = { HC: [0, 0.5 / 8.6, 4.8 / 8.6], TIE_EL: 0.55, PART: -0.34, MOUND: 0.6 / 8.6 };
  RG.A = [0, Math.cos(RG.TIE_EL), Math.sin(RG.TIE_EL)];                         // toward the tie: back and up
  RG.E2 = [0, RG.A[2], -RG.A[1]];                                               // A x (1, 0, 0)
  var RG_HAIRLINE = smoothCurve([[0.0, 0.49], [0.3, 0.5], [0.6, 0.47], [0.85, 0.34], [1.06, 0.1], [1.25, -0.2], [1.5, -0.52],      // (one soft oval: no step at the temple corners)
    [1.8, -0.76], [2.1, -0.82], [2.6, -0.82], [Math.PI, -0.8]]);
  function wrapA(a) { return Math.atan2(Math.sin(a), Math.cos(a)); }
  // the rogue's direction from the skull's centre (th from the front, el up from level), in creator coordinates
  // (the rogue's th runs the other way round: x = -sin th there)
  function rgDir(th, el) { return [Math.sin(th) * Math.cos(el), -Math.cos(th) * Math.cos(el), Math.sin(el)]; }
  // where that direction meets the scalp, lifted by lift
  function onScalp(d, lift) {
    var lo = 0.02, hi = 0.9;
    for (var k = 0; k < 18; k++) {
      var mid = (lo + hi) / 2, p = add(RG.HC, scl(d, mid)), th = Math.atan2(p[0], -(p[1] - 0.04));
      headPoint(clamp(p[2], NECK + 0.03, 1), th);
      if (p[2] < 1 && Math.hypot(p[0], p[1] - 0.04) < Math.hypot(OUT[0], OUT[1] - 0.04)) lo = mid; else hi = mid;
    }
    return add(RG.HC, scl(d, lo + (lift || 0)));
  }
  var RG_EDGE = {};
  // (a living hairline: a soft widow's peak and a few low, uneven swells and dips along it, fading out at the temples)
  function rgWave(th) {
    var a = Math.abs(th), f = 1 - sm(0.9, 1.25, a);
    return f * (0.008 * Math.sin(4.1 * th + 0.9) + 0.012 * Math.sin(9.7 * th + 0.9) + 0.006 * Math.sin(19.3 * th + 2.1));      // (a cut fringe: one clean line, only the faintest swell)
  }
  // (her fringe: swept off the parting, short at the part and falling longer across the brow to the far temple, then
  // lifting back into the temple; on the near side of the part a short fall that rounds off quickly)
  function rgSweep(th) { return 0; }      // (the fringe is no longer a lowered edge: see BANGS, shaped locks laid over the hairline)





  function rogueEdge(th) {
    var key = Math.round(th * 1000); if (RG_EDGE.ears !== EARS || RG_EDGE.v !== P.jawWidth + '|' + P.cheekWidth + '|' + P.chinTaper) RG_EDGE = { ears: EARS, v: P.jawWidth + '|' + P.cheekWidth + '|' + P.chinTaper };
    if (RG_EDGE[key] != null) return RG_EDGE[key];
    var a = Math.abs(th), near = Math.exp(-Math.pow(wrapA(-th - RG.PART) / 0.06, 2));
    var front = onScalp(rgDir(-th, RG_HAIRLINE(Math.min(a, 1.25)) + rgWave(th) * (1 - 0.8 * Math.exp(-Math.pow(wrapA(-th - RG.PART) / 0.3, 2))) + rgSweep(th)))[2];      // the rogue's hairline, on this head
    var e = lerp(front, 0.5, sm(1.25, 1.36, a));
    e = lerp(e, 0.585, sm(1.36, 1.46, a));      // arched close over the ear (higher left a bald band between the cut edge and the ear)
    e = lerp(e, 0.3, sm(1.08, 1.2, a) * (1 - sm(1.44, 1.52, a)));      // (down in front of the ear to the jaw, like a sideburn: bare skin there read as a bald patch)
    e = lerp(e, onScalp(rgDir(Math.PI, -0.81))[2], sm(1.64, 1.95, a));      // down close behind it to the nape (no bare patch behind the ear)
    return (RG_EDGE[key] = e);
  }
  function rogueDepth(z, th, edge) {
    headPoint(Math.max(z, NECK + 0.03), th);
    var d = norm(sub([OUT[0], OUT[1], OUT[2]], RG.HC)), t = clamp((z - edge) / Math.max(0.05, 1 - edge), 0, 1);
    var ek = sm(0, 0.45, t), ang = Math.acos(clamp(dot(d, RG.A), -1, 1)), mound = RG.MOUND * Math.exp(-Math.pow(ang / 0.36, 2));
    var front = 1 - sm(0.15, 0.55, t), dp = wrapA(-th - RG.PART), near = Math.exp(-Math.pow(dp / 0.06, 2));
    var part = -0.13 / 8.6 * near * front * ek;
    var big = sm(0, 0.12, dp) * Math.exp(-Math.pow((dp - 0.45) / 0.6, 2)), swell = 0.16 / 8.6 * big * front * sm(0.08, 0.45, t);
    var fa = Math.atan2(d[0], -dot(d, RG.E2));
    var combed = ((0.055 * Math.sin(6 * fa + 0.6) + 0.03 * Math.sin(15 * fa + 1.3)) * ek + 0.018 * Math.sin(33 * fa + 0.2) * sm(0, 0.08, t)) / 8.6 * (1 - mound / RG.MOUND);
    // (not a helmet: the hair lies close at the temples and over the ears, and the volume sits up on the crown)
    var a = Math.abs(th), sides = sm(0.65, 1.15, a) * (1 - sm(1.9, 2.4, a)) * (1 - sm(0.75, 0.95, z));
    var crown = 0.1 / 8.6 * sm(0.8, 0.95, z) * ek;
    var lift = 0.0 * (1 - sm(0.8, 1.25, a)) * sm(0.0, 0.08, t) * (1 - sm(0.3, 0.6, t));      // (the bangs stand a little off the brow, as cut bangs do, instead of lying painted on)
    return Math.max(0.0015, ((0.02 + ek * (0.12 + 0.12 * Math.max(0, d[2]))) / 8.6 + mound * ek + combed + part + swell) * (1 - 0.5 * sides) + crown + lift);
  }
  function catmull(knots, samples) {
    var out = [], n = knots.length;
    for (var i = 0; i < n - 1; i++) {
      var p0 = knots[Math.max(0, i - 1)], p1 = knots[i], p2 = knots[i + 1], p3 = knots[Math.min(n - 1, i + 2)], m = Math.ceil(samples / (n - 1));
      for (var k = 0; k < m; k++) {
        var t = k / m, t2 = t * t, t3 = t2 * t;
        out.push([0, 1, 2].map(function (c) { return 0.5 * (2 * p1[c] + (-p0[c] + p2[c]) * t + (2 * p0[c] - 5 * p1[c] + 4 * p2[c] - p3[c]) * t2 + (-p0[c] + 3 * p1[c] - 3 * p2[c] + p3[c]) * t3); }));
      }
    }
    out.push(knots[n - 1].slice()); return out;
  }
  function profile(table, x) {           // the rogue's _profile: cosine steps between (x, value) knots, x rising
    if (x <= table[0][0]) return table[0][1];
    for (var i = 0; i < table.length - 1; i++) if (x <= table[i + 1][0]) { var t = (x - table[i][0]) / (table[i + 1][0] - table[i][0]); return lerp(table[i][1], table[i + 1][1], (1 - Math.cos(Math.PI * t)) / 2); }
    return table[table.length - 1][1];
  }
  var TAIL_R = [[0.0, 0.72], [0.05, 0.66], [0.08, 0.66], [0.14, 1.3], [0.24, 1.75], [0.5, 1.7], [0.75, 1.4], [0.9, 0.9], [0.97, 0.4], [1.0, 0.08]];
  function tailR(s) { var r = profile(TAIL_R, s) / 8.6; return [r, 0.62 * r]; }
  // (angle round the tail, how far out from its middle, size, length, tone)
  var CLUMPS = [[0.15, 0.52, 1.0, 1.0, 1.0], [0.95, 0.56, 0.9, 0.93, 0.84], [1.75, 0.5, 1.05, 0.97, 1.12], [2.45, 0.55, 0.85, 0.88, 0.92],
    [3.2, 0.52, 1.0, 0.99, 1.06], [3.95, 0.56, 0.9, 0.91, 0.86], [4.7, 0.5, 1.05, 0.96, 1.14], [5.5, 0.55, 0.9, 0.9, 0.95], [0.0, 0.0, 0.95, 0.94, 1.02]];
  // (th, el) knots of each side lock, its half-width at the root and at the tip (rogue units)
  // the face-framing section at each side: a curtain of long locks from the temple to the jaw, overlapping so the side
  // of the face is filled; the front ones longest, stepping shorter and further back toward the ear
  var WISPS = [];
  (function () {
    for (var i = 0; i < 5; i++) {
      var t = i / 4, r = 0.46 + 0.36 * t, a = 0.66 + 0.3 * t, end = -1.12 + 0.32 * t;
      WISPS.push([[[r, 0.82], [lerp(r, a, 0.45), 0.5], [a, 0.22], [a + 0.08, -0.08], [a + 0.1, lerp(-0.08, end, 0.4)], [a + 0.08, lerp(-0.08, end, 0.75)], [a + 0.04, end]], 0.3, 0.1]);
    }
  })();
  /* a side lock that has left the head falls under its own weight: below the ear it keeps the distance from the head's axis
     it had there, so it hangs straight down past the jaw instead of following the jaw in toward the chin (on a narrow, tapered
     face it was drawn in against the chin and neck) */
  function hangDown(path) {
    var hc = RG.HC, z0 = 0.36, ref = null, out = [];
    path.forEach(function (p) { if (ref === null && p[2] <= z0) ref = Math.hypot(p[0] - hc[0], p[1] - hc[1]); });
    if (ref === null) return path;
    path.forEach(function (p) {
      var rad = Math.hypot(p[0] - hc[0], p[1] - hc[1]), b = 0.9 * sm(z0, z0 - 0.12, p[2]), k = rad > 1e-6 ? lerp(rad, Math.max(rad, ref), b) / rad : 1;
      out.push([hc[0] + (p[0] - hc[0]) * k, hc[1] + (p[1] - hc[1]) * k, p[2]]);
    });
    return out;
  }
  function tint(geo, k) { var c = geo.attributes.color; for (var i = 0; i < c.count; i++) c.setXYZ(i, c.getX(i) * k, c.getY(i) * k, c.getZ(i) * k); return geo; }
  var LEATHER = null, HAIR_VEIL_MAT = null, RG_FULL = false;      // (RG_FULL: the full-fringe variant, see ponytailFull)
  function P_HAIR() { return P.hairTone; }
  function P_SKIN() { return P.skinTone; }
  // a sheer wash of hair laid under a clump of strands: a ribbon along the clump's path, soft across its width,
  // fading in at the root and out before the strands end, so the gaps between strands show hair, not bare skin.
  // (warmer than the hair: over skin a sheer brown otherwise mixes to grey; the blending keeps the canvas alpha,
  // otherwise the page shows through pale)
  function hairVeil(cp, halfAt, tone, uo, opac) {
    var n = cp.length, P = [], C = [], U = [], I = [], NA = 9, VT = new THREE.Color(P_HAIR()).multiplyScalar(0.9), op = opac || 0.85;
    for (var q = 0; q < n; q++) {
      var Tq = norm(sub(cp[Math.min(n - 1, q + 1)], cp[Math.max(0, q - 1)])), nr = norm(sub(cp[q], RG.HC)), ax = norm(cross(Tq, nr));
      var u = q / (n - 1), half = halfAt(u), fade = sm(0, 0.15, u) * (1 - sm(0.78, 1, u));
      for (var a = 0; a < NA; a++) {
        var x = a / (NA - 1) * 2 - 1, p = add(cp[q], scl(ax, x * half));
        P.push(p[0] * HH, p[2] * HH, -p[1] * HH);
        C.push(VT.r * 1.3 * tone, VT.g * 0.95 * tone, VT.b * 0.8 * tone, fade * (1 - x * x) * op); U.push(uo + x * 0.06, 1 - u * 0.45);
      }
    }
    for (q = 0; q < n - 1; q++) for (var a2 = 0; a2 < NA - 1; a2++) { var i0 = q * NA + a2; I.push(i0, i0 + 1, i0 + NA, i0 + 1, i0 + NA + 1, i0 + NA); }
    var vg = new THREE.BufferGeometry();
    vg.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); vg.setAttribute('color', new THREE.Float32BufferAttribute(C, 4));
    vg.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2)); vg.setIndex(I); vg.computeVertexNormals(); vg.userData.noShadow = true;
    if (!HAIR_VEIL_MAT) {
      HAIR_VEIL_MAT = new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide });
      HAIR_VEIL_MAT.blending = THREE.CustomBlending; HAIR_VEIL_MAT.blendSrc = THREE.SrcAlphaFactor; HAIR_VEIL_MAT.blendDst = THREE.OneMinusSrcAlphaFactor;
      HAIR_VEIL_MAT.blendSrcAlpha = THREE.ZeroFactor; HAIR_VEIL_MAT.blendDstAlpha = THREE.OneFactor;
    }
    var vm = new THREE.Mesh(vg, HAIR_VEIL_MAT); vm.renderOrder = -1; return vm;
  }
  // a clump of fine strands along a guide path: together at the root, parting toward the end (spread, across the
  // path), stopping at staggered lengths. pth: the guide; O: its out-of-plane axis; wAt(u): the clump's half-width.
  function hairClump(pth, O, wAt, NS, seed, tone, mat, list, opts) {
    opts = opts || {}; var n0 = pth.length;
    if (window.__hairLog) window.__hairLog.push({ seed: seed, pth: pth });      // (for hairCheck, the check that runs before a render)
    for (var si = 0; si < NS; si++) {
      var c = (si + 0.5) / NS - 0.5, rnd = Math.sin(si * 12.9898 + seed * 78.233) * 43758.5453, r1 = rnd - Math.floor(rnd);
      var rnd2 = Math.sin(si * 4.1 + seed * 9.7) * 9631.7, r2 = rnd2 - Math.floor(rnd2);
      var n = Math.max(8, Math.round(n0 * (1 - (opts.stagger || 0.2) * r1 * (0.4 + 1.5 * Math.abs(c))))), P = [], OO = [], rx = [], ry = [];
      for (var q = 0; q < n; q++) {
        var Tq = norm(sub(pth[Math.min(n0 - 1, q + 1)], pth[Math.max(0, q - 1)])), ax = norm(cross(Tq, O[q])), u = q / (n0 - 1);
        var w = wAt(u), off = c * 2 * w * (0.75 + (opts.spread || 0.6) * sm(0.3, 1, u));
        P.push(add(add(pth[q], scl(ax, off)), scl(O[q], ((opts.layer || 0.004) * si) / 8.6))); OO.push(O[q]);      // (opts.layer: how far each strand sits over the last; too close and overlapping strands fight in the depth buffer)
        var ww = w * 2.4 / NS * (1 - 0.4 * sm(0.65, 1, u)) * (1 - 0.45 * Math.pow(2 * Math.abs(c), 2));      // (finer at the clump's edges: it feathers out instead of ending in a hard side)
        rx.push(ww); ry.push(Math.max(0.018 / 8.6, 0.16 * ww));
      }
      var g = tint(tube(P, OO, rx, ry, seed * 13 + si, 8), tone * (0.94 + 0.1 * r2));
      g.userData.tipLen = opts.tipLen || 0.16; g.userData.rootLen = opts.rootLen || 0.22; g.userData.noShadow = true;
      list.push(mesh(g, mat));
    }
  }
  // the ranger: curtain bangs as shaped locks over the cap. Each lock roots near the centre parting, lifts off the
  // forehead in a C, and sweeps outward and down as it falls: short beside the parting (an open inverted V), longer
  // toward the temples, where the outer ones run on as the locks that frame the face. Every lock is a clump of fine
  // strands over a sheer layer, rooted with a fade into the cap; the cap's own edge sits a little higher so the locks,
  // not the cap, make the outline.
  HAIR_STYLES.ranger.edge = function (th) { var a = Math.abs(th); return hairEdge(th) + 0.06 * (1 - sm(0.6, 0.95, a)) - 0.065 * Math.exp(-Math.pow(th / 0.16, 2)) + 0.05 * Math.exp(-Math.pow(th / 0.3, 2)); };      // (a round arch at the parting, not a narrow peak)
  HAIR_STYLES.ranger.extras = function (mat) { return rangerFallLocks(mat, rangerBangs(mat, [], true, 0.55, HAIR_STYLES.ranger, true)); };
  /* the break-up layer over the Ranger's fall (the 80 Level hair-card breakdowns: an opaque base, then less opaque
     locks on top that follow its flow and break it up): one clump of fine strands down the middle of each lock of
     the draped cap (RANGER_DRAPE), riding just over it from under the hair on the head to the lock's own end, so
     the clumps the cap is shaded into have real strands on top and the ends are many fine points. */
  function rangerFallLocks(mat, list) {
    if (window.DBG && DBG.noFall) return list;
    var ST = HAIR_STYLES.ranger, ear = earClearance(), cy = 0.04;
    RANGER_DRAPE.LOCKS.forEach(function (Lk, k) {
      var mid = 0.5 * (Lk.a0 + Lk.a1), a = Math.abs(mid);
      if (a < 1.3) return;      // (the side hair in front of the ear: its framing locks lie over it already)
      [0, 1].forEach(function (ly) {
        // (two per lock, the second narrower and a little to one side, so the strands over a lock are not one rope)
        var th = mid + (ly ? 0.28 * (Lk.a1 - Lk.a0) * (Lk.sway > 0 ? 1 : -1) : 0);
        var C = capColumn(ST, th, ear, 0, 1), NV = C.V.length, pth = [], O = [];
        for (var j = 0; j < NV; j++) {
          var z = C.P[j * 3 + 2]; if (z > 0.86 || C.A[j] < 0.3) continue;      // (rooted high on the back of the head, under the hair, so their roots fade in over the round of the skull, not in a row)
          var x = C.P[j * 3], y = C.P[j * 3 + 1], r = Math.hypot(x, y - cy) || 1, lift = lerp(-0.008, 0.026 + 0.008 * ly, sm(0.84, 0.45, z));      // (from under the cap: it hides the roots, as a long alpha fade would cut them into dashes)
          pth.push([x + x / r * lift, y + (y - cy) / r * lift, z]);
        }
        if (pth.length < 12) return;
        pth = resampleEven(pth, 70);
        for (var q = 0; q < pth.length; q++) {
          var T = norm(sub(pth[Math.min(pth.length - 1, q + 1)], pth[Math.max(0, q - 1)])), nr = norm([pth[q][0], pth[q][1] - cy, 0]);
          O.push(norm(cross(norm(cross(T, nr)), T)));
        }
        var w0 = (Lk.a1 - Lk.a0) * 0.42 * (ly ? 0.55 : 1) * 0.42;      // (half the lock's width round the back, near enough)
        hairClump(pth, O, function (u) { return w0 * (0.5 + 0.5 * sm(0, 0.25, u)) * (1 - 0.55 * sm(0.6, 1, u)); }, ly ? 6 : 9, 1600 + k * 5 + ly, Lk.tone * (ly ? 1.06 : 1.0), mat, list,
          { tipLen: 0.35, rootLen: 0.12, stagger: 0.3, spread: 0.15 });
      });
    });
    return list;
  }
  function resampleEven(pts, N) {      // (evenly along the length, so the strands' stagger and fades follow the hair, not the rows)
    var acc = [0];
    for (var q = 1; q < pts.length; q++) acc.push(acc[q - 1] + Math.hypot(pts[q][0] - pts[q - 1][0], pts[q][1] - pts[q - 1][1], pts[q][2] - pts[q - 1][2]));
    var out = [], L = acc[acc.length - 1], i = 0;
    for (var k = 0; k < N; k++) {
      var s = L * k / (N - 1); while (i < acc.length - 2 && acc[i + 1] < s) i++;
      var t = (s - acc[i]) / ((acc[i + 1] - acc[i]) || 1); out.push(mixv(pts[i], pts[i + 1], clamp(t, 0, 1)));
    }
    return out;
  }      // (as the 3D Ranger: closer to the head, rooted back under the cap across the part)
  // (the Ranger's curtain bangs, shared with the Warden's long waves, which takes them without the framing locks)
  function rangerBangs(mat, list, frame, liftK, capST, back) {
    liftK = liftK || 1;      // (back: the 3D Ranger's top locks, rooted further back under the cap with the innermost crossing the part, so the part shows no hole, their lift eased in over the cap from the root; and the sheer layer runs out to the strand tips)      // (a flatter head of hair takes the bangs closer to it, or they stand off it and notch the top)
    function guide(knots, lift0, n) {      // knots: [th, el, lift (rogue units)]; returns the path and its out axes
      // (on another style's cap the locks ride its surface: measured from the scalp, a thick cap swallows them and
      // its surface cuts through them in blocky steps)
      var pth = catmull(knots.map(function (q, k) {
        var d = rgDir(q[0], q[1]), base = 0;
        if (capST) { var p0 = onScalp(d, 0), th = Math.atan2(p0[0], -(p0[1] - 0.04)); base = capST.depth(Math.min(1, p0[2]), th, capST.edge(th)) * (back ? [0, 0.6, 1][Math.min(2, k)] : 1); }
        return onScalp(d, base + liftK * (lift0 + q[2]) / 8.6);
      }), n || 44), O = [];
      for (var q = 0; q < pth.length; q++) {
        var Tq = norm(sub(pth[Math.min(pth.length - 1, q + 1)], pth[Math.max(0, q - 1)])), nr = norm(sub(pth[q], RG.HC));
        O.push(norm(cross(norm(cross(Tq, nr)), Tq)));
      }
      return { pth: pth, O: O };
    }
    [-1, 1].forEach(function (s) {
      // the curtain: two staggered layers, so the locks overlap with no skin between them
      var NL = 7;
      for (var ly = 0; ly < 2; ly++) for (var i = 0; i < NL; i++) {
        var t = (i + 0.5 * ly) / (NL - 0.5); if (t > 0.56) continue;      // (the outer ones are left to the cover lock: their ends stepped down the temple)
        var th0 = s * ((back ? -0.025 : 0.03) + 0.2 * t), thT = s * (0.36 + 0.76 * t), elT = 0.14 - 0.56 * Math.pow(t, 1.2), dl = ly ? -0.12 : 0;
        var jit = 0.012 * Math.sin(i * 5.1 + s * 1.3 + ly * 2.2);
        var ea = 1 - t;
        // (and they stand further off the forehead, in a deeper C, which gives the curtain its volume: lifted at the
        // root, rounded out over the brow, the tip turning back in to the skin)
        // (the inner edge of the opening is concave: the locks drop almost straight off the part, then flare out over
        // the brow, so the opening is a narrow arch at the top widening to the brows, not a straight-sided V)
        var K = (back ? [[th0, 1.16, -0.04], [lerp(th0, thT, 0.03), 1.03, 0.12 + 0.1 * ea + 0.5 * dl], [lerp(th0, thT, 0.07), 0.88, 0.4 + 0.3 * ea + dl]] : [[th0, 1.05, 0.08], [lerp(th0, thT, 0.05), 0.88, 0.4 + 0.3 * ea + dl]]).concat([ [lerp(th0, thT, 0.17) + jit, 0.7, 0.62 + 0.5 * ea + dl],
          [lerp(th0, thT, 0.4), lerp(0.62, elT, 0.4), 0.4 + 0.25 * ea + dl], [lerp(th0, thT, 0.78) + jit, lerp(0.62, elT, 0.78), 0.22 + 0.08 * ea + 0.5 * dl], [thT + jit, elT, 0.08 + 0.3 * dl]]);      // (the lift is at the root; below the brow the lock falls back to the skin. Held off the face all the way down it is a stiff visor in profile.)
        var g = guide(K, 0.02 * ly + 0.01 * (i % 3)), w0 = lerp(0.36, 0.46, t), tone = 1 - 0.03 * ((i * 3 + ly) % 3);
        if (window.DBG && DBG.flat) tone = ly ? 1.8 : 0.45;
        if (!(window.DBG && DBG.noVeil)) list.push(hairVeil(g.pth, function (u) { return w0 * 1.5 * (0.6 + 0.4 * sm(0, 0.3, u)) / 8.6; }, tone, 0.2 + 0.04 * i, back ? 0.95 : 0.75));
        hairClump(g.pth, g.O, function (u) { return w0 * 1.1 * (0.55 + 0.45 * sm(0, 0.3, u)) / 8.6; }, 7, 900 + i * 4 + ly * 2 + (s > 0 ? 50 : 0), tone, mat, list, { tipLen: 0.32, stagger: 0.22, rootLen: 0.05 });      // (a short root fade: a long one is cut by the alpha test into steps across the bangs)      // (long, staggered tips, so where a curtain lock ends on the one below it there is no step)
      }
      // one wide cover lock over each side of the curtain, lying on top of the others, so the under layer at the
      // temple does not show through as bands
      (function () {
        var th0 = s * (back ? 0.06 : 0.14), thT = s * 1.06, elT = -0.45;
        var K = (back ? [[th0, 1.16, -0.02], [lerp(th0, thT, 0.04), 1.03, 0.2]] : [[th0, 1.05, 0.12]]).concat([[lerp(th0, thT, 0.12), 0.88, 0.62], [lerp(th0, thT, 0.35), 0.68, 0.8], [lerp(th0, thT, 0.6), lerp(0.6, elT, 0.4), 0.56],
          [lerp(th0, thT, 0.86), lerp(0.6, elT, 0.78), 0.3], [thT, elT, 0.12]]);      // (its end comes back to the skin: held off the cheek it stood out as a stiff flap in profile)
        var g = guide(K, 0.06), w0 = 0.75;
        if (!(window.DBG && DBG.noVeil)) list.push(hairVeil(g.pth, function (u) { return w0 * 1.4 * (0.6 + 0.4 * sm(0, 0.3, u)) / 8.6; }, 1.0, 0.75, back ? 0.95 : 0.8));
        hairClump(g.pth, g.O, function (u) { return w0 * (0.55 + 0.45 * sm(0, 0.3, u)) / 8.6; }, 11, 940 + (s > 0 ? 50 : 0), 1.0, mat, list, { tipLen: 0.26, stagger: 0.2, rootLen: 0.05 });
      })();
      // the face-framing locks: long curtains down the front edge of the side hair, from the temple to the jaw
      if (frame) for (var j = 0; j < 4; j++) {
        var u = j / 3, r = s * (0.62 + 0.3 * u), a = s * (0.98 + 0.2 * u), end = -0.95 + 0.25 * u;
        var K2 = [[r, 0.9, 0.1], [lerp(r, a, 0.45), 0.55, 0.5], [a, 0.25, 0.62], [a + s * 0.06, -0.08, 0.66], [a + s * 0.08, lerp(-0.08, end, 0.5), 0.66], [a + s * 0.05, end, 0.62]];      // (on top of the side hair, not under it)
        var g2 = guide(K2, 0.0, 50), tone2 = [1.0, 0.95, 1.03, 0.98][j];
        list.push(hairVeil(g2.pth, function (u2) { return 0.5 * (1 - 0.3 * u2) / 8.6; }, tone2, 0.6 + 0.05 * j, 0.7));
        hairClump(g2.pth, g2.O, function (u2) { return 0.36 * (1 - 0.35 * sm(0.6, 1, u2)) / 8.6; }, 7, 960 + j + (s > 0 ? 50 : 0), tone2, mat, list, { tipLen: 0.2, stagger: 0.22, spread: 0.4 });
      }
    });
    return list;
  }
  /* ---- the check before a render (hairlint.js): looks at every lock a style built, as geometry, for the faults that
     renders kept finding late. Set window.__hairLog = [], build the style, then call __hairCheck(style name). Each
     fault names the lock by its seed. It measures a lock against the head and the style's cap over the skull only
     (above the ears), where the cap is the scalp plus the style's depth.
       buried   the lock comes out of the cap and dips back into it, so the cap's surface cuts through it in blocky steps
       flap     the lock's end stands off the head instead of coming back to it, a stiff shape that does not fall
       float    the lock's last third is held off the head with nothing under it; hair falls back to the surface
       ledge    several locks end in a row on the side or back of the head, a shell with a rim
       bareroot the lock is rooted in front of the hairline, on bare skin, so its faded root shows as fuzz
       kink     the lock bends sharply at one point (a bad joint between two parts of its path) */
  window.__HAIR_KIT = { hairClump: hairClump, hairVeil: hairVeil, catmull: catmull, onScalp: onScalp, rgDir: rgDir, Shell: Shell, tube: tube, mesh: mesh, resample: resample, RG: RG,
    add: add, sub: sub, scl: scl, dot: dot, cross: cross, norm: norm, mixv: mixv };      // (shared with the male faces' crop and facial hair, male.js)
  window.__hairCheck = function (name) {
    var ST = HAIR_STYLES[name], log = window.__hairLog || [], out = [], ends = [];
    function probe(p) {      // the point's angle, height and clearance over the cap (or over the skin where there is no cap)
      var v = sub(p, RG.HC), r = Math.hypot(v[0], v[1], v[2]), d = scl(v, 1 / r), p0 = onScalp(d, 0), th = Math.atan2(p[0], -(p[1] - 0.04));
      var edge = ST.edge(th), cap = p[2] >= edge, dep = cap ? ST.depth(Math.min(1, p[2]), th, edge) : 0;
      return { th: th, z: p[2], cap: cap, edge: edge, clear: r - Math.hypot(p0[0] - RG.HC[0], p0[1] - RG.HC[1], p0[2] - RG.HC[2]) - dep };
    }
    log.forEach(function (L) {
      var pth = L.pth, n = pth.length, bur = 0, cnt = 0, kink = 0, kq = 0, out1 = false;
      for (var q = 0; q < n; q++) {
        // (a lock may start under the cap and come out from under it once; the fault is going back in)
        if (pth[q][2] > 0.52) { var cl = probe(pth[q]).clear; cnt++; if (cl > 0.002) out1 = true; else if ((out1 || q > 0.5 * n) && cl < -0.004) bur++; }
        if (q > 1 && q < n - 2) {
          var a = norm(sub(pth[q], pth[q - 2])), b = norm(sub(pth[q + 2], pth[q])), ang = Math.acos(clamp(dot(a, b), -1, 1));
          if (ang > kink) { kink = ang; kq = q; }
        }
      }
      var fl = 0, fc = 0;
      for (var q = Math.floor(0.7 * n); q < n; q++) { var pr = probe(pth[q]); if (pr.z > 0.5 || (!pr.cap && pr.z > 0.3)) { fc++; if (pr.clear > 0.055) fl++; } }
      if (fc > 3 && fl / fc > 0.3) out.push({ fault: 'float', seed: L.seed, note: Math.round(100 * fl / fc) + '% of its last third is held more than 0.055 heads off the head' });
      var root = probe(pth[0]), tip = probe(pth[n - 1]);
      if (cnt > 4 && bur / cnt > 0.15) out.push({ fault: 'buried', seed: L.seed, note: Math.round(100 * bur / cnt) + '% of the lock over the skull dips back inside the cap' });
      if (tip.z > 0.1 && (tip.z > 0.5 || !tip.cap) && tip.clear > 0.035) out.push({ fault: 'flap', seed: L.seed, note: 'its end stands ' + tip.clear.toFixed(3) + ' heads off the head at height ' + tip.z.toFixed(2) });
      if (root.z > 0.5 && root.z < root.edge - 0.02) out.push({ fault: 'bareroot', seed: L.seed, note: 'rooted ' + (root.edge - root.z).toFixed(3) + ' heads below the hairline at angle ' + root.th.toFixed(2) });
      if (kink > 0.6) out.push({ fault: 'kink', seed: L.seed, note: 'bends ' + Math.round(kink * 57.3) + ' degrees at ' + Math.round(100 * kq / n) + '% of its length' });
      if (tip.z > 0.45 && tip.cap && Math.abs(tip.th) > 1.1) ends.push({ z: tip.z, seed: L.seed });
    });
    ends.sort(function (a, b) { return a.z - b.z; });
    for (var i = 0; i < ends.length; i++) {
      var j = i; while (j + 1 < ends.length && ends[j + 1].z - ends[i].z < 0.12) j++;
      if (j - i + 1 >= 5) { out.push({ fault: 'ledge', seed: ends[i].seed, note: (j - i + 1) + ' locks end in a row on the head between heights ' + ends[i].z.toFixed(2) + ' and ' + ends[j].z.toFixed(2) }); i = j; }
    }
    return { locks: log.length, faults: out };
  };
  /* ---- the Warden's waves: wavy locks laid over the head of hair (HAIR_STYLES.wavy), built the way wavy hair is
     painted and carded (docs/hair-building-guide.md, "Wavy hair"). The cap stays as the opaque base. Over it, a dark
     under layer of broad locks and a top layer of narrower ones in the gaps between them. Every lock hangs straight
     from the crown to the ears (the hair's weight pulls the roots straight) and waves from there down: an S from side
     to side with the out-and-in a quarter turn behind it, so the lock is a ribbon winding down, wider and tighter
     toward the ends. Neighbours are out of step, so the locks cross and part instead of rippling as one sheet. Each
     lock is lighter over a crest (where the ribbon faces out) and darker in the trough behind it, and ends in a point. */
  var WAVY = { back: -1.15, side: -0.72, top: 11, amp: 0.06, bandUp: 0.22, bandDown: 0.42, under: 0.74 };
  (function () {
    var e0 = HAIR_STYLES.wavy.edge;
    HAIR_STYLES.wavy.edge = function (th) { return Math.max(e0(th), WAVY.back + 0.24 - 0.04 * Math.sin(7 * th)) + 0.03 * (1 - sm(0.15, 0.4, Math.abs(th))); };      // (the cap ends above the locks' ends, so the outline is theirs)
  })();
  HAIR_STYLES.wavy.extras = function (mat) {
    var ST = WAVY_MASS ? HAIR_STYLES.wavyFull : HAIR_STYLES.wavy, list = [], cx = 0.04, ear = earClearance();      // (the locks ride the cap of the style being built)
    function hash1(k) { var r = Math.sin(k * 127.1 + 311.7) * 43758.5453; return r - Math.floor(r); }
    // one lock down the column of hair at angle th: it rides on the cap's own surface (found the way buildHair finds
    // it), lifted by `lift`; o: { end, z0, w, amp, phase, tone, seed, ns, len (wave length in head heights) }
    function lock(thT, lift, o) {
      var th = thT, edge = ST.edge(th), drift = ST.drift(th), rmax = 0, zmax = 1, angHang = th, pth = [], O = [], band = [], phi = o.phase, zp = 1;
      var NPRE = 30, N = 120;
      for (var q = -NPRE; q < N; q++) {
        var z = q < 0 ? lerp(1, o.z0, (q + NPRE) / NPRE) : lerp(o.z0, o.end, Math.pow(q / (N - 1), 0.92)), zs = Math.max(z, NECK + 0.03);
        // (a lock combed off the parting roots beside it, at o.th0, and sweeps round to its own angle as it comes down)
        if (o.th0 != null) th = lerp(thT, o.th0, sm(0.6, 0.97, z));
        headPoint(zs, th);
        var x = OUT[0], y = OUT[1], zz = OUT[2], r = Math.max(Math.hypot(x, y - cx), ear.at(zz, th) + 0.012);
        var dep = ST.depth(Math.max(z, edge), th, edge), rr = r + dep;
        if (z < 0.72) rr = Math.max(rr, rmax - drift * (zmax - z));
        if (rr >= rmax - drift * (zmax - z)) { rmax = rr; zmax = z; }
        var ang = r < 1e-6 ? th : Math.atan2(x, -(y - cx));
        if (z > 0.3) angHang = ang; else ang = angHang;
        // the wave: none over the skull, coming in below the ears, widest two thirds of the way down, the waves
        // closer together toward the ends
        var W = sm(0.3 + (o.on || 0), -0.25 + (o.on || 0), z) * (0.75 + 0.25 * sm(-0.2, -0.8, z)), lam = o.len * lerp(1, 0.8, sm(-0.3, WAVY.back, z));
        phi += 2 * Math.PI * (zp - z) / lam * (z < 0.3 ? 1 : 0); zp = z;
        if (q < 0) continue;
        var t = q / (N - 1), A = o.amp * W, cs = Math.cos(phi), sn = Math.sin(phi);
        var endIn = sm(0.8, 1, t);                                                   // the ends turn in a little
        var MW = WAVY_MASS ? wavyMass(z, ang) : null;
        var rad = rr + lift + (o.c || 0) * Math.sin(Math.PI * sm(0.97, 0.45, z)) + 0.45 * A * cs - 0.03 * endIn + (MW ? MW[0] : 0), a2 = ang + A * sn / Math.max(0.2, rad) + (o.lean || 0) * sm(0.1, -1.2, z) + (MW ? MW[1] / Math.max(0.2, rad) : 0);
        var pz = (z < NECK + 0.03 ? z : zz);
        pth.push([Math.sin(a2) * rad, cx - Math.cos(a2) * rad - (o.fwd || 0) * sm(0.22, -0.3, z), pz]);      // (fwd: a section brought forward over the shoulder)
        // the ribbon turns with the wave: its face swings toward the side it is travelling to
        var tw = 0.55 * W * sn, on = [Math.sin(a2), -Math.cos(a2), 0], ot = [Math.cos(a2), Math.sin(a2), 0];
        O.push(norm(add(scl(on, Math.cos(tw)), scl(ot, Math.sin(tw)))));
        band.push(cs * W);
      }
      // (a lead-in: the lock's run from its root on the part, over the head, to where it starts to hang. The joint is
      // smoothed so the lock is one curve from root to end.)
      if (o.pre) {
        var np = o.pre.pth.length;
        pth = o.pre.pth.concat(pth); O = o.pre.O.concat(O); band = o.pre.pth.map(function () { return 0; }).concat(band);
        for (var pass = 0; pass < 30; pass++) for (var q = Math.max(1, np - 16); q < Math.min(pth.length - 1, np + 22); q++)
          pth[q] = scl(add(add(pth[q - 1], pth[q + 1]), scl(pth[q], 2)), 0.25);
      }
      if (ST.drapePath && !(window.DBG && DBG.noDrape)) pth = ST.drapePath(pth);      // (settled on the body as the cap is, its waves carried along)
      var w0 = o.w;
      // (a lock that starts on the cap starts as a point and fans out, so it comes out from under the hair above it;
      // started at full width it shows as a block)
      function wAt(u) { return w0 * (o.pre ? 0.8 + 0.2 * sm(0, 0.1, u) : o.point ? 0.06 + 0.94 * sm(0, 0.22, u) : 0.45 + 0.55 * sm(0, 0.3, u)) * (1 - 0.8 * sm(0.7, 1, u)); }
      // (a sheer layer only under the locks that lie on skin; over the cap it shows as flat patches and a halo)
      if (o.veil) list.push(hairVeil(pth, function (u) { return 1.1 * wAt(u); }, o.tone, hash1(o.seed), 0.7));
      var k0 = list.length;
      hairClump(pth, O, wAt, o.ns, o.seed, o.tone, mat, list, { tipLen: 0.3, rootLen: o.root || 0.2, stagger: 0.2, spread: 0.12 });
      for (var mm = k0; mm < list.length; mm++) { list[mm].geometry.userData.lock = o.seed; list[mm].geometry.userData.layer = o.layer || 0; }      // (for the Blender export: which lock and layer each strand is)
      // light and shade that follow the wave: each strand lighter over the crests, darker in the troughs and where
      // it turns under, and a little lighter toward the ends
      for (var m = k0; m < list.length; m++) {
        var g = list[m].geometry, c = g.attributes.color, S1 = 9;
        for (var v = 0; v < c.count; v++) {
          var i = Math.min(band.length - 1, Math.floor(v / S1)), b = band[i], kk = (b > 0 ? 1 + WAVY.bandUp * b : 1 + WAVY.bandDown * b) * (1 + 0.08 * i / band.length);
          c.setXYZ(v, c.getX(v) * kk, c.getY(v) * kk, c.getZ(v) * kk);
        }
      }
    }
    var A0 = WAVY_MASS ? 1.3 : 0.9, span = 2 * Math.PI - 2 * A0, NT = WAVY.top;
    // (how far down the locks reach: just past the shoulders at the sides, mid-back behind)
    function endAt(a) { return lerp(WAVY.side, WAVY.back, sm(1.0, 2.25, a)); }
    for (var ly = 0; ly < 2; ly++) for (var i = 0; i < NT + (ly ? 1 : 0); i++) {
      // (the under layer, ly 1, sits in the gaps of the top one and half a wave out of step with it)
      var f = ly ? i / NT : (i + 0.5) / NT, k = i + 40 * ly, th = A0 + f * span + (ly ? 0 : 0.05 * (hash1(k) - 0.5));
      if (th > Math.PI) th -= 2 * Math.PI;
      var a = Math.abs(th), side = th < 0 ? -1 : 1;
      var TH = WAVY_MASS ? 0.75 : 1;      // (the long waves: finer, flatter locks, so the curls do not read as thick ropes)
      lock(th, (ly ? 0.012 : 0.034) * (WAVY_MASS ? 0.6 : 1), {
        end: endAt(a) + (ly ? 0.1 : 0) + 0.12 * (hash1(k + 7) - 0.5), z0: WAVY_MASS ? 0.58 + 0.14 * hash1(k + 3) : 0.62 + 0.22 * hash1(k + 3), root: 0.1, point: true,
        w: (ly ? 0.105 : 0.07) * TH * (0.9 + 0.2 * hash1(k + 5)), amp: WAVY.amp * TH * (ly ? 0.7 : 1) * (0.85 + 0.3 * hash1(k + 11)),
        phase: WAVY_MASS ? wavySectionPhase(th, ly, k) : i * 0.7 + ly * 2.2 + 1.6 * hash1(k + 13), on: 0.28 * (hash1(k + 23) - 0.5), len: 0.62 * (0.9 + 0.2 * hash1(k + 17)),
        tone: (ly ? WAVY.under : 1) * (0.95 + 0.1 * hash1(k + 19)), seed: 1200 + k * 3, layer: ly, ns: WAVY_MASS ? (ly ? 6 : 7) : (ly ? 8 : 9) });
    }
    // the centre parting: on each side, locks rooted beside the parting and combed down and out over the temple, so
    // the forehead opens in an inverted V and the hairline's corners are covered; they lift off the brow in a shallow
    // C, come back to the cheek and run on past the jaw as the locks that frame the face, each a different length
    if (!WAVY_MASS) [-1, 1].forEach(function (s) {      // (the long waves keep the sides of the face open)
      for (var j = 0; j < 5; j++) {
        var u = j / 4, k2 = 90 + j + (s > 0 ? 10 : 0);
        // (the long waves: a sharp centre split, so every lock roots on the part line itself and lies flat to the head)
        lock(s * lerp(0.74, 0.94, u), WAVY_MASS ? 0.008 + 0.003 * j : 0.016 + 0.006 * j, { th0: s * (WAVY_MASS ? lerp(0.12, 0.34, u) : lerp(0.04, 0.3, u)), end: lerp(-0.4, WAVY.side - 0.03, u) + 0.08 * (hash1(k2) - 0.5), z0: WAVY_MASS ? 0.8 - 0.03 * u : 0.9 - 0.03 * u, w: WAVY_MASS ? 0.045 : 0.05,
          c: WAVY_MASS ? lerp(0.006, 0.002, u) : lerp(0.014, 0.006, u), amp: WAVY.amp * 0.8, phase: 1.3 * j + (s > 0 ? 0.9 : 0), on: -0.1, len: 0.58, tone: 1.03 - 0.03 * (j % 3), seed: 1400 + k2, ns: 8, lean: s * 0.04, veil: true });
      }
    });
    // (the long waves: only bangs in front of the face, the Ranger's curtain and cover locks, without its framing locks)
    if (WAVY_MASS && !(window.DBG && DBG.noBangs)) rangerBangs(mat, list, false, 0.45, ST, true);      // (pushed down as the Ranger's: closer to the head, rooted back under the cap across the part)
    // (the long waves: sections brought forward over each shoulder, so the waves show from the front, as in the
    // references. Each section is a few locks waving together, in step but a little loose, in big ribbon S-curves
    // that widen toward the ends; the two sections on a side are out of step, so they cross and part.)
    if (WAVY_MASS) [-1, 1].forEach(function (s) {
      for (var sc = 0; sc < 3; sc++) for (var j = 0; j < 4; j++) {
        var k3 = 300 + sc * 10 + j + (s > 0 ? 50 : 0), r3 = hash1(k3);
        lock(s * (0.98 + 0.2 * sc + 0.05 * (j - 1.5)), 0.012 + 0.004 * j + 0.005 * (2 - sc), { end: -0.92 - 0.1 * sc + 0.1 * (r3 - 0.5), z0: 0.5 - 0.04 * sc,      // (rooted under the side hair, below the ear, so they come out from under it)
          root: 0.12, point: true,
          w: 0.05 * (0.9 + 0.2 * r3), amp: 0.075 * (0.85 + 0.3 * hash1(k3 + 1)), phase: [0.4, 2.3, 4.1][sc] + 0.3 * j + (s > 0 ? 1.1 : 0) + 0.4 * (r3 - 0.5),
          on: 0.05 * sc, len: 0.6 * (0.92 + 0.16 * hash1(k3 + 2)), tone: (sc === 1 ? 0.9 : 1.0) * (0.95 + 0.1 * hash1(k3 + 3)), seed: 1600 + k3 * 3, ns: 7,
          fwd: 0.16 - 0.05 * sc, lean: -s * 0.05 });
      }
    });
    // (a sharp centre split, as in the reference: a line down the middle of the head from the hairline back to the
    // crown, and the hair on each side combed away from it at right angles, flat to the head, down over the sides to
    // the ears, where the hanging locks take over. Locks that hang from the crown instead radiate from one point and
    // read as a whorl, never a parting. Each part lock runs in the plane through the ear-to-ear axis and its root.)
    if (WAVY_MASS && !(window.DBG && DBG.noPart)) {
      var partAt = function (d, lift) {      // the cap's surface in direction d from the head centre, lifted
        var p0 = onScalp(d, 0), th = Math.atan2(p0[0], -(p0[1] - 0.04)), z = p0[2];
        return onScalp(d, ST.depth(Math.min(1, z), th, ST.edge(th)) + lift);
      };
      var NPL = 20, mid = [];
      for (var q = 0; q <= 40; q++) {
        var bq = lerp(0.74, 2.45, q / 40);
        mid.push(partAt([0, -Math.cos(bq), Math.sin(bq)], 0.004));
      }
      // (the line itself: a thin dark shade where the two sides part, so the split reads crisp)
      list.push(hairVeil(mid, function (u) { return 0.011 * sm(0, 0.06, u) * sm(1, 0.85, u); }, 0.42, 0.3, 0.8));
      // (every lock on top is one piece of hair from its root on the part to its end: over the head, down the side, and
      // on down with the hanging hair, waving with it. Short locks that stop above the ears make a stiff shell with a
      // ledge round the head; hair is continuous and falls. The ends are staggered from the jaw to the full length and
      // taper to points, as a layered cut does, so no row of ends lines up. Behind the crown end of the part the hair
      // radiates from the crown and the hanging locks cover it.)
      [-1, 1].forEach(function (s) {
        for (var j = 0; j < NPL; j++) {
          var k4 = 500 + j + (s > 0 ? 40 : 0), r4 = hash1(k4), u = (j + 0.5 * (s > 0 ? 1 : 0) + 0.25) / NPL;
          var beta = lerp(0.74, 2.45, u), m = [0, -Math.cos(beta), Math.sin(beta)];
          var aEnd = lerp(1.22, 2.25, Math.pow(u, 0.9)), h = [s * Math.sin(aEnd), -Math.cos(aEnd), 0];      // (where it comes down: beside the cheek at the front, behind the ear further back)
          var phEnd = 1.3, liftP = 0.012 + 0.004 * (j % 3), pp = [], PO = [];
          for (var q = 0; q < 40; q++) {
            var t = q / 39, ph = phEnd * t, d = norm(add(scl(m, Math.cos(ph)), scl(h, Math.sin(ph))));
            pp.push(partAt(d, liftP * sm(0, 0.15, t)));
          }
          for (var q = 0; q < pp.length; q++) {
            var Tq = norm(sub(pp[Math.min(pp.length - 1, q + 1)], pp[Math.max(0, q - 1)])), nr = norm(sub(pp[q], RG.HC));
            PO.push(norm(cross(norm(cross(Tq, nr)), Tq)));
          }
          var pe = pp.pop(); PO.pop();
          var thE = Math.atan2(pe[0], -(pe[1] - cx)), long = (j + (s > 0 ? 1 : 0)) % 2 === 0;
          lock(thE, liftP, { pre: { pth: pp, O: PO }, z0: pe[2], end: long ? endAt(Math.abs(thE)) + 0.1 * (r4 - 0.5) : lerp(0.15, -0.6, hash1(k4 + 5)),
            root: 0.07, w: 0.075 * (0.9 + 0.2 * r4), amp: WAVY.amp * 0.75 * (0.85 + 0.3 * hash1(k4 + 2)), phase: wavySectionPhase(thE, 0, k4), on: 0.2 * (hash1(k4 + 3) - 0.5),
            len: 0.62 * (0.9 + 0.2 * hash1(k4 + 4)), tone: 0.96 + 0.08 * hash1(k4 + 1), seed: 2000 + k4 * 3, ns: 8 });
        }
      });
    }
    return list;
  };
  /* The Warden's long waves: the same locks, but the whole head of hair waves, not only each lock. Wavy hair falls in a
     few big sections (a front section by the face, one at each side, the back), and the locks within a section wave
     together, so the outline of the whole mass swings out and in, in big S-curves down each side, and the hair spreads
     wider toward the ends (each wave pushes the next out). Within a section the locks keep a small offset of their own,
     so they still read as locks; between sections the waves are out of step, which is what breaks the mass into
     sections. The crown and the top of the head stay smooth: the waves begin below the ears. */
  var WAVY_MASS = false;
  // the whole mass's wave at height z, angle th: [out from the head, sideways] (head heights)
  function wavyMass(z, th) {
    var a = Math.abs(th), side = th < 0 ? -1 : 1, W = sm(0.3, -0.05, z), depth = 0.3 - z;
    var sec = Math.floor((a + 0.2) / 0.75), ph = [0.0, 1.9, 3.6, 5.1, 0.8][Math.min(4, sec)] + (side > 0 ? 0.6 : 0);      // (each section its own phase)
    var lam = 0.5 + 0.08 * sec, wv = Math.sin(2 * Math.PI * depth / lam + ph), wv2 = Math.cos(2 * Math.PI * depth / lam + ph);
    // (the mid section fans out: the hair spreads from the jaw down, most at the sides, so the front outline is an A)
    var flare = 0.11 * Math.pow(sm(0.2, -0.85, z), 1.3) * (0.45 + 0.55 * sm(0.8, 1.5, a)) * (1 - 0.5 * sm(2.0, 2.8, a));
    var fan = side * 0.07 * sm(0.15, -0.8, z) * sm(0.7, 1.2, a) * (1 - sm(1.9, 2.6, a));      // (and swings out to the sides)
    return [W * 0.034 * wv + flare, side * W * 0.04 * wv2 * (1 - 0.6 * sm(2.0, 2.8, a)) + fan];
  }
  function wavySectionPhase(th, ly, k) {
    var a = Math.abs(th), r = Math.sin(k * 127.1 + 311.7) * 43758.5453; r -= Math.floor(r);
    return 0.9 * Math.floor((a + 0.2) / 0.75) + (th > 0 ? 0.6 : 0) + ly * 1.2 + 0.6 * r;      // (in step within a section, a little loose)
  }
  HAIR_STYLES.wavyFull = Object.assign({}, HAIR_STYLES.wavy, { name: 'Warden (long, wavy, centre parting)',
    // (a sharp centre split: a narrow line where the cap thins to the scalp, from the hairline back over the crown,
    // and the hair beside it lying flat, so the top of the head is sleek and the volume starts below the ears)
    // (no notch at the part, and the sides open: the side hair starts behind the cheek, in front of the ear, instead
    // of hanging as a straight curtain beside the face; the face's opening is stretched back to there)
    edge: function (th) {
      var a = Math.abs(th), a2 = a < 0.86 ? a : a < 1.35 ? 0.86 + (a - 0.86) * 0.26 / 0.49 : a;
      return HAIR_STYLES.wavy.edge((th < 0 ? -1 : 1) * a2) - 0.03 * (1 - sm(0.15, 0.4, a)) + 0.06 * (1 - sm(0.6, 0.95, a)) + 0.06 * Math.exp(-Math.pow(th / 0.3, 2));      // (the cap's front edge tucked up under the bangs, as on the Ranger, so the locks make the outline, not the cap's ragged hairline)
    },
    depth: function (z, th, edge) {
      var d = HAIR_STYLES.wavy.depth(z, th, edge), top = sm(0.55, 0.75, z);
      d = lerp(d, Math.min(d, 0.012 + 0.012 * sm(0.75, 0.55, z)), top);
      return Math.max(0.002, d - 0.016 * Math.exp(-Math.pow(th / 0.03, 2)) * sm(0.62, 0.74, z));
    },
    // (the cap underneath waves with the mass, a little less, so no gap opens behind the locks in a trough)
    wave: function (z, th, rr) { var m = wavyMass(z, th); return (HAIR_STYLES.wavy.wave ? HAIR_STYLES.wavy.wave(z, th, rr) : 0) + 0.8 * m[0]; },
    extras: function (mat) { WAVY_MASS = true; try { return HAIR_STYLES.wavy.extras(mat); } finally { WAVY_MASS = false; } } });
  // (the Warden's hair has weight too: the cap and every wave lock settle on her collar, cape and back; see makeDrape)
  HAIR_STYLES.wavyFull.drape = WARDEN_DRAPE.drape; HAIR_STYLES.wavyFull.drapePath = WARDEN_DRAPE.drapePath; HAIR_STYLES.wavyFull.drapeBody = WARDEN_DRAPE;
  function frameAx(T) { var ax = [1, 0, 0]; ax = norm(sub(ax, scl(T, dot(ax, T)))); return { ax: ax, dp: norm(cross(T, ax)) }; }

  HAIR_STYLES.ponytail = { name: "Ponytail (the rogue's)",
    setFull: function (v) { RG_FULL = v; },
    edge: rogueEdge, depth: rogueDepth,
    drift: function () { return 0.6; },
    extras: function (mat) {
      var ST = HAIR_STYLES.ponytail, sh = Shell(ST), list = [], i, k;
      var A = RG.A, tieR = dot(sub(onScalp(A), RG.HC), A);
      var T = add(RG.HC, scl(A, tieR + 1.34 / 8.6));
      // the tail's line: out from the tie, arcing over and down, then falling; never let in closer to the hair
      // behind it than its own thickness
      var knots = [sub(T, scl(A, 0.5 / 8.6)), add(T, scl(A, 0.7 / 8.6)), add(add(T, scl(A, 1.2 / 8.6)), [0, 0.55 / 8.6, -1.2 / 8.6]),
        [0, T[1] - 0.6 / 8.6, T[2] - 3.4 / 8.6], [0.05 / 8.6, 0.3, 0.035], [0.2 / 8.6, 0.3, -0.42], [0.35 / 8.6, 0.3, -0.8]];      // (low on purpose: the tail is let fall against the hair behind it)
      var path = catmull(knots, 110), N = path.length, ys = path.map(function (p) { return p[1]; }), lo = [];
      for (i = 0; i < N; i++) {
        var s = i / (N - 1), p = path[i];
        lo.push(p[2] < T[2] - 1.5 / 8.6 ? sh.at(Math.PI, Math.max(p[2], NECK + 0.03))[1] + 0.8 * tailR(s)[1] : -9);
        ys[i] = Math.max(ys[i], lo[i]);
      }
      for (var it = 0; it < 40; it++) { var y2 = ys.slice(); for (i = 1; i < N - 1; i++) y2[i] = Math.max(lo[i], 0.5 * ys[i] + 0.25 * (ys[i - 1] + ys[i + 1])); y2[N - 1] = Math.max(lo[N - 1], ys[N - 1]); ys = y2; }
      path = path.map(function (p, j) { return [p[0], ys[j], p[2]]; });
      var kTie = 0, best = 9;
      path.forEach(function (p, j) { var dd = Math.hypot(p[0] - T[0], p[1] - T[1], p[2] - T[2]); if (dd < best) { best = dd; kTie = j; } });
      function tangent(j) { return norm(sub(path[Math.min(N - 1, j + 1)], path[Math.max(0, j - 1)])); }
      // the body, a little slimmer than the tail, so the clumps make its outline
      // The tail as a ponytail is built: not one mass but a hierarchy. A slim, dark core fills the middle (the shade
      // inside the tail, seen between the locks). Round it, seven primary locks leave the tie together, bloom out just
      // past it, fall gathered, and part again toward the end, each twisting a little round the tail and ending at
      // its own length. Every primary lock is three secondary locks that lie together near the tie and split apart over
      // the lower half, tapering to points at staggered lengths, their ends cut into strands.
      var B = [], BO = [], brx = [], bry = [];
      for (i = 0; i < N; i++) { var f = frameAx(tangent(i)), r = tailR(i / (N - 1)); B.push(path[i]); BO.push(f.dp); brx.push(r[0] * 0.5); bry.push(r[1] * 0.5); }
      list.push(mesh(tint(tube(B, BO, brx, bry, 201, 16), 0.62), mat));
      var NP = 7;
      for (var pl = 0; pl < NP; pl++) {
        var rp = Math.sin(pl * 12.9898) * 43758.5453; rp -= Math.floor(rp);
        var rq = Math.sin(pl * 4.77 + 1.3) * 24634.6; rq -= Math.floor(rq);
        // (each lock its own: place, length, thickness, twist, and a slow sway of its own as it falls, so the tail is not combed straight)
        var a0 = pl * TAU / NP + 0.6 * (rp - 0.5), endP = 0.74 + 0.26 * ((pl * 5) % NP) / (NP - 1) + 0.06 * (rq - 0.5), sizeP = 0.72 + 0.56 * rq, toneP = [1.0, 0.9, 1.08, 0.95, 1.04, 0.88, 1.0][pl];
        var twist = 0.3 + 0.7 * rp, swA = (0.55 + 0.65 * rq) / 8.6, swF = 1.4 + 1.6 * rp, swP = TAU * rq;
        for (var sl = 0; sl < 3; sl++) {
          var rs = Math.sin(pl * 7.31 + sl * 3.17) * 9631.7; rs -= Math.floor(rs);
          var subW = 0.75 + 0.5 * rs, iEnd = Math.floor(Math.min(1, endP * (0.86 + 0.14 * rs) - 0.04 * sl * (pl % 2)) * (N - 1)), C = [], CO = [], rx = [], ry = [];
          for (var j = kTie - 1; j <= iEnd; j++) {
            var s2 = j / (N - 1), u = (j - (kTie - 1)) / Math.max(1, iEnd - kTie + 1), rr = tailR(s2), fr = frameAx(tangent(j));
            // the primary lock's place round the tail: gathered at the tie, bloomed out past it, falling together, parting
            var fo = lerp(0.22, 0.78, sm(0, 0.16, s2)) - 0.1 * sm(0.25, 0.55, s2) + 0.45 * sm(0.6, 1, s2) * (0.8 + 0.4 * rp);
            var thc = a0 + twist * s2 + 0.35 * sm(0.6, 1, s2) * (rp - 0.5);
            var wob = 0.6 / 8.6 * sm(0.3, 1, s2) * noise2(pl * 3.7, s2 * 4, 5), sway = swA * sm(0.15, 0.6, s2) * Math.sin(swF * Math.PI * s2 + swP);
            var P0 = add(path[j], add(scl(fr.ax, rr[0] * fo * Math.cos(thc) + wob + sway), scl(fr.dp, rr[1] * fo * Math.sin(thc) + 0.5 * sway * Math.cos(swP))));
            // the secondary lock round the primary: together near the tie, splitting over the lower half
            var pr = 0.3 * sizeP, split = lerp(0.3, 1.4 + 0.5 * rs * (sl === 2 ? 1 : 0), sm(0.4 - 0.1 * rs, 0.95, s2)), ths = thc + sl * TAU / 3 + (0.5 + 0.6 * rs) * s2;
            C.push(add(P0, add(scl(fr.ax, rr[0] * pr * split * Math.cos(ths)), scl(fr.dp, rr[1] * pr * split * Math.sin(ths)))));
            var cr = pr * 0.62 * subW * sm(0, 0.05, u + 0.02) * Math.pow(1 - u, 0.55) + 0.012;
            CO.push(fr.dp); rx.push(rr[0] * cr); ry.push(rr[1] * cr * 1.15);
          }
          var tg = tint(tube(C, CO, rx, ry, 211 + pl * 13 + sl * 5, 12), toneP * (0.95 + 0.1 * rs));
          tg.userData.tipLen = 0.32; tg.userData.tipFrac = 0.4;      // (the ends cut into strands over a longer stretch: fine, separate points)
          list.push(mesh(tg, mat));
        }
      }
      // the bangs: shaped locks, as bangs are cut and blow-dried. Each lock roots back on the crown, lifts off the
      // forehead in a C (root lift, a bulge over the brow bone, the tip turning back in to the skin) and sweeps away
      // from the centre as it falls; short and thin in the middle, longer and fuller toward the temples, where
      // the last runs into the face-framing locks. [th at root, th at tip, el at tip, half-width (rogue units), tone]
      // (many wide, overlapping locks in two layers, so the fringe reads as one soft mass with a shaped outline,
      // not as separate spikes; the outline is an arch: brow length in the middle, longer toward the temples)
      var BANGS = [];
      var NB = RG_FULL ? 13 : 8;      // (the full fringe: more, finer locks)
      for (var bl = 0; bl < 2; bl++) for (var bi = 0; bi < NB; bi++) {
        var f = (bi + (bl ? 0.5 : 0)) / (NB - 0.5);                                      // 0 at the centre, 1 at the temple
        if (f > 1.02 || f < 0.25) continue;      // (the middle is left to two hooked locks: see below)      // (one layer only in the middle: it is thin there)
        BANGS.push([0.3 * f, 0.05 + 1.2 * f, 0.25 - 0.5 * Math.pow(f, 1.6) + (bl ? 0.03 : 0), lerp(0.3, 0.38, sm(0, 0.45, f)) * (RG_FULL ? 0.62 : 1), 1 - 0.03 * ((bi * 3 + bl) % 3), bl, 1]);
      }
      [-1, 1].forEach(function (side) {
        BANGS.forEach(function (b, j) {
          if (side < 0 && b[0] < 0.15 && !RG_FULL) return;
          if (side > 0) { b = b.slice(); b[2] += 0.11 * (1 - sm(0.55, 0.95, b[0] / 0.3)); }      // (the left-most ones end at the brow, not over the eye)      // (the inner locks on her left of the parting are cut out: they crossed the centre)
          var jit = 0.01 * Math.sin(j * 7.3 + side * 1.7), th0 = side * b[0] + jit, th1 = side * b[1] + 1.5 * jit, inner = 1 - sm(0.22, 0.6, Math.abs(b[1])), e1 = b[2] + 0.6 * jit, dl = (b[5] ? -0.17 : 0) + 0.055 * ((j * 2 + (side > 0 ? 1 : 0)) % 3 - 1);      // (each lock at its own height over the brow, so overlapping locks do not cut through each other)
          var K = [[0, 1.02, 0.08, 0], [0, 0.86, 0.36 + dl, 0.05], [0, 0.68, 0.58 + dl, 0.16], [0, 0.5, 0.44 + dl, 0.36], [0, lerp(0.5, e1, 0.5), 0.26 + 0.6 * dl, 0.64], [0, e1, (0.1 + 0.4 * dl) * (1 - 0.6 * sm(0.5, 0.95, Math.abs(b[1]) / 1.25)), 1]];      // (the lift is at the root; below the brow the lock falls back to the skin instead of standing off it)
          // (past its root each lock rides on the cap where there is one: at the temples the cap is thicker than the lock's
          // lift, and a lock measured from the scalp dips back into it)
          var STc = RG_FULL ? HAIR_STYLES.ponytailFull : HAIR_STYLES.ponytail;
          var pth = catmull(K.map(function (q) {
            var d = rgDir(-lerp(lerp(th0, th1, q[3]), side * (b[1] - 0.05) - 0.03 + 0.1 * q[3], inner) + 0.17 * Math.pow(q[3], 1.3), q[1]);
            var p0 = onScalp(d, 0), thc = Math.atan2(p0[0], -(p0[1] - 0.04)), ec = STc.edge(thc), base = p0[2] >= ec ? STc.depth(Math.min(1, p0[2]), thc, ec) * sm(0, 0.16, q[3]) : 0;
            return onScalp(d, base + q[2] * (RG_FULL ? 0.45 : 1) / 8.6);
          }), 44), n = pth.length, O = [], rx = [], ry = [];      // (the full fringe lies closer: a fourteen-lock mass at full lift stood off the brow like a visor)
          for (var q = 0; q < n; q++) {
            var Tq = norm(sub(pth[Math.min(n - 1, q + 1)], pth[Math.max(0, q - 1)])), nr = norm(sub(pth[q], RG.HC));
            var ax = norm(cross(Tq, nr)); O.push(norm(cross(ax, Tq)));
            var u = q / (n - 1), ww = b[3] * 1.15 * (0.55 + 0.45 * sm(0, 0.3, u));
            rx.push(ww / 8.6); ry.push(Math.max(0.035, 0.12 * ww) / 8.6);
          }
          if (RG_FULL) {      // (the full fringe: each lock a clump of fine strands over a sheer layer, so it blends into its neighbours)
            list.push(hairVeil(pth, function (u) { return b[3] * 1.5 * (0.6 + 0.4 * sm(0, 0.3, u)) / 8.6; }, b[4], 0.5 + 0.03 * j, 0.75));
            hairClump(pth, O, function (u) { return b[3] * 1.15 * (0.55 + 0.45 * sm(0, 0.3, u)) / 8.6; }, 6, 501 + j + (side > 0 ? 40 : 0), b[4], mat, list, { tipLen: 0.26, stagger: 0.18 });
            return;
          }
          var bg = tint(tube(pth, O, rx, ry, 501 + j + (side > 0 ? 20 : 0), 12), b[4]); bg.userData.thin = b[6]; bg.userData.tipLen = 0.3; bg.userData.rootLen = 0.22;      // (the centre of the fringe is sparse: see-through wisps, not a sheet)
          list.push(mesh(bg, mat));
        });
      });
      // the middle: two narrow locks, as in a French fringe. Each falls nearly straight from the crown and hooks to one
      // side over its last third, its tip curling in toward the brow. [th root, hook (th travel), el at tip, half-width, tone]
      // (each lock is a clump of fine sub-strands, as on a hair card: together near the root, they part toward the
      // end and stop at staggered lengths, which is what makes the end wispy instead of a solid ribbon)
      (function () { var L = [], N = RG_FULL ? 14 : 9; for (var i = 0; i < N; i++) { var t = i / (N - 1); L.push([(RG_FULL ? -0.72 : -0.22) + (RG_FULL ? 1.18 : 0.68) * t, 0.19, 0.16 - 0.09 * t + 0.13 * sm(0.45, 1, t) + 0.025 * Math.sin(i * 2.7), 0.2, [1.0, 0.95, 1.03][i % 3]]); } return L; })().forEach(function (h, k) {      // (a close, even set: each lock overlaps the next, so no skin shows between them)
        var NS = RG_FULL ? 11 : 7, KS = RG_FULL ? 0.03 * (k % 3) : 0.05 * k; h = h.slice();      // (KS: each lock a little over the one before; in the full fringe only over its neighbours, or the last of fourteen floated off the head)
        h[0] += 0.13; h[1] *= 1.3;      // (the whole set sits over toward her right, the viewer's left)
        // a sheer wash of hair under the clump: the strands lie on a thin, see-through layer of finer hair instead of
        // on bare skin; soft across its width and fading out before the strands end
        (function () {
          var K = [[0.86, 0.4, 0.0], [0.68, 0.48, 0.0], [0.5, 0.36, 0.06], [lerp(0.5, h[2] + 0.04, 0.55), 0.2, 0.4], [h[2] + 0.04, 0.07, 1]];
          var cp = catmull(K.map(function (q) { return onScalp(rgDir(-(h[0] + 0.02 + h[1] * Math.pow(q[2], 1.5)), q[0]), (q[1] * (RG_FULL ? 0.4 : 1) + KS) / 8.6); }), 40);
          list.push(hairVeil(cp, function (u) { return h[3] * (RG_FULL ? 2.8 : 1.3) * (1 - 0.35 * sm(0.5, 1, u)) / 8.6; }, h[4], 0.3 + 0.05 * k));
        })();
        for (var si = 0; si < NS; si++) {
          var c = (si + 0.5) / NS - 0.5, rnd = Math.sin(si * 12.9898 + k * 78.233) * 43758.5453, r1 = rnd - Math.floor(rnd), rnd2 = Math.sin(si * 4.1 + k * 9.7) * 9631.7, r2 = rnd2 - Math.floor(rnd2);
          var spread = c * (RG_FULL ? 0.12 : 0.05), short = 0.13 * r1 * (0.4 + Math.abs(c)), hook = h[1] * (0.8 + 0.4 * r2);
          var K = [[1.03, 0.08, 0], [0.86, 0.36, 0.0], [0.68, 0.56, 0.0], [0.5, 0.44, 0.06], [lerp(0.5, h[2] + short, 0.55), 0.27, 0.4], [h[2] + short, 0.1, 1]];
          var pth = catmull(K.map(function (q) { return onScalp(rgDir(-(h[0] + spread * (RG_FULL ? 0.65 + 0.35 * q[2] : 0.25 + 0.75 * q[2]) + hook * Math.pow(q[2], 1.5)), q[0]), (q[1] * (RG_FULL ? 0.4 : 1) + KS + 0.012 * si) / 8.6); }), 44), n = pth.length, O = [], rx = [], ry = [];
          for (var q = 0; q < n; q++) {
            var Tq = norm(sub(pth[Math.min(n - 1, q + 1)], pth[Math.max(0, q - 1)])), nr = norm(sub(pth[q], RG.HC));
            var ax = norm(cross(Tq, nr)); O.push(norm(cross(ax, Tq)));
            var u = q / (n - 1), ww = h[3] * 2.3 / NS * (1 - 0.45 * sm(0.6, 1, u));
            rx.push(ww / 8.6); ry.push(Math.max(RG_FULL ? 0.018 : 0.03, (RG_FULL ? 0.14 : 0.3) * ww) / 8.6);
          }
          var hg = tint(tube(pth, O, rx, ry, 601 + k * 10 + si, 8), h[4] * (0.94 + 0.1 * r2)); hg.userData.tipLen = 0.18; hg.userData.rootLen = 0.22; hg.userData.noShadow = true;      // (their shadow on the forehead read as a pale ghost lock)
          list.push(mesh(hg, mat));
        }
      });
      // the side locks, three at each temple
      [-1, 1].forEach(function (side) {
        WISPS.forEach(function (w, j) {
          // (each a clump of fine strands, as the fringe: together at the root, parting toward the end, stopping at
          // staggered lengths, with a sheer layer of hair under it)
          var base = hangDown(catmull(w[0].map(function (q) { return onScalp(rgDir(side * q[0], q[1]), 0.07 / 8.6); }), 40)), n0 = base.length, NS = 6;
          for (var si = 0; si < NS; si++) {
            var c = (si + 0.5) / NS - 0.5, rnd = Math.sin(si * 12.9898 + j * 78.233 + side * 3.1) * 43758.5453, r1 = rnd - Math.floor(rnd);
            var n = Math.max(8, Math.round(n0 * (1 - 0.22 * r1 * (0.4 + 2 * Math.abs(c))))), pth = [], O = [], rx = [], ry = [];
            for (var q = 0; q < n; q++) {
              var Tq = norm(sub(base[Math.min(n0 - 1, q + 1)], base[Math.max(0, q - 1)])), nr = norm(sub(base[q], RG.HC));
              var ax = norm(cross(Tq, nr)), u = q / (n0 - 1), ww = (w[2] + (w[1] - w[2]) * Math.pow(1 - u, 0.8));
              pth.push(add(add(base[q], scl(ax, c * ww * 1.7 * (0.55 + 0.9 * u) / 8.6)), scl(nr, (0.012 * si) / 8.6)));
              O.push(norm(cross(ax, Tq)));
              var sw = ww * 1.5 / NS; rx.push(sw / 8.6); ry.push(Math.max(0.03, 0.3 * sw) / 8.6);
            }
            var sg = tint(tube(pth, O, rx, ry, 301 + j * 10 + si + (side > 0 ? 100 : 0), 8), 0.95 + 0.1 * r1); sg.userData.tipLen = 0.14; sg.userData.rootLen = 0.12; sg.userData.noShadow = true;
            list.push(mesh(sg, mat));
          }
        });
      });
      // the strands along the hairline: each root a little below to a little above the hairline, growing along the
      // comb (back toward the tie) and rising into the hair; locks of strands share a tone; fine baby hairs below
      var pos = [], col = [], suv = [], idx = [], rnd = (function () { var a = 977; return function () { a = (a * 16807) % 2147483647; return a / 2147483647; }; })();
      for (var tries = 0; tries < 0 && pos.length < 3 * 2 * 5 * 1800; tries++) {
        var th = (rnd() * 2 - 1) * 1.75, v = -0.035 + rnd() * 0.2;
        if (rnd() > 0.06 + 0.94 * sm(-0.02, 0.05, v)) continue;      // (rooted at the hairline and above, growing back into the hair: few strays below it, so it reads as a hairline, not stubble)
        if (Math.abs(th) > 1.2 && Math.abs(th) < 2.0) continue;                // (no hairline strands over the ears)
        var baby = v < -0.012, root = onScalp(rgDir(-th, RG_HAIRLINE(Math.abs(th)) + v), 0.0008);
        var len = (baby ? 0.012 + 0.014 * rnd() : 0.03 + 0.035 * rnd()), wid = baby ? 0.0011 : 0.0019;
        var tone = (0.94 + 0.1 * noise2(th * 9, v * 4, 17)) * (baby ? 1.06 : 1), base = idx.length ? pos.length / 3 : 0, p0 = root;
        for (k = 0; k <= 4; k++) {
          var u2 = k / 4, dn = norm(sub(p0, RG.HC)), g = norm(sub(A, scl(dn, dot(dn, A))));
          g = norm(add(g, scl(cross(dn, g), 0.35 * noise2(th * 7, v * 5 + u2, 23))));      // (each wanders a little off the comb)
          var acr = norm(cross(g, dn)), ww2 = wid * (1 - 0.6 * u2), lift = 0.0008 + 0.012 * u2 * u2 * sm(-0.05, 0.1, v);
          var c0 = add(onScalp(dn, 0), scl(dn, lift));
          [-1, 1].forEach(function (sd) { var q2 = add(c0, scl(acr, sd * ww2)); pos.push(q2[0] * HH, q2[2] * HH, -q2[1] * HH); col.push(tone, tone, tone);
            suv.push((Math.atan2(q2[0], -(q2[1] - 0.04)) + Math.PI) / TAU, 1 - clamp((1 - q2[2]) / 3, 0, 1)); });
          if (k < 4) { var b0 = base + k * 2; idx.push(b0, b0 + 1, b0 + 2, b0 + 1, b0 + 3, b0 + 2); }
          p0 = add(c0, scl(g, len / 4));
        }
      }
      var sg = new THREE.BufferGeometry();
      sg.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); sg.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); sg.setAttribute('uv', new THREE.Float32BufferAttribute(suv, 2));
      sg.setIndex(idx); sg.computeVertexNormals();
      if (pos.length) list.push(mesh(sg, mat));
      // the tie: a leather thong wound three times round the root of the tail
      if (!LEATHER) LEATHER = new THREE.MeshStandardMaterial({ color: 0x5c3d2b, roughness: 0.7, vertexColors: true, envMapIntensity: 0.4 });
      var seg = path.slice(Math.max(0, kTie - 4), kTie + 6), SO = [], srx = [], sry = [];
      seg.forEach(function (p, j) {
        var u3 = j / (seg.length - 1), r3 = (0.8 + 0.07 * Math.abs(Math.sin(3 * Math.PI * u3)) - 0.06 * Math.pow(2 * u3 - 1, 8)) / 8.6;
        SO.push(frameAx(norm(sub(seg[Math.min(seg.length - 1, j + 1)], seg[Math.max(0, j - 1)]))).dp); srx.push(r3); sry.push(r3 * 0.85);
      });
      list.push(mesh(tube(seg, SO, srx, sry, 401, 24), LEATHER));
      return list;
    } };

  /* Bun: a knotted bun on the back of the crown with curtain bangs, everything else swept up into it (see
     face-creator/knotted-bun-research.md). Not a coil of rings round one centre: it is built the way a messy knot is
     made. The hair is gathered up to the tie in locks; the tail is split into sections, each twisted as a rope and
     wrapped round its own tilted axis, the sections running opposite ways so they cross, over and under in turn;
     loops pulled out of the mass and pancaked (pinched at the legs, wide at the apex) with a dark hollow inside;
     ends tucked under a band (narrowing and darkening as they go under), one end and a few short pieces escaping and
     falling, and fine flyaways last. A dark core under it all, so every gap shows shade, not scalp. */
  function knotBun(sh, mat) {
    var list = [], zk = 0.86, K = sh.at(Math.PI, zk), n = sh.normal(Math.PI, zk), i, j, k;
    function rnd(q) { var r = Math.sin(q * 12.9898 + 4.1) * 43758.5453; return r - Math.floor(r); }
    var e1 = norm(sub([1, 0, 0], scl(n, n[0]))), e2 = cross(n, e1), DOWN = [0, 0, -1];
    // the knot's body: an ellipsoid round CD (RA across, RB along the head's up-down, RC out from it), the bands lie on it
    var RA = 0.155, RB = 0.148, RC = 0.135, CD = add(K, scl(n, 0.062));      // (a ball standing on the head, the bands pulled tight on it)
    function surfR(d) { var a = dot(d, e1) / RA, b = dot(d, e2) / RB, c = dot(d, n) / RC; return 1 / Math.sqrt(a * a + b * b + c * c); }
    function onKnot(d, off) { d = norm(d); return add(CD, scl(d, surfR(d) + off)); }
    function around(psi) { return add(scl(e1, Math.cos(psi)), scl(e2, Math.sin(psi))); }
    // (a few passes of neighbour averaging: no sharp corner where a band turns along the knot's foot)
    function relax(P, passes) { for (var it = 0; it < passes; it++) { var Q = P.map(function (p) { return p.slice(); }); for (var r = 1; r < P.length - 1; r++) P[r] = add(scl(Q[r], 0.5), scl(add(Q[r - 1], Q[r + 1]), 0.25)); } return P; }
    // shade a tube row by row (f(i) for the i-th point of its path; the two end caps take the end rows' shade)
    function rows(geo, np, sides, f) {
      var c = geo.attributes.color, S1 = sides + 1;
      for (var r = 0; r < np; r++) { var m = f(r); for (var s = 0; s < S1; s++) { var v = r * S1 + s; c.setXYZ(v, c.getX(v) * m, c.getY(v) * m, c.getZ(v) * m); } }
      var m0 = f(0), m1 = f(np - 1), v0 = np * S1; c.setXYZ(v0, c.getX(v0) * m0, c.getY(v0) * m0, c.getZ(v0) * m0); c.setXYZ(v0 + 1, c.getX(v0 + 1) * m1, c.getY(v0 + 1) * m1, c.getZ(v0 + 1) * m1);
      return geo;
    }

    // 1. the core: a dark, low dome under the knot
    (function () {
      var B = [], BO = [], rx = [], ry = [];
      for (i = 0; i <= 28; i++) { var t = i / 28, pr = Math.sqrt(Math.max(0, 1 - Math.pow(2 * t - 1, 2))) + 0.02; B.push(add(CD, scl(n, lerp(-RC, RC, t) * 0.96))); BO.push(e2); rx.push(RA * 0.97 * pr); ry.push(RB * 0.97 * pr); }
      var g = tint(tube(B, BO, rx, ry, 51, 24), 0.62); g.userData.tipLen = 0.01; list.push(mesh(g, mat));
    })();

    // 2. the gather: locks from all round the hairline up to the knot's foot, riding the cap
    var c0 = [0, 0.1, 0.6];
    function onHair(d) {
      var lo = 0.05, hi = 1.0;
      for (var q = 0; q < 30; q++) {
        var mid = (lo + hi) / 2, p = add(c0, scl(d, mid)), th = Math.atan2(p[0], -(p[1] - 0.04)), s = sh.at(th, p[2]);
        if (p[2] < s[2] + 0.03 && Math.hypot(p[0], p[1] - 0.04) < Math.hypot(s[0], s[1] - 0.04) && p[2] < 1.08) lo = mid; else hi = mid;
      }
      return add(c0, scl(d, lo));
    }
    var NG = 26;
    for (j = 0; j < NG; j++) {
      var thr = lerp(-2.95, 2.95, j / (NG - 1)) + 0.05 * (rnd(j + 3) - 0.5), a = Math.abs(thr);
      if (window.DBG && DBG.noGather) continue;
      if (a < 1.25) continue;      // (over the top the cap's own strands run to the knot: locks laid over the crown came out of it in tabs)
      var zr = HAIR_STYLES.bun.hairline(thr) + 0.06, root = sh.at(thr, zr);
      // where it meets the knot: on the foot, on the side it comes from
      var rel = sub(root, CD), toward = norm(sub(rel, scl(n, dot(rel, n)))), foot = add(add(CD, scl(toward, 0.75 * surfR(toward))), scl(n, -0.03));
      var d0 = norm(sub(root, c0)), d1 = norm(sub(foot, c0)), P = [], O = [];
      for (k = 0; k <= 40; k++) {
        var t = k / 40, d = norm(add(scl(d0, 1 - t), scl(d1, t))), p = onHair(d);
        P.push(add(p, scl(d, 0.0 + 0.003 * Math.sin(Math.PI * t) + 0.012 * sm(0.8, 1, t)))); O.push(d);
      }
      // (a messy gather: a small bow sideways in a few of them)
      var bow = (rnd(j * 7 + 1) - 0.5) * 0.02;
      for (k = 0; k <= 40; k++) { var tt = k / 40, T = norm(sub(P[Math.min(40, k + 1)], P[Math.max(0, k - 1)])), ax = norm(cross(T, O[k])); P[k] = add(P[k], scl(ax, bow * Math.sin(Math.PI * tt))); }
      var tone = 0.9 + 0.12 * rnd(j * 3 + 2);
      hairClump(P, O, function (u) { return lerp(0.026, 0.02, u); }, 7, 1100 + j, tone, mat, list, { tipLen: 0.02, stagger: 0.05, spread: 0.7, rootLen: 0.06 });
    }

    // 2b. the front: combed sections either side of a centre part, from the hairline up over the top to the knot's
    // foot. Each lies on the cap a little proud of it, lit along its top with a dark trough beside it, so from the
    // front the sweep shows as ridgelines converging on the knot (the reference: a top knot seen from the front).
    (function () {
      var STb = HAIR_STYLES.bun, A = bunAxis(), NF = 6;
      function capAt(d, lift) {
        var p0 = onScalp(d, 0), th = Math.atan2(p0[0], -(p0[1] - 0.04)), e = STb.edge(th);
        return onScalp(d, (p0[2] >= e ? STb.depth(Math.min(1, p0[2]), th, e) : 0) + lift);
      }
      // (shade a section across its width: full where it faces straight out from the head, darker as its sides turn
      // down into the groove. Lit from the front, a dome barely shades itself; painted, the crest stands out.)
      function ridgeShade(g, lo) {
        var p = g.attributes.position, nn = g.attributes.normal, c = g.attributes.color, hc = [RG.HC[0] * HH, RG.HC[2] * HH, -RG.HC[1] * HH];
        for (var v = 0; v < p.count; v++) {
          var o = norm([p.getX(v) - hc[0], p.getY(v) - hc[1], p.getZ(v) - hc[2]]), f = Math.max(0, o[0] * nn.getX(v) + o[1] * nn.getY(v) + o[2] * nn.getZ(v));
          var k = lerp(lo, 1.08, Math.pow(f, 1.6));
          c.setXYZ(v, c.getX(v) * k, c.getY(v) * k, c.getZ(v) * k);
        }
        return g;
      }
      function slerpD(a, b, t) { var w = Math.acos(clamp(dot(a, b), -1, 1)); if (w < 1e-4) return a.slice(); return norm(add(scl(a, Math.sin((1 - t) * w) / Math.sin(w)), scl(b, Math.sin(t * w) / Math.sin(w)))); }
      [-1, 1].forEach(function (s) {
        // (past the temple the sections carry on round the side, over and behind the ear: NSd more a side, so the sides
        // are combed up to the knot as the front is, with no gaps of bare cap between)
        var NSd = 4;
        for (var ly = 0; ly < 2; ly++) for (var q = 0; q < NF + NSd - ly; q++) {
          if (ly && q + 0.5 > NF - 1) continue;      // (no dark under-layer round the side: its ends showed above the ear as dark ticks)
          var x = q + 0.5 * ly, u = x / (NF - 1), th = s * (x <= NF - 1 ? lerp(0.15, 1.15, u) : lerp(1.15, 1.95, (x - NF + 1) / NSd)), e = STb.hairline(th);
          headPoint(x <= NF - 1 ? e - 0.012 : Math.max(e, 0.6) - 0.035, th);      /* (round the side they rise out of the scalp at the hairline over the ear, as at the front; not down at the sideburn) */ var d0 = norm(sub([OUT[0], OUT[1], OUT[2]], RG.HC));
          // (the end: just inside the knot's foot, on the side facing the lock, a little apart from its neighbours)
          var fw = norm(sub([0, -1, 0], scl(A, -A[1]))), lat = norm(cross(A, fw)), d1 = norm(add(A, add(scl(fw, 0.27 - 0.1 * u), scl(lat, s * Math.sign(dot(lat, [1, 0, 0])) * (0.05 + 0.2 * u)))));
          // (by way of a point up and out to its own side: from the front the sections leave the part on the diagonal,
          // up and outward, before they turn back to the knot)
          var fan = (1 - sm(0.3, 1.0, u)), tm = 0.38;
          // (sk: round the side, over the ear, the sections lie flatter and grow out of the scalp over a longer run, or
          // their roots stand off it as a ledge seen from the side)
          var sk = sm(NF - 2, NF, x);
          headPoint(Math.min(0.97, e + 0.12 + 0.05 * fan), th + s * 0.42 * fan); var dm = norm(sub([OUT[0], OUT[1], OUT[2]], RG.HC));
          var P = [], O = [], NP = 60, r1 = rnd(q * 9 + ly * 31 + (s > 0 ? 5 : 0));
          for (var k2 = 0; k2 < NP; k2++) {
            var t = k2 / (NP - 1), d = t < tm ? slerpD(d0, dm, t / tm) : slerpD(dm, d1, (t - tm) / (1 - tm));
            // (fanned out from the part: each section first sweeps out to its own side, left or right, then turns back up
            // to the knot, as hair combed away from a centre part does. Most beside the part, less toward the temple.)
            d = norm(add(d, scl([1, 0, 0], s * 0.06 * (1 - sm(0.2, 1.1, u)) * Math.sin(Math.PI * Math.pow(Math.min(1, t * 1.25), 0.8)))));
            var lift = lerp(-0.02 - 0.012 * sk, 0.004, sm(0.0, 0.12 + 0.18 * sk, t)) + (ly ? 0.002 : 0.009 * (1 - 0.6 * sk)) * Math.pow(Math.sin(Math.PI * sm(0, 0.6, t)), 0.8) * (1 - 0.5 * u) + 0.006 * sm(0.85, 1, t);
            P.push(capAt(d, lift)); O.push(d);
          }
          relax(P, 4);
          // (two layers: six full sections a side on top, and under them, in the grooves between, darker ones lying low)
          var tone = (ly ? 0.74 : 1.06) + 0.05 * (r1 - 0.5), w0 = (ly ? 0.056 : 0.046) * (1 - 0.15 * Math.min(u, 1)) * (x > NF - 1 ? 1.8 : 1);      // (wider round the side: the head is broader there, and the sections further apart)
          // (a dark sheer layer under each lock: it shows in the trough between two locks, the shade that makes the ridge)
          // (each section is one smooth, domed ribbon, not a clump of fine strands: fine strands side by side up the
          // forehead read as a fringe. The dome catches the light along its top, the gap beside it lies in the cap's
          // shade, and that is the ridgeline. Its root starts under the skin just below the hairline and
          // comes out of it there, so the hairline is the ribbons rising out of the scalp, not their rounded ends.)
          var rxs = [], rys = [];
          for (var k3 = 0; k3 < NP; k3++) { var tt = k3 / (NP - 1), ww = w0 * (0.85 + 0.15 * sm(0, 0.1, tt)) * (1 - 0.45 * sm(0.55, 1, tt)); rxs.push(ww); rys.push(ww * lerp(0.14 - 0.08 * sk, (ly ? 0.18 : 0.3) * (1 - 0.35 * sk), sm(0.04, 0.2 + 0.2 * sk, tt))); }
          var gS = tint(tube(P, O, rxs, rys, 1600 + q * 4 + ly * 2 + (s > 0 ? 60 : 0), 14), tone); if (!ly) ridgeShade(gS, 0.68);
          gS.userData.tipLen = 0.05; gS.userData.rootLen = 0.004; list.push(mesh(gS, mat));
        }
      });
      // (the part's edge: one line both sides share, every lock beside the part starting on it. Its half-width tapers
      // from the hairline back to the crown, as a real part narrows; pe is that half-width in head units, partTh the
      // angle round the head at which a lock w wide has its inner edge on the line.)
      var eP = STb.hairline(0);
      function pe(z) { return lerp(0.0006, -0.006, sm(eP, 0.94, z)); }      // (it closes before the crown: past that the two sides overlap, converging on the knot)
      function rxyAt(z) { headPoint(Math.min(0.985, z), 0); return Math.max(0.06, Math.hypot(OUT[0], OUT[1] - 0.04)); }
      function partTh(z, w) { return (pe(z) + w) / rxyAt(z); }
      // (the scalp in the part lies in shade: a sheer dark wash either side of the line, close along each edge, so the
      // part reads as scalp between the roots with a pale thread down its middle, not as a white cut)
      [-1, 1].forEach(function (s) {
        var cp = [];
        for (var k = 0; k < 40; k++) { var z = lerp(eP + 0.003, 0.95, k / 39); headPoint(z, s * 0.001 / rxyAt(z)); cp.push(onScalp(norm(sub([OUT[0], OUT[1], OUT[2]], RG.HC)), 0.0015)); }
        list.push(hairVeil(cp, function (u) { return lerp(0.006, 0.004, u); }, 0.55, 0.2 + (s > 0 ? 0.5 : 0), 0.8));
      });
      // (under the seam, a soft wash of root colour along the centre line: where two rows of locks meet at the part the
      // dips between them showed diamonds of bare skin; now they show roots. A wash, not a strip of hair: a solid
      // strip read as a rod lying in the part.)
      (function () {
        var cp = [], N = 60;
        for (var k = 0; k < N; k++) { headPoint(lerp(eP + 0.004, 0.95, k / (N - 1)), 0); cp.push(capAt(norm(sub([OUT[0], OUT[1], OUT[2]], RG.HC)), 0.003)); }
        var vr = hairVeil(cp, function (u) { return 0.02; }, 0.7, 0.3, 1), c = vr.geometry.attributes.color;
        for (var v = 0; v < c.count; v++) { var x = (v % 9) / 4 - 1, u = Math.floor(v / 9) / (N - 1); c.setW(v, Math.pow(1 - x * x, 1.6) * sm(0, 0.05, u) * (1 - sm(0.85, 1, u))); }
        vr.renderOrder = 2; list.push(vr);
      })();
      // (the scalp seen down the part: a pale line over the root wash, brightest at its centre and fading into the roots
      // either side. Its colour is measured from the reference photo: scalp is the skin colour made greyer and cooler.
      // It is uneven on purpose: it wanders a little, swells and thins, and breaks, as scalp does seen between hairs.)
      (function () {
        var cp = [], N = 90, sk = new THREE.Color(P_SKIN()), SC = [sk.r * 0.80, sk.g * 0.83, sk.b * 0.88];
        function nz(u, f, o) { var a = u * f + o, i = Math.floor(a), fr = a - i; fr = fr * fr * (3 - 2 * fr); return lerp(rnd(i * 13 + 7), rnd(i * 13 + 20), fr); }
        for (var k = 0; k < N; k++) { var u0 = k / (N - 1), zz = lerp(eP + 0.002, 0.945, u0); headPoint(zz, (nz(u0, 7, 0) - 0.5) * 0.002 / rxyAt(zz)); cp.push(capAt(norm(sub([OUT[0], OUT[1], OUT[2]], RG.HC)), 0.0135)); }      /* (lifted to just over the locks' roots: lower, the locks cut its soft sides off and left a hard edge) */
        var vm = hairVeil(cp, function (u) { return lerp(0.013, 0.007, u) * (0.75 + 0.5 * nz(u, 22, 3)); }, 1, 0.45, 1), c = vm.geometry.attributes.color;
        for (var v = 0; v < c.count; v++) {
          var x = (v % 9) / 4 - 1, u = Math.floor(v / 9) / (N - 1), f = Math.pow(1 - x * x, 4), br = 0.45 + 0.55 * sm(0.15, 0.6, nz(u, 31, 9)), tn = 0.9 + 0.2 * nz(u, 40, 5);
          c.setXYZW(v, SC[0] * tn, SC[1] * tn, SC[2] * tn, f * br * sm(0, 0.04, u) * (1 - sm(0.65, 1, u)) * 0.8);
        }
        vm.renderOrder = 3; list.push(vm);
      })();
      // (root hairs: fine short hairs leaving the part one by one to either side, lying over the pale line's edges. They
      // turn its two straight sides into a ragged band a few hairs wide, which is what makes a part read as hair growing
      // out of scalp.)
      [-1, 1].forEach(function (s) {
        var NH = 46;
        for (var k = 0; k < NH; k++) {
          var r1 = rnd(k * 17 + (s > 0 ? 3 : 11)), r2 = rnd(k * 29 + (s > 0 ? 5 : 2)), r3 = rnd(k * 41 + (s > 0 ? 9 : 4));
          var z0 = lerp(eP + 0.004, 0.935, (k + r1) / NH), x0 = lerp(-0.0012, 0.003, r2), len = lerp(0.012, 0.02, r3), P = [], O = [], rxs = [], rys = [], NP = 8;
          for (var k2 = 0; k2 < NP; k2++) {
            var t = k2 / (NP - 1), zz = Math.min(0.975, z0 + (0.006 + 0.008 * r3) * t * t), xx = x0 + len * t; headPoint(zz, s * xx / rxyAt(zz));
            var d = norm(sub([OUT[0], OUT[1], OUT[2]], RG.HC)); P.push(capAt(d, lerp(0.001, 0.0085, sm(0, 0.5, t)))); O.push(d); rxs.push(0.0011 * (1 - 0.3 * t)); rys.push(0.0009);
          }
          var gH = tint(tube(P, O, rxs, rys, 2100 + k + (s > 0 ? 60 : 0), 5), 0.72 + 0.3 * r2); gH.userData.tipLen = 0.004; gH.userData.rootLen = 0.003; list.push(mesh(gH, mat));
        }
      });
      // (along the part itself: sections rooted on the part line from the hairline back over the top, each combed out
      // to its own side and back to the knot, lying over the front sections. The part is then a clean line of scalp
      // with the hair leaving it on either side, as in a real centre part.)
      [-1, 1].forEach(function (s) {
        var NPp = 5;
        for (var k = 0; k < NPp; k++) {
          var v = k / (NPp - 1), e = STb.hairline(0), zr = lerp(e + 0.02, 0.93, Math.pow(v, 0.85)), th = s * partTh(zr, 0.036);
          headPoint(zr, th); var d0 = norm(sub([OUT[0], OUT[1], OUT[2]], RG.HC));
          var fw = norm(sub([0, -1, 0], scl(A, -A[1]))), lat = norm(cross(A, fw)), sg = s * Math.sign(dot(lat, [1, 0, 0]));
          var d1 = norm(add(A, add(scl(fw, 0.22 - 0.1 * v), scl(lat, sg * (0.07 - 0.05 * v)))));
          var P = [], O = [], NP = 50;
          for (var k2 = 0; k2 < NP; k2++) {
            var t = k2 / (NP - 1), d = slerpD(d0, d1, t);
            d = norm(add(d, scl([1, 0, 0], s * (0.035 - 0.02 * v) * Math.sin(Math.PI * Math.pow(Math.min(1, t * 1.15), 0.7)))));
            var lift = lerp(-0.012, 0.008, sm(0, 0.12, t)) + 0.005 * Math.sin(Math.PI * sm(0, 0.7, t)) + 0.006 * sm(0.85, 1, t);
            P.push(capAt(d, lift)); O.push(d);
          }
          relax(P, 4);
          var rxs = [], rys = [], w0 = 0.036;
          for (var k3 = 0; k3 < NP; k3++) { var tt = k3 / (NP - 1), ww = w0 * (1 - 0.45 * sm(0.55, 1, tt)); rxs.push(ww); rys.push(ww * lerp(0.12, 0.28, sm(0.03, 0.2, tt))); }
          var gP = ridgeShade(tint(tube(P, O, rxs, rys, 1750 + k + (s > 0 ? 10 : 0), 14), 1.08 + 0.04 * (rnd(k * 7 + (s > 0 ? 3 : 0)) - 0.5)), 0.68);
          gP.userData.tipLen = 0.05; gP.userData.rootLen = 0.004; list.push(mesh(gP, mat));
        }
      });
      // (over it all, the front's sideways flow: a few long locks from the part combed out across the front, almost level
      // at first, curving down over the temple and tucking under the side hair on their way back. They lie on top, so
      // the front reads as hair swept to either side of the part, not straight up.)
      [-1, 1].forEach(function (s) {
        var e0 = STb.hairline(0);
        [[0.02, 1.18, 0.0, 0.04], [0.055, 1.26, 0.02, 0.04], [0.09, 1.34, 0.04, 0.039], [0.13, 1.42, 0.06, 0.038], [0.17, 1.5, 0.08, 0.036], [0.21, 1.58, 0.1, 0.034], [0.25, 1.66, 0.12, 0.032], [0.29, 1.74, 0.14, 0.03], [0.33, 1.82, 0.16, 0.028]].forEach(function (L, k) {
          if (k > 6) return;
          // (the rows start evenly along the part, from the hairline to where it closes. Height bunches up toward the top of
          // the head, so the steps in height shrink as they go: dz is this row's height above the hairline.)
          var kr = k / 6, dz = 0.022 + (0.93 - e0 - 0.022) * (1 - Math.pow(1 - kr, 2)), kf = sm(0.5, 1, kr), z0 = e0 + L[0], thE = L[1], zE = STb.hairline(s * thE) + 0.06 + L[2], P = [], O = [], NP = 64;
          for (var k2 = 0; k2 < NP; k2++) {
            var t = k2 / (NP - 1), th = s * lerp(0.008, thE, Math.pow(t, 0.85)), z = STb.hairline(th) + dz * (1 - 0.25 * t) + 0.012 * Math.sin(Math.PI * t);      // (each one follows the hairline's curve, the lowest close along it: no square shoulder beside the part)
            headPoint(Math.min(0.985, z), th); var d = norm(sub([OUT[0], OUT[1], OUT[2]], RG.HC));
            var xo = Math.abs(OUT[0]), pz = pe(Math.min(0.985, z)), lift = lerp(-0.012, (0.016 + 0.002 * k) * (1 - 0.6 * kf), sm(pz - 0.02, pz + 0.0, xo)) - 0.03 * sm(0.8, 1, t);      // (it starts inside the part, under the scalp, and comes out of it exactly at the part's edge: the edge is then one straight line, the same on both sides, not the lock's rounded end. Tucked under at the far end.)
            P.push(capAt(d, lift)); O.push(d);
          }
          relax(P, 4);
          var rxs = [], rys = [];
          // (a rounded end at the part: each lock starts as a narrow round tip about as wide as the spacing between rows and
          // swells to full width over its first stretch, so the rows meet the part in a run of small round ends with the
          // fine root hairs showing in the scoops between them, not in pinched points)
          var acc = [0]; for (var k4 = 1; k4 < NP; k4++) acc.push(acc[k4 - 1] + Math.hypot(P[k4][0] - P[k4 - 1][0], P[k4][1] - P[k4 - 1][1], P[k4][2] - P[k4 - 1][2]));
          for (var k3 = 0; k3 < NP; k3++) { var tt = k3 / (NP - 1), r0 = 0.02, rr = Math.min(1, acc[k3] / r0), rc = Math.sqrt(Math.max(0.12, 1 - Math.pow(1 - rr, 2))), ww = lerp(r0, L[3], Math.pow(sm(0, 0.04, acc[k3]), 0.6)) * rc * (1 - 0.35 * sm(0.6, 1, tt)); rxs.push(ww); rys.push(L[3] * (1 - 0.35 * sm(0.6, 1, tt)) * lerp(0.16, 0.26 - 0.14 * kf, sm(0.03, 0.15, tt)) * Math.max(0.5, rc)); }
          var gO = ridgeShade(tint(tube(P, O, rxs, rys, 1900 + k + (s > 0 ? 20 : 0), 14), 1.08 + 0.05 * (rnd(k * 5 + (s > 0 ? 2 : 0)) - 0.5)), 0.7);
          gO.userData.tipLen = 0.05; gO.userData.rootLen = 0.004; list.push(mesh(gO, mat));
        });
      });
    })();

    // 2c. the face frame: two loose tendrils a side, left out of the sweep at the temple. Each rises out of the
    // hairline there and falls beside the cheek in a soft wave, close to the face; nothing crosses over the top.
    (function () {
      var STb = HAIR_STYLES.bun;
      [-1, 1].forEach(function (s) {
        [[1.08, 0.056, 0.0, 1.0], [1.13, 0.042, 0.7, 0.94], [1.2, 0.046, 1.3, 0.86], [1.27, 0.04, 1.9, 0.98], [1.34, 0.044, 2.4, 0.92]].forEach(function (L, li) {
          var th0 = s * L[0], z0 = STb.hairline(th0) + 0.08, zh = STb.hairline(th0), zEnd = [-0.14, -0.2, -0.1, -0.24, -0.16][li], P = [], O = [], NP = 48;
          for (var k = 0; k < NP; k++) {
            var t = k / (NP - 1), z = lerp(z0, zEnd, Math.pow(t, 0.9)), th = th0 + s * (0.12 * sm(0.1, 0.55, t) + 0.12 * sm(0.4, 1, t)), free = sm(zh, zh - 0.12, z);      // (free: 0 while it lies on the scalp, 1 once it has fallen clear)
            headPoint(Math.max(z, NECK + 0.05), th);
            var o = norm([Math.sin(th), -Math.cos(th), 0.6 * (1 - free)]);
            var off = lerp(-0.008, 0.006, sm(0, 0.12, t)) + 0.026 * free + 0.075 * Math.pow(t, 1.4) * free;      // (and flares out from the face as it falls)      // (rooted under the combed sections, it runs down the scalp, out of the hairline, then lifts away)
            var w = 0.036 * Math.sin(Math.PI * 3.2 * t + L[2]) * free;      // (the wave, side to side)
            var side = norm([Math.cos(th), Math.sin(th), 0]);
            P.push(add(add([OUT[0], OUT[1], OUT[2]], scl(o, off)), scl(side, w))); O.push(o);
          }
          relax(P, 3);
          hairClump(P, O, function (u) { return L[1] * (0.6 + 0.4 * sm(0, 0.2, u)) * (1 + 0.25 * sm(0.4, 0.8, u) - 0.55 * sm(0.75, 1, u)); }, 9, 1800 + li + (s > 0 ? 10 : 0), L[3] * 1.04, mat, list, { tipLen: 0.12, stagger: 0.25, spread: 0.75, rootLen: 0.01 });
        });
      });
    })();

    // 3. the bands: [axis tilt, axis azimuth, latitude, turns, way round, start angle, half-width, tone, end, rope]
    // (few and broad: a collar round the foot and two wide bands crossing once over the top. More bands than this
    // tangle into a mess instead of reading as a knot.)
    var BANDS = [
      [0.12, 0.6, 0.3, 1.08, 1, 0.3, 0.06, 0.92, 'tuck', false],       // the collar: round the foot, darker
      [1.45, 0.5, 0.1, 0.56, -1, 0.2, 0.085, 1.1, 'tuck', true],       // over the top, one way
      [1.35, 2.3, 0.02, 0.6, 1, 3.3, 0.082, 1.02, 'tuck', true],       // over the top the other way, crossing it
      [1.0, 4.2, 0.35, 0.62, -1, 1.6, 0.075, 1.06, 'free', true]       // round the shoulder of the ball, closing it; its end slips out
    ];
    var NB = 130, paths = [];
    BANDS.forEach(function (b, bi) {
      var ax = norm(add(scl(n, Math.cos(b[0])), scl(around(b[1]), Math.sin(b[0])))), f1 = norm(sub(e1, scl(ax, dot(e1, ax)))), f2 = cross(ax, f1), D = [];
      for (k = 0; k < NB; k++) {
        var s = k / (NB - 1), phi = b[5] + b[4] * TAU * b[3] * s;
        var d = norm(add(scl(add(scl(f1, Math.cos(phi)), scl(f2, Math.sin(phi))), Math.cos(b[2])), scl(ax, Math.sin(b[2]))));
        var up = dot(d, n), lack = -0.25 - up; d = norm(add(d, scl(n, 0.5 * (lack + Math.sqrt(lack * lack + 0.02)))));          // (never under the knot's foot: it hugs the head there)
        d = norm(add(d, scl(around(phi), 0.11 * noise2(bi * 3.1, s * 3, 77))));          // (no wrap is a true circle)
        D.push(d);
      }
      paths.push({ b: b, D: D, off: D.map(function () { return 0; }), up: D.map(function () { return 0; }), dn: D.map(function () { return 0; }), dark: D.map(function () { return 0; }) });
    });
    // the crossings: where two bands meet, one passes over and presses the other down, over and under in turn along each
    var X = [];
    for (var p1 = 0; p1 < paths.length; p1++) for (var p2 = p1 + 1; p2 < paths.length; p2++) {
      var A = paths[p1], Bp = paths[p2], thrA = (A.b[6] + Bp.b[6]) * 1.1 / 0.15, best = [];
      for (k = 8; k < NB - 4; k++) {
        var mn = 9, ml = -1;
        for (var l = 8; l < NB - 4; l++) { var ang = Math.acos(clamp(dot(A.D[k], Bp.D[l]), -1, 1)); if (ang < mn) { mn = ang; ml = l; } }
        if (mn < thrA) best.push([k, ml, mn]);
      }
      // keep one per meeting: the closest point of each run of near points
      var run = [];
      best.concat([[1e9, 0, 0]]).forEach(function (q) {
        if (run.length && q[0] - run[run.length - 1][0] > 3) { var m = run.reduce(function (x, y) { return y[2] < x[2] ? y : x; }); X.push({ a: p1, b: p2, ka: m[0], kb: m[1] }); run = []; }
        run.push(q);
      });
    }
    X.sort(function (x, y) { return x.ka - y.ka; });
    var last = paths.map(function (q, qi) { return qi === 0 ? 1 : -1; });      // (the first wrap starts under: everything else was wound over it)
    X.forEach(function (x) {
      var aOver = last[x.a] < 0; if (x.a === 0) aOver = false;
      if (x.b === paths.length - 1) aOver = false;                             // (the last band wound goes over at its crossings)
      last[x.a] = aOver ? 1 : -1; last[x.b] = aOver ? -1 : 1;
      var th = (paths[x.a].b[6] + paths[x.b].b[6]) * 0.42;
      [[x.a, x.ka, aOver], [x.b, x.kb, !aOver]].forEach(function (e) {
        var P = paths[e[0]], wk = P.b[6] * 1.6 / (0.95 * TAU * 0.15 * P.b[3] / NB);   // (about one and a half widths, in samples)
        for (k = 0; k < NB; k++) { var g = Math.exp(-Math.pow((k - e[1]) / wk, 2)); if (e[2]) P.up[k] = Math.max(P.up[k], 0.32 * th * g); else { P.dn[k] = Math.max(P.dn[k], 0.2 * th * g); P.dark[k] = Math.max(P.dark[k], g); } }
      });
    });
    // (the strongest crossing at each point sets the lift, so neighbouring crossings do not stack it into a hoop)
    paths.forEach(function (P) { for (k = 0; k < NB; k++) P.off[k] = P.up[k] - P.dn[k]; });
    // each band into geometry
    paths.forEach(function (P, bi) {
      var b = P.b, pts = [], OUTS = [], W = [], free = b[8] === 'free';
      for (k = 0; k < NB; k++) {
        var s = k / (NB - 1), rf = lerp(0.78, 1, sm(0, 0.18, s)) * (free ? 1 : 1 - 0.2 * sm(0.86, 1, s));
        var crest = 0.62 + 0.38 * Math.pow(Math.sin(Math.PI * 2 * b[3] * s + bi), 2), pinch = 1 - 0.32 * P.dark[k];
        var w = b[6] * sm(-0.05, 0.12, s) * crest * pinch * (free ? 1 : 1 - 0.55 * sm(0.85, 1, s)) + 0.006;
        var R = surfR(P.D[k]);
        pts.push(add(CD, scl(P.D[k], R * rf + 0.3 * w + P.off[k] + 0.003 * bi + (bi ? 0.016 : 0.004) * Math.pow(Math.sin(Math.PI * s), 2) * (1 + 0.6 * noise2(bi * 5.3, s * 2.5, 91))))); OUTS.push(P.D[k]); W.push(w);
      }
      relax(pts, 12);
      function shade(r) { var s = r / (NB - 1); return lerp(0.95, 1.2, s) * (1 - 0.42 * P.dark[r]) * (free ? 1 : 1 - 0.5 * sm(0.84, 1, s)); }
      if (b[9]) {
        // a rope: two sub-locks twisted round each other the other way from the wrap, one turn every 1.6 widths
        var R2 = resample(pts, OUTS, W, 0.004), ph = 0, NR = R2.P.length;
        for (var sl = 0; sl < 2; sl++) {
          var C = [], CO = [], rx = [], ry = [], idx = [];
          ph = 0;
          for (k = 0; k < NR; k++) {
            if (k) ph -= b[4] * (R2.S[k] - R2.S[k - 1]) / (4.0 * 2 * R2.W[k]) * TAU;
            var T = norm(sub(R2.P[Math.min(NR - 1, k + 1)], R2.P[Math.max(0, k - 1)])), Bv = norm(sub(R2.O[k], scl(T, dot(R2.O[k], T)))), Nv = cross(T, Bv), q = ph + Math.PI * sl, w2 = R2.W[k];
            C.push(add(R2.P[k], add(scl(Nv, 0.3 * w2 * Math.cos(q)), scl(Bv, 0.16 * w2 * Math.sin(q))))); CO.push(Bv);
            rx.push(0.7 * w2); ry.push(0.26 * w2); idx.push(Math.min(NB - 1, Math.round(R2.S[k] / R2.L * (NB - 1))));
          }
          var g = tube(C, CO, rx, ry, 300 + bi * 7 + sl, 12);
          rows(g, NR, 12, function (r) { return shade(idx[r]) * (sl ? 0.94 : 1.03) * b[7]; });
          g.userData.tipLen = free ? 0.05 : 0.02; list.push(mesh(g, mat));
        }
      } else {
        var g1 = tube(pts, OUTS, W, W.map(function (w) { return 0.42 * w; }), 300 + bi * 7, 14);
        rows(g1, NB, 14, function (r) { return shade(r) * b[7]; }); g1.userData.tipLen = 0.02; list.push(mesh(g1, mat));
      }
      // a few fine strands over the band's face, so it reads as hair (they part a little toward its end)
      var SO = [], SP = [];
      for (k = 0; k < NB; k++) { SP.push(add(pts[k], scl(OUTS[k], 0.3 * W[k]))); SO.push(OUTS[k]); }
      hairClump(SP, SO, function (u) { return W[Math.round(u * (NB - 1))] * 0.8; }, 6, 1200 + bi, b[7] * 1.06, mat, list, { tipLen: free ? 0.06 : 0.03, stagger: 0.12, spread: 0.2, rootLen: 0.04 });
      // the free end: out of the mass and falling, splitting into fine points
      if (free) {
        var pe = pts[NB - 1], te = norm(sub(pts[NB - 1], pts[NB - 4])), rd = P.D[NB - 1], KN = [pe, add(pe, add(scl(te, 0.025), scl(rd, 0.012))), add(pe, add(add(scl(te, 0.05), scl(rd, 0.02)), scl(DOWN, 0.02))), add(pe, add(add(scl(te, 0.065), scl(rd, 0.012)), scl(DOWN, 0.06))), add(pe, add(add(scl(te, 0.07), scl(rd, 0.0)), scl(DOWN, 0.1)))];
        var EP = catmull(KN, 30), EO = EP.map(function (p) { return norm(sub(p, CD)); }), w0 = W[NB - 1];
        hairClump(EP, EO, function (u) { return w0 * (1 - 0.5 * u); }, 6, 1250, b[7] * 1.08, mat, list, { tipLen: 0.04, stagger: 0.3, spread: 0.55, rootLen: 0.01 });
      }
    });

    // 4. loops pulled out of the mass: [azimuth, height on the knot, lean back toward the head, roll, length, width, tone]
    [].forEach(function (L, li) {
      var bd = norm(add(scl(around(L[0]), Math.sqrt(1 - L[1] * L[1])), scl(n, L[1]))), P0 = onKnot(bd, 0.004);
      var hz = norm(sub(bd, scl(n, dot(bd, n)))), td = norm(sub(hz, scl(bd, dot(hz, bd))));
      var d = norm(add(scl(td, Math.sin(L[2])), scl(bd, Math.cos(L[2])))), q0 = norm(cross(d, bd)), q = norm(add(scl(q0, Math.cos(L[3])), scl(bd, Math.sin(L[3]))));
      var NL = 60, Pp = [], Oo = [], rx = [], ry = [], mid = add(P0, scl(d, 0.5 * L[4])), w0 = 0.05;
      for (k = 0; k < NL; k++) {
        var t = k / (NL - 1), p = add(add(P0, scl(d, L[4] * (1 - Math.cos(TAU * t)) / 2)), scl(q, (L[5] * L[4] / 2) * Math.sin(TAU * t) + 0.014 * (2 * t - 1)));
        p = add(p, scl(DOWN, 0.1 * L[4] * Math.pow(Math.sin(Math.PI * t), 2)));
        var sink = 0.03 * (1 - sm(0, 0.12, t) * sm(1, 0.88, t));      // (its legs go under the bands, into the knot)
        var dd = norm(sub(p, CD)), rr = Math.hypot(p[0] - CD[0], p[1] - CD[1], p[2] - CD[2]), need = surfR(dd) + 0.012 - sink;
        if (rr < need) p = add(CD, scl(dd, need));
        p = add(p, scl(dd, -sink));
        Pp.push(p); var w = w0 * (0.55 + 1.0 * Math.pow(Math.sin(Math.PI * t), 1.5)); rx.push(w); ry.push(0.32 * w);
        Oo.push(norm(sub(p, mid)));
      }
      relax(Pp, 6); Oo = Pp.map(function (p) { return norm(sub(p, mid)); });
      // (the ribbon's broad face is the loop's outside, its width across the loop's plane)
      var g = tube(Pp, Oo.map(function (o, kk) { var T = norm(sub(Pp[Math.min(NL - 1, kk + 1)], Pp[Math.max(0, kk - 1)])); return norm(cross(T, o)); }), rx, ry, 400 + li, 12);
      rows(g, NL, 12, function (r) { var t = r / (NL - 1); return L[6] * (0.72 + 0.36 * Math.sin(Math.PI * t)); }); g.userData.tipLen = 0.02; list.push(mesh(g, mat));
      hairClump(Pp.map(function (p, kk) { return add(p, scl(Oo[kk], 0.25 * rx[kk])); }), Oo, function (u) { return w0 * (0.5 + 0.9 * Math.pow(Math.sin(Math.PI * u), 1.5)); }, 6, 1300 + li, L[6] * 1.06, mat, list, { tipLen: 0.02, stagger: 0.05, spread: 0.15, rootLen: 0.02 });
      // the hollow inside it: a dark patch on the knot under the loop's middle
      var H = [], HO = [], hr = [];
      for (k = 0; k <= 10; k++) { var tq = k / 10, pr = Math.sqrt(Math.max(0, 1 - Math.pow(2 * tq - 1, 2))) + 0.05; H.push(add(add(mid, scl(d, lerp(-0.3, 0.3, tq) * L[4])), scl(bd, -0.012))); HO.push(bd); hr.push(pr * L[5] * L[4] * 0.26); }
      var hg = tint(tube(H, HO, hr, hr.map(function (r) { return r * 0.35; }), 450 + li, 10), 0.22); hg.userData.tipLen = 0.01; hg.userData.noShadow = true; list.push(mesh(hg, mat));
    });

    // 5. short ends slipping out between the bands, and the flyaways
    [[0.9, 0.3, 0.045], [3.9, 0.2, 0.035]].forEach(function (E, ei) {
      var bd = norm(add(scl(around(E[0]), Math.sqrt(1 - E[1] * E[1])), scl(n, E[1]))), p0 = onKnot(bd, -0.004), tg = norm(cross(n, bd));
      var KN = [p0, onKnot(norm(add(bd, scl(tg, 0.15))), 0.02), add(onKnot(norm(add(bd, scl(tg, 0.25))), 0.03), scl(DOWN, E[2] * 0.4)), add(onKnot(norm(add(bd, scl(tg, 0.3))), 0.025), scl(DOWN, E[2]))];
      var EP = catmull(KN, 24), EO = EP.map(function (p) { return norm(sub(p, CD)); });
      hairClump(EP, EO, function (u) { return 0.02 * (1 - 0.6 * u); }, 4, 1400 + ei, 1.08, mat, list, { tipLen: 0.03, stagger: 0.3, spread: 0.5, rootLen: 0.015 });
    });
    for (j = 0; j < 5; j++) {
      var ps = TAU * rnd(j * 5 + 11), el = lerp(0.3, 0.9, rnd(j * 5 + 12)), bd2 = norm(add(scl(around(ps), Math.sqrt(1 - el * el)), scl(n, el)));
      var base = onKnot(bd2, 0.006), tq2 = norm(add(scl(cross(n, bd2), rnd(j + 40) < 0.5 ? 1 : -1), scl(bd2, 0.3))), len = lerp(0.06, 0.14, rnd(j * 5 + 13)), FP = [], FO = [];
      for (k = 0; k <= 16; k++) { var u2 = k / 16; FP.push(add(add(add(base, scl(tq2, len * u2)), scl(bd2, len * 0.15 * Math.sin(Math.PI * u2 * 0.9))), scl(DOWN, len * 0.3 * u2 * u2))); FO.push(bd2); }
      hairClump(FP, FO, function () { return 0.0035; }, 2, 1500 + j, 1.15, mat, list, { tipLen: 0.05, stagger: 0.3, spread: 0.6, rootLen: 0.01 });
    }
    return list;
  }
  // the bun's pull: where a point of the head lies round the knot (az, its angle round the knot's axis, the seam
  // straight down the back; ang, its angle from the knot), for the cap's flow, its combed ridges and the gather
  var BUN_A = null;
  function bunAxis() {      // (from the scalp under the knot: the cap's own surface would ask its depth, which asks this)
    if (!BUN_A || BUN_A.v !== state.geoVersion + '|' + P.jawWidth) { headPoint(0.86, Math.PI); var K = [OUT[0], OUT[1], OUT[2]]; BUN_A = { v: state.geoVersion + '|' + P.jawWidth, A: norm(sub(K, RG.HC)) }; } return BUN_A.A; }
  function bunFlowAt(p) {
    var A = bunAxis(), d = norm(sub(p, RG.HC)), ang = Math.acos(clamp(dot(d, A), -1, 1));
    var g = norm(sub([0, 0, -1], scl(A, -A[2]))), e1 = [1, 0, 0], x = dot(d, e1), y = -dot(d, g);
    return { az: Math.atan2(x, y), ang: ang, seam: Math.abs(x) < 1e-5 && y < 0 };
  }
  function bunFlow(z, th) { headPoint(z, th); return bunFlowAt([OUT[0], OUT[1], OUT[2]]); }
  HAIR_STYLES.bun = { name: 'Bun (knotted, curly sides)',
    // no bangs: pulled back off the face on a natural hairline (the rogue's, arched over the ear with a sideburn in
    // front of it, as the half-up princess), up off the nape behind
    // (the hairline, where the combed sections rise out of the scalp; the cap itself starts only behind them)
    hairline: function (th) { var a = Math.abs(th), e = lerp(rogueEdge(th), 0.63, sm(0.95, 1.2, a) * (1 - sm(1.5, 1.75, a))); return e - 0.12 * Math.exp(-Math.pow((a - 1.3) / 0.13, 2)); },
    // (no cap over the front and temples: there the sections are the hair, and between them, at the part, the scalp
    // shows, as in a real pulled-back part. The cap stays from above the ears round the back, swept up to the knot.)
    edge: function (th) { var a = Math.abs(th), e = HAIR_STYLES.bun.hairline(th); e = lerp(0.999, e, sm(1.12, 1.22, a));      /* (a quick change, under the sections at the temple: a cap edge part way up the side shows as a cut line) */ var nape = 0.27 + 0.12 * Math.pow(sm(3.1, 2.15, a), 1.6); return lerp(e, nape, sm(1.9, 2.35, a)); },      /* (the nape: one soft U from behind the ears, lowest at the middle, not a level cut with a corner under each ear) */
    // pulled back: a soft lift over the forehead (the hair rises off the hairline before lying back toward the knot),
    // and combed ridges that run with it to the knot, so the light breaks into bands along the pull
    depth: function (z, th, edge) {
      var d0 = sleek(0.012, 0.004)(z, th, edge), a = Math.abs(th), f = bunFlow(Math.max(z, NECK + 0.03), th, true);
      var lift = 0.014 * Math.exp(-Math.pow(th / 0.75, 2)) * sm(edge, edge + 0.2, z) * (1 - sm(0.9, 1.0, z));
      var ridge = (0.0035 * Math.sin(17 * f.az + 0.7) + 0.002 * Math.sin(41 * f.az + 2.1)) * sm(edge, edge + 0.06, z) * sm(0.15, 0.5, f.ang);
      // (the centre part: a fine groove from the hairline back toward the knot)
      var part = -0.005 * Math.exp(-Math.pow(th / 0.035, 2)) * sm(edge, edge + 0.03, z) * sm(0.35, 0.7, f.ang);
      return d0 + lift + ridge + part;
    },
    drift: function (th) { return lerp(0.6, 8, sm(1.35, 2.1, Math.abs(th))); },      // (swept up: at the nape the hair hugs the neck instead of hanging)
    // the strand texture runs to the knot, not down from the crown: u round the knot, v away from it (buildHair asks)
    flowUV: function (px, py, pz, i, NT) {
      var f = bunFlowAt([px, py, pz]), u = 0.5 + f.az / (2 * Math.PI);
      if (f.seam) u = i < NT / 2 ? 0 : 1;      // (the texture's seam runs down the back below the knot, on the mesh's own seam)
      return [u * 1.15, 1 - clamp(f.ang * 0.5 / 3, 0, 1)];
    },
    // (a short fine edge where the hairs come out of the skin round the face: they point back toward the knot now)
    // (pulled-back hair grows up from its hairline: a soft line all round, at the brow and at the nape, never the
    // points of hairs hanging down. Hanging tips there read as a fringe or a bowl cut.)
    softHairline: true,
    // (the cap at the front is only the dark layer under the combed locks: its own strands there ran straight up the
    // forehead and ended in a cut line, a fringe under the sweep. In shade they show only in the troughs.)
    capShade: function (z, th, edge) { return 1 - 0.5 * (1 - sm(1.05, 1.4, Math.abs(th))) * sm(edge + 0.03, edge + 0.07, z) * (1 - sm(0.97, 1.0, z)); },
    tipLen: function (th) { return 0.035 - 0.015 * sm(1.7, 2.4, Math.abs(th)); },
    // the knot, and on each side of the face a section left out of it: two thin locks of the half-up princess's wavy, curled face frame
    extras: function (mat) { return knotBun(Shell(HAIR_STYLES.bun), mat); } };

  /* Braid: one plait down the back from the nape, a little fuller at the top, with wispy bangs; the hair pulled back
     over the ears into it. The plait starts inside the hair at the nape, so it runs out of the hair with no seam. */
  HAIR_STYLES.braid = { name: 'Braid (wispy bangs)',
    edge: function (th) { return tucked(th, BANGS.wispy, 0.625, 0.15, 0.6); },
    depth: sleek(0.012, 0.004),
    drift: function () { return 0.6; },
    extras: function (mat) {
      var sh = Shell(HAIR_STYLES.braid), P = [], O = [], W = [], N = 30, y0 = 0;
      for (var i = 0; i <= N; i++) {
        var t = i / N, z = lerp(0.38, -0.56, t), w = lerp(0.2, 0.14, t);   // (rooted well above the nape's ragged ends)
        var s = sh.at(Math.PI, Math.max(z, 0.16)), n = sh.normal(Math.PI, Math.max(z, 0.16));
        var p = add(s, scl(n, w * 0.18 - 0.03 * sm(0.12, 0, t)));
        if (z < 0.16) p = [0, Math.max(y0, p[1]), z];                         // below the nape it hangs straight
        y0 = Math.max(y0, p[1]); P.push(p); O.push([0, 1, 0.2 * sm(0.3, 0, t)]); W.push(w);
      }
      var list = plait(P, O, W, mat, 71), end = P[N];
      list.push(tieBand(add(end, [0, 0, 0.01]), [0, 0, -1], [0, 1, 0], 0.05, mat));
      return list.concat(tufts(add(end, [0, 0, -0.005]), [0, 0, -1], [1, 0, 0], [0, 1, 0], 0.11, mat, 80));
    } };

  /* Princess: long waves (the wavy style, else the ranger's long hair) dressed with braids: a crown braid from ear
     to ear behind the fringe, two finer braids from behind the ears meeting at the back of the head, and one braid
     falling from where they meet down over the waves. */
  function princessBase() { return HAIR_STYLES.wavy || HAIR_STYLES.ranger; }
  HAIR_STYLES.princess = { name: 'Princess (waves and braids)',
    edge: function (th) { return princessBase().edge(th); },
    depth: function (z, th, edge) { return princessBase().depth(z, th, edge); },
    drift: function (th) { return princessBase().drift(th); },
    wave: function (z, th, rr) { var b = princessBase(); return b.wave ? b.wave(z, th, rr) : 0; },
    extras: function (mat) {
      var sh = Shell(HAIR_STYLES.princess), list = [], i, t;
      // a point of the hair's surface reached from the head's middle along the direction d (marching out to it)
      var c0 = [0, 0.1, 0.6];
      function onHair(d) {
        var lo = 0.05, hi = 1.0;
        for (var k = 0; k < 30; k++) {
          var mid = (lo + hi) / 2, p = add(c0, scl(d, mid)), th = Math.atan2(p[0], -(p[1] - 0.04)), s = sh.at(th, p[2]);
          var inside = p[2] < s[2] + 0.03 && Math.hypot(p[0], p[1] - 0.04) < Math.hypot(s[0], s[1] - 0.04) && p[2] < 1.08;
          if (inside) lo = mid; else hi = mid;
        }
        return add(c0, scl(d, lo));
      }
      // the crown braid: over the top in a band leaning back 25 degrees, ending above the front of each ear
      var CP = [], CO = [], CW = [], b = 25 * Math.PI / 180;
      for (i = 0; i <= 40; i++) {
        var psi = lerp(-1.32, 1.32, i / 40), d = norm([Math.sin(psi), Math.cos(psi) * Math.sin(b), Math.cos(psi) * Math.cos(b)]);
        var p = onHair(d); CP.push(add(p, scl(d, 0.012))); CO.push(d); CW.push(lerp(0.1, 0.085, Math.abs(psi) / 1.32));
      }
      list = list.concat(plait(CP, CO, CW, mat, 91));
      // the two side braids, from behind the ears (clear of them: the ears round to th 1.94) to the back of the head
      var tieZ = 0.42;
      [-1, 1].forEach(function (sd) {
        var P = [], O = [], W = [];
        for (i = 0; i <= 24; i++) {
          t = i / 24; var th = sd * lerp(2.12, Math.PI - 0.04, t), z = lerp(0.64, tieZ, sm(0, 1, t));
          var s = sh.at(th, z), n = sh.normal(th, z); P.push(add(s, scl(n, 0.012))); O.push(n); W.push(lerp(0.075, 0.085, t));
        }
        list = list.concat(plait(P, O, W, mat, 101 + sd));
      });
      // the braid falling from where they meet, lying on the waves
      var FP = [], FO = [], FW2 = [], y0 = -1;
      for (i = 0; i <= 30; i++) {
        t = i / 30; var z2 = lerp(tieZ, -0.35, t), s2 = sh.at(Math.PI, z2), n2 = sh.normal(Math.PI, z2), w2 = lerp(0.12, 0.09, t);
        var p2 = add(s2, scl(n2, w2 * 0.2)); y0 = Math.max(y0, p2[1]); p2[1] = Math.max(p2[1], y0 - 0.05 * t);
        FP.push(p2); FO.push(n2); FW2.push(w2);
      }
      list = list.concat(plait(FP, FO, FW2, mat, 111));
      var tieAt = sh.at(Math.PI, tieZ), tn = sh.normal(Math.PI, tieZ);
      list.push(tieBand(add(tieAt, scl(tn, 0.03)), [0, 0, -1], tn, 0.07, mat));
      var end = FP[30];
      list.push(tieBand(add(end, [0, 0, 0.008]), [0, 0, -1], FO[30], 0.05, mat));
      return list.concat(tufts(add(end, [0, 0, -0.004]), [0, 0, -1], [1, 0, 0], FO[30], 0.09, mat, 120));
    } };

  /* Princess, half up (the reference: a back view of long hair, the top section swept back from the face and tied at
     the back of the crown, the tied ends twisted through and falling over the rest; the lengths smooth down to the
     shoulder blades and turning into heavy ringlet barrels over the lower third; a loose curled tendril by one ear),
     with a thick wavy section left out on each side of the face, framing it and curling at the ends.
     Built the way the hair guide says hair falls: every lock is one piece from its root to its end. The top section's
     locks root on the hairline, run back over the head to the tie, go through it and fall on as the tail, so the tail
     is the swept hair itself. The lower section's locks root on the cap below the tie and hang straight to the
     shoulders, where they wind into curls: a ringlet is the lock's ribbon wound round a barrel beside the hair, its
     face turned out from the barrel, lit on the barrel's front and dark where it turns back against the hair. Each
     lock starts its curl at its own height, winds its own way and ends at its own length, so the ends stagger. */
  HAIR_STYLES.princessHalf = { name: 'Princess (half-up curls)',
    // pulled back off the face (the rogue's hairline, arched over the ear, with a sideburn in front of it: the hair
    // grows down there, it is not bare), long behind the ears
    edge: function (th) { var a = Math.abs(th), e = lerp(rogueEdge(th), 0.63, sm(0.95, 1.2, a) * (1 - sm(1.5, 1.75, a))); e -= 0.12 * Math.exp(-Math.pow((a - 1.3) / 0.13, 2)); return lerp(e, -0.55 + 0.03 * Math.sin(7 * th), sm(1.8, 2.15, a)); },      // (round the face the cap's edge sits just above the hairline, under the locks, so the locks make the hairline)      // (the sideburn is swept up too: the hairline runs on in one smooth line up over the ear)
    // sleek over the top (the hair is pulled to the tie), a little lift at the crown, full where it hangs at the back
    depth: function (z, th, edge) {
      var a = Math.abs(th), d = 0.012 + 0.012 * sm(0.78, 0.96, z) + 0.036 * sm(0.9, 2.3, a) * sm(0.05, 0.45, z) * (1 - 0.7 * sm(0.55, 0.72, z));
      return Math.max(0.004, d * (0.5 + 0.5 * sm(edge, edge + 0.06, z)));
    },
    drift: function (th) { return lerp(0.12, 0.035, sm(1.3, 2.3, Math.abs(th))); },
    // (a short fine edge where the hair comes out of the skin round the face, the long thinning ends behind)
    tipLen: function (th) { var e = HAIR_STYLES.princessHalf.edge(th); return lerp(0.035, lerp(0.19, 0.55, sm(0.3, -0.5, e)), sm(1.7, 2.1, Math.abs(th))); },
    extras: function (mat) { return princessHalfLocks(mat); } };
  var PH = { tieZ: 0.76, tieEl: 0.42, bandUp: 0.24, bandDown: 0.3, under: 0.74 };
  function princessHalfLocks(mat, opt) {      // (opt: { ST, frameOnly, nf, w } lays only the face frame, on another style's cap: the knotted bun's sides)
    opt = opt || {}; var ST = opt.ST || HAIR_STYLES.princessHalf, sh = Shell(ST), list = [], cx = 0.04;
    function hash1(k) { var r = Math.sin(k * 127.1 + 311.7) * 43758.5453; return r - Math.floor(r); }
    // the cap's outside in direction d from the skull's centre, lifted (for paths over the top of the head)
    function surf(d, lift) {
      var p0 = onScalp(d, 0), th = Math.atan2(p0[0], -(p0[1] - cx)), e = ST.edge(th);
      return onScalp(d, ST.depth(clamp(p0[2], e, 1), th, e) * sm(e - 0.04, e + 0.01, p0[2]) + lift);      // (no step where the path crosses the hairline)
    }
    // the hanging hair's outside at angle th and height z, lifted straight out; below the cap's end it hangs on down
    function hang(th, z, lift) {
      var e = ST.edge(th), p = sh.at(th, Math.max(z, e + 0.13)), a = Math.atan2(p[0], -(p[1] - cx)), rr = Math.hypot(p[0], p[1] - cx) + lift;
      return [Math.sin(a) * rr, cx - Math.cos(a) * rr, z];
    }
    // the direction from the skull's centre to a root at (th, z), raised until the root is on the cap, not the skin
    function rootDir(th, z, margin) {
      headPoint(z, th); var d = norm(sub([OUT[0], OUT[1], OUT[2]], RG.HC));
      for (var it = 0; it < 40; it++) {
        var p = surf(d, 0.006), tp = Math.atan2(p[0], -(p[1] - cx));
        if (p[2] >= ST.edge(tp) + (margin == null ? 0.015 : margin)) break;
        d = norm(add(d, [0, 0, 0.012]));
      }
      return d;
    }
    function outAt(p) { var a = Math.atan2(p[0], -(p[1] - cx)); return [Math.sin(a), -Math.cos(a), 0]; }
    function slerp(a, b, t) {
      var w = Math.acos(clamp(dot(a, b), -1, 1)); if (w < 1e-4) return a.slice();
      return norm(add(scl(a, Math.sin((1 - t) * w) / Math.sin(w)), scl(b, Math.sin(t * w) / Math.sin(w))));
    }
    // smooth a path's joint (q0..q1) so it is one curve
    function smoothJoin(P, q0, q1, passes) {
      for (var ps = 0; ps < passes; ps++) for (var q = Math.max(1, q0); q < Math.min(P.length - 1, q1); q++) P[q] = scl(add(add(P[q - 1], P[q + 1]), scl(P[q], 2)), 0.25);
    }
    /* wind the end of a lock into a ringlet. P, O: the lock's path (dense, falling) and the way out from the hair;
       below zc the ribbon winds round a barrel that sits just outside the hair (axis R out from the path), R growing
       in over the first stretch and easing at the very end, pitch the drop per turn. Returns the path, its out
       directions and a shade band (1 on the barrel's front, -1 where it turns back against the hair). */
    function ringlet(P, O, c) {
      var NP = [], NO = [], band = [], cf = [], phi = c.phase || 0, zp = null;
      for (var q = 0; q < P.length; q++) {
        var p = P[q], o = O[q], z = p[2];
        if (z >= c.zc) { NP.push(p); NO.push(o); band.push(0); cf.push(0); continue; }
        var dz = c.zc - z, k = sm(0, 0.38, dz) * (1 - 0.35 * sm(c.len * 0.7, c.len, dz)), R = c.R * k;
        phi += zp == null ? 0 : c.dir * 2 * Math.PI * (zp - z) / (c.pitch * (1 - 0.18 * sm(0, c.len, dz)) * (1 + 0.9 * (1 - sm(0, 0.35, dz)))) * (0.35 + 0.65 * sm(0, 0.2, dz)); zp = z;      // (the turn eases in: the lock waves loosely first and tightens into its curl)
        var side = norm(cross([0, 0, 1], o)), axis = add(p, scl(o, R));
        var rad = add(scl(o, -Math.cos(phi)), scl(side, Math.sin(phi)));
        NP.push(add(axis, scl(rad, R))); NO.push(norm(mixv(o, scl(rad, -1), k))); band.push(-Math.cos(phi) * k); cf.push(sm(0, 0.18, dz));      // (the ribbon turns with the curl as it grows, from facing out of the hair to facing out of the barrel: -rad, which is o where the curl starts, so the blend never passes through zero)
      }
      return { P: NP, O: NO, band: band, cf: cf };
    }
    // lay a lock: resample evenly, draw it as a clump of strands, and shade its curls by their band
    /* In a curl the lock gathers into a round rope (a flat ribbon wound round a barrel reads as cut paper): it narrows
       across, and an inner clump laid just inside it, toward the barrel's axis and darker, gives the rope its depth. */
    function lay(P, O, band, o, cfIn) {
      var B = band || P.map(function () { return 0; }), R = resample(P, O, B, 0.016), w0 = o.w;
      var CF = cfIn ? resample(P, O, cfIn, 0.016).W : R.W.map(function () { return 0; }), nR = CF.length;
      function cfAt(u) { return CF[Math.min(nR - 1, Math.round(u * (nR - 1)))]; }
      var wAt = function (u) { return w0 * (o.point ? 0.15 + 0.85 * sm(0, 0.12, u) : 0.7 + 0.3 * sm(0, 0.1, u)) * (1 - 0.75 * sm(0.86, 1, u)) * (1 - 0.45 * cfAt(u)); };
      var k0 = list.length;
      hairClump(R.P, R.O, wAt, o.ns || 8, o.seed, o.tone, mat, list, { tipLen: o.tipLen || 0.22, rootLen: o.root || 0.15, stagger: o.stagger || 0.14, spread: o.spread || 0.18 });
      if (cfIn && CF.some(function (v) { return v > 0.5; })) {
        var q0 = 0; while (q0 < nR - 1 && CF[q0] < 0.3) q0++;
        var IP = [], IO = [];      // (O faces the barrel's axis: the inner clump lies inside the rope)
        for (var q = q0; q < nR; q++) { IP.push(add(R.P[q], scl(R.O[q], 0.016 * CF[q]))); IO.push(R.O[q]); }
        if (IP.length > 10) {
          if (window.__hairLog) { var lg = window.__hairLog; hairClump(IP, IO, function (u) { return 0.6 * w0 * sm(0, 0.2, u) * (1 - 0.7 * sm(0.8, 1, u)); }, 3, o.seed + 1, o.tone * 0.78, mat, list, { tipLen: 0.2, rootLen: 0.3, stagger: 0.12, spread: 0.1 }); lg.pop(); }
          else hairClump(IP, IO, function (u) { return 0.6 * w0 * sm(0, 0.2, u) * (1 - 0.7 * sm(0.8, 1, u)); }, 3, o.seed + 1, o.tone * 0.78, mat, list, { tipLen: 0.2, rootLen: 0.3, stagger: 0.12, spread: 0.1 });
        }
      }
      for (var m = k0; m < list.length; m++) {
        var c = list[m].geometry.attributes.color, n = R.W.length;
        for (var v = 0; v < c.count; v++) {
          var i = Math.min(n - 1, Math.floor(v / 9)), b = R.W[i], kk = (b > 0 ? 1 + PH.bandUp * b : 1 + PH.bandDown * b) * (1 + 0.06 * i / n);
          c.setXYZ(v, c.getX(v) * kk, c.getY(v) * kk, c.getZ(v) * kk);
        }
      }
      return R;
    }
    // a hanging lock from (th, z0) down to zEnd, riding the cap, its last stretch wound into a ringlet
    function hangPath(th, z0, zEnd, lift, dz) {
      var P = [], O = [], step = dz || 0.004;
      for (var z = z0; z >= zEnd; z -= step) { var p = hang(th, z, lift); P.push(p); O.push(outAt(p)); }
      return { P: P, O: O };
    }

    if (opt.frameOnly) { faceFrame(); return list; }
    /* -- the tie: on the back of the head, a little above the ears' tops -- */
    var dK = rgDir(Math.PI, PH.tieEl), K = surf(dK, 0.018), nK = norm(sub(K, RG.HC));
    var down = norm(sub(hang(Math.PI, PH.tieZ - 0.12, 0.04), hang(Math.PI, PH.tieZ, 0.04)));

    // (every curl on a side winds the same way, away from the face: neighbours winding against each other weave into a plait)
    /* -- the lower section: two layers hanging from below the tie, smooth to the shoulders, curling below -- */
    var A0 = 1.98;
    for (var ly = 0; ly < 2; ly++) {
      var NL = ly ? 13 : 16;
      for (var i = 0; i < NL; i++) {
        var k = i + 40 * ly, f = (i + (ly ? 0 : 0.5)) / (NL - (ly ? 1 : 0)), th = A0 + f * 2 * (Math.PI - A0) + 0.04 * (hash1(k) - 0.5);
        if (th > Math.PI) th -= 2 * Math.PI;
        var a = Math.abs(th), sd = th < 0 ? -1 : 1, back = sm(2.2, 3.0, a);
        var zEnd = lerp(-0.95, -1.22, back) + 0.14 * (hash1(k + 3) - 0.5) + (ly ? 0.06 : 0);
        var z0 = lerp(0.68, 0.72, back) + 0.03 * hash1(k + 5) - (ly ? 0.04 : 0);      // (rooted under the swept top section, so it covers their roots)
        var hp = hangPath(th, z0, zEnd, ly ? 0.012 : 0.03);
        var zc = lerp(0.02, -0.22, back) + 0.4 * (hash1(k + 7) - 0.5);      // (each lock starts its curl at its own height: no row of curls)
        var rc = ringlet(hp.P, hp.O, { zc: zc, len: zc - zEnd, R: (ly ? 0.06 : 0.07) * (0.85 + 0.3 * hash1(k + 9)), pitch: 0.38 * (0.85 + 0.3 * hash1(k + 11)),
          dir: -sd, phase: 0.6 * hash1(k + 15) });
        lay(rc.P, rc.O, rc.band, { w: (ly ? 0.064 : 0.058) * (0.9 + 0.2 * hash1(k + 17)), point: false, ns: ly ? 6 : 7, seed: 3000 + k * 3, root: 0.3,
          tone: (ly ? PH.under : 1) * (0.95 + 0.1 * hash1(k + 19)) }, rc.cf);
      }
    }

    /* -- the top section: swept back off the face and over the ears to the tie, through it, and down as the tail -- */
    // (in two layers: an under layer, darker and close to the scalp, and a top layer over it in its gaps, half a step
    // round, so the scalp is covered by hair growing from the hairline, not by the cap's flat stripes)
    var NSW = 12, swept = [];
    for (var ly = 0; ly < 2; ly++) for (var s = -1; s <= 1; s += 2) for (var j = 0; j < NSW; j++) {
      var u = (j + (s > 0 ? 0.5 : 0) + (ly ? 0 : 0.25)) / (NSW - 0.5), thr = s * lerp(0.03, 2.05, Math.pow(u, 1.15)), ar = Math.abs(thr), kk2 = 200 + j + (s > 0 ? 20 : 0) + 40 * (1 - ly);
      // (round the face it roots on the hairline itself; behind the ear on the line that parts the top section from the rest)
      var zr = ar < 1.42 ? ST.edge(thr) - 0.012 : lerp(0.66, PH.tieZ - 0.03, sm(1.42, 2.6, ar));
      var d0 = rootDir(thr, zr, ly ? -0.014 : -0.006);
      // (each lock arrives at its own place round the tie, the ones from the face over the top, the side ones from the side)
      var dE = norm(add(dK, add(scl([1, 0, 0], s * 0.05 * (0.3 + 0.7 * u)), [0, 0, 0.04 * (1 - u) - 0.02]))), NPh = 44, P = [], O = [];
      var front = 1 - sm(0.9, 1.5, ar), pre = j * 0.0025 + (ly ? 0.006 : 0);
      for (var q = 0; q < NPh; q++) {
        var t = q / (NPh - 1), dq = slerp(d0, dE, t);
        // (lift at the root: the swept hair rises off the hairline and over the crown in a soft pouf, and settles into the tie)
        var lift = 0.004 + pre + (0.016 * front + 0.004) * Math.pow(Math.sin(Math.PI * Math.min(1, t * 1.15)), 0.7) * (1 - 0.6 * t);
        P.push(surf(dq, lift)); O.push(norm(sub(P[q], RG.HC)));
      }
      swept.push({ P: P, O: O, s: s, u: u, k: kk2, th: thr, ly: ly });
    }
    // (the temple and sideburn in front of the ear: locks rooted down the sideburn, combed up and back over the top of
    // the ear and on to the tie with the rest of the top section, so there is no bare patch between the face frame and
    // the ear)
    for (var s = -1; s <= 1; s += 2) for (var j = 0; j < 6; j++) {
      var u = j / 5, thr = s * lerp(1.02, 1.4, u), kk2 = 300 + j + (s > 0 ? 20 : 0);
      var d0 = rootDir(thr, ST.edge(thr) - 0.01, -0.01);
      var dV = norm(rgDir(s * lerp(1.55, 1.7, u), 0.32 + 0.04 * u)), dE = norm(add(dK, add(scl([1, 0, 0], s * 0.05), [0, 0, -0.03]))), NPh = 50, P = [], O = [];
      for (var q = 0; q < NPh; q++) {
        var t = q / (NPh - 1), dq = slerp(slerp(d0, dV, t), slerp(dV, dE, t), t);      // (a curve on the head through dV, with no corner)
        P.push(surf(dq, 0.006 + 0.008 * Math.sin(Math.PI * Math.min(1, t * 1.3)) + 0.002 * j)); O.push(norm(sub(P[q], RG.HC)));
      }
      swept.push({ P: P, O: O, s: s, u: 1, k: kk2, th: thr, ly: 1 });
    }
    // through the tie: each swept lock goes on round the tail (on the side it came from, so it does not double back), the tail twisting once just below the tie (the tied ends
    // pulled through and looped) and blooming out, then falling on the hair behind and fanning out, curling at the end
    var NT = swept.length, tailEnd = -0.62;
    swept.forEach(function (L, idx) {
      var k = L.k, psi = (L.s > 0 ? 0 : Math.PI) + 1.4 * (hash1(k + 10) - 0.5), RS = resample(L.P, L.O, L.P.map(function () { return 0; }), 0.005), P = RS.P, O = RS.O, npre = P.length;      // (even spacing, so the joint at the tie smooths into one curve)
      var zEnd = tailEnd - 0.5 * hash1(k + 1), across0 = (hash1(k + 2) - 0.5) * 2;
      for (var z = PH.tieZ - 0.01; z >= zEnd; z -= 0.004) {
        var sT = clamp((PH.tieZ - z) / (PH.tieZ - tailEnd), 0, 1.6);
        var rT = 0.016 + 0.045 * sm(0, 0.1, sT) + 0.03 * sm(0.2, 0.8, sT);
        var tw = psi + (L.k >= 300 ? 1.0 : 3.0) * sm(0, 0.22, sT);      // (the temple locks join the tail on its outside, with less of the twist)
        var fan = 0.11 * across0 * sm(0.25, 1.0, sT);      // (the tail spreads over the hair below)
        var thc = Math.PI + Math.atan2(Math.cos(tw) * rT + fan, 0.5);
        var lift = 0.05 + 0.03 * Math.sin(Math.PI * sm(0, 0.3, sT)) - 0.012 * sm(0.4, 1, sT) - (L.ly ? 0 : 0.01);
        var c0 = hang(thc, z, lift + 0.55 * rT * Math.sin(tw) * (1 - 0.6 * sm(0.3, 0.9, sT)));
        P.push(c0); O.push(outAt(c0));
      }
      smoothJoin(P, 1, P.length - 1, 320);      // (over the whole lock: smoothing only round the joint leaves a corner where the smoothing stops)
      var zc = 0.05 - 0.4 * hash1(k + 4);
      var rc = ringlet(P, O, { zc: zc, len: zc - zEnd, R: 0.065 * (0.85 + 0.3 * hash1(k + 5)), pitch: 0.38 * (0.85 + 0.3 * hash1(k + 6)), dir: L.s < 0 ? 1 : -1, phase: hash1(k + 8) });
      lay(rc.P, rc.O, rc.band, { w: lerp(0.058, 0.046, L.u) * (L.ly ? 1 : 1.15), ns: L.ly ? 7 : 5, seed: 3400 + k * 3, root: 0.025, spread: 0.45, tipLen: 0.25, tone: (L.ly ? 1.02 : 0.86) + 0.08 * (hash1(k + 9) - 0.5) }, rc.cf);      // (rooted with a short fade: each lock grows out of the hairline)
    });
    // the tie: a cord round the gathered hair
    list.push(tieBand(add(K, scl(nK, 0.035)), down, nK, 0.042, mat));

    /* -- the face frame: on each side a thick section left out of the half-up, in front of the swept hair. Its locks
       root on the parting on top of the head, arch forward and out over the corner of the forehead and the temple
       (a curtain off a centre part, as John marked it) and fall close down the side of the face, past the jaw to the collarbone. The locks of a section wave together, a little out of step, so the
       section reads as one thick wavy curve that hugs the cheek; the waves start at the brow and grow toward the
       ends, and each end turns into a loose curl winding away from the face. (The reference: a bride's half-up with
       soft curled front pieces framing the face.) -- */
    function faceFrame() { [-1, 1].forEach(function (s) {
      // (layered: an under layer of broader, darker locks, and a top layer over it, a little out of step, so the
      // section has depth and the dark under layer shows in the troughs of the waves)
      var NF = opt.nf || 6;
      for (var lf = 0; lf < (opt.layers || 2); lf++) for (var j = 0; j < NF - lf; j++) {
        var u = (j + (lf ? 0.5 : 0)) / (NF - 1), kf = 800 + j + (s > 0 ? 20 : 0) + 40 * lf, r1 = hash1(kf);
        // (rooted on the part, the front locks nearer the hairline and the later ones further back on top; each arches
        // over the forehead, crosses the hairline at the corner of the forehead, and runs down beside the cheek)
        var thC = s * lerp(0.42, 0.82, u), thJ = s * lerp(1.0, 1.2, u) + s * (lf ? -0.03 : 0.03);
        var elR = lerp(1.0, 1.32, u) + 0.03 * (r1 - 0.5), dC = rootDir(thC, ST.edge(thC) - 0.012, -0.014), elC = Math.asin(clamp(dC[2], -1, 1)), elJ = -0.9;
        var KN = catmull([[s * 0.04, elR, 0], [s * lerp(0.2, 0.32, u), lerp(elR, elC, 0.5) + 0.06, 0], [thC, elC - 0.03, 0], [lerp(thC, thJ, 0.6), lerp(elC, elJ, 0.45), 0], [thJ, elJ, 0]], 240);
        var zEnd = -0.62 + 0.14 * (r1 - 0.5) - 0.08 * u, P = [], O = [], band = [], held = null, phi = 0.9 * s + 0.35 * j + 0.3 * r1 + (lf ? 0.9 : 0), zPrev = null;
        var N = 600;
        for (var q = 0; q < N; q++) {
          var t = q / (N - 1), p, out;
          var kn = KN[Math.min(KN.length - 1, Math.round(Math.min(1, t / 0.62) * (KN.length - 1)))], el = kn[1], th = kn[0];
          if (t <= 0.62) {
            // (lifted off the root a little, then lying close on the skin down the side of the face)
            p = surf(norm(rgDir(th, el)), 0.008 + 0.014 * Math.sin(Math.PI * sm(0.02, 0.3, t)) + 0.003 * j + (lf ? 0.012 : 0));      // (a soft lift over the forehead, flat on the part and on the cheek)
            held = p;
          } else {
            // (below the jaw it hangs on straight, a little forward, toward the collarbone)
            var zz = lerp(held[2], zEnd, (t - 0.62) / 0.38);
            p = [held[0] * (1 + 0.15 * (held[2] - zz)), held[1] - 0.08 * (held[2] - zz), zz];
          }
          // (on top of the head the ribbon lies flat on the scalp: its face is the head's normal there, turning to level as it falls)
          out = norm(mixv(outAt(p), norm(sub(p, RG.HC)), sm(0.5, 0.75, p[2])));
          // the wave: none on the head, coming in at the brow and growing toward the ends
          var z = p[2], W = sm(0.62, 0.3, z) * (0.6 + 0.4 * sm(0.2, -0.1, z)) * (1 - sm(-0.15, -0.35, z));      // (the wave hands over to the curl at the end)
          if (zPrev != null) phi += 2 * Math.PI * Math.max(0, zPrev - z) / 0.38; zPrev = z;
          var side = norm(cross([0, 0, 1], out)), A = 0.05 * W;
          p = add(p, add(scl(side, A * Math.sin(phi)), scl(out, 0.3 * A * (1 + Math.cos(phi)))));      // (the out-and-in only outward: the hair never cuts into the cheek)
          P.push(p); O.push(out); band.push(Math.cos(phi) * W);
        }
        smoothJoin(P, 1, P.length - 1, 200);      // (no corner where the lock leaves the jaw and hangs)
        var rcF = ringlet(P, O, { zc: -0.28 - 0.08 * r1, len: 0.4, R: 0.05, pitch: 0.3, dir: -s, phase: phi });
        rcF.band = rcF.band.map(function (b, q) { return b || band[q] || 0; });
        lay(rcF.P, rcF.O, rcF.band, { w: (opt.w || 1) * (lf ? 0.05 : 0.064) * (0.9 + 0.2 * r1), ns: lf ? 8 : 6, seed: 4200 + kf * 3, root: 0.04, tipLen: 0.22, spread: 0.25, tone: (lf ? 1.06 : 0.84) + 0.06 * (r1 - 0.5) }, rcF.cf);
      }
    }); }
    faceFrame();
    return list;
  }
})();

/* Hair pulled back from the face (the rogue's) ends on its hairline, lying on the scalp: a short fine edge where the
   hairs come out of the skin, not the long thinning ends of hair that hangs free, which made a bare band round her
   head with a fringe of strands above it. */
// (her fringe and sides end in the same strands as every other style's, over a shorter stretch: her hairline sits high,
// and the full length cut it into deep notches)
HAIR_STYLES.ponytail.tipLen = function (th) {
  // where the hairline runs steeply (the turn beside the parting, the temples) the strands lie almost along it and a
  // fixed fade leaves a hard cut edge: lengthen the fade with the slope, so it keeps its width across the edge
  var E = HAIR_STYLES.ponytail.edge, slope = Math.abs(th) < 1.3 ? Math.abs(E(th + 0.04) - E(th - 0.04)) / (0.08 * 0.42) : 0;
  var c = 0;      // (the centre of the fringe is strands from root to tip: no solid sheet above them)
  return 0.17 * Math.min(1.4, Math.hypot(1, 0.8 * slope));      // (a long thinning fade: the fringe goes see-through in fine wisps, not a cut line)
};      // (a neat cut across the fringe, long soft strands elsewhere)
// (and it lies a little proud of the skin: at the bench's thinnest, the sides and the back down to the nape were under it)
(function () { var d0 = HAIR_STYLES.ponytail.depth; HAIR_STYLES.ponytail.depth = function (z, th, e) { return d0(z, th, e) + 0.013; }; })();
// the same ponytail with a full fringe: the bangs cover the whole forehead, brow to brow
HAIR_STYLES.ponytail.noCapShadow = true;
HAIR_STYLES.ponytailFull = Object.assign({}, HAIR_STYLES.ponytail, { name: "Ponytail, full fringe",
  extras: function (mat) { HAIR_STYLES.ponytail.setFull(true); try { return HAIR_STYLES.ponytail.extras(mat); } finally { HAIR_STYLES.ponytail.setFull(false); } } });
/* ======================================================================================================
   Male faces: the Knight's short crop, and facial hair (stubble, a short beard and a moustache), built on the head
   the sliders make. The research and the rules are in hair-building-guide.md, "Facial hair". Facial hair is three
   layers, the way game beards are built:
     1. skin: the growth zones painted onto the skin (a cool shadow of hair under it, and the stubs of cut hairs,
        each laid along the growth direction), on a layer over the head in its wrap-around coordinates (uv1);
     2. body: for a beard, stacked shells over the zones (fur shells: each layer a little further out and combed a
        little further along the growth, each cutting the hairs' dots shorter), so the hair has depth and fades into
        the skin at the cheek line and the neck line instead of ending in a rim;
     3. locks: the moustache as clumps of fine strands (hairClump, as the scalp's locks), rooted under the nose,
        combed out from the middle and down, their ends lying back on the upper lip.
   Uses the shared lock kit (__HAIR_KIT) from the bench hairstyles above.
   ====================================================================================================== */
var BEARD_STYLES = { none: 'None', shadow: "Five o'clock shadow", stubble: 'Stubble (a few days)', short: 'Short beard and moustache' };
(function () {
  var K = window.__HAIR_KIT, add = K.add, sub = K.sub, scl = K.scl, dot = K.dot, cross = K.cross, norm = K.norm, HC = K.RG.HC;
  function hsh(n) { var h = Math.sin(n * 127.1 + 311.7) * 43758.5453; return h - Math.floor(h); }

  /* ---- the Knight's crop: short over the crown, close at the sides, tapered to the nape. A man's hairline: level
     across the forehead, the corners at the temples set back (the M every adult male hairline has to some degree),
     then down in front of the ear as a sideburn that the beard's sideburn joins. All its edges are hairlines (hair
     growing out of the skin), so the cut-out is the soft hairline one. ---- */
  var CROP_HL = smoothCurve([[0, 0.5], [0.3, 0.515], [0.55, 0.55], [0.78, 0.5], [0.98, 0.3], [1.12, 0.04], [1.24, -0.18], [1.32, -0.24]]);
  var CROP_E = {};
  // the top of the ear by angle round the head (measured on the ears' mesh: from th 1.45 to 1.93, highest 0.585)
  var CROP_EAR_T = [[1.38, 0], [1.45, 0.41], [1.5, 0.515], [1.55, 0.549], [1.6, 0.567], [1.65, 0.578], [1.7, 0.584], [1.75, 0.585], [1.8, 0.584], [1.85, 0.578], [1.9, 0.565], [1.95, 0.525], [2.0, 0]];
  function CROP_EAR(a) {
    if (a <= CROP_EAR_T[0][0] || a >= CROP_EAR_T[CROP_EAR_T.length - 1][0]) return 0;
    for (var i = 1; i < CROP_EAR_T.length; i++) if (a <= CROP_EAR_T[i][0]) { var A = CROP_EAR_T[i - 1], B = CROP_EAR_T[i]; return lerp(A[1], B[1], (a - A[0]) / (B[0] - A[0])); }
    return 0;
  }
  function smax(x, y, k) { var h = clamp(0.5 + 0.5 * (x - y) / k, 0, 1); return lerp(y, x, h) + k * h * (1 - h); }
  function cropEdge(th) {
    var v = (typeof state !== 'undefined' ? state.geoVersion : 0) + '|' + (EARS ? 1 : 0), key = Math.round(th * 1000);
    if (CROP_E.v !== v) CROP_E = { v: v };
    if (CROP_E[key] != null) return CROP_E[key];
    var a = Math.abs(th), wav = 0.014 * Math.sin(7.3 * th + 0.4) * (1 - sm(0.8, 1.1, a));       // (an uneven, living line)
    var front = K.onScalp(K.rgDir(th, CROP_HL(Math.min(a, 1.32)) + wav))[2] - 0.03 * sm(1.3, 1.5, a);      // (the sideburn runs on down to the ear)
    // round the ear in one arch, from the sideburn up over the top of the ear and down behind it
    // (close round it: the ear runs from about th 1.5 to 1.95 and up to z 0.585)
    // A man's hairline round the ear (the barber's outline): the sideburn down in front of it, then close over the top
    // of the ear, a few millimetres clear, and straight down behind it to the mastoid, then along to the nape. The old
    // wide arch from the sideburn to well behind the ear left a bald patch on each side.
    var base = lerp(front, 0.4, sm(1.9, 2.04, a)), et = CROP_EAR(a);
    var e = a < 1.3 ? front : (et > 0 ? smax(base, et + 0.014, 0.012) : base);
    e = lerp(e, K.onScalp(K.rgDir(Math.PI, -1.0))[2], sm(2.04, 2.35, a));
    return (CROP_E[key] = e);
  }
  function cropDepth(z, th, edge) {
    var a = Math.abs(th), top = sm(0.6, 0.93, z), sides = sm(0.9, 1.5, a) * (1 - sm(2.4, 2.8, a)) * sm(0.92, 0.72, z);
    var d = 0.004 + 0.02 * top * (1 - 0.6 * sides) + 0.004 * noise2(th * 6, z * 8, 23) * top;
    d *= 1 - 0.35 * Math.exp(-Math.pow((th - CROP_PART * 1.25) / 0.05, 2)) * sm(0.8, 0.9, z) * (1 - sm(1.2, 1.6, a));
    d *= 1 - 0.5 * sm(0.95, 1.15, a) * (1 - sm(1.5, 1.7, a)) * sm(0.7, 0.6, z);      // (the sideburns close to the skin: thick, they stood out from the temple as a flat panel)      // (the part: a shallow line where the hair divides)
    d = Math.max(0.0025, d * (0.25 + 0.75 * sm(edge, edge + 0.16, z)));      // (tapered: thinner and thinner down the sides and the back to the nape)
    // (buildHair draws the ends of hair at the back in by up to 12 percent, for long hair curling under; a crop's ends
    // lie on the nape, so they are lifted by as much again, or they end inside the head)
    var eT = sm(edge + 0.12, edge, z) * sm(1.9, 2.2, a);
    if (eT > 0) { headPoint(Math.max(z, NECK + 0.03), th); var r = Math.hypot(OUT[0], OUT[1] - 0.04) + d; d += r * 0.12 * eT / (1 - 0.12 * eT); }
    return d;
  }
  /* The Knight's cut, a short side part (the reference: a classic men's side part or Ivy League cut). The sides and
     back are short and close to the skull, tapered to the nape (the cap). The top is longer, longest at the front,
     parted on his right above the outer corner of the eye and combed away from the part at right angles: across the
     top to his left and a little back, the front lifted off the forehead in a low quiff that turns over to the side.
     Each lock is rooted on the part line, lifts over its first third and lies back down on the short sides above the
     ear, so its end comes back to the head (Hair must fall, rules 2, 7 and 8). Locks are placed in a frame of the
     part: al the angle in the head's middle plane (0 straight ahead, pi/2 straight up, more toward the crown) and be
     the angle out to the side (0 the middle line). */
  var CROP_PART = -0.3;
  function cropDir(al, be) { return norm([Math.sin(be), -Math.cos(be) * Math.cos(al), Math.cos(be) * Math.sin(al)]); }
  /* The part (hair-part-roots-research.md, as the knotted bun's): one edge line both sides share, every lock beside the
     part starting on it. CROP_PE is its half-width, as the angle out to the side in the part's frame: about 4 mm at
     the hairline, narrowing toward the crown. A lock starts inside the part, under the hair's surface, and comes out
     of it exactly on the edge, so the edge is one straight line on both sides, not a row of rounded lock ends. */
  function CROP_PE(al) { return lerp(0.03, 0.01, sm(0.7, 1.8, al)); }
  // (shade a section across its width by how far it faces out from the head: lit along the crest, darker as its sides
  // turn down into the groove; the bun's ridgeShade)
  function cropRidge(g, lo) {
    var p = g.attributes.position, nn = g.attributes.normal, c = g.attributes.color, hc = [HC[0] * HH, HC[2] * HH, -HC[1] * HH];
    for (var v = 0; v < p.count; v++) {
      var o = norm([p.getX(v) - hc[0], p.getY(v) - hc[1], p.getZ(v) - hc[2]]), f = Math.max(0, o[0] * nn.getX(v) + o[1] * nn.getY(v) + o[2] * nn.getZ(v)), k = lerp(lo, 1.08, Math.pow(f, 1.6));
      c.setXYZ(v, c.getX(v) * k, c.getY(v) * k, c.getZ(v) * k);
    }
    return g;
  }
  function cropLocks(mat, list) {
    var ST = HAIR_STYLES.crop;
    function knot(q) {
      var d = q.length === 2 ? q[0] : cropDir(q[0], q[1]), p0 = K.onScalp(d, 0), th = Math.atan2(p0[0], -(p0[1] - 0.04)), ed = ST.edge(th);
      var base = p0[2] > ed ? ST.depth(Math.min(1, p0[2]), th, ed) : 0;
      return K.onScalp(d, base + q[q.length - 1] / 8.6);
    }
    /* crop-rows-v13. The top, built as the knotted bun's sides are (hair-building-guide.md, Building the sides):
       even rows of rounded sections rooted on the part, each one combed away from it at a right angle and a little
       back, lying side by side so the top is covered and no section crosses another. Each starts inside the part,
       under the surface, comes out on the part's shared edge with a small round end, runs to the side and tucks under
       at its far end, thinner all the way. Past the back of the part the same sections fan round the crown and down
       the back. dirAt(t) is the section's direction from the head's centre, offAt(t) its distance from the part. */
    var CROP_TIP_HL = cropLocks.HL || (cropLocks.HL = { value: 0 }), CROP_TIP_MAT = cropLocks.MAT;
    var CROP_VOL = 0.05;
    var P0 = CROP_PART, RA0 = 0.56, RA1 = 1.84;
    function capPt(d, lift) {
      var p0 = K.onScalp(d, 0), th = Math.atan2(p0[0], -(p0[1] - 0.04)), ed = ST.edge(th);
      return K.onScalp(d, (p0[2] > ed ? ST.depth(Math.min(1, p0[2]), th, ed) : 0) + lift);
    }
    function clear(al, be) { var p0 = K.onScalp(cropDir(al, be), 0); return p0[2] - ST.edge(Math.atan2(p0[0], -(p0[1] - 0.04))); }
    function section(sp) {
      var NP = 64, D = [], P = [], O = [], k, t;
      for (k = 0; k < NP; k++) D.push(sp.dirAt(k / (NP - 1)));
      for (k = 0; k < NP; k++) {
        t = k / (NP - 1); var off = sp.offAt(t), pe = sp.pe;
        // (out of the part on its edge, whatever the section: the edge is one line. A lift off the forehead at the
        // front, the quiff. Tucked under over the last quarter.)
        var lift = lerp(-0.012, sp.lift, sm(pe - 0.02, pe + 0.014, off)) + sp.q * 0.016 * Math.sin(Math.PI * sm(0, 0.6, t)) - (sp.lift - 0.0015) * sm(0.55, 1, t);
        // (volume: a cut this length stands up off the head over the top, most at the front, and settles down the sides.
        // It rises over a long stretch from the part, so the part is a soft valley, not a cliff.)
        var up = D[k][2], fw = Math.max(0, -D[k][1]), p0v = K.onScalp(D[k], 0), hlc = p0v[2] - ST.edge(Math.atan2(p0v[0], -(p0v[1] - 0.04)));
        lift += CROP_VOL * (sp.volK == null ? 1 : sp.volK) * sm(0.35, 0.9, up) * (1 + 0.7 * fw) * sm(pe - 0.01, pe + 0.3, off) * (1 - 0.85 * sm(0.6, 1, t)) * (0.35 + 0.65 * sm(0.01, 0.09, hlc));      /* (rising from the hairline: full height only a little behind it, or the front edge stands off the forehead as a shelf) */
        P.push(capPt(D[k], lift));
      }
      for (var it = 0; it < 4; it++) { var Q = P.map(function (x) { return x.slice(); }); for (k = 1; k < NP - 1; k++) P[k] = add(scl(Q[k], 0.5), scl(add(Q[k - 1], Q[k + 1]), 0.25)); }
      for (k = 0; k < NP; k++) O.push(norm(sub(P[k], HC)));
      var acc = [0], rxs = [], rys = []; for (k = 1; k < NP; k++) acc.push(acc[k - 1] + Math.hypot(P[k][0] - P[k - 1][0], P[k][1] - P[k - 1][1], P[k][2] - P[k - 1][2]));
      for (k = 0; k < NP; k++) {      // (a small round end at the part swelling to full width; thinner toward the far end)
        t = k / (NP - 1); var r0 = 0.018, rr = Math.min(1, acc[k] / r0), rc = Math.sqrt(Math.max(0.12, 1 - Math.pow(1 - rr, 2))), tp = 1 - 0.15 * sm(0.6, 1, t);
        rxs.push(lerp(r0, sp.w, Math.pow(sm(0, 0.04, acc[k]), 0.6)) * rc * tp);
        rys.push(sp.w * tp * lerp(0.14, sp.under ? 0.16 : 0.27, sm(0.03, 0.16, t)) * Math.max(0.5, rc) / tp * (1 - 0.8 * sm(0.6, 1, t)));
      }
      var g = K.tube(P, O, rxs, rys, sp.seed, 14); if (!sp.under) cropRidge(g, 0.68);
      var c = g.attributes.color; for (var v = 0; v < c.count; v++) c.setXYZ(v, c.getX(v) * sp.tone, c.getY(v) * sp.tone, c.getZ(v) * sp.tone);
      // (its far end is cut into strands, as hanging hair's is, whatever the scalp's hairline mode: the cap's soft hairline
      // cut left each section a hard-edged tab over the short sides. So the sections get their own copy of the cap's
      // material, and their end fade is written here as buildHair writes it for the other styles' pieces.)
      if (!CROP_TIP_MAT) {
        CROP_TIP_MAT = hairCapMat.clone(); CROP_TIP_MAT.onBeforeCompile = function (sh) { hairCapMat.onBeforeCompile(sh); sh.uniforms.hairline = CROP_TIP_HL; };
        CROP_TIP_MAT.customProgramCacheKey = function () { return 'crop-sections'; }; cropLocks.MAT = CROP_TIP_MAT;
      }
      CROP_TIP_MAT.map = hairCapMat.map; CROP_TIP_MAT.color.copy(hairCapMat.color);
      var alg = g.userData.along, Lg = g.userData.len, tl = Math.min(0.26, 0.45 * Lg), c4 = new Float32Array(alg.length * 4);
      for (v = 0; v < alg.length; v++) { var ke = lerp(1, sp.endTone || 1, sm(0.25, 0.85, alg[v] / Lg)); c4[v * 4] = c.getX(v) * ke; c4[v * 4 + 1] = c.getY(v) * ke; c4[v * 4 + 2] = c.getZ(v) * ke; c4[v * 4 + 3] = Math.min(clamp((Lg - alg[v]) / tl, 0, 1), clamp(alg[v] / 0.004, 0, 1)); }
      g.setAttribute('color', new THREE.BufferAttribute(c4, 4));
      var ms = new THREE.Mesh(g, CROP_TIP_MAT); ms.customDepthMaterial = hairDepthMat; ms.castShadow = true; list.push(ms);
      if (!sp.under && window.__hairLog) window.__hairLog.push({ seed: sp.seed, pth: P });      // (for hairlint)
    }
    // (a row off the part: from al0 on the part out to the side s, len far, drifting back as it goes. Where that would
    // take it below the hairline it rides along just above it instead: the front rows follow the hairline's curve.)
    function row(al0, s, len, back, o) {
      var NA = 64, als = [], k, t;
      for (k = 0; k < NA; k++) { t = k / (NA - 1); var al = al0 + back * Math.pow(t, 1.3), be = P0 + s * len * t, n = 0; while (clear(al, be) < 0.02 && n++ < 200) al += 0.004; als.push(al); }
      for (var it = 0; it < 3; it++) { var Q = als.slice(); for (k = 1; k < NA - 1; k++) als[k] = Math.max(Q[k], 0.5 * Q[k] + 0.25 * (Q[k - 1] + Q[k + 1])); }
      function at(t) { var x = t * (NA - 1), i = Math.min(NA - 2, Math.floor(x)); return lerp(als[i], als[i + 1], x - i); }
      o.dirAt = function (t) { return cropDir(at(t), P0 + s * len * t); }; o.offAt = function (t) { return len * t; }; o.pe = CROP_PE(al0);
      section(o);
    }
    var NR = 10, STEP = (RA1 - RA0) / (NR - 1), i, j, al0;
    // the long side, to his left: under the rows, in the grooves between them, shorter darker sections lying low
    for (i = 0; i < NR - 1; i++) { al0 = RA0 + (i + 0.5) * STEP; row(al0, 1, 1.05, 0.2, { lift: 0.002, q: 0.6 * sm(1.0, 0.66, al0), w: 0.04, tone: 0.76, seed: 8200 + i * 3, under: true, volK: 0.97 }); }
    for (i = NR - 1; i >= 0; i--) {      // (back to front: each row's forward edge lies over the one behind)
      al0 = RA0 + i * STEP; j = hsh(i * 13 + 1);
      row(al0, 1, (i % 2 ? 1.32 : 1.5) + 0.1 * j, 0.26 + 0.1 * sm(1.0, 1.7, al0), { lift: 0.008, q: sm(1.0, 0.66, al0), w: 0.034, tone: 1.06 - 0.05 * (i % 3) + 0.03 * (j - 0.5), seed: 8100 + i * 3, endTone: 1.08 });
    }
    // the short side, down to his right: shorter, flatter, no under-layer (at the side it shows as a ledge)
    for (i = NR - 1; i >= 0; i--) {
      al0 = RA0 + i * STEP; j = hsh(i * 7 + 29);
      row(al0, -1, (i % 2 ? 0.72 : 0.88) + 0.08 * j, 0.2 + 0.1 * sm(1.0, 1.7, al0), { lift: 0.005, q: 0.35 * sm(1.0, 0.66, al0), w: 0.034, tone: 1.02 - 0.05 * (i % 2) + 0.03 * (j - 0.5), seed: 8300 + i * 3, endTone: 1.22, volK: 0.55 });      /* (lighter toward its end: it lies down onto the close-cut side, which is lit and paler) */
    }
    // the crown: where the part ends the rows carry on round its end as a fan, down the back and to either side, with
    // a slight swirl, so the top has no back edge against the cap
    (function () {
      var C = cropDir(RA1 + 0.04, P0), eL = norm([Math.cos(P0), Math.sin(P0) * Math.cos(RA1), -Math.sin(P0) * Math.sin(RA1)]), eB = norm([0, Math.cos(P0) * Math.sin(RA1), Math.cos(P0) * Math.cos(RA1)]);
      var NF = 7;
      for (var ly = 1; ly >= 0; ly--) for (var f = 0; f < NF - ly; f++) {
        (function (f, ly) {
          var ph0 = lerp(0.3, Math.PI - 0.3, (f + 0.5 * ly) / (NF - 1)), len = ly ? 0.7 : (f % 2 ? 0.92 : 1.08) + 0.08 * hsh(f * 11 + 3);
          section({ dirAt: function (t) { var ph = ph0 + 0.22 * t, rho = 0.02 + len * t; return norm(add(scl(C, Math.cos(rho)), scl(add(scl(eL, Math.cos(ph)), scl(eB, Math.sin(ph))), Math.sin(rho)))); },
            offAt: function (t) { return 0.02 + len * t; }, pe: 0.03, volK: ly ? 0.9 : 1, lift: ly ? 0.002 : 0.008, q: 0, w: ly ? 0.042 : 0.036, tone: ly ? 0.76 : 1.02 - 0.05 * (f % 2), seed: 8400 + f * 3 + ly * 30, under: !!ly });
        })(f, ly);
      }
    })();
    var NPt = 60, A0 = 0.6, A1 = 1.85;
    function rn(i) { var h = Math.sin(i * 91.7 + 13.1) * 43758.5453; return h - Math.floor(h); }
    function nz(u, f, o) { var a = u * f + o, i = Math.floor(a), t = a - i; t = t * t * (3 - 2 * t); return lerp(rn(i * 13 + 7), rn(i * 13 + 20), t); }
    [-1, 1].forEach(function (sd) {      // (the scalp beside each edge lies in the roots' shade)
      var cp = []; for (var k = 0; k < NPt; k++) { var a = lerp(A0, A1, k / (NPt - 1)); cp.push(knot([a, P0 + sd * 0.6 * CROP_PE(a), 0.02])); }
      var vw = K.hairVeil(cp, function (u) { return lerp(0.007, 0.004, u); }, 0.5, 0.2 + (sd > 0 ? 0.5 : 0), 0.85); vw.renderOrder = 2; list.push(vw);
    });
    (function () {      // (the scalp down the part: the skin's tone made greyer and cooler, opaque at its centre, fading into the roots; it wanders, swells, thins and breaks)
      var cp = [], sk = new THREE.Color(P.skinTone), SC = [sk.r * 0.8, sk.g * 0.83, sk.b * 0.88];
      for (var k = 0; k < NPt; k++) { var u0 = k / (NPt - 1), a = lerp(A0, A1, u0); cp.push(knot([a, P0 + (nz(u0, 7, 0) - 0.5) * 0.006, 0.035])); }
      var vm = K.hairVeil(cp, function (u) { return lerp(0.011, 0.004, u) * (0.75 + 0.5 * nz(u, 22, 3)); }, 1, 0.45, 1), c = vm.geometry.attributes.color;
      for (var v = 0; v < c.count; v++) {
        var x = (v % 9) / 4 - 1, u = Math.floor(v / 9) / (NPt - 1), f = Math.pow(1 - x * x, 4), br = 0.45 + 0.55 * sm(0.15, 0.6, nz(u, 31, 9)), tn = 0.9 + 0.2 * nz(u, 40, 5);
        c.setXYZW(v, SC[0] * tn, SC[1] * tn, SC[2] * tn, f * br * sm(0, 0.04, u) * (1 - sm(0.6, 1, u)) * 0.8);
      }
      vm.renderOrder = 3; list.push(vm);
    })();
    [-1, 1].forEach(function (sd) {      // (fine root hairs leaving the part one by one over the pale line's edges: the boundary a ragged band a few hairs wide)
      for (var k = 0; k < 34; k++) {
        var r1 = rn(k * 17 + (sd > 0 ? 3 : 11)), r2 = rn(k * 29 + (sd > 0 ? 5 : 2)), r3 = rn(k * 41 + (sd > 0 ? 9 : 4));
        var a = lerp(A0 + 0.03, A1 - 0.25, (k + r1) / 34), b0 = P0 + sd * lerp(-0.004, 0.006, r2), b1 = P0 + sd * (CROP_PE(a) + lerp(0.035, 0.06, r3));
        var pth = K.catmull([[a, b0, 0.03], [a + 0.01 * r3, lerp(b0, b1, 0.5), 0.07], [a + 0.025 * r3, b1, 0.1]].map(knot), 10), O = pth.map(function (pp) { return norm(sub(pp, HC)); });
        K.hairClump(pth, O, function (u) { return 0.0011 * (1 - 0.3 * u); }, 1, 8600 + k + (sd > 0 ? 50 : 0), 0.7 + 0.25 * r2, mat, list, { tipLen: 0.3, stagger: 0, rootLen: 0.2, spread: 0 });
        if (window.__hairLog) window.__hairLog.pop();      // (single root hairs a few mm long, not locks: the lock checks skip them)
      }
    });
    return list;
  }
  function cropFlow(px, py, pz, i, NT) {      // crop-flow-v9: (u leans with the height: going down the side the strands run back, on both sides; none at the front and back, so no seam)
    var th = -Math.PI + 2 * Math.PI * (i % NT) / NT, z = pz;
    return [i / NT - 0.075 * Math.sin(th) * sm(0.95, 0.45, z), 1 - clamp((1.0 - z) / 3.0, 0, 1)];
  }
  HAIR_STYLES.crop = { name: 'Knight, short crop', flowUV: cropFlow, edge: cropEdge, depth: cropDepth, drift: function () { return 2.5; }, softHairline: true, tipLen: function (th) { return 0.05 + 0.08 * sm(1.9, 2.6, Math.abs(th)); },      // (a longer fade at the nape: a tapered cut, not a line)
   
    extras: function (mat) { return cropLocks(mat, []); } };

  /* ---- where the beard grows: a density 0..1 at (th, z) on the head (X its distance across before the sculpt) ----
     The cheek line runs from the bottom of the sideburn down to the corner of the moustache; the neck line from
     under the angle of the jaw to a little above the Adam's apple; the hair is sparse near both and full on the chin,
     the jaw and the upper lip. Bare: the lips' red, the corners of the mouth, and thin patches either side of the
     soul patch, where most men grow less. */
  function beardZone(th, z, X) {
    var a = Math.abs(th), ax = Math.abs(X), zw = z < 0 ? z : FACE_WARP(z);
    if (a > 1.8 || z > 0.62) return 0;
    var t = sm(0.28, 1.25, a), zCL = 0.285 + 0.165 * Math.pow(t, 0.85) + P.cheekLine;
    var cheek = sm(zCL + 0.012, zCL - 0.035, z) * lerp(0.7, 1, sm(zCL - 0.02, zCL - 0.12, z));
    var side = sm(1.1, 1.2, a) * sm(1.56, 1.46, a) * sm(0.6, 0.54, z);                          // the sideburn, up into the scalp's
    var aBack = 1.44 + 0.08 * sm(0.36, 0.2, z), back = sm(aBack + 0.1, aBack - 0.08, a);       // behind: the back edge of the jaw
    var zNL = -0.035 + 0.215 * Math.pow(sm(0.2, 1.5, a), 1.3) + P.neckLine, neck = sm(zNL - 0.016, zNL + 0.014, z);      // (from a little above the Adam's apple up to just under the angle of the jaw)
    var front = 1 - sm(0.3, 0.5, a);
    var zTop = 0.347 + P.noseLen - 0.8 * Math.max(0, ax - 0.05), mous = front * sm(zTop + 0.004, zTop - 0.012, zw) * sm(0.135, 0.11, ax);
    var D = Math.max(cheek, side, mous) * back * neck;
    var my = zw - 0.256, ry = my > 0 ? 0.04 * (0.6 + 0.4 * P.lipUpper) : 0.043 * (0.6 + 0.4 * P.lipLower), mr = Math.pow(ax / (0.086 * P.mouthWidth), 2) + Math.pow(my / ry, 2);
    D *= 1 - front * (1 - sm(0.84, 0.97, mr));
    D *= 1 - front * (0.45 * Math.exp(-Math.pow((ax - 0.058) / 0.022, 2) - Math.pow((zw - 0.19) / 0.022, 2)) + 0.5 * Math.exp(-Math.pow((ax - 0.1 * P.mouthWidth) / 0.018, 2) - Math.pow((zw - 0.255) / 0.025, 2)));
    D *= 1 + 0.14 * noise2(th * 7, z * 22, 41) + 0.08 * noise2(th * 23, z * 61, 43);       // (patchy, as real growth is)
    return clamp(D * P.beardDensity, 0, 1);
  }
  // which way the hair grows there, as [across (toward +th), down the face]: down on the cheeks, jaw and chin (a
  // little back on the lower cheek), out from the middle and down on the upper lip, and up toward the jaw on the throat
  function growth(th, z, X) {
    var a = Math.abs(th), s = th < 0 ? -1 : 1, zw = z < 0 ? z : FACE_WARP(z), ax = Math.abs(X);
    var lip = sm(0.24, 0.27, zw) * (1 - sm(0.3, 0.5, a));
    var across = lip * s * 0.95 * sm(0, 0.07, ax) + (1 - lip) * s * 0.18 * sm(0.4, 0.8, a);
    var down = 1 - 1.3 * sm(0.02, -0.06, z) * (1 - sm(0.8, 1.4, a));
    return [across, down];
  }
  // how long the hair is, against the style's length: longest on the chin, shorter on the upper cheek and the throat
  function lenAt(th, z, D) {
    var a = Math.abs(th);
    return Math.sqrt(D) * (0.82 + 0.35 * Math.exp(-Math.pow(a / 0.45, 2)) * sm(0.24, 0.06, z) - 0.15 * sm(0.03, -0.04, z) - 0.12 * sm(0.3, 0.42, z));
  }
  // the skin there: its point, the outward normal, and unit vectors across (toward +th) and down the surface
  function skinAt(th, z, e) {
    e = e || 0.004;
    headPoint(z, th); var p = [OUT[0], OUT[1], OUT[2]], X = OUT[4];
    headPoint(z, th + e); var pa = [OUT[0], OUT[1], OUT[2]];
    headPoint(Math.max(NECK, z - e), th); var pd = [OUT[0], OUT[1], OUT[2]];
    var ea = norm(sub(pa, p)), ed = norm(sub(pd, p)), n = norm(cross(ea, ed));
    if (dot(n, sub(p, [0, 0.04, 0.45])) < 0) n = scl(n, -1);
    return { p: p, n: n, ea: ea, ed: ed, X: X, ra: Math.hypot(pa[0] - p[0], pa[1] - p[1], pa[2] - p[2]) / e, rd: Math.hypot(pd[0] - p[0], pd[1] - p[1], pd[2] - p[2]) / e };
  }
  var STY = { shadow: { tint: 0.3, stub: 0.0012, shell: 0 }, stubble: { tint: 0.36, stub: 0.0055, shell: 0 }, short: { tint: 0.46, stub: 0.008, shell: 0.04, mous: true, base: 0.92, clumps: true } };      // beard-volume-v6 (shell: its depth off the skin at full length, in head heights, about 1 cm)

  /* ---- layer 1: the skin. A canvas over uv1 (u = th * 0.36 + 0.5, v = (z + 0.13) / 1.13) for th in +-1.85 and z
     up to 0.62, laid over the head as a transparent coat on the same geometry. ---- */
  var SW2 = 2048, SH2 = 1280, U0 = 0.5 - 0.36 * 1.85, U1 = 0.5 + 0.36 * 1.85, V0 = 0, V1 = (0.62 + 0.13) / 1.13;
  var stubCanvas = document.createElement('canvas'); stubCanvas.width = SW2; stubCanvas.height = SH2;
  var stubTex = new THREE.CanvasTexture(stubCanvas); stubTex.colorSpace = THREE.SRGBColorSpace; stubTex.channel = 1;
  stubTex.repeat.set(1 / (U1 - U0), 1 / (V1 - V0)); stubTex.offset.set(-U0 / (U1 - U0), -V0 / (V1 - V0)); stubTex.anisotropy = 4;
  var stubMat = new THREE.MeshStandardMaterial({ map: stubTex, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -4,
    roughness: 0.8, metalness: 0, vertexColors: true, envMapIntensity: 0.3 });
  var stubMesh = new THREE.Mesh(new THREE.BufferGeometry(), stubMat); stubMesh.receiveShadow = true; stubMesh.renderOrder = 1; stubMesh.visible = false; scene.add(stubMesh);
  function paintStubble(S) {
    var ctx = stubCanvas.getContext('2d'); ctx.clearRect(0, 0, SW2, SH2);
    var GT = 150, GZ = 100, D = new Float32Array((GT + 1) * (GZ + 1)), cells = [];
    function thOf(px) { return ((U0 + px / SW2 * (U1 - U0)) - 0.5) / 0.36; }
    function zOf(py) { return (V1 - py / SH2 * (V1 - V0)) * 1.13 - 0.13; }
    for (var j = 0; j <= GZ; j++) for (var i = 0; i <= GT; i++) {
      var th = thOf(i / GT * SW2), z = zOf(j / GZ * SH2);
      if (Math.abs(th) > 1.8 || z > 0.62 || z < NECK + 0.01) { cells.push(null); continue; }
      var s = skinAt(th, z); s.D = beardZone(th, z, s.X); s.g = growth(th, z, s.X); s.th = th; s.z = z; D[j * (GT + 1) + i] = s.D; cells.push(s);
    }
    // the shadow of hair under the skin: the beard's colour, deeper and cooler; weaker the fairer the hair
    var bt = hex(P.beardTone), lum = (0.3 * bt[0] + 0.59 * bt[1] + 0.11 * bt[2]) / 255, dark = clamp(1.15 - 1.2 * lum, 0.15, 1) * (1 - 0.6 * P.beardGrey);
    var shc = mix3(bt.map(function (v) { return v * 0.5; }), [62, 70, 84], 0.4), bsc = bt.map(function (v) { return v * 0.38; }), img = ctx.createImageData(SW2, SH2), d = img.data;      // (bsc: a beard's base, the hair's own colour deep in shade)
    for (var py = 0; py < SH2; py++) {
      var fj = py / SH2 * GZ, j0 = Math.min(GZ - 1, Math.floor(fj)), tj = fj - j0;
      for (var px = 0; px < SW2; px++) {
        var fi = px / SW2 * GT, i0 = Math.min(GT - 1, Math.floor(fi)), ti = fi - i0, q = j0 * (GT + 1) + i0;
        var dv = lerp(lerp(D[q], D[q + 1], ti), lerp(D[q + GT + 1], D[q + GT + 2], ti), tj);
        if (dv <= 0.002) continue;
        var o = (py * SW2 + px) * 4, al = clamp(dv * S.tint * dark, 0, 1);
        if (S.base) { var bk = S.base * sm(0.15, 0.75, dv); al = Math.max(al, bk); d[o] = lerp(shc[0], bsc[0], bk); d[o + 1] = lerp(shc[1], bsc[1], bk); d[o + 2] = lerp(shc[2], bsc[2], bk); }
        else { d[o] = shc[0]; d[o + 1] = shc[1]; d[o + 2] = shc[2]; }
        d[o + 3] = 255 * al;
      }
    }
    ctx.putImageData(img, 0, 0);
    // the hairs' stubs, one per follicle, about 1.1 mm apart (0.0048 head heights) where the growth is full
    var r = rng(91), sp = 0.0048, len = S.stub * (S.shell ? 1 : P.beardLen), cw = SW2 / GT, ch = SH2 / GZ;
    var root = bt.map(function (v) { return v * 0.42; }), grey = [196, 192, 186];
    ctx.lineCap = 'round';
    for (j = 0; j < GZ; j++) for (i = 0; i < GT; i++) {
      var c = cells[j * (GT + 1) + i]; if (!c) continue;
      var dc = Math.max(D[j * (GT + 1) + i], D[j * (GT + 1) + i + 1], D[(j + 1) * (GT + 1) + i], D[(j + 1) * (GT + 1) + i + 1]); if (dc <= 0.01) continue;
      var dth = (thOf(cw) - thOf(0)), dz = zOf(0) - zOf(ch), area = (c.ra * dth) * (c.rd * dz), nh = area / (sp * sp);
      var gl = Math.hypot(c.g[0], c.g[1]) || 1, gx = c.g[0] / gl, gy = c.g[1] / gl;
      // the stub's run in texture pixels: across through the angle round the head, down through the height
      var lx = gx * len / c.ra * 0.36 / (U1 - U0) * SW2, ly = gy * len / c.rd / 1.13 / (V1 - V0) * SH2;
      for (var h = 0; h < nh; h++) {
        var ui = r(), vj = r(), dl = lerp(lerp(D[j * (GT + 1) + i], D[j * (GT + 1) + i + 1], ui), lerp(D[(j + 1) * (GT + 1) + i], D[(j + 1) * (GT + 1) + i + 1], ui), vj);
        if (r() > dl) continue;
        var x0 = (i + ui) * cw, y0 = (j + vj) * ch, k = (0.6 + 0.6 * r()) * (S.shell ? 1 : lenAt(c.th, c.z, 1) * 1.1), isG = r() < P.beardGrey * (0.6 + 0.5 * Math.exp(-Math.pow(c.th / 0.5, 2)));
        var tipc = isG ? grey : bt, rc = isG ? mix3(grey, root, 0.4) : root, jx = 0.25 * (r() - 0.5);
        // the follicle: a dark point where the hair leaves the skin
        ctx.fillStyle = 'rgba(' + (rc[0] | 0) + ',' + (rc[1] | 0) + ',' + (rc[2] | 0) + ',0.45)'; ctx.fillRect(x0 - 0.6, y0 - 0.6, 1.2, 1.2);
        if (len < 0.002) continue;
        var x1 = x0 + (lx + jx * ly) * k, y1 = y0 + (ly - jx * lx) * k;
        var gr = ctx.createLinearGradient(x0, y0, x1, y1);
        gr.addColorStop(0, 'rgba(' + (rc[0] | 0) + ',' + (rc[1] | 0) + ',' + (rc[2] | 0) + ',0.9)');
        gr.addColorStop(1, 'rgba(' + (tipc[0] | 0) + ',' + (tipc[1] | 0) + ',' + (tipc[2] | 0) + ',0.55)');
        ctx.strokeStyle = gr; ctx.lineWidth = 1.25; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      }
    }
    stubTex.needsUpdate = true;
  }

  /* ---- layer 2: the body, fur shells. A tile of hair dots (each hair a soft dot whose value is its length) cut by
     each shell at a rising threshold, so each hair thins and stops at its own length; times the zone's density, so
     at the cheek and neck lines only a few short hairs reach out. The tile has no mipmaps: averaged, the dots fall
     under every threshold and the beard would vanish with distance. ---- */
  var TILE = 1.1, TP = 1024, NSHELL = 14, NBASE = 4;
  var dotCanvas = document.createElement('canvas'), colCanvas = document.createElement('canvas'); dotCanvas.width = dotCanvas.height = colCanvas.width = colCanvas.height = TP;
  var HAIRS = [];
  (function () {
    // (R: the hair's rank, so a thinner zone keeps fewer hairs; G: its length, falling off from its middle)
    // beard-shell-v3: (a hair is a strand about 1.3 px wide and 5 to 8 long down the tile; its value falls from root to tip,
    // so the inner shells keep the whole strand and the outer ones only its root end, and the hair tapers outward)
    var ctx = dotCanvas.getContext('2d'), img = ctx.createImageData(TP, TP), d = img.data, r = rng(57), C = 3.6, NC = 40, CS = TP / NC;
    for (var q = 0; q < TP * TP; q++) d[q * 4 + 3] = 255;
    var CL = [];      // the clumps: a tileable grid of cells, each with a tone and a lean
    for (q = 0; q < NC * NC; q++) CL.push([r(), (r() - 0.5) * 0.7]);
    function clumpAt(x, y) {      // (smooth between the cells' values, wrapping, so the clumps have no square edges)
      var fx = (((x % TP) + TP) % TP) / CS - 0.5, fy = (((y % TP) + TP) % TP) / CS - 0.5, i = Math.floor(fx), j = Math.floor(fy), tx = fx - i, ty = fy - j;
      tx = tx * tx * (3 - 2 * tx); ty = ty * ty * (3 - 2 * ty);
      function at(a, b, k) { return CL[(((b % NC) + NC) % NC) * NC + (((a % NC) + NC) % NC)][k]; }
      return [0, 1].map(function (k) { return lerp(lerp(at(i, j, k), at(i + 1, j, k), tx), lerp(at(i, j + 1, k), at(i + 1, j + 1, k), tx), ty); });
    }
    var NX = Math.floor(TP / C);
    for (var cy = 0; cy < NX; cy++) for (var cx = 0; cx < NX; cx++) {
      var x = (cx + 0.1 + 0.8 * r()) * C, y = (cy + 0.1 + 0.8 * r()) * C, cl = clumpAt(x, y), h = 0.6 + 0.4 * r(), tone = clamp(0.5 * (cl[0] - 0.5) * 2.2 + 0.5 + 0.5 * (r() - 0.5) * 1.6, 0, 1), gq = r(), rank = 0.02 + 0.96 * r();
      var L = 6 + 4 * r(), lean = cl[1] + 0.3 * (r() - 0.5), dx = Math.sin(lean), dy = Math.cos(lean), W = 1.0;
      HAIRS.push([x, y, tone, gq, dx * L, dy * L]);
      for (var yy = Math.floor(y - 1); yy <= Math.ceil(y + L + 1); yy++) for (var xx = Math.floor(x - L * 0.5 - 2); xx <= Math.ceil(x + L * 0.5 + 2); xx++) {
        var px = xx + 0.5 - x, py = yy + 0.5 - y, t = px * dx + py * dy; if (t < -0.8 || t > L) continue;
        var dd = Math.abs(px * dy - py * dx), tq = Math.max(0, t) / L, wq = W * (1 - 0.55 * tq); if (dd >= wq + 0.5) continue;
        var o = ((((yy % TP) + TP) % TP) * TP + (((xx % TP) + TP) % TP)) * 4, v = 255 * h * (1 - 0.7 * tq) * clamp(wq + 0.5 - dd, 0, 1);
        if (v > d[o + 1]) { d[o] = 255 * rank; d[o + 1] = d[o + 2] = v; }
      }
    }
    ctx.putImageData(img, 0, 0);
  })();
  function tileTex(cv, srgb) { var t = new THREE.CanvasTexture(cv); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.generateMipmaps = false; t.minFilter = THREE.LinearFilter; if (srgb) t.colorSpace = THREE.SRGBColorSpace; return t; }
  var dotTex = tileTex(dotCanvas), colTex = tileTex(colCanvas, true);
  function paintShellColours() {      // each hair its own tone round the beard's colour; some grey
    var ctx = colCanvas.getContext('2d'), bt = hex(P.beardTone), R = hairRamp(P.beardTone);
    function enc(v) { v = clamp(v, 0, 1); return 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055); }
    ctx.fillStyle = 'rgb(' + R.dark.map(enc).map(function (v) { return v | 0; }).join(',') + ')'; ctx.fillRect(0, 0, TP, TP);
    HAIRS.forEach(function (hr) {
      var t = hr[2], c = t < 0.5 ? R.dark.map(function (v, k) { return lerp(v, R.mid[k], t * 2); }) : R.mid.map(function (v, k) { return lerp(v, R.light[k], (t - 0.5) * 2); });
      var css = c.map(enc);
      if (hr[3] < P.beardGrey * 0.7) css = [192 + 20 * t, 188 + 20 * t, 182 + 20 * t];
      ctx.strokeStyle = 'rgb(' + (css[0] | 0) + ',' + (css[1] | 0) + ',' + (css[2] | 0) + ')'; ctx.lineWidth = 3.0; ctx.lineCap = 'round';
      for (var ox = -TP; ox <= TP; ox += TP) for (var oy = -TP; oy <= TP; oy += TP) {
        if (hr[0] + ox < -10 || hr[0] + ox > TP + 10 || hr[1] + oy < -10 || hr[1] + oy > TP + 10) continue;
        ctx.beginPath(); ctx.moveTo(hr[0] + ox, hr[1] + oy); ctx.lineTo(hr[0] + ox + hr[4], hr[1] + oy + hr[5]); ctx.stroke();
      }
    });
    colTex.needsUpdate = true;
  }
  var SHELL_MATS = [];
  for (var k = 0; k < NSHELL; k++) SHELL_MATS.push(new THREE.MeshStandardMaterial({ color: 0xffffff, map: colTex, alphaMap: dotTex, alphaTest: 0.1 + 0.8 * (k + 1) / NSHELL,
    vertexColors: true, roughness: 0.78, metalness: 0, side: THREE.DoubleSide, envMapIntensity: 0.25 }));
  // (the vertex alpha is the zone's density: a hair is there only where the density passes its rank, and a little
  // shorter where the growth is thin)
  SHELL_MATS.forEach(function (m) {
    m.onBeforeCompile = function (sh) { sh.fragmentShader = sh.fragmentShader.replace('#include <alphamap_fragment>',
      'vec4 hd = texture2D( alphaMap, vAlphaMapUv );\n\tfloat vD = diffuseColor.a;\n\tdiffuseColor.a = hd.g * ( 0.6 + 0.4 * vD ) * smoothstep( hd.r - 0.04, hd.r + 0.04, vD );'); };
    m.customProgramCacheKey = function () { return 'beard-shell'; };
  });
  /* The beard is painted the way a painter or a groom builds one (docs/hair-building-guide.md, "Beard volume"): the
     form first as a dark solid mass, then breakup layers of strands less and less dense, then clumps lying over it
     with the light on their upper planes. The mass stands off the face (about 1 cm, more under the jaw and at the
     chin, where the hair grows down off the edge and gathers), so the silhouette changes, not just the colour. */
  function under(th, z) { return Math.exp(-Math.pow((z - 0.02) / 0.06, 2)) * (1 - sm(1.0, 1.4, Math.abs(th))) + 0.6 * Math.exp(-Math.pow(th / 0.35, 2) - Math.pow((z - 0.08) / 0.06, 2)); }
  function bulk(s, f, Lb) {      // the point at depth f (0 skin, 1 the beard's outside) over the skin point s: out along the normal, combed along the growth
    var h = Lb * s.L * f * (0.85 + 0.45 * s.u2), c2 = Lb * s.L * 0.5 * Math.pow(f, 1.4);
    return [s.p[0] + s.n[0] * h + s.g[0] * c2, s.p[1] + s.n[1] * h + s.g[1] * c2, s.p[2] + s.n[2] * h + s.g[2] * c2];
  }
  function beardPt(th, z) {      // the skin point with its zone, length and growth (the shells' grid point)
    var s = skinAt(th, z), g = growth(th, z, s.X);
    s.D = beardZone(th, z, s.X); s.L = lenAt(th, z, s.D); s.u2 = under(th, z); s.gr = g;
    var gv = add(scl(s.ea, g[0]), scl(s.ed, g[1])); s.g = norm(sub(gv, scl(s.n, dot(gv, s.n)))); return s;
  }
  // the mass: solid shells, each cut where the zone is thinner than its threshold, so the mass slopes down to the
  // edges instead of ending in a wall; dark, darker deeper in (the shadow in the recesses)
  var BASE_MATS = [];
  for (var kb = 0; kb < NBASE; kb++) BASE_MATS.push(new THREE.MeshStandardMaterial({ color: 0xffffff, map: colTex, vertexColors: true, alphaTest: 0.42 + 0.12 * kb, roughness: 0.85, metalness: 0, envMapIntensity: 0.2 }));
  var NTB = 200, NZB = 130, TH0 = 1.75, ZB0 = -0.075, ZB1 = 0.6;
  function shells(S, list) {
    var W = NTB + 1, G = [];
    for (var j = 0; j <= NZB; j++) for (var i = 0; i <= NTB; i++) {
      G.push(beardPt(lerp(-TH0, TH0, i / NTB), lerp(ZB1, ZB0, j / NZB)));
    }
    // texture coordinates: distance along the surface, across each row from the middle and down each column
    for (j = 0; j <= NZB; j++) {
      var m = j * W + NTB / 2; G[m].u = 0;
      for (i = NTB / 2 + 1; i <= NTB; i++) G[j * W + i].u = G[j * W + i - 1].u + Math.hypot.apply(null, sub(G[j * W + i].p, G[j * W + i - 1].p));
      for (i = NTB / 2 - 1; i >= 0; i--) G[j * W + i].u = G[j * W + i + 1].u - Math.hypot.apply(null, sub(G[j * W + i].p, G[j * W + i + 1].p));
    }
    for (i = 0; i <= NTB; i++) { G[i].v = 0; for (j = 1; j <= NZB; j++) G[j * W + i].v = G[(j - 1) * W + i].v + Math.hypot.apply(null, sub(G[j * W + i].p, G[(j - 1) * W + i].p)); }
    var idx = [];
    for (j = 0; j < NZB; j++) for (i = 0; i < NTB; i++) {
      var a = j * W + i, b = a + 1, c = a + W, d = c + 1;
      if (Math.max(G[a].D, G[b].D, G[c].D, G[d].D) > 0.02) idx.push(a, c, b, b, c, d);
    }
    var Lb = S.shell * P.beardLen, nrm = new Float32Array(G.length * 3), uv = new Float32Array(G.length * 2);
    G.forEach(function (s, q) { nrm[q * 3] = s.n[0]; nrm[q * 3 + 1] = s.n[2]; nrm[q * 3 + 2] = -s.n[1]; uv[q * 2] = s.u / TILE; uv[q * 2 + 1] = s.v / TILE; });
    var nA = new THREE.BufferAttribute(nrm, 3), uA = new THREE.BufferAttribute(uv, 2);
    function layer(f, mat, shade, ro) {
      var pos = new Float32Array(G.length * 3), col = new Float32Array(G.length * 4);
      G.forEach(function (s, q) {
        var b = bulk(s, f, Lb); pos[q * 3] = b[0] * HH; pos[q * 3 + 1] = b[2] * HH; pos[q * 3 + 2] = -b[1] * HH;
        col[q * 4] = col[q * 4 + 1] = col[q * 4 + 2] = shade * (1 - 0.35 * s.u2 * (1 - f)); col[q * 4 + 3] = s.D;      // (darker deep under the jaw)
      });
      var geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setAttribute('normal', nA); geo.setAttribute('uv', uA);
      geo.setAttribute('color', new THREE.BufferAttribute(col, 4)); geo.setIndex(idx); geo.computeBoundingSphere();
      var me = new THREE.Mesh(geo, mat); me.castShadow = false; me.receiveShadow = true; me.renderOrder = ro; list.push(me);
    }
    // 1. the mass (the painter's dark base shape): solid, from a fifth of the way out to two thirds
    for (var kb = 0; kb < NBASE; kb++) layer(0.2 + 0.47 * kb / (NBASE - 1), BASE_MATS[kb], 0.4 + 0.07 * kb, 2);
    // 2. the breakup: strands over the mass, out to the beard's edge, each layer thinner (the tile's threshold rises)
    for (var kk = 0; kk < NSHELL; kk++) { var f = 0.35 + 0.65 * (kk + 1) / NSHELL; layer(f, SHELL_MATS[kk], 0.6 + 0.4 * Math.pow((kk + 1) / NSHELL, 0.8), 3); }
    return list;
  }

  /* ---- layer 3: clumps over the beard's mass (the painter's grouped strands and highlights; the groom's top cards).
     Each roots inside the mass, rises out through it along the growth, lies along its outside and tucks its end
     back in; under the jaw they follow the surface round and in toward the neck. Lighter where the beard faces up
     toward the light (the cheeks' and the chin's upper planes), darker underneath. ---- */
  function clumps(S, list) {
    var Lb = S.shell * P.beardLen, out = [], n = 0;
    for (var zi = 0; zi < 10; zi++) for (var ti = -8; ti <= 8; ti++) {
      var j = hsh(zi * 31 + ti * 7 + 5), th = ti * 0.19 + 0.12 * (j - 0.5) + 0.095 * (zi % 2), z = 0.35 - zi * 0.042 + 0.025 * (hsh(zi * 3 + ti * 11) - 0.5);      // (well jittered: a regular grid of clumps reads as scales)
      var s0 = beardPt(th, z); if (s0.D < 0.7 || Math.abs(th) > 1.55) continue;
      var KN = [], Lc = (0.065 + 0.035 * hsh(ti * 5 + zi)) * (0.7 + 0.3 * P.beardLen), NK = 7, pth = [], ok = true, t = th, zz = z;
      for (var k = 0; k < NK; k++) {
        var sk = k ? beardPt(t, zz) : s0; if (sk.D < 0.25 || sk.gr[1] < 0.35) { ok = false; break; }      // (not over the throat, where the growth turns up: the lock would fold back on itself)
        var u = k / (NK - 1), f = u < 0.3 ? lerp(0.55, 0.98, u / 0.3) : 0.98 - 0.14 * sm(0.55, 1, u);
        pth.push(bulk(sk, f, Lb)); KN.push([t, zz, f]);
        var gl = Math.hypot(sk.gr[0], sk.gr[1]) || 1, stp = Lc / (NK - 1);
        t += sk.gr[0] / gl * stp / sk.ra; zz -= sk.gr[1] / gl * stp / sk.rd;
        if (zz < NECK + 0.02) { ok = false; break; }
      }
      if (!ok || pth.length < NK) continue;
      pth = K.catmull(pth, 22);
      var bent = false;      // (where the surface turns sharply, round the chin's point, a clump would fold: leave it to the strands)
      for (var q0 = 2; q0 < pth.length - 2; q0++) if (dot(norm(sub(pth[q0], pth[q0 - 2])), norm(sub(pth[q0 + 2], pth[q0]))) < Math.cos(40 * Math.PI / 180)) bent = true;
      if (bent) continue;
      var O = [];
      for (var q = 0; q < pth.length; q++) {
        var Tq = norm(sub(pth[Math.min(pth.length - 1, q + 1)], pth[Math.max(0, q - 1)])), nr = s0.n;
        O.push(norm(cross(norm(cross(Tq, nr)), Tq)));
      }
      var up = clamp(s0.n[2] * 1.6 + 0.35, 0, 1), tone = 0.84 + 0.16 * up + 0.05 * (j - 0.5) - 0.1 * s0.u2;
      var w0 = 0.017 + 0.007 * j;
      K.hairClump(pth, O, function (u) { return w0 * (0.85 + 0.15 * sm(0, 0.15, u)) * (1 - 0.75 * sm(0.3, 1, u)); }, 14, 7500 + n, tone, hairShellMat, out, { tipLen: 0.6, stagger: 0.4, rootLen: 0.015, spread: 0.12 });      // (broad where it leaves the mass, narrowing to its point: a clump hangs to a V, never fans out like a flame)
      if (window.__hairLog && window.__hairLog.length) window.__hairLog[window.__hairLog.length - 1].bp = { kn: KN, Lb: Lb };      // (for the check: where it grows, in the beard's own terms)
      n++;
    }
    out.forEach(toCap);
    return list.concat(out);
  }
  window.__beardDepth = function (th, z) { var s = beardPt(th, z), S = STY[P.beard]; return S && S.shell ? S.shell * P.beardLen * s.L * (0.85 + 0.45 * s.u2) : 0; };

  /* ---- layer 4: the moustache's locks, in the beard's own colour ---- */
  var beardCanvas = document.createElement('canvas'); beardCanvas.width = HT_W; beardCanvas.height = HT_H;
  var beardTex = new THREE.CanvasTexture(beardCanvas); beardTex.colorSpace = THREE.SRGBColorSpace; beardTex.wrapS = THREE.RepeatWrapping; beardTex.anisotropy = 8;
  function paintBeardTex() {
    var F = hairField(), R = hairRamp(P.beardTone), ctx = beardCanvas.getContext('2d'), img = ctx.createImageData(HT_W, HT_H), d = img.data, gy = [0.5, 0.48, 0.45];
    function enc(v) { v = clamp(v, 0, 1); return 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055); }
    var thr = 1 - 1.6 * P.beardGrey;
    for (var q = 0; q < HT_W * HT_H; q++) {
      var t = F.T[q], lo = t > 0 ? R.mid : R.dark, hi = t > 0 ? R.light : R.mid, kq = t > 0 ? t : 1 + t, x = q % HT_W, y = (q / HT_W) | 0;
      var gk = P.beardGrey > 0 ? sm(thr, thr + 0.12, strandNoise(x / HT_W, y / HT_H, 330, 5, 77)) : 0;
      for (var c = 0; c < 3; c++) { var val = lo[c] + (hi[c] - lo[c]) * kq; if (F.G[q]) val += (R.light[c] - val) * 0.5; val = lerp(val, gy[c] * (0.85 + 0.3 * kq), gk); d[q * 4 + c] = enc(val); }
      d[q * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0); beardTex.needsUpdate = true;
  }
  var lockMat = hairCapMat.clone(); lockMat.map = beardTex; lockMat.alphaMap = tipTex; lockMat.alphaTest = 0.5; lockMat.vertexColors = true;
  var LOCK_HL = { value: 0 };      // (the locks end in hanging strands, whatever the scalp's hairline mode)
  lockMat.onBeforeCompile = function (sh) { hairCapMat.onBeforeCompile(sh); sh.uniforms.hairline = LOCK_HL; };
  lockMat.customProgramCacheKey = function () { return 'beard-locks'; };
  // a lock's strands end the way the scalp's do: cut out of their last stretch (buildHair's conversion of the extras)
  function toCap(m) {
    var g = m.geometry, al = g.userData.along, c3 = g.attributes.color.array, n = al.length, c4 = new Float32Array(n * 4), L = g.userData.len, tl = Math.min(g.userData.tipLen || 0.16, (g.userData.tipFrac || 0.45) * L);
    for (var q = 0; q < n; q++) { c4[q * 4] = c3[q * 3]; c4[q * 4 + 1] = c3[q * 3 + 1]; c4[q * 4 + 2] = c3[q * 3 + 2]; c4[q * 4 + 3] = Math.min(clamp((L - al[q]) / tl, 0, 1), g.userData.rootLen ? clamp(al[q] / g.userData.rootLen, 0, 1) : 1); }
    g.setAttribute('color', new THREE.BufferAttribute(c4, 4));
    m.material = lockMat; m.customDepthMaterial = hairDepthMat; m.castShadow = false; m.receiveShadow = false;
  }
  // The moustache: two staggered layers of six locks a side. Each roots on the upper lip under the nose, rises a
  // little off the skin (the hair's own spring), is combed out from the middle and down, and lays its end back on
  // the lip just over the red, the outer ones turning down to the corners of the mouth.
  function moustache(list) {
    var Lk = 0.75 + 0.25 * P.beardLen, out = [];
    [-1, 1].forEach(function (s) {
      for (var ly = 0; ly < 2; ly++) for (var i = 0; i < 6; i++) {
        var t = (i + 0.5 * ly) / 5.5, j = hsh(i * 5 + ly * 17 + (s > 0 ? 40 : 0));
        var th0 = s * (0.01 + 0.2 * t), zr = 0.304 - 0.008 * t - 0.003 * ly;
        var thT = s * (0.05 + 0.27 * Math.pow(t, 0.9)) + s * 0.01 * (j - 0.5), zT = lerp(0.262, 0.236, Math.pow(t, 1.6)) - 0.004 * j;
        var Kn = [[th0, zr, 0.0012], [lerp(th0, thT, 0.35), lerp(zr, zT, 0.38), (0.008 + 0.002 * ly) * Lk], [lerp(th0, thT, 0.72), lerp(zr, zT, 0.76), 0.0065 * Lk], [thT, zT, 0.0022]];
        // (smoothed in (th, z, lift) and only then laid on the skin: a curve through points on the skin cuts the
        // chord under the curve of the face)
        var dM = 0.55 * __beardDepth(th0, zr - 0.012), nM = skinAt(th0, zr - 0.012, 0.014).n, pth = K.catmull(Kn, 30).map(function (q, qi, all) { var sk = skinAt(q[0], q[1], 0.014), uq = qi / (all.length - 1); return add(add(sk.p, scl(sk.n, q[2])), scl(nM, dM * (1 - sm(0.0, 1.1, uq)))); }), O = [];      // (lifted onto the beard along one direction, coming down to the lip at its end: following the depth and the normal point by point kinked it)      // (a wide normal: the lip's rim would kink the lock)
        for (var q = 0; q < pth.length; q++) {
          var Tq = norm(sub(pth[Math.min(pth.length - 1, q + 1)], pth[Math.max(0, q - 1)])), nr = norm(sub(pth[q], [0, 0.04, 0.3]));
          O.push(norm(cross(norm(cross(Tq, nr)), Tq)));
        }
        var w0 = 0.0085 * (1 - 0.25 * t), tone = 0.9 + 0.12 * j - 0.06 * ly;
        K.hairClump(pth, O, function (u) { return w0 * (0.6 + 0.4 * sm(0, 0.3, u)) * (1 - 0.4 * sm(0.7, 1, u)); }, 7, 7100 + i * 4 + ly * 2 + (s > 0 ? 60 : 0), tone, hairShellMat, out, { tipLen: 0.5, stagger: 0.25, rootLen: 0.008, spread: 0.45 });
      }
    });
    out.forEach(toCap);
    return list.concat(out);
  }

  /* ---- keeping it built: rebuilt when the zones, the length or the head change; recoloured on its own ---- */
  var BEARD = { meshes: [], key: null, ckey: null, cache: [] };
  window.__updateBeard = function () {
    var S = STY[P.beard];
    stubMesh.geometry = head.geometry;
    stubMesh.visible = !!S;
    if (!S) { BEARD.meshes.forEach(function (m) { m.visible = false; }); return; }
    var gk = [P.beard, P.beardLen, P.beardDensity, P.cheekLine, P.neckLine, state.geoVersion].join('|'), ck = gk + '|' + P.beardTone + '|' + P.beardGrey;
    if (BEARD.key !== gk || window.__hairLog) {
      BEARD.meshes.forEach(function (m) { scene.remove(m); });
      var hit = window.__hairLog ? null : BEARD.cache.filter(function (e) { return e.k === gk; })[0];
      if (!hit) {
        var list = S.shell ? shells(S, []) : [];
        if (S.clumps) list = clumps(S, list);
        if (S.mous) list = moustache(list);
        hit = { k: gk, meshes: list }; BEARD.cache.push(hit);
        while (BEARD.cache.length > 3) { var old = BEARD.cache.shift(); old.meshes.forEach(function (m) { if (BEARD.meshes.indexOf(m) < 0 && hit.meshes.indexOf(m) < 0) m.geometry.dispose(); }); }
      }
      BEARD.meshes = hit.meshes; BEARD.meshes.forEach(function (m) { scene.add(m); }); BEARD.key = gk;
    }
    if (BEARD.ckey !== ck) { paintStubble(S); paintShellColours(); paintBeardTex(); BEARD.ckey = ck; }
    BEARD.meshes.forEach(function (m) { m.visible = true; });
  };

  /* ---- the check before a render, for the facial hair's locks (beardlint.js): call with window.__hairLog filled by
     a build. Each lock: rooted where the beard grows (bareroot), never under the skin (buried), its end back on the
     skin (flap), no sharp bend (kink). ---- */
  function above(p) {      // how far the point stands off the skin: to the nearest point of the skin round it, signed by its normal
    // (the section's angle th is not the angle round the axis: over the face it runs well ahead of it, so search wide
    // in th, then finely round the nearest)
    var th0 = Math.atan2(p[0], -(p[1] - 0.04)), z0 = p[2], best = 1e9, bt = th0, bz = z0;
    function probe(th, z) { z = clamp(z, NECK + 0.01, 1); headPoint(z, th); var dd = Math.hypot(p[0] - OUT[0], p[1] - OUT[1], p[2] - OUT[2]); if (dd < best) { best = dd; bt = th; bz = z; } }
    for (var a = -24; a <= 24; a++) for (var b = -3; b <= 3; b++) probe(th0 * 1.25 + a * 0.012, z0 + b * 0.01);
    var t1 = bt, z1 = bz;
    for (a = -6; a <= 6; a++) for (b = -6; b <= 6; b++) probe(t1 + a * 0.002, z1 + b * 0.0017);
    var s2 = skinAt(bt, bz);
    return (dot(sub(p, s2.p), s2.n) < 0 ? -1 : 1) * best;
  }
  window.__beardCheck = function () {
    var log = (window.__hairLog || []).filter(function (l) { return l.seed >= 7000 && l.seed < 8000; }), faults = [];
    log.forEach(function (l) {
      var p = l.pth, n = p.length, r0 = p[0], th = Math.atan2(r0[0], -(r0[1] - 0.04)); headPoint(r0[2], th);
      if (l.seed >= 7500 && l.bp) {      // (a clump of the beard: checked in the beard's own terms; the skin search above() is lost a centimetre out under the jaw)
        var kn = l.bp.kn, b0 = beardPt(kn[0][0], kn[0][1]), worst = 0, fmin = 9, fmax = 0;
        if (b0.D < 0.6) faults.push({ seed: l.seed, fault: 'bareroot', note: 'rooted where the beard is thin (density ' + b0.D.toFixed(2) + ')' });
        kn.forEach(function (k3) {      // each knot's point in the beard, against the smoothed lock: the curve must pass through it
          var bk = bulk(beardPt(k3[0], k3[1]), k3[2], l.bp.Lb), dep = Math.max(__beardDepth(k3[0], k3[1]), 0.004), dm = 1e9;
          for (var q2 = 0; q2 < n; q2++) dm = Math.min(dm, Math.hypot(p[q2][0] - bk[0], p[q2][1] - bk[1], p[q2][2] - bk[2]));
          worst = Math.max(worst, dm / dep); fmin = Math.min(fmin, k3[2]); fmax = Math.max(fmax, k3[2]);
        });
        if (fmin < 0.3) faults.push({ seed: l.seed, fault: 'buried', note: 'sinks to ' + fmin.toFixed(2) + ' of the beard depth' });
        if (fmax > 1.05 || worst > 0.35) faults.push({ seed: l.seed, fault: 'flap', note: 'stands past the beard (depth ' + fmax.toFixed(2) + ', off its knots by ' + worst.toFixed(2) + ' of the depth)' });
        for (var q = 2; q < n - 2; q++) { var a1 = norm(sub(p[q], p[q - 2])), b1 = norm(sub(p[q + 2], p[q])); if (dot(a1, b1) < Math.cos(50 * Math.PI / 180)) { faults.push({ seed: l.seed, fault: 'kink', note: 'bends sharply at point ' + q }); break; } }
        return;
      }
      if (beardZone(th, r0[2], OUT[4]) < 0.3) faults.push({ seed: l.seed, fault: 'bareroot', note: 'rooted where the beard does not grow (th ' + th.toFixed(2) + ', z ' + r0[2].toFixed(3) + ')' });
      var minH = 1; for (var q = 0; q < n; q++) minH = Math.min(minH, above(p[q]));
      if (minH < -0.0015) faults.push({ seed: l.seed, fault: 'buried', note: 'dips ' + (-minH * 8.6).toFixed(3) + ' model units under the skin' });
      var tipH = above(p[n - 1]); if (tipH > 0.006) faults.push({ seed: l.seed, fault: 'flap', note: 'its end stands ' + (tipH * 8.6).toFixed(3) + ' model units off the skin' });
      for (q = 2; q < n - 2; q++) { var a = norm(sub(p[q], p[q - 2])), b = norm(sub(p[q + 2], p[q])); if (dot(a, b) < Math.cos(50 * Math.PI / 180)) { faults.push({ seed: l.seed, fault: 'kink', note: 'bends sharply at point ' + q }); break; } }
    });
    return { locks: log.length, faults: faults };
  };
  window.__beard = { zone: beardZone, skinAt: skinAt, rebuild: function () { BEARD.key = null; BEARD.ckey = null; BEARD.cache = []; } };
})();
var hairExtras = [];

/* the hair's soft shade on the skin. A lock lying over the skin or close above it blocks part of the sky's light, so
   the skin is a little darker along the hairline, under a fringe and beside hanging locks. This is ambient
   occlusion, not the key light's shadow (which falls only where the light points, and which the fringe locks skip
   because their hard shadow read as a pale ghost lock). For each point of the head: the hair points just over it
   (above the skin along its normal, within HAIR_AO_R) count towards its shade, nearer ones more. The shade is warm
   (light scattered under the skin fills it with red), and slight: at most about a quarter darker. */
var HAIR_AO_R = 1.5, HAIR_AO_MAX = 0.15;
function hairShade() {
  var g = head.geometry, col = g.attributes.color; if (!col) return;
  if (!g.userData.baseCol) g.userData.baseCol = col.array.slice();
  var c = col.array; c.set(g.userData.baseCol);
  if (P.hair) {
    var CS = HAIR_AO_R, cells = new Map(), hp = [];
    var meshes = [hairMesh].concat(hairExtras), total = 0;
    meshes.forEach(function (m) { var p = m.geometry && m.geometry.attributes.position; if (p) total += p.count; });
    var step = Math.max(1, Math.round(total / 24000));      // about 24 000 hair points in all
    meshes.forEach(function (m) {
      var p = m.geometry && m.geometry.attributes.position; if (!p || !p.count) return;
      m.updateMatrixWorld(); var e = m.matrixWorld.elements;
      for (var i = 0; i < p.count; i += step) {
        var x = p.getX(i), y = p.getY(i), z = p.getZ(i);
        hp.push(e[0] * x + e[4] * y + e[8] * z + e[12], e[1] * x + e[5] * y + e[9] * z + e[13], e[2] * x + e[6] * y + e[10] * z + e[14]);
      }
    });
    function key(ix, iy, iz) { return (ix + 512) + 1024 * ((iy + 512) + 1024 * (iz + 512)); }
    for (var q = 0; q < hp.length; q += 3) {
      var k = key(Math.floor(hp[q] / CS), Math.floor(hp[q + 1] / CS), Math.floor(hp[q + 2] / CS)), L = cells.get(k);
      if (!L) cells.set(k, L = []); L.push(q);
    }
    var pos = g.attributes.position.array, nr = g.attributes.normal.array, n = pos.length / 3, R2 = HAIR_AO_R * HAIR_AO_R;
    for (var v = 0; v < n; v++) {
      var vx = pos[v * 3], vy = pos[v * 3 + 1], vz = pos[v * 3 + 2], nx = nr[v * 3], ny = nr[v * 3 + 1], nz = nr[v * 3 + 2];
      var ix = Math.floor(vx / CS), iy = Math.floor(vy / CS), iz = Math.floor(vz / CS), S = 0, dmin = R2;
      for (var a = -1; a <= 1; a++) for (var b = -1; b <= 1; b++) for (var d = -1; d <= 1; d++) {
        var Lc = cells.get(key(ix + a, iy + b, iz + d)); if (!Lc) continue;
        for (var t = 0; t < Lc.length; t++) {
          var o = Lc[t], dx = hp[o] - vx, dy = hp[o + 1] - vy, dz = hp[o + 2] - vz, r2 = dx * dx + dy * dy + dz * dz;
          if (r2 > R2) continue;
          var up = dx * nx + dy * ny + dz * nz; if (up < -0.03) continue;           // hair under or inside the skin: no shade
          S += (1 - r2 / R2) * (1 - r2 / R2); if (r2 < dmin) dmin = r2;
        }
      }
      if (S <= 0) continue;
      var fall = 1 - sm(0, 1, Math.sqrt(dmin) / HAIR_AO_R), occ = HAIR_AO_MAX * fall * fall * Math.min(1, S * step / 12);
      c[v * 3] *= 1 - 0.78 * occ; c[v * 3 + 1] *= 1 - occ; c[v * 3 + 2] *= 1 - 0.96 * occ;
    }
  }
  col.needsUpdate = true;
}
/* One column of the head of hair, from the crown (row 0) down to its end, at angle th round the head: every point the
   scalp's own point at that height and angle, lifted by the style's depth; below the widest part of the head it hangs.
   Returns its points (head heights, x, y, z), shade (V), alpha (A) and strand coordinates (U). A style with a drape
   (ST.drape) then lets the hanging part settle on the body (see RANGER_DRAPE). */
function capColumn(ST, th, ear, i, NT) {
  var NV = HAIR_NV, hairEdge = ST.edge, hairDepth = ST.depth, cx = 0.04;
  var Q = new Float64Array(NV * 3), V = new Float64Array(NV), A = new Float64Array(NV), U = new Float64Array(NV * 2);
  var edge = hairEdge(th), rmax = 0, zmax = 1, angHang = th;
  var drift = ST.drift(th);      // how far hanging hair may come back in per head height it falls
  // (the cut-out reaches further up long hair's ends than a fringe's: 0.1 of a head on the brow, 0.3 down the back)
  var tipLen = Math.max(0.001, P.hairEnds) * ((typeof ST.tipLen === 'function' ? ST.tipLen(th) : ST.tipLen) || lerp(0.19, 0.55, sm(0.3, -0.5, edge)));
  for (var j = 0; j < NV; j++) {
      // rows from the crown (j 0) down to the edge, closer together toward the edge
      var t = j / (NV - 1), z = 1.0 - (1.0 - edge) * (1 - Math.pow(1 - t, 1.4)), zs = Math.max(z, NECK + 0.03);
      headPoint(zs, th);
      var x = OUT[0], y = OUT[1], zz = OUT[2], r = Math.hypot(x, y - cx);
      // (over the face the scalp point is the plain head's, without the brow's relief, so the fringe lies on the
      // forehead, not on the brow ridge)
      r = Math.max(r, ear.at(zz, th) + 0.012);
      var d = hairDepth(z, th, edge), rr = r + d;
      // below the widest part of the head the hair hangs: never further in than it was above
      if (z < 0.72) rr = Math.max(rr, rmax - drift * (zmax - z));
      if (rr >= rmax - drift * (zmax - z)) { rmax = rr; zmax = z; }
      if (ST.wave) rr += ST.wave(z, th, rr);           // (a style's waves, after the hang so they don't build up)
      // over the crown the radius barely lifts it: add the depth straight up as well
      var up = 0.7 * d * sm(0.8, 0.98, z), ang = Math.atan2(x, -(y - cx));
      if (r < 1e-6) { ang = th; }
      // (below the jaw the hair hangs straight: it keeps the angle it had there, instead of following the neck's
      // own section round, which bent the strands from side to side)
      if (z > 0.3) angHang = ang; else ang = angHang;
      var px = Math.sin(ang) * rr, py = cx - Math.cos(ang) * rr, pz = (z < NECK + 0.03 ? z : zz) + up;
      // the ends of the fall taper in and curl a little under
      var endT = sm(edge + 0.12, edge, z) * sm(1.9, 2.2, Math.abs(th));
      px *= 1 - 0.12 * endT; py = cx + (py - cx) * (1 - 0.12 * endT);
      Q[j * 3] = px; Q[j * 3 + 1] = py; Q[j * 3 + 2] = pz;
      // strands: broad locks of light and shade running down from the parting, darker underneath and at the ends
      // (the strands themselves are the texture, laid round the head and down the hair; here only the shade under
      // the hair's edge, and the ends a little lighter, as the finer hair there catches the light)
      var v = (0.93 + 0.07 * sm(edge, edge + 0.1, z)) * (1 + 0.1 * sm(-0.9, -1.4, z));
      if (ST.capShade) v *= ST.capShade(z, th, edge);      // (a style may shade its cap: the bun's front lies dark under its combed locks)
      V[j] = v;
      U[j * 2] = i / NT; U[j * 2 + 1] = 1 - clamp((1.0 - z) / 3.0, 0, 1);
      if (ST.flowUV) { var fuv = ST.flowUV(px, py, pz, i, NT); U[j * 2] = fuv[0]; U[j * 2 + 1] = fuv[1]; }      // (a style may run its strands another way: the bun's to its knot)
      A[j] = clamp((z - edge) / tipLen, 0, 1);
  }
  var out = { P: Q, V: V, A: A, U: U, edge: edge, tipLen: tipLen };
  if (ST.drape) ST.drape(th, out, ST, ear);
  return out;
}
function buildHair() {
  var NT = HAIR_NT, NV = HAIR_NV, ear = earClearance(), ST = HAIR_STYLES[P.hairStyle] || HAIR_STYLES.ranger;
  var hairEdge = ST.edge, hairDepth = ST.depth;
  hairExtras.forEach(function (m) { scene.remove(m); }); hairExtras = [];      // (kept: they may be a cached preset's, disposed when it leaves the cache)
  if (ST.extras) hairExtras = ST.extras(hairMat) || [];
  /* The tied pieces (tails, side locks, plaits) end the way the head of hair does: in strands cut out of their last
     stretch, the same cut-out on the same material, not in a rounded tube end. */
  hairExtras.forEach(function (m) {
    var g = m.geometry, al = g.userData.along;
    if (!al || m.material !== hairShellMat) return;
    var c3 = g.attributes.color.array, n = al.length, c4 = new Float32Array(n * 4), L = g.userData.len, tl = Math.min(g.userData.tipLen || 0.16, (g.userData.tipFrac || 0.45) * L);
    for (var q = 0; q < n; q++) { c4[q * 4] = c3[q * 3]; c4[q * 4 + 1] = c3[q * 3 + 1]; c4[q * 4 + 2] = c3[q * 3 + 2]; c4[q * 4 + 3] = Math.min(clamp((L - al[q]) / tl, 0, 1), g.userData.rootLen ? clamp(al[q] / g.userData.rootLen, 0, 1) : 1, lerp(1, g.userData.thin || 1, sm(0.12, 0.4, al[q] / L))); }
    g.setAttribute('color', new THREE.BufferAttribute(c4, 4));
    m.material = hairCapMat; m.customDepthMaterial = hairDepthMat;
  });
  hairExtras.forEach(function (m) { m.castShadow = !m.geometry.userData.noShadow; m.receiveShadow = false; scene.add(m); });
  // (a style can keep its cap from casting: the rogue's close sides threw a hard, stepped shadow over the temple)
  hairMesh.castShadow = !ST.noCapShadow;
  // (one more column than there are angles: the last repeats the first, so the strand texture wraps without a seam)
  var NTC = NT + 1, pos = new Float32Array(NTC * NV * 3), col = new Float32Array(NTC * NV * 4), uv = new Float32Array(NTC * NV * 2), i;
  for (i = 0; i < NTC; i++) {
    var th = -Math.PI + 2 * Math.PI * (i % NT) / NT, C = capColumn(ST, th, ear, i, NT);
    for (var j = 0; j < NV; j++) {
      var k = i * NV + j;
      pos[k * 3] = C.P[j * 3] * HH; pos[k * 3 + 1] = C.P[j * 3 + 2] * HH; pos[k * 3 + 2] = -C.P[j * 3 + 1] * HH;
      col[k * 4] = col[k * 4 + 1] = col[k * 4 + 2] = C.V[j]; col[k * 4 + 3] = C.A[j];
      uv[k * 2] = C.U[j * 2]; uv[k * 2 + 1] = C.U[j * 2 + 1];
    }
  }
  var idx = [];
  for (i = 0; i < NT; i++) for (var j2 = 0; j2 < NV - 1; j2++) {
    var a = i * NV + j2, b = (i + 1) * NV + j2;
    idx.push(a, b, a + 1, b, b + 1, a + 1);
  }
  var geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 4));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(idx); geo.computeVertexNormals();
  var nrm = geo.attributes.normal;       // the repeated column shares its normals with the first, so no crease shows
  for (j2 = 0; j2 < NV; j2++) {
    var p0 = j2, p1 = NT * NV + j2, nx = nrm.getX(p0) + nrm.getX(p1), ny = nrm.getY(p0) + nrm.getY(p1), nz = nrm.getZ(p0) + nrm.getZ(p1), nl = Math.hypot(nx, ny, nz) || 1;
    nrm.setXYZ(p0, nx / nl, ny / nl, nz / nl); nrm.setXYZ(p1, nx / nl, ny / nl, nz / nl);
  }
  hairMesh.geometry = geo;
  HAIRLINE.value = ST.softHairline ? 1 : 0;
  hairCapMat.needsUpdate = true; hairDepthMat.needsUpdate = true;       // (the first program may have been made before the colours had their alpha)
}


var VIEWS = {
  front: { az: 0, el: 4, dist: 34, ty: 0.5 },
  three: { az: 35, el: 6, dist: 34, ty: 0.5 },
  profile: { az: 88, el: 3, dist: 34, ty: 0.5 },
  eyes: { az: 10, el: 3, dist: 16, ty: 0.53 },
  lips: { az: 16, el: -2, dist: 15, ty: 0.27 }
};
var anim = null;
function setView(name, instant) {
  var v = VIEWS[name], az = v.az * Math.PI / 180, el = v.el * Math.PI / 180, ty = v.ty * HH;
  var to = new THREE.Vector3(v.dist * Math.sin(az) * Math.cos(el), ty + v.dist * Math.sin(el), v.dist * Math.cos(az) * Math.cos(el));
  var tgt = new THREE.Vector3(0, ty, 0);
  document.querySelectorAll('[data-view]').forEach(function (b) { b.classList.toggle('on', b.dataset.view === name); });
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (instant || reduce) { camera.position.copy(to); controls.target.copy(tgt); controls.update(); requestRender(); return; }
  anim = { t0: performance.now(), from: camera.position.clone(), to: to, tf: controls.target.clone(), tt: tgt };
  requestRender();
}
function resize() {
  var w = viewEl.clientWidth, h = viewEl.clientHeight;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); requestRender();
}
var needRender = true;
function requestRender() { needRender = true; }
controls.addEventListener('change', requestRender);
function loop(now) {
  if (anim) {
    var t = Math.min(1, (now - anim.t0) / 600), e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    camera.position.lerpVectors(anim.from, anim.to, e); controls.target.lerpVectors(anim.tf, anim.tt, e);
    if (t >= 1) anim = null; needRender = true;
  }
  if (controls.update()) needRender = true;
  if (needRender) { renderer.render(scene, camera); needRender = false; }
  requestAnimationFrame(loop);
}

/* ======================================================================================================
   Rebuilding: only what a change touches (the mesh, the eye paintings, the face painting, the materials)
   ====================================================================================================== */
var cache = {}, state = { meshKey: null, eyes: null, geoVersion: 0, eyeKey: null };
/* Built presets, kept: switching faces rebuilt the head mesh, the hair (hundreds of strands) and the face paint every
   time, which is where the seconds went. Each built piece is kept by the key that decides it (the shape sliders for
   the mesh, the style and mesh for the hair, every setting for the paint), a few of each, least recently used
   dropped first, so going back to a face already seen is a swap instead of a rebuild. */
var BUILT = { mesh: [], hair: [], shade: [], face: [] }, BUILT_MAX = { mesh: 6, hair: 8, shade: 8, face: 5 }, GEO_ID = 0;
function builtGet(kind, key) {
  var L = BUILT[kind];
  for (var i = 0; i < L.length; i++) if (L[i].key === key) { var e = L.splice(i, 1)[0]; L.push(e); return e.val; }
  return null;
}
function builtPut(kind, key, val, drop) {
  var L = BUILT[kind]; L.push({ key: key, val: val, drop: drop });
  while (L.length > BUILT_MAX[kind]) { var e = L.shift(); if (e.drop) e.drop(e.val); }
}
function rampFor() {
  if (P.ramp !== 'custom') return IRIS_RAMPS[P.ramp];
  var b = hexRgb(P.custom); return [0.3, 0.55, 0.8, 1.1, 1.45].map(function (f) { return b.map(function (v) { return clamp(v * f, 0, 255); }); });
}
function update() {
  var t0 = performance.now(), mk = keyFor(MESH_KEYS);
  if (mk !== state.meshKey) {
    var M = builtGet('mesh', mk);
    if (!M) {
      LID_CACHE = {};
      var built = buildHeadGeometry();
      M = { geo: built.geo, eyes: built.eyes, eyeGeos: built.eyes.map(buildEyeGeometry), gv: ++GEO_ID };
      eyeMeshes.forEach(function (m, k) { m.geometry = M.eyeGeos[k]; });
      buildEars(); M.ears = EARS; M.earGeos = earMeshes.map(function (m) { return m.geometry; }); M.lid = LID_CACHE;
      builtPut('mesh', mk, M, function (v) { [v.geo].concat(v.eyeGeos, v.earGeos).forEach(function (g) { if (g !== head.geometry && eyeMeshes.concat(earMeshes).every(function (m) { return m.geometry !== g; })) g.dispose(); }); });
    }
    head.geometry = M.geo; state.eyes = M.eyes; state.meshKey = mk; state.geoVersion = M.gv; LID_CACHE = M.lid;
    bakeSkinLayers(M.geo, M.gv);
    eyeMeshes.forEach(function (m, k) { m.geometry = M.eyeGeos[k]; });
    EARS = M.ears; earMeshes.forEach(function (m, k) { m.geometry = M.earGeos[k]; }); colourEars();
  }
  var hk = P.hairStyle + '|' + P.hairEnds + '|' + state.geoVersion;
  if (state.hairKey !== hk) {
    var Hc = window.__hairLog ? null : builtGet('hair', hk);      // (the pre-render check logs the locks as they are built)
    if (Hc) {
      hairExtras.forEach(function (m) { scene.remove(m); });
      hairMesh.geometry = Hc.geo; hairExtras = Hc.extras; hairExtras.forEach(function (m) { scene.add(m); });
      hairMesh.castShadow = Hc.cast; HAIRLINE.value = Hc.hl;
    } else {
      buildHair();
      builtPut('hair', hk, { geo: hairMesh.geometry, extras: hairExtras, cast: hairMesh.castShadow, hl: HAIRLINE.value }, function (v) {
        if (hairMesh.geometry !== v.geo) v.geo.dispose();
        v.extras.forEach(function (m) { if (hairExtras.indexOf(m) < 0) m.geometry.dispose(); });
      });
    }
    state.hairKey = hk;
  }
  var hsk = hk + '|' + P.hair;
  if (state.hairShadeKey !== hsk) {
    var hc = head.geometry.attributes.color, psk = 'shade|' + mk + '|' + P.hairStyle + '|' + P.hairEnds + '|' + P.hair, Sc = builtGet('shade', hsk) || PC.get(psk);      // (or kept from the last visit)
    if (Sc && hc && Sc.length === hc.array.length) { hc.array.set(Sc); hc.needsUpdate = true; }
    else { hairShade(); if (hc) { builtPut('shade', hsk, hc.array.slice()); PC.put(psk, hc.array); } }
    state.hairShadeKey = hsk;
  }
  var ek = keyFor(['ramp', 'custom', 'pupil', 'fibre', 'crypts', 'collarette', 'limbal', 'warm', 'seed']);
  if (!cache.iris || cache.iris.k !== ek) { cache.iris = makeIris({ ramp: rampFor(), pupil: P.pupil, fibre: P.fibre, crypts: P.crypts, collarette: P.collarette, limbal: P.limbal, warm: P.warm, seed: P.seed }); cache.iris.k = ek; state.eyeKey = null; }
  var sk = keyFor(['vessels', 'tint', 'seed', 'milk'], state.geoVersion);
  if (!cache.sclera || cache.sclera.k !== sk) { cache.sclera = makeSclera({ vessels: P.vessels, tint: P.tint, seed: P.seed, milk: P.milk }); cache.sclera.k = sk; state.eyeKey = null; }
  var pk = keyFor(['irisSize', 'gazeX', 'lift', 'glint', 'flush', 'redness'], cache.iris.k + cache.sclera.k);
  if (state.eyeKey !== pk) {
    state.eyes.forEach(function (E, k) { paintEye(E.s, eyeCanvases[k], E); eyeTexs[k].needsUpdate = true; });
    state.eyeKey = pk;
  }
  var fk = JSON.stringify(P) + state.geoVersion;
  if (state.faceKey !== fk) {
    var pfk = 'face|' + JSON.stringify(P), Fc = builtGet('face', fk) || PC.get(pfk);      // (or kept from the last visit)
    if (Fc && !Fc.lip) Fc = null;      // (a face kept from before the layered lips: paint it again)
    if (Fc) { fctx.putImageData(Fc.face, 0, 0); roughCanvas.getContext('2d').putImageData(Fc.rough, 0, 0); skinMaskCtx.putImageData(Fc.mask, 0, 0); lipMapCanvas().x.putImageData(Fc.lip, 0, 0); }
    else {
      paintFace(state.eyes, state.geoVersion);
      var Fn = { face: fctx.getImageData(0, 0, TW, TH), rough: roughCanvas.getContext('2d').getImageData(0, 0, roughCanvas.width, roughCanvas.height), mask: skinMaskCtx.getImageData(0, 0, TW, TH), lip: lipMapCanvas().x.getImageData(0, 0, TW, TH) };
      builtPut('face', fk, Fn); PC.put(pfk, Fn);
    }
    faceTex.needsUpdate = true; roughTex.needsUpdate = true; skinMaskTex.needsUpdate = true; state.faceKey = fk;
    if (!skinU.lipMap.value) { skinU.lipMap.value = new THREE.CanvasTexture(lipMapCanvas().c); skinU.lipMap.value.anisotropy = 4; }
    skinU.lipMap.value.needsUpdate = true;
  }
  var lbk = keyFor(['mouthWidth', 'smile', 'lipUpper', 'lipLower'], state.geoVersion);
  if (bumpTex && BUMPLIP && state.lipBumpKey !== lbk) { bakeLips(); bumpTex.needsUpdate = true; state.lipBumpKey = lbk; }
  // materials
  var fairM = skinFair(hex(P.skinTone)), pk = Math.min(1, P.texture);
  if (bumpTex) skinMat.bumpScale = 0.9 * P.texture * (1 - 0.3 * fairM);
  poreTint.value.set(1 - pk * lerp(0.1, 0.07, fairM), 1 - pk * lerp(0.15, 0.17, fairM), 1 - pk * lerp(0.17, 0.17, fairM));
  // fair skin is light, not luminous: its albedo stays well short of white, and the sheen standing in for the glow
  // under the skin is kept lower there so the face does not radiate
  skinGain.value = 1 - 0.16 * fairM;
  // (and less of the bright room's light on fair skin: it lifted the parts of the face turned to the camera into the
  // tone curve's pale shoulder, a washed-out white oval with the pink only round its edge)
  skinMat.envMapIntensity = earMat.envMapIntensity = 0.5 * (1 - 0.55 * fairM); earMat.color.setScalar(skinGain.value);
  skinMat.sheen = 0.35 * P.sss * (1 - 0.5 * fairM); skinMat.sheenColor.setRGB(1.0, 0.42, 0.32);
  // the layered skin (skin_layers.py's surface): its reflection, oil film and down in place of the sheen that stood in
  // for the scatter, which the wrapped light now carries (red reaching furthest, by Blender's radius)
  var SL = SKIN_LAYERS, lay = clamp(P.skinLayers, 0, 1);
  skinU.skinLayers.value = lay; skinU.skinVeins.value = P.veins; skinU.skinSpots.value = P.sunspots; skinU.skinMoles.value = P.moles; skinU.skinPores.value = Math.min(1, P.texture);
  skinU.skinWrapRGB.value.set(1, 0.36, 0.18).multiplyScalar(SL.SSS_SCALE / SKIN_WRAP_RADIUS * P.sss * lay);
  var bk = SKIN_BOUNCE_W.share * key.intensity * lay; skinU.skinBounceCol.value.set(SKIN_BOUNCE_W.col[0] * bk, SKIN_BOUNCE_W.col[1] * bk, SKIN_BOUNCE_W.col[2] * bk);
  skinMat.specularIntensity = lerp(0.55, 2 * SL.SPECULAR, lay);
  skinMat.clearcoat = Math.max(SL.COAT[0] * lay, 1e-3); skinMat.clearcoatRoughness = SL.COAT[1];      // (never 0: the lips' top layer is the clearcoat)
  var LL = LIP_LAYERS, ll = clamp(P.lipLayers == null ? 1 : P.lipLayers, 0, 1), gl_ = P.lipGloss, ls_ = P.lipstickAmt;
  skinU.lipWrap.value.set(lerp(1, LL.WRAP[0], ll), lerp(1, LL.WRAP[1], ll), lerp(1, LL.WRAP[2], ll));
  skinU.lipCoat.value.set(LL.COAT[0] * ll, LL.COAT[1] * ll, lerp(LL.COAT_ROUGH[0], 0.3, 0.6 * gl_ + 0.3 * ls_), lerp(LL.COAT_ROUGH[1], 0.1, gl_));
  skinU.lipCoatBump.value = LL.COAT_BUMP * ll; skinU.lipBaseSpec.value = lerp(1, LL.BASE_SPEC, ll);
  eyeGlow.value = clamp(P.milk == null ? 1 : P.milk, 0, 2);
  skinMat.sheen = lerp(skinMat.sheen, SL.SHEEN[0], lay); skinMat.sheenRoughness = lerp(0.55, SL.SHEEN[1], lay);
  skinMat.sheenColor.setRGB(lerp(1.0, 1, lay), lerp(0.42, 1, lay), lerp(0.32, 1, lay));
  hairMesh.visible = !!P.hair; hairExtras.forEach(function (m) { m.visible = !!P.hair; }); hairMat.color.set(P.hairTone); paintHair(); colourEars();
  if (window.__updateBeard) __updateBeard();      // (the facial hair, male.js)
  hudEl.textContent = Math.round(performance.now() - t0) + ' ms';
  writeExport();
  requestRender();
}
var pending = 0;
function schedule(meshChange) {
  busyEl.hidden = false; busyEl.textContent = meshChange ? 'sculpting…' : 'painting…';
  clearTimeout(pending);
  pending = setTimeout(function () { requestAnimationFrame(function () { setTimeout(function () { try { update(); } finally { busyEl.hidden = true; } }, 0); }); }, meshChange ? 160 : 70);
}

/* ======================================================================================================
   Controls
   ====================================================================================================== */
var TABS = [
  ['shape', 'Shape', [
    ['Jaw and chin', null, [['jawWidth', 'Jaw width', -0.15, 0.15, 0.005], ['jawDef', 'Jawline edge', 0, 2.5, 0.05], ['jawSharp', 'Jaw edge crispness', 0.4, 2, 0.02], ['jawAngle', 'Jaw corner', 0, 1.5, 0.02], ['jawUnder', 'Soft under jaw', 0, 0.15, 0.005], ['chinProj', 'Chin forward', 0, 2.2, 0.02], ['chinWidth', 'Chin width', 0.6, 1.6, 0.01], ['chinHeight', 'Chin height', 0.6, 1.5, 0.01], ['chinTaper', 'Jaw to chin (square to V)', -1, 1, 0.02]]],
    ['Cheeks', null, [['cheekWidth', 'Face width', -0.1, 0.1, 0.005], ['cheekbones', 'Cheekbones', 0, 2.5, 0.05], ['cbHeight', 'Cheekbone height', -0.04, 0.04, 0.002], ['apples', 'Cheek apples', 0, 2, 0.05], ['cheekFull', 'Cheek fullness', 0, 2, 0.05]]],
    ['Nose', null, [['noseProj', 'Bridge height', 0.4, 1.8, 0.02], ['noseWidth', 'Nose width', 0.7, 1.5, 0.01], ['noseLen', 'Tip height', -0.03, 0.03, 0.001], ['tipBall', 'Tip roundness', 0, 3, 0.05], ['nostrils', 'Nostril wings', 0, 2, 0.05]]],
    ['Brow and eyes', null, [['browRidge', 'Brow ridge', 0, 2.5, 0.05], ['sockets', 'Socket depth', 0, 2, 0.05], ['eyeSpacing', 'Eye spacing', 0.125, 0.155, 0.001]]],
    ['Mouth', null, [['mouthWidth', 'Mouth width', 0.8, 1.25, 0.01], ['lipUpper', 'Upper lip', 0.3, 2, 0.02], ['lipLower', 'Lower lip', 0.3, 2, 0.02], ['smile', 'Mouth corners', -1.5, 3, 0.05]]]
  ]],
  ['eyes', 'Eyes', [
    ['Iris', 'iris', [['irisSize', 'Iris size', 0.24, 0.38, 0.005], ['pupil', 'Pupil', 0.15, 0.62, 0.01], ['fibre', 'Fibres', 0, 0.6, 0.01], ['crypts', 'Crypts', 0, 80, 1], ['collarette', 'Collarette', 0, 0.3, 0.01], ['limbal', 'Limbal ring', 0, 1, 0.01], ['warm', 'Warm ring', 0, 1, 0.01], ['glint', 'Painted catchlight', 0, 1, 0.01]]],
    ['Lids', 'Changing the lids re-sculpts the head round the eyes.', [['open', 'Openness', 0.5, 1.0, 0.01], ['tilt', 'Corner tilt', -0.05, 0.22, 0.005], ['innerAngle', 'Inner corner angle', 25, 70, 0.5], ['innerRun', 'Inner straight run', 0, 0.2, 0.005], ['archFull', 'Arch fullness', 0.7, 1.7, 0.01], ['peakPos', 'Peak position', -0.45, 0.25, 0.01], ['outerAngle', 'Outer corner angle', 25, 62, 0.5]]],
    ['Gaze', null, [['gazeX', 'Look across', -0.25, 0.25, 0.005], ['lift', 'Look up', 0.0, 0.2, 0.005]]],
    ['White', null, [['vessels', 'Vessel seeds', 0, 2500, 50], ['redness', 'Redness', 0, 1.4, 0.01], ['flush', 'Flush', 0, 0.5, 0.01], ['tint', 'Yellowing', 0, 1, 0.01], ['milk', 'Cream and milk', 0, 2, 0.02]], 'seed']
  ]],
  ['brows', 'Brows', [
    ['Brows', 'Painted hair by hair: Poisson-disk roots, hairs that stand up at the head and lie flat along the tail.', [['browThick', 'Thickness', 0.5, 1.8, 0.01], ['browArch', 'Arch', 0, 2.2, 0.02], ['browHeight', 'Height', -0.12, 0.15, 0.005], ['browLen', 'Tail length', 0.8, 1.25, 0.01], ['browDensity', 'Density', 0.3, 1.6, 0.02]], 'browcolor']
  ]],
  ['lips', 'Lips', [
    ['Natural colour', 'A dusty rose a few shades deeper than the skin: the upper lip deeper, the lower fuller and lighter, both darkening into the line between them.', [['lipLine', 'Lip line (pale rim)', 0, 2, 0.02]], 'liptone'],
    ['Layers', 'Two layers: a smooth pink under layer (the blood under a thin skin) and a rougher top layer with the vertical lip lines, wet at the parting and dry at the border.', [['lipLayers', 'Layered lips', 0, 1, 0.01], ['lipLines', 'Lip lines', 0, 2, 0.02], ['lipMoist', 'Moisture', 0, 2, 0.02]]],
    ['Lipstick', null, [['lipstickAmt', 'Amount', 0, 1, 0.01], ['lipGloss', 'Gloss', 0, 1, 0.01]], 'lipstick']
  ]],
  ['skin', 'Skin', [
    ['Tone', 'Picking a tone also moves the blush and the natural lip colour with it.', [], 'skintone'],
    ['Shading', null, [['flushAmt', 'Natural flush', 0, 2, 0.02], ['noseFlush', 'Red nose (fair skin)', 0, 1.5, 0.02], ['coolUnder', 'Shade under eyes', 0, 2, 0.02], ['blotch', 'Uneven tone', 0, 2, 0.02], ['sss', 'Subsurface glow', 0, 4, 0.05]], 'flushtone'],
    ['Texture', null, [['freckles', 'Freckles', 0, 2, 0.02], ['texture', 'Pores and creases', 0, 2, 0.02], ['oil', 'Oily sheen', 0, 2, 0.02]]],
    ['Layers', 'Built as Blender builds it (skin_layers.py): a red and brown flesh under the skin, veins where the skin is thin, sun spots and moles, and light that spreads under the surface. 0 is the painted skin alone.', [['skinLayers', 'Layered skin', 0, 1, 0.02], ['veins', 'Veins', 0, 2, 0.02], ['sunspots', 'Sun spots', 0, 2, 0.02], ['moles', 'Moles', 0, 2, 0.02]]]
  ]],
  ['hair', 'Hair', [
    ['Hair', 'Built on the head the sliders make, so every style follows the face and clears the ears.', [['hairEnds', 'Wispy ends', 0, 2, 0.05]], 'hair']
  ]],
  ['makeup', 'Makeup', [
    ['Looks', null, [], 'presets'],
    ['Eyeshadow', null, [['shadowStrength', 'Strength', 0, 1.6, 0.01], ['smoke', 'Smoke', 0, 1, 0.01], ['lower', 'Under the eye', 0, 1.6, 0.01], ['shadowInner', 'Toward the nose', 0, 1, 0.01]], 'shadowcolor'],
    ['Liner', null, [['liner', 'Liner', 0, 1.2, 0.01], ['wing', 'Wing', 0, 1, 0.01]]],
    ['Lashes', null, [['lashUp', 'Upper count', 0, 260, 1], ['lashLen', 'Length', 0.3, 2.2, 0.01], ['lashLean', 'Sweep out', 0, 1.6, 0.01], ['lashCurl', 'Curl', 0, 0.6, 0.01], ['lashFuzz', 'Fuzz', 0, 600, 5], ['lashThick', 'Thickness', 0.5, 2, 0.01], ['lashLow', 'Lower count', 0, 130, 1]]],
    ['Cheeks', null, [['blush', 'Blush', 0, 1.4, 0.01], ['contour', 'Contour', 0, 1.2, 0.01], ['highlight', 'Highlight', 0, 1.2, 0.01]], 'blushcolor']
  ]]
];
TABS[0][2].splice(1, 0, ['Sex', 'From her head (0) to his (1), modelled in the sculpt: his skull, brow bar, jaw, chin, nose, cheeks and throat. The sliders below then shape either.', [['sex', 'Female to male', 0, 1, 0.01]]]);
TABS.splice(TABS.length - 1, 0, ['beard', 'Facial hair', [
  ['Facial hair', 'Grown on the face the sliders make, in its growth zones: painted into the skin (stubble), shells of fine hair over it (a beard) and locks for the moustache.',
    [['beardLen', 'Length', 0.3, 1.8, 0.02], ['beardDensity', 'Density', 0.3, 1.5, 0.02], ['beardGrey', 'Grey hairs', 0, 1, 0.01], ['cheekLine', 'Cheek line', -0.06, 0.05, 0.002], ['neckLine', 'Neck line', -0.03, 0.06, 0.002]], 'beard']
]]);
var SKIN_SWATCHES = [['Ranger', '#cf9f84'], ['Fair', '#efcfb9'], ['Light', '#e2b597'], ['Olive', '#c39a6e'], ['Tan', '#b07a55'], ['Brown', '#8a573a'], ['Deep', '#5c3826']];
/* Whole faces (blender/rogue/rogue.py on the rogue's branch, female.py FACE): every shape key, and the eyes and hair
   that go with them; anything a face leaves out goes back to the ranger's. */
var FACES = {
  // (Ranger: soft and round, a gentle jaw, a short rounded nose, open eyes; slim cheeks and a modest mouth, cut down
  // from full cheeks and apples at 1.4 and lips at 1.1, which read as puffy on the body)
  'Ranger': { jawWidth: 0.05, jawDef: 0.7, jawSharp: 0.8, jawAngle: 0.05, jawUnder: 0.03, chinProj: 0.85, chinWidth: 1.12, chinHeight: 0.85, chinTaper: 0.15,
    cheekWidth: 0.01, cheekbones: 0.7, apples: 0.55, cheekFull: 0.5, noseProj: 0.88, noseWidth: 1.04, noseLen: 0.006, tipBall: 1.5,
    browRidge: 0.8, sockets: 0.8, mouthWidth: 0.94, lipUpper: 0.7, lipLower: 0.75, open: 0.78, tilt: 0.085,
    // (her skin and make-up: the in-game fair-warm tone with its freckles, a fresh flush, a soft rose blush on the round
    // cheeks, barely-there shadow and a clear balm on the lips)
    flushAmt: 1.0, blush: 0.25, blushTone: '#e08a8c', shadowStrength: 0.55, liner: 0.2, lipGloss: 0.35,
    // (her eyes, defined for her colouring: a mulberry-brown shadow opposite her green iris and beside her copper hair, a plum-brown
    // liner tapering out to a short wing past the outer corner, as for a round, open eye: apply-eye-makeup.py)
    shadow: '#6e4652', shadowStrength: 1.15, liner: 0.75, linerTone: '#3a2228', wing: 0.15 },
  // (Rogue: a narrow fox face, a slim jaw, a neat tapered chin, high cheekbones, a long fine nose, tilted narrow eyes)
  // (jaw blunted 2026-12-08, John: too sharp. jawWidth -0.1 -> -0.06 and chinTaper 0.3 -> 0.05: the chin 56 -> 61 mm wide 8 mm above its
  // base, the Ranger's is 63)
  'Rogue': { jawWidth: -0.06, jawDef: 1.6, jawSharp: 1.0, jawAngle: 0.2, jawUnder: 0.1, chinProj: 1.3, chinWidth: 0.82, chinHeight: 1.06, chinTaper: 0.05, cheekWidth: -0.01,
    cheekbones: 1.8, cbHeight: 0.014, apples: 0.9, cheekFull: 0.8, noseProj: 1.15, noseWidth: 0.88, noseLen: 0.005, tipBall: 0.65, nostrils: 0.8,
    browRidge: 1.1, sockets: 1.08, eyeSpacing: 0.137, mouthWidth: 0.95, lipUpper: 0.82, lipLower: 1.0, smile: 1.6, open: 0.66, tilt: 0.13,
    jawShade0: 0.0, jawShadeRange: 1.6, jawShadeAmt: 0.75, ramp: 'rogue', hairStyle: 'ponytail', hairTone: '#46312b',
    // (her skin: a warm olive, few freckles, a little sheen; her make-up: smoky brown shadow smudged under the eye, a
    // lined lid with no wing, a nude-rose lip and a sharp contour under the cheekbones)
    skinTone: '#bd8d6a', freckles: 0.25, blotch: 0.8, oil: 1.25, flushAmt: 1.4, blush: 0.35, blushTone: '#d0766a',
    shadow: '#3a3133', shadowStrength: 1.35, smoke: 1, lower: 1.3, liner: 0.9, wing: 0, lashLen: 1.25, lashUp: 150,
    lipstick: '#8c5a58', lipstickAmt: 0.4, contour: 0.4, highlight: 0.3 },
  // (Warden: long and strong, a firm squarish jaw, a tall forward chin, a heavy brow over deep sockets, a high straight nose, a wide firm mouth)
  'Warden': { jawWidth: 0.03, jawDef: 1.6, jawSharp: 0.95, jawAngle: 0.6, chinProj: 1.3, chinWidth: 1.1, chinHeight: 1.15, chinTaper: -0.2, cheekWidth: -0.02,
    cheekbones: 1.5, cbHeight: -0.004, apples: 0.65, cheekFull: 0.55, noseProj: 1.25, noseWidth: 1.04, noseLen: -0.006, tipBall: 0.75, nostrils: 1.1,
    browRidge: 1.6, sockets: 1.35, eyeSpacing: 0.145, mouthWidth: 1.06, lipUpper: 0.75, lipLower: 0.88, smile: 0.3, open: 0.64, tilt: 0.06,
    ramp: 'warden', hairStyle: 'wavyFull', hairTone: '#36251c',
    // (her skin: fair and cool, almost no freckles, a matte finish)
    skinTone: '#efcfb9', freckles: 0.15, blotch: 0.9, oil: 0.8, flushAmt: 1.6, noseFlush: 0.3, coolUnder: 0.6, sss: 3.4, blush: 0.4, blushTone: '#e08a84',
    // (her make-up: a light plum wash of shadow, lined and winged, wine lips, a little contour; her brows a shade lighter than her hair)
    shadow: '#6a4a70', shadowStrength: 0.75, shadowInner: 0, smoke: 0.8, lower: 0.35, liner: 0.8, wing: 0.5, lashLen: 1.2, lashUp: 140,
    lipstick: '#6e2438', lipstickAmt: 0.85, contour: 0.4, highlight: 0.3,
    // (her brows: slim and set low, rising to a sharp high arch before a long tail; a shade lighter than her hair, as brows on dark hair are matched (L'Oreal Paris, brow colour by hair colour: one to two shades lighter), not near black)
    browColor: '#4a3428', browThick: 0.8, browArch: 1.5, browHeight: -0.04, browLen: 1.1, browDensity: 1.35 }
};
IRIS_RAMPS.warden = [[30, 20, 48], [58, 40, 96], [92, 66, 146], [132, 102, 188], [176, 150, 214]];      // (violet)
IRIS_RAMPS.rogue = [[34, 26, 20], [62, 44, 30], [92, 66, 40], [124, 94, 54], [156, 128, 74]];
IRIS_RAMPS.knight = [[30, 20, 14], [58, 40, 26], [88, 64, 44], [118, 88, 62], [150, 118, 86]];      // (warm brown, the sprite's [96, 70, 50])
/* (Knight: the game's male sprite head, sprites.js FIGHTER and HEAD_SHAPE.male: broader and longer in the lower face than
   hers, a heavy brow ridge over deep sockets, a square jaw with a real corner under the ear and a broad chin, a larger,
   higher nose, lean cheeks with a hollow under the bone, thinner lips, a thick neck; brown eyes, low flat heavy brows,
   short dark brown hair and a trimmed beard with a moustache. No make-up.) */
FACES.Knight = { sex: 1, jawAngle: 0.3, chinWidth: 1.1, chinTaper: -0.3, noseProj: 1.15, noseWidth: 1.05, browRidge: 1.3, sockets: 1.15,
  cheekbones: 0.5, apples: 0.8, cheekFull: 0.8, eyeSpacing: 0.144, mouthWidth: 1.04, lipUpper: 0.85, smile: 0.15, open: 0.64, tilt: 0.04,
  browColor: '#463428', browThick: 1.1, browArch: 0.8, browHeight: 0, browLen: 1.04, browDensity: 1.3,
  ramp: 'knight', hairStyle: 'crop', hairTone: '#654733',

  shadowStrength: 0, smoke: 0, lower: 0, liner: 0, wing: 0, lashUp: 80, lashLen: 0.72, lashFuzz: 120, lashLow: 35, contour: 0, highlight: 0, lipstickAmt: 0,
  freckles: 0.35, flushAmt: 0.85, beard: 'short', beardTone: '#664330' };
/* (Sorceress: the purple satin gown's wearer, blender/gown/gown.py: elegant and a little cold. A narrow tapering jaw with
   a clean edge and a small pointed chin, high sharp cheekbones over hollowed cheeks, a fine straight nose, a defined brow
   over slightly deep sockets, a fuller lower lip with the corners lifted a touch, long eyes tilted up and a little
   hooded; pale cool skin, violet eyes, near-black hair with a plum cast; smoky violet-black shadow with a long wing,
   dark plum lips, and dark, fine, high-arched brows.) */
// (jaw blunted 2026-12-08, John: too sharp. jawWidth -0.08 -> -0.05 and chinTaper 0.3 -> 0.05: the chin 53 -> 57 mm wide)
FACES.Sorceress = { jawWidth: -0.05, jawDef: 1.3, jawSharp: 1.25, jawAngle: 0.2, chinProj: 1.05, chinWidth: 0.82, chinHeight: 1.08, chinTaper: 0.05,
  cheekWidth: -0.01, cheekbones: 1.6, cbHeight: 0.008, apples: 0.6, cheekFull: 0.3, noseProj: 1.0, noseWidth: 0.88, noseLen: 0.01, tipBall: 0.75, nostrils: 0.85,
  browRidge: 1.2, sockets: 1.25, mouthWidth: 0.96, lipUpper: 0.95, lipLower: 1.2, smile: 0.65, open: 0.6, tilt: 0.13,
  ramp: 'sorceress', hairStyle: 'wavyFull', hairTone: '#22161f',
  skinTone: '#f0ddd6', freckles: 0.05, blotch: 0.6, oil: 0.8, flushAmt: 0.9, coolUnder: 0.8, blush: 0.2, blushTone: '#c88a96',
  shadow: '#3e2248', shadowStrength: 1.3, shadowInner: 0, smoke: 1, lower: 0.6, liner: 1.0, wing: 1.1, lashLen: 1.35, lashUp: 150,
  lipstick: '#5c1e3a', lipstickAmt: 0.9, contour: 0.5, highlight: 0.35,
  browColor: '#1e161e', browThick: 0.7, browArch: 1.7, browHeight: 0.04, browLen: 1.1, browDensity: 1.4 };
IRIS_RAMPS.sorceress = [[34, 16, 56], [70, 36, 120], [112, 64, 176], [156, 110, 216], [204, 170, 238]];      // (violet, paler toward the pupil)
var FACE_KEYS = MESH_KEYS.concat(['ramp', 'hairStyle', 'hairTone', 'shadow', 'shadowStrength', 'shadowInner', 'smoke', 'lower', 'liner', 'linerTone', 'wing', 'lashLen', 'lashUp',
  'lipstick', 'lipstickAmt', 'lipGloss', 'blush', 'blushTone', 'contour', 'highlight', 'skinTone', 'flushTone', 'lipTone', 'flushAmt', 'noseFlush', 'coolUnder', 'sss', 'freckles', 'blotch', 'oil', 'browColor', 'browThick', 'browArch', 'browHeight', 'browLen', 'browDensity']);      // (a face's make-up goes back to the ranger's too)
var CUR_FACE = null;
function markFace() { document.querySelectorAll('[data-face]').forEach(function (b) { var on = b.dataset.face === CUR_FACE; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on ? 'true' : 'false'); }); }
FACE_KEYS.push('sex', 'beard', 'beardTone', 'beardLen', 'beardDensity', 'beardGrey', 'cheekLine', 'neckLine', 'lashFuzz', 'lashLow', 'freckles', 'flushAmt');      // (the facial hair, and the Knight's bare face, go back to the ranger's too)
function applyFace(nm) {
  FACE_KEYS.forEach(function (k) { P[k] = DEFAULTS[k]; });
  var F = FACES[nm]; Object.assign(P, F);
  if (F.skinTone) { var fa = P.lipstickAmt; P.lipstickAmt = 0; setSkin(F.skinTone); P.lipstickAmt = fa; }      // (the flush and the natural lip colour follow the face's skin)
  state.meshKey = null; CUR_FACE = nm; markFace(); syncUI(); schedule(true);
}
var FACE_NOTES = { 'Ranger': 'Round and soft, freckled, a fresh flush', 'Rogue': 'Heart-shaped, olive skin, smoky eyes', 'Warden': 'Long and strong, fair skin, plum and wine', 'Sorceress': 'Sharp and elegant, pale, smoky violet' };
(function () {
  var box = document.getElementById('faces');
  Object.keys(FACES).forEach(function (nm) {
    var b = document.createElement('button'); b.type = 'button'; b.dataset.face = nm; b.setAttribute('aria-pressed', 'false');
    var t = document.createElement('b'); t.textContent = nm; b.appendChild(t);
    if (FACE_NOTES[nm]) { var d = document.createElement('span'); d.textContent = FACE_NOTES[nm]; b.appendChild(d); }
    b.addEventListener('click', function () { applyFace(nm); }); box.appendChild(b);
  });
})();
var LOOKS = {
  'Ranger': {},
  'Bare': { shadowStrength: 0, liner: 0, wing: 0, lashUp: 90, lashLen: 0.8, lashFuzz: 160, blush: 0, contour: 0, highlight: 0, lipstickAmt: 0, lipGloss: 0 },
  'Smoky': { shadow: '#3a3133', shadowStrength: 1.5, smoke: 1, lower: 1.5, liner: 1.0, wing: 0.2, lashLen: 1.4, lashUp: 160, contour: 0.4, lipstickAmt: 0.35, lipstick: '#8c5a58' },
  'Soft rose': { shadow: '#8a5a5a', shadowStrength: 1.1, smoke: 0.7, lower: 0.6, liner: 0.4, blush: 0.6, blushTone: '#e08a8c', highlight: 0.5, lipstickAmt: 0.6, lipstick: '#c0606a', lipGloss: 0.5 },
  'Bold lip': { shadowStrength: 0.5, liner: 0.9, wing: 0.6, lashLen: 1.3, lipstickAmt: 1, lipstick: '#9c1f2e', lipGloss: 0.25, contour: 0.3, highlight: 0.4 }
};
var sliders = {}, outputs = {}, tabsEl = document.getElementById('tabs'), panesEl = document.getElementById('panes');
function fmt(v, step) { return step >= 1 ? String(Math.round(v)) : v.toFixed(step < 0.01 ? 3 : 2); }
function colourRow(parent, key, label) {
  var row = document.createElement('div'); row.className = 'crow';
  var lab = document.createElement('label'); lab.textContent = label; lab.htmlFor = 'col-' + key;
  var inp = document.createElement('input'); inp.type = 'color'; inp.id = 'col-' + key;
  inp.addEventListener('input', function () { P[key] = inp.value; schedule(false); });
  row.appendChild(lab); row.appendChild(inp); parent.appendChild(row); sliders['col-' + key] = inp; return row;
}
function chip(parent, label, colour, on) {
  var b = document.createElement('button'); b.type = 'button';
  if (colour) { var d = document.createElement('span'); d.className = 'dot'; d.style.background = colour; b.appendChild(d); }
  b.appendChild(document.createTextNode(label)); b.addEventListener('click', on); parent.appendChild(b); return b;
}
TABS.forEach(function (tab, ti) {
  var tb = document.createElement('button'); tb.type = 'button'; tb.textContent = tab[1]; tb.setAttribute('role', 'tab'); tb.id = 'tab-' + tab[0]; tb.dataset.tab = tab[0];
  tabsEl.appendChild(tb);
  var pane = document.createElement('div'); pane.className = 'tabpane'; pane.setAttribute('role', 'tabpanel'); pane.id = 'pane-' + tab[0]; pane.hidden = ti !== 0;
  tab[2].forEach(function (gp) {
    var g = document.createElement('div'); g.className = 'grp';
    var h = document.createElement('h3'); h.textContent = gp[0]; g.appendChild(h);
    if (gp[1] && gp[1] !== 'iris') { var nt = document.createElement('p'); nt.className = 'note'; nt.textContent = gp[1]; g.appendChild(nt); }
    var extra = gp[3] || (gp[1] === 'iris' ? 'iris' : null);
    if (extra === 'iris') {
      var ch = document.createElement('div'); ch.className = 'chips';
      Object.keys(IRIS_RAMPS).forEach(function (nm) { var b = chip(ch, nm, 'rgb(' + IRIS_RAMPS[nm][2].join(',') + ')', function () { P.ramp = nm; syncUI(); schedule(false); }); b.dataset.ramp = nm; });
      var bc = chip(ch, 'custom', null, function () { P.ramp = 'custom'; syncUI(); schedule(false); }); bc.dataset.ramp = 'custom';
      g.appendChild(ch); colourRow(g, 'custom', 'Custom iris colour').querySelector('input').addEventListener('input', function () { P.ramp = 'custom'; syncUI(); });
    }
    if (extra === 'skintone') {
      var ch2 = document.createElement('div'); ch2.className = 'chips';
      SKIN_SWATCHES.forEach(function (sw) { chip(ch2, sw[0], sw[1], function () { setSkin(sw[1]); }); });
      g.appendChild(ch2); colourRow(g, 'skinTone', 'Skin tone');
    }
    if (extra === 'presets') {
      var ch3 = document.createElement('div'); ch3.className = 'chips';
      Object.keys(LOOKS).forEach(function (nm) { chip(ch3, nm, null, function () { applyLook(nm); }); });
      g.appendChild(ch3);
    }
    gp[2].forEach(function (c) {
      var row = document.createElement('div'); row.className = 'row';
      var lab = document.createElement('label'); lab.textContent = c[1]; lab.htmlFor = 'sl-' + c[0];
      var inp = document.createElement('input'); inp.type = 'range'; inp.id = 'sl-' + c[0]; inp.min = c[2]; inp.max = c[3]; inp.step = c[4];
      var out = document.createElement('output'); out.htmlFor = 'sl-' + c[0]; outputs[c[0]] = out; sliders[c[0]] = inp;
      var isMesh = MESH_KEYS.indexOf(c[0]) >= 0;
      inp.addEventListener('input', function () { P[c[0]] = parseFloat(inp.value); out.textContent = fmt(P[c[0]], c[4]); schedule(isMesh); });
      row.appendChild(lab); row.appendChild(inp); row.appendChild(out); g.appendChild(row);
    });
    if (extra === 'seed') { var ch4 = document.createElement('div'); ch4.className = 'chips'; chip(ch4, 'New iris and vessel pattern', null, function () { P.seed = 1 + Math.floor(Math.random() * 9000); schedule(false); }); g.appendChild(ch4); }
    if (extra === 'browcolor') colourRow(g, 'browColor', 'Brow colour');
    if (extra === 'liptone') colourRow(g, 'lipTone', 'Lip tone');
    if (extra === 'lipstick') colourRow(g, 'lipstick', 'Lipstick colour');
    if (extra === 'flushtone') colourRow(g, 'flushTone', 'Flush colour');
    if (extra === 'shadowcolor') colourRow(g, 'shadow', 'Shadow colour');
    if (extra === 'blushcolor') colourRow(g, 'blushTone', 'Blush colour');
    if (extra === 'hair') {
      var lb = document.createElement('label'); lb.className = 'check'; var cb = document.createElement('input'); cb.type = 'checkbox'; cb.id = 'chk-hair';
      cb.addEventListener('change', function () { P.hair = cb.checked; schedule(false); }); lb.appendChild(cb); lb.appendChild(document.createTextNode('Show the hair'));
      g.appendChild(lb); sliders['chk-hair'] = cb;
      var sl = document.createElement('label'); sl.className = 'check'; sl.appendChild(document.createTextNode('Style '));
      var sel = document.createElement('select'); sel.id = 'sel-hair'; sel.setAttribute('aria-label', 'Hairstyle');
      Object.keys(HAIR_STYLES).forEach(function (k) { var o = document.createElement('option'); o.value = k; o.textContent = HAIR_STYLES[k].name; sel.appendChild(o); });
      sel.addEventListener('change', function () { P.hairStyle = sel.value; schedule(false); }); sl.appendChild(sel);
      g.appendChild(sl); sliders['sel-hair'] = sel; colourRow(g, 'hairTone', 'Hair colour');
    }
    pane.appendChild(g);
  });
  panesEl.appendChild(pane);
  tb.addEventListener('click', function () { selectTab(tab[0]); });
});
function selectTab(name) {
  TABS.forEach(function (t) { var on = t[0] === name; document.getElementById('tab-' + t[0]).setAttribute('aria-selected', on ? 'true' : 'false'); document.getElementById('pane-' + t[0]).hidden = !on; });
  try { localStorage.setItem('fc-tab', name); } catch (e) { }
}
/* the colour ratio for the red things in the skin (flush, blotches, the shade under the eyes). Scaled channel by channel like the
   rest, a darker tone loses blue faster than red and the blood turns mustard, so olive and tan skin looked yellow and flat;
   these keep most of the red and take only part of the shift in hue */
function warmRatio(rt) { var L = 0.3 * rt[0] + 0.59 * rt[1] + 0.11 * rt[2]; return [lerp(rt[0], Math.max(rt[0], L), 0.5) , lerp(rt[1], L, 0.65), lerp(rt[2], L, 0.65)]; }
function setSkin(hexv) {
  var b0 = hex(DEFAULTS.skinTone), nb = hex(hexv), r = ratio(b0, nb);
  P.skinTone = hexv; P.flushTone = rgbHex(scale3(hex(DEFAULTS.flushTone), warmRatio(r)));
  if (P.lipstickAmt < 0.5) P.lipTone = rgbHex(scale3(hex(DEFAULTS.lipTone), r.map(function (v) { return Math.pow(v, 0.85); })));
  syncUI(); schedule(false);
}
function applyLook(nm) {
  ['shadow', 'shadowStrength', 'shadowInner', 'smoke', 'lower', 'liner', 'wing', 'lashUp', 'lashLen', 'lashFuzz', 'blush', 'blushTone', 'contour', 'highlight', 'lipstickAmt', 'lipstick', 'lipGloss'].forEach(function (k) { P[k] = DEFAULTS[k]; });
  Object.assign(P, LOOKS[nm]); syncUI(); schedule(false);
}
function syncUI() {
  Object.keys(sliders).forEach(function (k) {
    var el = sliders[k];
    if (k.indexOf('col-') === 0) el.value = P[k.slice(4)];
    else if (k === 'chk-hair') el.checked = !!P.hair;
    else if (k === 'sel-hair') el.value = HAIR_STYLES[P.hairStyle] ? P.hairStyle : 'ranger';
    else { el.value = P[k]; outputs[k].textContent = fmt(P[k], parseFloat(el.step)); }
  });
  document.querySelectorAll('[data-ramp]').forEach(function (b) { b.classList.toggle('on', b.dataset.ramp === P.ramp); });
}

/* ---- export: the values under ranger.py's own names ---- */
function tup(a) { return '(' + a.map(function (v) { return +(+v).toFixed(3); }).join(', ') + ')'; }
function rgbList(c) { return '[' + c.map(function (v) { return Math.round(clamp(v, 0, 255)); }).join(', ') + ']'; }
var pyText = '';
function writeExport() {
  var base = hex(P.skinTone), rt = ratio([207, 159, 132], base), SKIN0 = [[160, 100, 80], [191, 134, 108], [207, 159, 132], [218, 180, 156], [229, 203, 184]];
  var fam = lipFamily(), sh = hex(P.shadow), tip = hex(P.browColor);
  var shapeKeys = MESH_KEYS.slice(0, 22);
  var L = [];
  L.push('# ---- eyes (ranger.py, the lids\' construction) ----');
  L.push('EYE_OPEN = ' + +P.open.toFixed(3));
  L.push('EYE_TILT = ' + +P.tilt.toFixed(3));
  L.push('EYE_TOP_PEAK = ' + tup([P.peakPos, 0.62]));
  L.push('EYE_BOT_LOW = ' + tup([-P.peakPos * 1.67, 0.32]));
  L.push('EYE_INNER_ANGLES = ' + tup([P.innerAngle, P.innerAngle * 0.26]));
  L.push('EYE_OUTER_ANGLES = ' + tup([P.outerAngle, P.outerAngle * 0.68]));
  L.push('EYE_INNER_RUN = ' + +P.innerRun.toFixed(3));
  L.push('EYE_PEAK_FULL = ' + tup([P.archFull, P.archFull * 0.96]));
  L.push('# build_eye: IR = ' + +P.irisSize.toFixed(3) + '; iris_image: pupil ' + P.pupil + ', fibres ' + P.fibre + ', crypts ' + P.crypts);
  L.push("M_EYE = mat_def(16, 'iris', [" + rampFor().map(rgbList).join(', ') + "], 0.0, flat='painted')");
  L.push('');
  L.push('# ---- skin (skin_tones) ----');
  L.push('SKIN = [' + SKIN0.map(function (c) { return rgbList(scale3(c, rt)); }).join(', ') + ']');
  L.push('flushc = _srgb_lin(' + rgbList(hex(P.flushTone)) + ')   # scaled by ' + +P.flushAmt.toFixed(2));
  L.push('');
  L.push('# ---- lips (lip_painting) ----');
  ['MID', 'UP', 'HI', 'DEEP'].forEach(function (k) { L.push(k + ' = np.array(' + rgbList(P.lipstickAmt > 0 ? mix3(fam[k], fam.LS, P.lipstickAmt) : fam[k]) + ', dtype=np.float32)'); });
  L.push('');
  L.push('# ---- eyeshadow_image and brow_image ----');
  L.push('base = np.array(' + rgbList(sh) + ', dtype=np.float32)    # strength ' + P.shadowStrength + ', smoke ' + P.smoke);
  L.push('dark = np.array(' + rgbList(sh.map(function (v) { return v * 0.49; })) + ', dtype=np.float32)');
  L.push('ROOT = np.array(' + rgbList(scale3(tip, [40 / 116, 24 / 66, 17 / 36])) + ', dtype=np.float32)');
  L.push('TIP = np.array(' + rgbList(tip) + ', dtype=np.float32)');
  L.push('');
  L.push('# ---- face shape: multipliers on face_relief / mouth_relief / jaw_relief (not read by ranger.py yet) ----');
  L.push('FACE_SHAPE = {');
  shapeKeys.forEach(function (k) { L.push("    '" + k + "': " + +(+P[k]).toFixed(4) + ','); });
  L.push('}');
  pyText = L.join('\n');
  document.getElementById('out').textContent = pyText;
}
function copyText(btn, text, label) {
  var done = function (m) { btn.textContent = m; setTimeout(function () { btn.textContent = label; }, 1600); };
  try { navigator.clipboard.writeText(text).then(function () { done('Copied'); }, function () { selectOut(); done('Selected: press Ctrl+C'); }); } catch (e) { selectOut(); done('Selected: press Ctrl+C'); }
}
function selectOut() { var el = document.getElementById('out'), rg = document.createRange(); rg.selectNodeContents(el); var s = getSelection(); s.removeAllRanges(); s.addRange(rg); }
document.getElementById('copypy').addEventListener('click', function () { copyText(this, pyText, 'Copy ranger.py values'); });
document.getElementById('copyjson').addEventListener('click', function () { document.getElementById('out').textContent = JSON.stringify(P, null, 2); copyText(this, JSON.stringify(P, null, 2), 'Copy settings (JSON)'); setTimeout(writeExport, 4000); });
document.getElementById('pastejson').addEventListener('click', function () { var b = document.getElementById('pastebox'); b.hidden = !b.hidden; document.getElementById('pasterow').hidden = b.hidden; if (!b.hidden) b.focus(); });
document.getElementById('pasteload').addEventListener('click', function () {
  var msg = document.getElementById('pastemsg');
  try { var o = JSON.parse(document.getElementById('pastebox').value); Object.keys(DEFAULTS).forEach(function (k) { if (k in o) P[k] = o[k]; }); syncUI(); schedule(true); msg.textContent = 'Loaded.'; }
  catch (e) { msg.textContent = 'That is not valid settings JSON. Copy it from "Copy settings" and paste the whole block.'; }
});
document.querySelectorAll('[data-view]').forEach(function (b) { b.addEventListener('click', function () { setView(b.dataset.view); }); });
document.getElementById('reset').addEventListener('click', function () { P = JSON.parse(JSON.stringify(DEFAULTS)); CUR_FACE = null; markFace(); syncUI(); schedule(true); });
document.getElementById('rand').addEventListener('click', function () {
  CUR_FACE = null; markFace();
  var r = rng((Date.now() & 0xffffff) | 1), names = Object.keys(IRIS_RAMPS);
  function rr(a, b) { return a + (b - a) * r(); }
  Object.assign(P, {
    jawWidth: rr(-0.08, 0.08), jawDef: rr(0.5, 1.8), chinProj: rr(0.6, 1.6), chinWidth: rr(0.8, 1.3), chinHeight: rr(0.85, 1.2), cheekWidth: rr(-0.04, 0.05),
    cheekbones: rr(0.6, 1.8), cbHeight: rr(-0.015, 0.015), apples: rr(0.6, 1.4), cheekFull: rr(0.6, 1.4), noseProj: rr(0.75, 1.3), noseWidth: rr(0.85, 1.25),
    noseLen: rr(-0.012, 0.012), tipBall: rr(0.6, 1.8), nostrils: rr(0.7, 1.4), browRidge: rr(0.6, 1.6), sockets: rr(0.7, 1.3), eyeSpacing: rr(0.133, 0.147),
    mouthWidth: rr(0.92, 1.1), lipUpper: rr(0.7, 1.5), lipLower: rr(0.7, 1.6), smile: rr(0.2, 1.8),
    seed: 1 + Math.floor(r() * 9000), ramp: names[Math.floor(r() * names.length)], irisSize: rr(0.29, 0.33), pupil: rr(0.26, 0.42), fibre: rr(0.2, 0.42), crypts: Math.round(rr(10, 60)), warm: rr(0, 0.8),
    open: rr(0.64, 0.84), innerAngle: rr(42, 58), archFull: rr(1.05, 1.45), peakPos: rr(-0.28, -0.06), outerAngle: rr(36, 52), tilt: rr(0.04, 0.14),
    browThick: rr(0.75, 1.3), browArch: rr(0.6, 1.5), browHeight: rr(-0.04, 0.06), browColor: rgbHex([rr(50, 140), rr(30, 90), rr(18, 50)]),
    freckles: rr(0, 1.6), blotch: rr(0.6, 1.4), flushAmt: rr(0.6, 1.4), hairTone: rgbHex([rr(40, 160), rr(26, 100), rr(16, 60)])
  });
  var sw = SKIN_SWATCHES[Math.floor(r() * SKIN_SWATCHES.length)][1]; setSkin(sw);
  applyLook(Object.keys(LOOKS)[Math.floor(r() * Object.keys(LOOKS).length)]);
  syncUI(); schedule(true);
});

/* ---- the Facial hair tab's style chips and colour (male.js, BEARD_STYLES) ---- */
(function () {
  var inp = document.getElementById('sl-beardLen'); if (!inp) return;
  var g = inp.closest('.grp'), first = g.querySelector('.row'), ch = document.createElement('div'); ch.className = 'chips';
  Object.keys(BEARD_STYLES).forEach(function (k) { var b = chip(ch, BEARD_STYLES[k], null, function () { P.beard = k; syncUI(); schedule(false); }); b.dataset.beard = k; });
  g.insertBefore(ch, first); g.insertBefore(colourRow(g, 'beardTone', 'Beard colour'), first);
  var sync0 = syncUI;
  syncUI = function () { sync0(); document.querySelectorAll('[data-beard]').forEach(function (b) { b.classList.toggle('on', b.dataset.beard === P.beard); }); };
})();
window.__applyFace = applyFace;

/* ---- start ---- */
var startTab = 'shape'; try { startTab = localStorage.getItem('fc-tab') || 'shape'; } catch (e) { }
if (!document.getElementById('tab-' + startTab)) startTab = 'shape';
selectTab(startTab); syncUI();
new ResizeObserver(resize).observe(viewEl); resize();
setView('three', true);
requestAnimationFrame(loop);
busyEl.textContent = 'sculpting…';
/* the loading screen (#loader in the page): its step and bar move between the stages of the first build, each stage
   given a frame to show before the next starts; it fades out once the first picture is drawn */
var loaderEl = document.getElementById('loader');
function loadStep(text, f) { if (!loaderEl) return; document.getElementById('ld-step').textContent = text; document.getElementById('ld-fill').style.transform = 'scaleX(' + f + ')'; }
function nextFrame(fn) { requestAnimationFrame(function () { setTimeout(fn, 0); }); }
loadStep('Preparing the skin', 0.18);
setTimeout(function () {
  buildFields();
  bump = buildBumpTile(); bumpTex = new THREE.CanvasTexture(bump.canvas); bumpTex.wrapS = THREE.RepeatWrapping; bumpTex.wrapT = THREE.ClampToEdgeWrapping; bumpTex.repeat.set(bump.repeat[0], bump.repeat[1]); bumpTex.offset.set(bump.offset[0], bump.offset[1]); bumpTex.anisotropy = 8; bumpTex.channel = 1;
  skinMat.bumpMap = bumpTex; skinMat.needsUpdate = true;
  loadStep('Sculpting the head and growing the hair', 0.5);
  nextFrame(function () {
    update(); busyEl.hidden = true;
    loadStep('Lighting the scene', 0.9);
    // (the first frame compiles the shaders and uploads the meshes: wait for it, then fade out)
    requestAnimationFrame(function () { requestAnimationFrame(function () {
      loadStep('Ready', 1);
      if (loaderEl) { loaderEl.classList.add('done'); setTimeout(function () { loaderEl.hidden = true; }, 480); }
    }); });
  });
}, 30);
window.__skin = { THREE: THREE, U: skinU, bounce: SKIN_BOUNCE_W, B: SKIN_BAKE, head: head, eyes: eyeMeshes, ears: earMeshes, camera: camera, scene: scene, face: faceCanvas, mask: skinMaskCanvas, lights: { key: key, rim: rim, fill: fill, hemi: hemi } };      // (for the Blender bench: tools/face-creator/dump-head.cjs)
window.__fc = { HAIR_STYLES: HAIR_STYLES, hairMesh: hairMesh, hairCapMat: hairCapMat, renderer: renderer, P: P, state: state, update: update, setView: setView, VIEWS: VIEWS, camera: camera, controls: controls, head: head, eyeMeshes: eyeMeshes };
