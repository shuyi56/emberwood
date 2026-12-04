// Eye shape gauge: measures a Face Creator head's eye openings in millimetres (from the head's own scale, 219 mm chin
// to crown) and compares them with adult female anthropometric norms. Geometry only: lids, canthi, crease, globe.
//
//   node tools/gauges/face/eye_measure.cjs <face-creator.html> <out.json> [Ranger,Warden,...] [settings JSON]
//
// Norms (mean, sd, source) are in NORMS below; the report flags any value more than 1 sd off the mean.
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const NORMS = {
  fissure_w: [27.5, 2.5, 'women: 25.1 photo (Rana 2023, van den Bosch 1999), 26.0 3dMD (Jayaratne 2013), 29.6 photo (PMC3482776), 30-31 (Entokey)'],
  aperture_h: [9.5, 1.3, 'Rana 2023 female 8.5; Vaca 2021 young women 10.6 (mid)'],
  mrd1: [4.0, 0.8, 'Rana 2023 female 3.6; Vaca 2021 4.54; StatPearls 4'],
  mrd2: [5.4, 1.0, 'Rana 2023 female 5.0; Vaca 2021 5.93'],
  en_en: [32.9, 3.4, 'Rana 2023 female inner intercanthal'],
  ex_ex: [86.0, 4.5, 'women: 82.9 (Rana 2023), 88.4 (Jayaratne 2013)'],
  canthal_rise: [2.0, 1.3, 'Vaca 2021 intercanthal height 2.55; van den Bosch RL-LC women 1.9'],
  upper_peak_x: [0.25, 0.73, 'Vaca 2021 lash-line peak 0.25 mm lateral of mid-pupil (+ lateral)'],
  crease_h: [8.0, 2.2, 'women upper lid crease 7.98 +/- 2.2 (PMC5586704)'],
  margin_w_up: [2.0, 0.3, 'Entokey, Anatomy of the Eyelids: margin about 2 mm thick (sd: our tolerance)'],
  margin_w_lo: [2.0, 0.3, 'Entokey: margin about 2 mm thick'],
  cornea_d: [11.8, 0.6, 'van den Bosch 1999 women corneal diameter'],
};
(async () => {
  const [page_, out, facesArg, extra] = process.argv.slice(2);
  const faces = (facesArg || 'Ranger').split(',');
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 900, height: 700 } });
  p.on('pageerror', (e) => console.log('page error:', e.message));
  // a measuring copy of the page that keeps the carved sockets (orbitCarve's rings) on window, for the 3D numbers
  const src = fs.readFileSync(page_, 'utf8').replace('var SOCK = P.socket ? buildSockets(', 'var SOCK = window.__SOCK = P.socket ? buildSockets(');
  const tmp = path.join(path.dirname(path.resolve(page_)), '.eye_measure_' + process.pid + '.html'); fs.writeFileSync(tmp, src);
  process.on('exit', () => { try { fs.unlinkSync(tmp); } catch (e) { } });
  await p.goto('file://' + tmp);
  const idle = () => window.__fc && window.__fc.head.geometry.attributes.position && document.getElementById('busy').hidden;
  await p.waitForFunction(idle, null, { timeout: 600000 });
  const res = {};
  for (const nm of faces) {
    await p.click(`button[data-face="${nm}"]`); await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 });
    if (extra) { await p.evaluate((x) => { Object.assign(__fc.P, JSON.parse(x)); __fc.update(); }, extra); await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 }); }
    res[nm] = await p.evaluate(() => {
      const S = __fc.state.eyes[0].S, mm = S.mm;
      // the wet line (orbitMarginZ, inlined: the page keeps it in module scope)
      function otab(tab, u) { var f = (Math.min(1, Math.max(-1, u)) + 1) / 2 * (tab.length - 1), i = Math.min(tab.length - 2, Math.floor(f)); return tab[i] + (tab[i + 1] - tab[i]) * (f - i); }
      function mz(xl, top) { var u = Math.min(1, Math.max(-1, (xl - S.xc) / S.a)), z = S.cz - S.lift + S.tilt * xl; return top ? z + S.kt * S.a * otab(S.tabTop, u) : z - S.kb * S.a * otab(S.tabBot, u); }
      let tz = -1e9, tx = 0, bz = 1e9, bx = 0;
      for (let k = 0; k <= 2000; k++) { const xl = -S.med + (S.lat + S.med) * k / 2000, a = mz(xl, true), c = mz(xl, false); if (a > tz) { tz = a; tx = xl; } if (c < bz) { bz = c; bx = xl; } }
      // the inner-corner and outer-corner angles: the lids' directions 1.5 mm out of each corner
      const d = 1.5 * mm, ang = (x0, x1, top) => Math.atan2(Math.abs(mz(x1, top) - mz(x0, top)), Math.abs(x1 - x0)) * 180 / Math.PI;
      const inA = ang(-S.med, -S.med + d, true) + ang(-S.med, -S.med + d, false), outA = ang(S.lat, S.lat - d, true) + ang(S.lat, S.lat - d, false);
      const zMed = mz(-S.med, true), zLat = mz(S.lat, true);
      // 3D, from the carved rings of the eye at x > 0 (orbit.py's frame: y depth, the face toward -y). Upper spokes t < nh
      // (lateral -> medial), lower t >= nh (medial -> lateral). Per spoke: the margin's width (lash line to wet line), how far
      // the lash line stands in front of the ball's surface under it, and its depth behind the corneal apex
      const C = window.__SOCK.parts[0].C, inf = C.info, nb = inf.nb, nh = nb >> 1, P3 = C.P;
      const pt = (ring0, t) => [P3[(ring0 + t) * 3], P3[(ring0 + t) * 3 + 1], P3[(ring0 + t) * 3 + 2]];
      const apexY = S.cy - S.apex, ball = (x, z) => { const d = Math.min(S.r, Math.hypot(x - S.cx, z - S.cz)); return S.cy - Math.sqrt(S.r * S.r - d * d); };
      const spokes = [];
      for (let t = 0; t < nb; t++) {
        const L = pt(inf.lash, t), Wt = pt(inf.wet, t), xl = L[0] - S.cx;
        const fw = Math.hypot(L[0] - Wt[0], L[2] - Wt[2]) / mm;      // (the margin's width as the front view shows it)
        spokes.push({ upper: t < nh, xl: xl / mm, width: Math.hypot(L[0] - Wt[0], L[1] - Wt[1], L[2] - Wt[2]) / mm, front_w: fw, stand: (Wt[1] - L[1]) / mm, behind_apex: (L[1] - apexY) / mm, wet_behind_apex: (Wt[1] - apexY) / mm });
      }
      const pick = (up, f) => { let best = null; for (const s of spokes) if (s.upper === up && (!best || Math.abs(s.xl - f) < Math.abs(best.xl - f))) best = s; return best; };
      const at = {}; for (const [nm, up] of [['up', true], ['lo', false]]) for (const f of [-12, -8, -4, 0, 4, 8, 11]) at[nm + (f < 0 ? 'm' + -f : 'l' + f)] = pick(up, f);
      const lat3 = pick(true, 99), med3 = pick(true, -99);
      const sp = (up, key) => spokes.filter((s) => s.upper === up).map((s) => s[key]);
      const mid = (arr) => arr.slice().sort((a, b) => a - b)[arr.length >> 1];
      const r3 = {
        margin_w_up: mid(sp(true, 'width')), margin_w_lo: mid(sp(false, 'width')), margin_front_up: at.upl0.front_w, margin_front_lo: at.lol0.front_w,
        stand_up_mid: at.upl0.stand, stand_lo_mid: at.lol0.stand, stand_up_med: at.upm12.stand, stand_lo_med: at.lom12.stand,
        lash_up_behind_apex: at.upl0.behind_apex, lash_lo_behind_apex: at.lol0.behind_apex,
        lat_canthus_behind_apex: lat3.behind_apex, med_canthus_behind_apex: med3.behind_apex,
      };
      return Object.assign(r3, {
        mm_per_unit: 1 / mm, globe_d: 2 * S.r / mm, cornea_d: 2 * S.limbus / mm,
        fissure_w: (S.med + S.lat) / mm, aperture_h: (mz(0, true) - mz(0, false)) / mm,
        aperture_max: (tz - bz) / mm, mrd1: (mz(0, true) - S.cz) / mm, mrd2: (S.cz - mz(0, false)) / mm,
        en_en: 2 * (S.cx - S.med) / mm, ex_ex: 2 * (S.cx + S.lat) / mm, ipd: 2 * S.cx / mm,
        canthal_rise: (zLat - zMed) / mm, canthal_tilt_deg: Math.atan2(zLat - zMed, S.lat + S.med) * 180 / Math.PI,
        upper_peak_x: tx / mm, lower_low_x: bx / mm, inner_angle_deg: inA, outer_angle_deg: outA,
        h_to_w: (mz(0, true) - mz(0, false)) / (S.med + S.lat),
        crease_h: S.crease / mm, margin_t: S.margin_t / mm, lid_t: S.lid_t / mm,
        apex_ahead_of_brow: (S.measured.brow_y - (S.cy - S.apex)) / mm, apex_ahead_of_cheek: (S.measured.cheek_y - (S.cy - S.apex)) / mm,
      }, { spokes: spokes });
    });
  }
  await b.close();
  const NO = NORMS;
  for (const nm of faces) {
    console.log('\n' + nm);
    for (const [k, v] of Object.entries(res[nm])) {
      if (typeof v !== 'number') continue;
      const n = NO[k], z = n ? (v - n[0]) / n[1] : null;
      console.log(k.padEnd(20) + v.toFixed(2).padStart(8) + (n ? `   norm ${n[0]} ± ${n[1]}  z ${z >= 0 ? '+' : ''}${z.toFixed(1)}${Math.abs(z) > 1 ? '  FLAG' : ''}` : ''));
    }
  }
  fs.writeFileSync(out, JSON.stringify({ norms: NORMS, faces: res }, null, 1));
})();
