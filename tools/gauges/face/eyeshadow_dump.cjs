// The eyeshadow gauge's first stage: dump the painted face texture round one eye, bare and with each variant, with the
// socket's landmarks under every pixel, so eyeshadow_ramp.py can measure the shade's placement, falloff and value
// against the researched numbers (docs/faces/brow-study.md).
//
//   node tools/gauges/face/eyeshadow_dump.cjs PAGE.html OUT_DIR FACE VARIANTS_JSON
//
// VARIANTS_JSON: {"name": {settings...}} applied over the face; a "bare" variant (shadowStrength 0) is always added.
// Writes OUT_DIR/<variant>.bin (uint8 RGB crop) and OUT_DIR/meta.json (crop box, mm per pixel, and per pixel u, dz,
// the lash line, the brow's lower edge and the up component of the head's normal at 1.5 mm). The page is read as
// given; the gauge adds one line exposing the paint's functions to a private copy. A variant already on disk and newer
// than PAGE is skipped (the stage cache: the page is the input).
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path'), os = require('os');
(async () => {
  const [page_, out, face, varJ] = process.argv.slice(2);
  const variants = Object.assign({ bare: { shadowStrength: 0 } }, JSON.parse(varJ || '{}'));
  fs.mkdirSync(out, { recursive: true });
  const pm = fs.statSync(page_).mtimeMs, fresh = (f) => fs.existsSync(f) && fs.statSync(f).mtimeMs > pm;
  const todo = Object.keys(variants).filter((k) => !fresh(path.join(out, k + '.bin')));
  if (!todo.length && fresh(path.join(out, 'meta.json'))) { console.log('all variants cached'); return; }
  const t0 = Date.now();
  let s = fs.readFileSync(page_, 'utf8');
  const a = 'window.__fc = {';
  if (s.split(a).length !== 2) throw new Error('anchor window.__fc not found once');
  s = s.replace(a, 'window.__es = { washAt: washAt, lidTop: lidTop, lidBot: lidBot, browCentre: browCentre, state: state, fctx: fctx, P: P, ' +
    'blushNormals: blushNormals, blushNormalAt: blushNormalAt, K: { RX: RX, HH: HH, TPX: TPX, TW: TW, TH: TH, PXU: PXU } };\n' + a);
  const tmp = path.join(os.tmpdir(), 'eyeshadow-gauge-' + process.pid + '.html'); fs.writeFileSync(tmp, s);
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 900, height: 700 } });
  p.on('pageerror', (e) => console.log('page error:', e.message));
  await p.goto('file://' + tmp);
  const idle = () => window.__fc && window.__fc.head.geometry.attributes.position && document.getElementById('busy').hidden;
  await p.waitForFunction(idle, null, { timeout: 600000 });
  await p.click(`button[data-face="${face}"]`); await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 });
  console.log('page ready', ((Date.now() - t0) / 1000).toFixed(1), 's');
  const base = await p.evaluate(() => JSON.stringify(window.__fc.P));
  // the crop and the landmarks (from the face as loaded: the variants change paint, not the shape)
  const meta = await p.evaluate(() => {
    const X = window.__es, K = X.K, P = X.P, E = X.state.eyes.find((e) => e.s > 0);
    const texX = (xm) => (xm / K.HH + 0.5) * K.TPX, texY = (zm) => (1 - zm / K.HH) * K.TPX;
    const x0 = Math.floor(texX(E.ox - 1.9 * K.RX * E.k)), x1 = Math.ceil(texX(E.ox + 1.9 * K.RX * E.k));
    const y0 = Math.floor(texY(E.ez + 1.5)), y1 = Math.ceil(texY(E.oz - 0.7 * E.k));
    const W = x1 - x0, H = y1 - y0, n = W * H, U = [], DZ = [], T = [], BR = [], NY = [];
    const BN = X.blushNormals(X.state.geoVersion), v = [0, 0, 1];
    for (let yy = y0; yy < y1; yy++) for (let xx = x0; xx < x1; xx++) {
      const xm = (xx + 0.5) / K.PXU - K.HH / 2, zm = (K.TPX - (yy + 0.5)) / K.PXU;
      const u = (xm - E.ox) * E.s / (K.RX * E.k), dz = (zm - E.oz) / E.k - u * K.RX * P.tilt;
      U.push(+u.toFixed(4)); DZ.push(+dz.toFixed(4)); T.push(+X.lidTop(Math.max(-1, Math.min(1, u))).toFixed(4));
      const ub = (xm - E.x) * E.s / K.RX, cr = X.browCentre(ub);
      BR.push(+(((E.ez + cr[0] - cr[1] + ub * K.RX * P.tilt) - E.oz) / E.k - u * K.RX * P.tilt).toFixed(4));      // (the brow's lower edge, in the wash's dz)
      NY.push(BN && BN.ok ? +X.blushNormalAt(BN, xx, yy, v, BN.nf)[1].toFixed(4) : 0);
    }
    return { x0, y0, W, H, k: E.k, mmPerPx: K.HH * 27 / K.TPX, eyeWidthU: 2 * K.RX * E.k, unitMM: 27, U, DZ, T, BR, NY, P: { shadow: P.shadow, skinTone: P.skinTone, browColor: P.browColor, hairTone: P.hairTone, shadowStrength: P.shadowStrength, smoke: P.smoke } };
  });
  for (const k of todo) {
    await p.evaluate(([b0, s]) => { Object.assign(__fc.P, JSON.parse(b0), s); __fc.update(); }, [base, variants[k]]);
    await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 });
    const rgb = await p.evaluate(([x0, y0, W, H]) => { const d = window.__es.fctx.getImageData(x0, y0, W, H).data, o = [];      // (the canvas, not paintFace's ImageData: a cached paint is put straight on the canvas)
      for (let i = 0; i < W * H * 4; i += 4) o.push(d[i], d[i + 1], d[i + 2]); return o; }, [meta.x0, meta.y0, meta.W, meta.H]);
    fs.writeFileSync(path.join(out, k + '.bin'), Buffer.from(Uint8Array.from(rgb)));
    console.log(k, ((Date.now() - t0) / 1000).toFixed(1), 's');
  }
  meta.variants = variants;
  fs.writeFileSync(path.join(out, 'meta.json'), JSON.stringify(meta));
  await b.close(); fs.unlinkSync(tmp);
})();
