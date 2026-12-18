// Fixed-camera shots of a Face Creator face for the value and tone field study (tools/gauges/face/value_tone_field.py).
//
//   node tools/gauges/face/tone_field_shots.cjs PAGE.html OUT_DIR FACE[,FACE...] [VIEWS] [EXTRA_LAYERS_JSON]
//
// For each face, three layers on the same pixels, the hair hidden, the creator's own light:
//   flat  - uniform skin albedo: no flush, under-eye shade, blotch, texture, freckles, and no makeup. Its value is
//           the form field (the light on the shape) and nothing else.
//   bare  - the face's own skin, makeup off. bare - flat is the skin's own value and tone pattern.
//   made  - the face as its preset paints it. made - bare is the makeup.
// VIEWS: comma list of name=az/el/dist/ty (default front=0/2/26/0.3,q34=35/2/26/0.3,side=90/2/26/0.3).
// Writes OUT_DIR/<face>/<layer>-<view>.png and OUT_DIR/<face>/meta-<view>.json (the pupils' pixel positions, for the
// unit: pupil distance = 63 mm, the same unit as face_flow.py and plane_breaks.py).
// Stage cache: a face whose shots and meta are all newer than PAGE is skipped.
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');

const MAKEUP_OFF = { shadowStrength: 0, smoke: 0, lower: 0, liner: 0, wing: 0, blush: 0, contour: 0, highlight: 0, lipstickAmt: 0, lipGloss: 0 };
const SKIN_FLAT = { flushAmt: 0, noseFlush: 0, coolUnder: 0, freckles: 0, blotch: 0, texture: 0 };
const LAYERS = { flat: Object.assign({}, MAKEUP_OFF, SKIN_FLAT), bare: MAKEUP_OFF, made: {} };

(async () => {
  const [page_, out, faces0, views0, extra0] = process.argv.slice(2);
  Object.assign(LAYERS, extra0 ? JSON.parse(extra0) : {});      // (extra layers, e.g. {"heavy": {"contour": 1.2}}: the preset with these set)
  const faces = faces0.split(',');
  const views = (views0 || 'front=0/2/26/0.3,q34=35/2/26/0.3,side=90/2/26/0.3').split(',').map((v) => { const [n, s] = v.split('='); const [az, el, dist, ty] = s.split('/').map(Number); return { n, cam: { az, el, dist, ty } }; });
  const pm = fs.statSync(page_).mtimeMs;
  const fresh = (f) => fs.existsSync(f) && fs.statSync(f).mtimeMs > pm;
  const todo = faces.filter((fc) => views.some((v) => !fresh(path.join(out, fc, `meta-${v.n}.json`)) || Object.keys(LAYERS).some((k) => !fresh(path.join(out, fc, `${k}-${v.n}.png`)))));
  if (!todo.length) { console.log('all shots cached'); return; }
  const t0 = Date.now();
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 2000, height: 1600 } });
  p.on('pageerror', (e) => console.log('page error:', e.message));
  await p.goto('file://' + path.resolve(page_));
  const idle = () => window.__fc && window.__fc.head.geometry.attributes.position && document.getElementById('busy').hidden;
  await p.waitForFunction(idle, null, { timeout: 600000 });
  console.log('page ready', ((Date.now() - t0) / 1000).toFixed(1), 's');
  for (const face of todo) {
    const dir = path.join(out, face); fs.mkdirSync(dir, { recursive: true });
    await p.click(`button[data-face="${face}"]`); await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 });
    const base = await p.evaluate(() => JSON.stringify(window.__fc.P));
    fs.writeFileSync(path.join(dir, 'P.json'), base);
    for (const k of Object.keys(LAYERS)) {
      await p.evaluate(([b0, s]) => { Object.assign(__fc.P, JSON.parse(b0), s); __fc.update(); }, [base, LAYERS[k]]);
      await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 });
      await p.evaluate(() => { const FC = window.__fc, keep = new Set([FC.head, ...FC.eyeMeshes]);
        FC.head.parent.traverse((m) => { if (!m.isMesh || keep.has(m)) return; const mat = [].concat(m.material)[0];
          if (m === FC.hairMesh || mat === FC.hairCapMat || (mat && (mat.alphaMap || mat.isShaderMaterial)) || /hair/i.test(m.name || '')) m.visible = false; }); });
      for (const v of views) {
        await p.evaluate((c) => { __fc.VIEWS._shot = c; __fc.setView('_shot', true); }, v.cam);
        await p.waitForTimeout(1500);
        const shot = path.join(dir, `${k}-${v.n}.png`);
        await p.locator('#gl').screenshot({ path: shot });
        if (k === 'flat') {
          const meta = await p.evaluate(() => { const FC = window.__fc, cv = FC.renderer.domElement, r = cv.getBoundingClientRect();
            FC.camera.updateMatrixWorld();
            const pts = FC.eyeMeshes.filter((m) => m.geometry).map((m) => { m.geometry.computeBoundingSphere(); const v = m.geometry.boundingSphere.center.clone().applyMatrix4(m.matrixWorld); v.project(FC.camera);
              return [(v.x + 1) / 2 * r.width, (1 - v.y) / 2 * r.height]; });
            return { eyes: pts, canvas: [r.width, r.height] }; });
          meta.view = v; fs.writeFileSync(path.join(dir, `meta-${v.n}.json`), JSON.stringify(meta));
        }
        console.log(face, k, v.n, ((Date.now() - t0) / 1000).toFixed(1), 's');
      }
    }
  }
  await b.close();
})();
