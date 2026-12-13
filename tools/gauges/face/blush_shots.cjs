// Fixed-camera shots of a Face Creator face for the blush blend: the hair hidden, the creator's own light, one shot
// per view per variant, so before and after land on the same pixels.
//
//   node tools/gauges/face/blush_shots.cjs PAGE.html OUT_DIR FACE VARIANTS_JSON [VIEWS]
//
// VARIANTS_JSON: {"name": {settings...}, ...} applied over the face (e.g. {"bare": {"blush": 0}, "blush": {}}).
// VIEWS: comma list of name=az/el/dist/ty (default front=0/2/17/0.43,q34=35/2/17/0.43). Writes OUT_DIR/<variant>-<view>.png.
// A shot already on disk with a newer mtime than PAGE is skipped (the stage cache: the page is the input).
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const [page_, out, face, varJ, views0] = process.argv.slice(2);
  const variants = JSON.parse(varJ);
  const views = (views0 || 'front=0/2/17/0.43,q34=35/2/17/0.43').split(',').map((v) => { const [n, s] = v.split('='); const [az, el, dist, ty] = s.split('/').map(Number); return { n, cam: { az, el, dist, ty } }; });
  fs.mkdirSync(out, { recursive: true });
  const pm = fs.statSync(page_).mtimeMs;
  const todo = Object.keys(variants).filter((k) => views.some((v) => { const f = path.join(out, `${k}-${v.n}.png`); return !fs.existsSync(f) || fs.statSync(f).mtimeMs < pm; }));
  if (!todo.length) { console.log('all shots cached'); return; }
  const t0 = Date.now();
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 1000, height: 800 } });
  p.on('pageerror', (e) => console.log('page error:', e.message));
  await p.goto('file://' + path.resolve(page_));
  const idle = () => window.__fc && window.__fc.head.geometry.attributes.position && document.getElementById('busy').hidden;
  await p.waitForFunction(idle, null, { timeout: 600000 });
  await p.click(`button[data-face="${face}"]`); await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 });
  console.log('page ready', ((Date.now() - t0) / 1000).toFixed(1), 's');
  const base = await p.evaluate(() => JSON.stringify(window.__fc.P));
  for (const k of todo) {
    await p.evaluate(([b0, s]) => { Object.assign(__fc.P, JSON.parse(b0), s); __fc.update(); }, [base, variants[k]]);
    await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 });
    await p.evaluate(() => { const FC = window.__fc, keep = new Set([FC.head, ...FC.eyeMeshes]);
      FC.head.parent.traverse((m) => { if (!m.isMesh || keep.has(m)) return; const mat = [].concat(m.material)[0];
        if (m === FC.hairMesh || mat === FC.hairCapMat || (mat && (mat.alphaMap || mat.isShaderMaterial)) || /hair/i.test(m.name || '')) m.visible = false; }); });
    for (const v of views) {
      await p.evaluate((c) => { __fc.VIEWS._shot = c; __fc.setView('_shot', true); }, v.cam);
      await p.waitForTimeout(1500);
      await p.locator('#gl').screenshot({ path: path.join(out, `${k}-${v.n}.png`) });
      console.log(k, v.n, ((Date.now() - t0) / 1000).toFixed(1), 's');
    }
  }
  await b.close();
})();
