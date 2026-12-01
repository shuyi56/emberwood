// Render a baked groom in the Face Creator's own page, as the creator draws it (the hair fidelity mode's strands).
//   node tools/face-creator/render-groom.cjs <page.html> <style> <out dir> <face preset> <view> [view ...]
// <page.html> is the creator with the groom baked in (apply-hair-fidelity.py IN.html OUT.html STYLE=asset.json). The
// views are the creator's own (front, three, profile, eyes, lips). Writes <out dir>/<style>-<view>.png (the canvas).
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const [page, style, out, face, ...views] = process.argv.slice(2);
  fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1000, height: 1000 }, deviceScaleFactor: 1 });
  p.on('pageerror', e => { console.log('pageerror:', e.message); process.exit(1); });
  p.on('console', m => { if (m.type() === 'error') console.log(m.text()); });
  await p.goto('file://' + path.resolve(page));
  await p.waitForFunction(() => document.getElementById('busy').hidden && window.__skin, null, { timeout: 900000 });
  if (face) {
    await p.evaluate(f => document.querySelector(`[data-face="${f}"]`).click(), face);
    await p.waitForTimeout(500);
    await p.waitForFunction(() => document.getElementById('busy').hidden, null, { timeout: 900000 });
  }
  await p.waitForFunction(() => window.__hairFidelity, null, { timeout: 60000 });
  await p.evaluate(s => { __fc.P.hairStyle = s; __fc.update(); __hairFidelity.set('strands'); __hairFidelity.body(false); }, style);
  await p.waitForFunction(s => __hairFidelity.built[s], style, { timeout: 300000 });
  await p.waitForFunction(() => !(__fc.P.skinLayers > 0) || __skin.B.done, null, { timeout: 900000 });
  for (const v of views) {
    await p.evaluate(v => __fc.setView(v, true), v);
    await p.waitForTimeout(2500);
    await p.locator('#gl').screenshot({ path: path.join(out, `${style}-${v}.png`) });
    console.log('wrote', `${style}-${v}.png`);
  }
  await b.close();
})();
