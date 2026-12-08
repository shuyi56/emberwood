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
  const p = await b.newPage({ viewport: { width: 1000, height: 1000 }, deviceScaleFactor: +(process.env.SCALE || 1) });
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
  // LOOK='{"scatter":3}' overrides the baked asset's look for this render (to try lighting without baking again)
  if (process.env.LOOK) await p.evaluate(([s, l]) => { const el = document.getElementById('groom-asset-' + s); const A = JSON.parse(el.textContent); Object.assign(A.look, JSON.parse(l)); el.textContent = JSON.stringify(A); }, [style, process.env.LOOK]);
  // HAIR_TONE=#7e4c34 sets the hair's colour (the mannequin renders use the Ranger's, render.py FILL_SRGB)
  await p.evaluate(([s, tone]) => { __fc.P.hairStyle = s; if (tone) __fc.P.hairTone = tone; __fc.update(); __hairFidelity.set('strands'); __hairFidelity.body(false); }, [style, process.env.HAIR_TONE || '']);
  await p.waitForFunction(s => __hairFidelity.built[s], style, { timeout: 300000 });
  await p.waitForFunction(() => !(__fc.P.skinLayers > 0) || __skin.B.done, null, { timeout: 900000 });
  // VIEWS_EXTRA='{"back":{"az":180,"el":4,"dist":44,"ty":0.3}}' adds camera views (the creator has no back view)
  if (process.env.VIEWS_EXTRA) await p.evaluate(x => Object.assign(__fc.VIEWS, JSON.parse(x)), process.env.VIEWS_EXTRA);
  for (const v of views) {
    await p.evaluate(v => __fc.setView(v, true), v);
    await p.waitForTimeout(2500);
    await p.locator('#gl').screenshot({ path: path.join(out, `${style}-${v}.png`) });
    console.log('wrote', `${style}-${v}.png`);
  }
  await b.close();
})();
