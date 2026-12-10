// Dump a creator face's whole skin (positions and triangles, scene units) after optional parameter overrides, to
// measure a change before it goes into a preset.   node dump_face.cjs face-creator.html OUT.json FACE '{"lipLower":1.3}'
const { chromium } = require('playwright'); const path = require('path'); const fs = require('fs');
(async () => {
  const [page, out, face, over] = process.argv.slice(2);
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 320, height: 240 } });
  p.on('pageerror', e => console.log('pageerror:', e.message));
  await p.goto('file://' + path.resolve(page));
  const idle = () => document.getElementById('busy').hidden;
  await p.waitForFunction(idle, null, { timeout: 600000 });
  if (face) { await p.locator(`[data-face="${face}"]`).click(); await p.waitForTimeout(500); await p.waitForFunction(idle, null, { timeout: 600000 }); }
  if (over) { await p.evaluate(o => { Object.assign(__fc.P, JSON.parse(o)); __fc.update(); }, over); await p.waitForTimeout(500); await p.waitForFunction(idle, null, { timeout: 600000 }); }
  const r = await p.evaluate(() => {
    let root = __fc.head; while (root.parent) root = root.parent; root.updateMatrixWorld(true);
    const g = __fc.head.geometry, P = g.attributes.position, e = __fc.head.matrixWorld.elements, v = [];
    for (let i = 0; i < P.count; i++) { const x = P.getX(i), y = P.getY(i), z = P.getZ(i);
      v.push(e[0]*x+e[4]*y+e[8]*z+e[12], e[1]*x+e[5]*y+e[9]*z+e[13], e[2]*x+e[6]*y+e[10]*z+e[14]); }
    return { v, f: g.index ? Array.from(g.index.array) : null, P: Object.assign({}, __fc.P) };
  });
  fs.writeFileSync(out, JSON.stringify(r)); console.log('ok', r.v.length / 3, r.P.lipUpper, r.P.lipLower);
  await b.close();
})();
