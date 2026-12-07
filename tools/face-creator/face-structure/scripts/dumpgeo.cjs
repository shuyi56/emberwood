const { chromium } = require('playwright'); const path = require('path'); const fs = require('fs');
(async () => {
  const [page_, out] = process.argv.slice(2);
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 400, height: 300 } });
  p.on('pageerror', (e) => console.log('page error:', e.message));
  await p.goto('file://' + path.resolve(page_));
  const idle = () => window.__fc && window.__fc.head.geometry.attributes.position && document.getElementById('busy').hidden;
  await p.waitForFunction(idle, null, { timeout: 600000 });
  await p.click('button[data-face="Warden"]'); await p.waitForTimeout(500);
  await p.waitForFunction(idle, null, { timeout: 600000 }); await p.waitForTimeout(1000);
  const r = await p.evaluate(() => { var g = __fc.head.geometry; return { P: Array.from(g.attributes.position.array), I: Array.from(g.index.array), N: Array.from(g.attributes.normal.array) }; });
  fs.writeFileSync(out, JSON.stringify(r)); await b.close();
})();
