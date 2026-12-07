// creator screenshots: node shoot2.cjs PAGE OUTPREFIX clay|tex hair|nohair
const { chromium } = require('playwright'); const path = require('path');
(async () => {
  const [page_, out, mode, hair] = process.argv.slice(2);
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 900, height: 900 }, deviceScaleFactor: 1 });
  p.on('pageerror', (e) => console.log('page error:', e.message));
  await p.goto('file://' + path.resolve(page_));
  const idle = () => window.__fc && window.__fc.head.geometry.attributes.position && document.getElementById('busy').hidden;
  await p.waitForFunction(idle, null, { timeout: 600000 });
  await p.click('button[data-face="Warden"]'); await p.waitForTimeout(500);
  await p.waitForFunction(idle, null, { timeout: 600000 }); await p.waitForTimeout(1500);
  await p.evaluate(([mode, hair]) => {
    if (mode === 'clay') __skin.U.skinDebug.value = 2;
    if (hair === 'nohair') { __fc.hairMesh.visible = false; __fc.scene && 0; __fc.head.parent.traverse(function (o) { if (o !== __fc.head && o.material && (o.material === __fc.hairCapMat || (o.name || '').match(/hair|brow|lash/i))) o.visible = o.name && o.name.match(/brow|lash/i) ? o.visible : false; }); }
    __fc.VIEWS.back = { az: 180, el: 4, dist: 26, ty: 0.45 }; __fc.VIEWS.side = { az: 90, el: 2, dist: 26, ty: 0.45 };
    __fc.VIEWS.ear = { az: 70, el: 2, dist: 13, ty: 0.42 }; __fc.VIEWS.tq = { az: 35, el: 2, dist: 24, ty: 0.45 }; __fc.VIEWS.fr = { az: 0, el: 2, dist: 24, ty: 0.45 };
  }, [mode, hair]);
  const cv = await p.$('canvas');
  for (const v of ['fr', 'tq', 'side', 'back', 'ear', 'eyes']) {
    await p.evaluate((v) => __fc.setView(v, true), v); await p.waitForTimeout(1500);
    await cv.screenshot({ path: `${out}-${v}.png` });
  }
  await b.close();
})();
