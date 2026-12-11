const { chromium } = require('playwright'); const path = require('path'); const fs = require('fs');
(async () => { const [page, out, face] = process.argv.slice(2); const b = await chromium.launch({ args: ['--use-angle=swiftshader','--enable-unsafe-swiftshader'] }); const p = await b.newPage({ viewport: { width: 320, height: 240 } });
p.on('pageerror', e => console.log('pageerror', e.message)); p.on('console', m => { if (m.type() === 'warning' && /surround/.test(m.text())) console.log(m.text()); }); await p.addInitScript(() => { window.__BL_DUMP = 1; }); const idle = () => document.getElementById('busy').hidden;
await p.goto('file://' + path.resolve(page)); await p.waitForFunction(idle, null, { timeout: 600000 });
await p.locator('[data-face="' + face + '"]').click(); await p.waitForTimeout(800); await p.waitForFunction(idle, null, { timeout: 600000 }); await p.waitForTimeout(2000);
const r = await p.evaluate(() => { const g = __fc.head.geometry; return { n: __BL_POST.n, base: __BL_POST.pos, lash: __BL_LASH, S: __BL_POST.S, v: Array.from(g.attributes.position.array), f: Array.from(g.index.array), HH: (typeof HH !== 'undefined' ? HH : 8.6) }; });
fs.writeFileSync(out, JSON.stringify(r)); console.log('ok', r.n, r.v.length / 3); await b.close(); })();
