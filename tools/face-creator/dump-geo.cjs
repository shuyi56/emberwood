// The head's and eyeballs' geometry as the page builds them (page units, three.js axes: x across, y up, z front), and
// the lid rings of each eye's carved block: the head's vertex index of every loop from the block's outer border in to
// the wet line and the sac behind it. tools/solvers/face/lid_seat.py and tools/gauges/face/lid_standoff.py read it.
//
//   node tools/face-creator/dump-geo.cjs <face-creator.html> <out dir> [face preset] [settings JSON]
//
// Writes <out>/geo.json: {head: {v, f}, nt: {v, f} (the retopologized head the page draws, when it is on), eyes: [{v, f}], rings: [{side, nb, nSkin, lash, rim, wet, sac, vi: [[...] per loop]}], P}
// and <out>/front.png.
const { chromium } = require('playwright'); const fs = require('fs'), path = require('path');
(async () => {
  const [page, out, face, extra] = process.argv.slice(2); fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1300, height: 1000 } });
  p.on('pageerror', (e) => console.log('pageerror', e.message));
  const src = fs.readFileSync(page, 'utf8'), hook = 'var SOCK = P.socket ? buildSockets(';
  if (!src.includes(hook)) throw new Error('the page has no socket build to read the rings from');
  const tmp = path.join(path.dirname(path.resolve(page)), '.dump_geo_' + process.pid + '.html'); fs.writeFileSync(tmp, src.replace(hook, 'var SOCK = window.__SOCK = P.socket ? buildSockets('));
  process.on('exit', () => { try { fs.unlinkSync(tmp); } catch (e) { } });
  await p.goto('file://' + tmp);
  const idle = () => document.getElementById('busy').hidden && window.__skin && (!window.__nt || !__nt.NT.on || __nt.NT.ready);
  await p.waitForFunction(idle, null, { timeout: 900000 });
  await p.evaluate((f) => document.querySelector(`[data-face="${f}"]`).click(), face || 'Warden'); await p.waitForTimeout(500);
  await p.waitForFunction(idle, null, { timeout: 900000 });
  if (extra) { await p.evaluate((x) => { Object.assign(__fc.P, JSON.parse(x)); __fc.update(); }, extra); await p.waitForTimeout(500); await p.waitForFunction(idle, null, { timeout: 900000 }); }
  await p.waitForTimeout(1500);
  await p.locator('#gl').screenshot({ path: path.join(out, 'front.png') });
  const d = await p.evaluate(() => {
    const S = __skin;
    function mesh(m) { m.updateWorldMatrix(true, false); const g = m.geometry.clone(); g.applyMatrix4(m.matrixWorld); return { v: Array.from(g.attributes.position.array), f: g.index ? Array.from(g.index.array) : null }; }
    const rings = (window.__SOCK ? window.__SOCK.parts : []).map((pt) => {
      const inf = pt.C.info, nb = inf.nb, vi = [];
      for (let rr = 0; rr * nb < inf.cap; rr++) { const a = []; for (let j = 0; j < nb; j++) a.push(pt.vi(rr * nb + j)); vi.push(a); }
      return { side: pt.side, nb, nSkin: inf.nSkin, lash: inf.lash / nb, rim: inf.rim / nb, wet: inf.wet / nb, sac: inf.sac / nb, vi };
    });
    const ga = S.head.geometry.attributes, at = (k) => ga[k] ? Array.from(ga[k].array) : null;
    const nt = window.__nt && __nt.NT.on && __nt.sync() ? (() => { const g = __nt.mesh.geometry; return { v: Array.from(g.attributes.position.array), f: Array.from(g.index.array) }; })() : null;      // (the retopologized head the page draws, in the old head's frame)
    return { head: mesh(S.head), nt, eyes: S.eyes.map(mesh), rings, eyepatch: at("_eyepatch"), marg: at("aMarg"), P: __fc.P };
  });
  fs.writeFileSync(path.join(out, 'geo.json'), JSON.stringify(d));
  console.log('head', d.head.v.length / 3, 'nt', d.nt ? d.nt.v.length / 3 : null, 'eyes', d.eyes.map((e) => e.v.length / 3), 'rings', d.rings.map((r) => [r.side, r.nb, r.vi.length, r.lash, r.wet, r.sac]));
  await b.close();
})();
