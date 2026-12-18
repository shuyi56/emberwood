// Before/after check for Face Creator speed work: the same slider moves on two copies of the page, timed, and every
// output the page builds hashed (head, ears, eyes and hair geometry, the face, eye and mask textures) so a speedup can
// be shown to give the same head bit for bit.
//
//   node tools/face-creator/compare-sliders.cjs <before.html> <after.html> <out dir> [keys,comma,separated] [steps]
//
// A move runs what the page runs when a drag pauses (schedule): update() with the hair deferred, then update() again
// for the hair if the head moved it. Writes <out>/compare.json (per slider and step: ms before, ms after, which
// outputs differ) and prints a table. Run with NODE_PATH=$(npm root -g).
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const PAINT = ['irisSize', 'gazeX', 'vessels', 'browArch', 'lipLines', 'freckles', 'skinLayers', 'texture'];
async function run(b, page, keys, steps) {
  const ctx = await b.newContext({ viewport: { width: 1300, height: 1000 } }), p = await ctx.newPage();      // (own storage: no paint kept by the other page)
  p.on('pageerror', (e) => console.log('pageerror:', e.message));
  await p.goto('file://' + path.resolve(page));
  await p.waitForFunction(() => document.getElementById('busy').hidden && window.__skin, null, { timeout: 900000 });
  await p.waitForTimeout(1500);
  await p.evaluate(() => {
    window.__hashOut = function () {
      const F = window.__fc, S = window.__skin, out = {};
      function h(arr) {      // FNV-1a over the bytes, with the length
        const u = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength); let x = 0x811c9dc5 | 0;
        for (let i = 0; i < u.length; i++) x = Math.imul(x ^ u[i], 16777619);
        return u.length + ':' + (x >>> 0).toString(16);
      }
      function geo(g) { return g ? Object.keys(g.attributes).sort().map((k) => k + '=' + h(g.attributes[k].array)).join(',') + (g.index ? ',i=' + h(g.index.array) : '') : '-'; }
      function cv(c) { if (!c || !c.getContext) return '-'; return h(c.getContext('2d').getImageData(0, 0, c.width, c.height).data); }
      out.head = geo(F.head.geometry);
      out.ears = S.ears.map((m) => geo(m.geometry)).join('|');
      out.eyes = F.eyeMeshes.map((m) => geo(m.geometry)).join('|');
      out.hair = geo(F.hairMesh.geometry);
      out.face = cv(S.face); out.mask = cv(S.mask);
      out.eyeTex = F.eyeMeshes.map((m) => cv(m.material.map && m.material.map.image)).join('|');
      return out;
    };
  });
  const sliders = await p.evaluate(() => Array.from(document.querySelectorAll('input[type=range]')).map((i) => ({
    key: i.id.slice(3), min: +i.min, max: +i.max, step: +i.step, tab: i.closest('.tabpane').id.slice(5) })));
  const want = keys ? keys.split(',') : sliders.filter((s) => s.tab === 'shape' || ['open', 'tilt', 'innerAngle', 'innerRun', 'archFull', 'peakPos', 'outerAngle'].includes(s.key) || PAINT.includes(s.key)).map((s) => s.key);
  const res = {};
  for (const key of want) {
    const s = sliders.find((x) => x.key === key); if (!s) continue;
    res[key] = await p.evaluate(([s, steps]) => {
      const F = window.__fc, P = F.P, v0 = P[s.key], rows = [];
      function move() {
        const t = performance.now();
        window.__deferHair = true; F.state.hairPending = false; F.update(); window.__deferHair = false;
        const t1 = performance.now(); let hair = 0;
        if (F.state.hairPending) { F.update(); hair = performance.now() - t1; }
        return { ms: Math.round(performance.now() - t), hair_ms: Math.round(hair) };
      }
      for (let k = 1; k <= steps; k++) {
        let v = s.min + (s.max - s.min) * (0.2 + 0.6 * k / (steps + 1));
        v = Math.round(v / s.step) * s.step; if (v === P[s.key]) v += s.step;
        P[s.key] = v;
        const r = move(); r.v = v; r.out = window.__hashOut(); rows.push(r);
      }
      P[s.key] = v0; move();
      return rows;
    }, [s, steps]);
    console.log(path.basename(page).padEnd(24), key.padEnd(12), res[key].map((r) => r.ms + 'ms').join(' '));
  }
  await ctx.close();
  return res;
}
(async () => {
  const [before, after, out, keys, stepsArg] = process.argv.slice(2);
  const steps = +(stepsArg || 2);
  fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
    proxy: process.env.HTTPS_PROXY ? { server: process.env.HTTPS_PROXY } : undefined });
  const A = await run(b, before, keys, steps), B = await run(b, after, keys, steps);
  await b.close();
  const rows = [];
  for (const key of Object.keys(A)) {
    A[key].forEach((a, k) => {
      const c = B[key] && B[key][k]; if (!c) return;
      const diff = Object.keys(a.out).filter((o) => a.out[o] !== c.out[o]);
      rows.push({ key, v: a.v, before_ms: a.ms, after_ms: c.ms, before_hair_ms: a.hair_ms, after_hair_ms: c.hair_ms, differs: diff });
    });
  }
  fs.writeFileSync(path.join(out, 'compare.json'), JSON.stringify(rows, null, 1));
  console.log('\nslider        value     before ms  after ms  outputs that differ');
  rows.forEach((r) => console.log(r.key.padEnd(13), String(r.v).slice(0, 8).padEnd(9), String(r.before_ms).padStart(9), String(r.after_ms).padStart(9), ' ', r.differs.join(',') || 'none (identical)'));
})();
