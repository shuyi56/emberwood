// Time what a Face Creator slider drag costs, slider by slider, and where the time goes (Chrome's CPU profiler).
//
//   node tools/face-creator/profile-sliders.cjs <face-creator.html> <out dir> [keys,comma,separated] [steps]
//
// For each slider: the page's update() (what schedule() runs once the drag pauses) at `steps` new values across the
// slider's range (new values each time, so no cached build is reused), and the frame drawn after it. Writes
// <out>/sliders.json (per slider: update ms per step, median, render ms) and <out>/profile.json (self time by
// function over all the timed updates, top 60) and <out>/profile-total.json (time including callees, top 80) and prints the ranking. Mesh sliders (MESH_KEYS) rebuild the head;
// the others only repaint.
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const [page, out, keysArg, stepsArg] = process.argv.slice(2);
  const steps = +(stepsArg || 3);
  fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
    proxy: process.env.HTTPS_PROXY ? { server: process.env.HTTPS_PROXY } : undefined });
  const p = await b.newPage({ viewport: { width: 1300, height: 1000 } });
  p.on('pageerror', (e) => { console.log('pageerror:', e.message); });
  await p.goto('file://' + path.resolve(page));
  await p.waitForFunction(() => document.getElementById('busy').hidden && window.__skin, null, { timeout: 900000 });
  await p.waitForTimeout(2000);
  const sliders = await p.evaluate(() => Array.from(document.querySelectorAll('input[type=range]')).map((i) => ({
    key: i.id.slice(3), min: +i.min, max: +i.max, step: +i.step, tab: i.closest('.tabpane').id.slice(5) })));
  const want = keysArg ? keysArg.split(',') : sliders.filter((s) => s.tab === 'shape' || ['open', 'tilt', 'innerAngle', 'innerRun', 'archFull'].includes(s.key)).map((s) => s.key);
  const cdp = await p.context().newCDPSession(p);
  await cdp.send('Profiler.enable'); await cdp.send('Profiler.setSamplingInterval', { interval: 200 });
  await cdp.send('Profiler.start');
  const res = {};
  for (const key of want) {
    const s = sliders.find((x) => x.key === key); if (!s) continue;
    res[key] = await p.evaluate(([s, steps]) => {
      const F = window.__fc, P = F.P, v0 = P[s.key], times = [], rend = [];
      for (let k = 1; k <= steps; k++) {
        let v = s.min + (s.max - s.min) * (0.2 + 0.6 * k / (steps + 1));
        v = Math.round(v / s.step) * s.step; if (v === P[s.key]) v += s.step;
        P[s.key] = v;
        const t = performance.now(); window.__deferHair = true; F.update(); window.__deferHair = false; times.push(performance.now() - t);
        const r = performance.now(); F.renderer.render(F.renderer.__scene || window.__skin.scene || F.head.parent, F.camera); rend.push(performance.now() - r);
      }
      P[s.key] = v0; window.__deferHair = true; F.update(); window.__deferHair = false;
      const med = times.slice().sort((a, b) => a - b)[times.length >> 1];
      return { update_ms: times.map((x) => Math.round(x)), median_ms: Math.round(med), render_ms: rend.map((x) => Math.round(x)) };
    }, [s, steps]);
    console.log(key.padEnd(14), JSON.stringify(res[key]));
  }
  const { profile } = await cdp.send('Profiler.stop');
  // self time by function (sample counts x interval)
  const byId = new Map(profile.nodes.map((n) => [n.id, n])), self = new Map();
  const dt = profile.timeDeltas; let i = 0;
  for (const id of profile.samples) {
    const n = byId.get(id), f = n.callFrame, name = (f.functionName || '(anon)') + ':' + f.lineNumber;
    self.set(name, (self.get(name) || 0) + (dt[i++] || 0) / 1000);
  }
  // total time by function: every function on a sample's stack, counted once per sample
  const parent = new Map(); profile.nodes.forEach((n) => (n.children || []).forEach((c) => parent.set(c, n.id)));
  const total = new Map(); i = 0;
  for (const id of profile.samples) {
    const d = (dt[i++] || 0) / 1000, seen = new Set();
    for (let q = id; q !== undefined; q = parent.get(q)) { const f = byId.get(q).callFrame, name = (f.functionName || '(anon)') + ':' + f.lineNumber; if (!seen.has(name)) { seen.add(name); total.set(name, (total.get(name) || 0) + d); } }
  }
  const tot = [...total.entries()].sort((a, b) => b[1] - a[1]).slice(0, 80).map(([k, v]) => ({ fn: k, total_ms: Math.round(v) }));
  fs.writeFileSync(path.join(out, 'profile-total.json'), JSON.stringify(tot, null, 1));
  const top = [...self.entries()].sort((a, b) => b[1] - a[1]).slice(0, 60).map(([k, v]) => ({ fn: k, self_ms: Math.round(v) }));
  fs.writeFileSync(path.join(out, 'sliders.json'), JSON.stringify(res, null, 1));
  fs.writeFileSync(path.join(out, 'profile.json'), JSON.stringify(top, null, 1));
  console.log('--- total time (all timed updates):'); tot.slice(0, 45).forEach((t) => console.log(String(t.total_ms).padStart(8), t.fn));
  console.log('--- self time (all timed updates):'); top.slice(0, 30).forEach((t) => console.log(String(t.self_ms).padStart(8), t.fn));
  await b.close();
})();
