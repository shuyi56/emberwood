// Coverage lab: the Face Creator's two strand renderers side by side, per hair colour, from fixed cameras.
//
//   node tools/hair/coverage_lab.cjs PAGE.html OUT_DIR [key=value ...]
//
//   style=ponytail  tones=name:#hex,...  views=profile,back  modes=fast,oit,cov  size=640  scale=1  flags=name:json;...  js=...
//
// Modes: fast (the one-pass strand level of detail), oit (the coverage renderer), cov (its coverage buffer, white =
// fully covered), wsum (the blend's summed weight over the covered share: white where the weights are the true
// transmittances), solid (the coverage renderer with every hair opaque). `flags` are window globals set before the
// draw (the page's diagnostic switches, e.g. flags=__oitEdges:[1,2,4,8]); `js` is run in the page once the groom is
// built (b is the built style), for one-off experiments.
// scale: the device pixel ratio. A fast shot at scale=4, averaged down 4 x 4, is the reference for the coverage
// renderer: the one-pass path's keep-or-drop is exact in the mean (stochastic transparency), so many samples of it
// converge on the ordered blend.
// The page's animation frames are stepped by hand, so each picture is exactly one draw (the coverage renderer takes
// tens of seconds a frame in the software renderer), read back from the canvas in the same turn.
// Cached: OUT_DIR/<sha of the page + the shot's own settings>.png; a shot is drawn only when one of those changes.
// Writes OUT_DIR/index.json: [{tone, hex, view, mode, file, ms, cached}].
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path'), crypto = require('crypto');
const PRESET = {
  front: { az: 0, el: 4, dist: 44, ty: 0.15 }, three: { az: 40, el: 6, dist: 44, ty: 0.15 },
  profile: { az: 90, el: 3, dist: 44, ty: 0.15 }, back3q: { az: 140, el: 6, dist: 44, ty: 0.15 },
  back: { az: 180, el: 4, dist: 44, ty: 0.15 }, tail: { az: 120, el: 2, dist: 26, ty: -0.15 },
};
// Test tones (sRGB albedo as the page's "Hair colour" takes it). Not a palette: five spread over the value range.
const TONES = { black: '#16110f', darkbrown: '#3a2619', ginger: '#a85a2a', blonde: '#c8a46c', grey: '#9c9a96' };
(async () => {
  const [page, out, ...rest] = process.argv.slice(2);
  const A = Object.fromEntries(rest.map(s => { const i = s.indexOf('='); return [s.slice(0, i), s.slice(i + 1)]; }));
  const style = A.style || 'ponytail', size = +(A.size || 640), scale = +(A.scale || 1);
  const tones = A.tones ? Object.fromEntries(A.tones.split(',').map(s => s.split(':'))) : TONES;
  const views = (A.views || 'profile,back').split(','), modes = (A.modes || 'fast,oit,cov').split(',');
  const flags = A.flags || '', js = A.js || '';
  fs.mkdirSync(out, { recursive: true });
  const st = fs.statSync(page), pageKey = crypto.createHash('sha1').update(fs.readFileSync(page)).digest('hex').slice(0, 12);
  const jobs = [];
  for (const [tone, hex] of Object.entries(tones)) for (const view of views) for (const mode of modes) {
    const key = crypto.createHash('sha1').update([pageKey, style, hex, view, mode, size, scale, flags, js].join('|')).digest('hex').slice(0, 16);
    jobs.push({ tone, hex, view, mode, file: path.join(out, `${tone}-${view}-${mode}-${key}.png`) });
  }
  const todo = jobs.filter(j => !fs.existsSync(j.file));
  jobs.forEach(j => { j.cached = !todo.includes(j); });
  console.log(`page ${pageKey} (${(st.size / 1e6).toFixed(1)} MB): ${jobs.length} shots, ${todo.length} to draw`);
  if (todo.length) {
    const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
    const p = await b.newPage({ viewport: { width: size + 420, height: size + 200 }, deviceScaleFactor: scale });
    p.on('pageerror', e => console.log('pageerror:', e.message));
    await p.addInitScript(() => {
      let q = []; window.requestAnimationFrame = f => { q.push(f); return q.length; };
      window.__step = () => { const r = q; q = []; r.forEach(f => f(performance.now())); };
    });
    const t0 = Date.now();
    await p.goto('file://' + path.resolve(page));
    const pump = async ready => { for (let i = 0; i < 20000; i++) { if (await p.evaluate(ready)) return; await p.evaluate(() => window.__step()); await p.waitForTimeout(30); } throw new Error('page did not settle'); };
    await pump(() => !!(window.__fc && window.__hairFidelity && document.getElementById('busy').hidden));
    await p.evaluate(() => window.__hairFidelity.oit(false));
    await p.evaluate(s => { __fc.P.hairStyle = s; const h = document.getElementById('sel-hair'); if (h) h.value = s; __fc.update(); __hairFidelity.set('strands'); }, style);
    for (let i = 0; i < 40; i++) { await p.evaluate(() => window.__step()); await p.waitForTimeout(50); }
    await pump(() => !!(document.getElementById('busy').hidden && window.__hairFidelity.built[__fc.P.hairStyle]));
    console.log(`loaded in ${((Date.now() - t0) / 1000).toFixed(1)} s; canvas`, await p.evaluate(() => [__fc.renderer.domElement.width, __fc.renderer.domElement.height]));
    if (js) await p.evaluate(({ js, style }) => new Function('b', js)(window.__hairFidelity.built[style]), { js, style });
    let lastTone = null, lastView = null;
    for (const j of todo) {
      if (j.hex !== lastTone) {
        await p.evaluate(h => { __fc.P.hairTone = h; __fc.update(); }, j.hex);
        for (let i = 0; i < 30; i++) { await p.evaluate(() => window.__step()); await p.waitForTimeout(40); }
        await pump(() => document.getElementById('busy').hidden);
        lastTone = j.hex; lastView = null;
      }
      if (j.view !== lastView) {
        let cam = PRESET[j.view];
        if (j.view.includes('=')) { const [az, el, dist, ty] = j.view.split('=')[1].split('/').map(Number); cam = { az, el, dist, ty }; }
        await p.evaluate(c => { __fc.VIEWS._shot = c; __fc.setView('_shot', true); window.__step(); }, cam);
        await p.waitForTimeout(260); lastView = j.view;                       // (past the coverage renderer's settle time)
      }
      const t = Date.now();
      const url = await p.evaluate(({ mode, flags }) => {
        window.__oitDbg = mode === 'cov' ? 1 : mode === 'wsum' ? 2 : 0; window.__oitSolid = mode === 'solid' ? 1 : 0;
        if (flags) flags.split(';').forEach(s => { const i = s.indexOf(':'); window[s.slice(0, i)] = JSON.parse(s.slice(i + 1)); });
        window.__hairFidelity.oit(mode !== 'fast'); window.__step();
        if (mode === 'fast') return __fc.renderer.domElement.toDataURL('image/png');
      }, { mode: j.mode, flags }) || (await p.waitForTimeout(260),                 // (the coverage renderer draws once the camera has been still for its settle time)
        await p.evaluate(() => { __fc.controls.dispatchEvent({ type: 'change' }); window.__step(); return __fc.renderer.domElement.toDataURL('image/png'); }));
      fs.writeFileSync(j.file, Buffer.from(url.split(',')[1], 'base64'));
      j.ms = Date.now() - t; console.log(path.basename(j.file), j.ms, 'ms');
      await p.evaluate(() => { window.__hairFidelity.oit(false); window.__oitDbg = 0; window.__oitSolid = 0; });
    }
    await b.close();
  }
  fs.writeFileSync(path.join(out, 'index.json'), JSON.stringify(jobs, null, 1));
})();
