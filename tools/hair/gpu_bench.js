// GPU test for the Face Creator's strand renderers (John 2026-12-14, "test my iPad gpu"). Added to a copy of the page
// by tools/hair/gpu_bench.py. It reports the GPU the browser names, WebGL 2 and WebGPU support, the texture limits and
// float-texture extensions the coverage renderer uses, then turns the head and times three ways of drawing it:
// the coverage renderer (smooth), the one-pass strand path (speckled) and the page's own sculpted hair (plain).
// Two timings each: frames per second as the browser presents them (capped at the display's refresh rate), and the
// time of one draw with the GPU made to finish it (a 1-pixel read-back after the draw).
(function () {
  // (#quick in the address: 1 s a pass, for checking the page where the GPU is a software renderer and a frame takes a minute)
  const QUICK = location.hash === '#quick', SECONDS = QUICK ? 1 : 6, MAX_FRAMES = QUICK ? 3 : 150, WARM_MS = 700, WARM_MIN = 2, SYNC_DRAWS = QUICK ? 2 : 8, STEP_DEG = 3;
  const box = document.createElement('div');
  box.style.cssText = 'position:fixed;left:8px;right:8px;top:8px;z-index:99999;background:#fffdf8;border:1px solid #b9a98f;border-radius:10px;padding:12px 14px;font:14px/1.45 -apple-system,system-ui,sans-serif;color:#2a2420;box-shadow:0 4px 18px rgba(0,0,0,.25);max-height:70vh;overflow:auto';
  box.innerHTML = '<b>Hair GPU test</b> <span id="gb-status">waiting for the page...</span><pre id="gb-out" style="white-space:pre-wrap;font:12px/1.4 ui-monospace,Menlo,monospace;margin:8px 0;user-select:text;-webkit-user-select:text"></pre>' +
    '<button id="gb-copy" type="button" disabled style="font:inherit;padding:8px 14px;border-radius:8px;border:1px solid #8c4a3c;background:#a8574a;color:#fff">Copy results</button> ' +
    '<button id="gb-again" type="button" disabled style="font:inherit;padding:8px 14px;border-radius:8px;border:1px solid #b9a98f;background:#fff">Run again</button> ' +
    '<button id="gb-hide" type="button" style="font:inherit;padding:8px 14px;border-radius:8px;border:1px solid #b9a98f;background:#fff">Hide</button> <span id="gb-copied"></span>';
  document.body.appendChild(box);
  const $ = id => document.getElementById(id), status = t => { $('gb-status').textContent = t; };
  let lines = [];
  const say = t => { lines.push(t); $('gb-out').textContent = lines.join('\n'); };
  $('gb-hide').onclick = () => { box.style.display = 'none'; };
  $('gb-copy').onclick = () => {
    const text = lines.join('\n'), done = ok => { $('gb-copied').textContent = ok ? 'Copied.' : 'Select the text above and copy it.'; };
    try { navigator.clipboard.writeText(text).then(() => done(true), () => done(false)); } catch (e) { done(false); }
  };
  const raf = () => new Promise(r => requestAnimationFrame(r)), sleep = ms => new Promise(r => setTimeout(r, ms));
  const med = a => { const s = a.slice().sort((x, y) => x - y); return s[s.length >> 1]; };
  const pct = (a, p) => { const s = a.slice().sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };

  function device() {
    const fc = window.__fc, R = fc.renderer, gl = R.getContext(), dbg = gl.getExtension('WEBGL_debug_renderer_info');
    const ext = n => (gl.getExtension(n) ? 'yes' : 'no');
    say('Hair GPU test, ' + new Date().toISOString());
    say('user agent: ' + navigator.userAgent);
    say('GPU: ' + (dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) + ' (' + gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) + ')' : gl.getParameter(gl.RENDERER) + ' (not unmasked)'));
    say('WebGL: ' + gl.getParameter(gl.VERSION) + (R.capabilities.isWebGL2 ? '' : ' (WebGL 1: the coverage renderer needs 2)'));
    say('max texture ' + gl.getParameter(gl.MAX_TEXTURE_SIZE) + ', max 3D texture ' + (R.capabilities.isWebGL2 ? gl.getParameter(gl.MAX_3D_TEXTURE_SIZE) : 'none') +
      ', max draw buffers ' + (R.capabilities.isWebGL2 ? gl.getParameter(gl.MAX_DRAW_BUFFERS) : 1) + ', max vertex textures ' + gl.getParameter(gl.MAX_VERTEX_TEXTURE_IMAGE_UNITS));
    say('float targets: EXT_color_buffer_float ' + ext('EXT_color_buffer_float') + ', EXT_color_buffer_half_float ' + ext('EXT_color_buffer_half_float') +
      ', OES_texture_float_linear ' + ext('OES_texture_float_linear') + ', EXT_float_blend ' + ext('EXT_float_blend'));
    say('canvas ' + R.domElement.width + ' x ' + R.domElement.height + ' device pixels, pixel ratio ' + R.getPixelRatio() + ' (screen ' + window.devicePixelRatio + '), cores ' + (navigator.hardwareConcurrency || '?') + ', memory ' + (navigator.deviceMemory || '?') + ' GB');
  }
  async function webgpu() {
    if (!navigator.gpu) { say('WebGPU: not offered by this browser'); return; }
    try { const a = await navigator.gpu.requestAdapter(); if (!a) { say('WebGPU: offered, no adapter'); return; }
      const i = a.info || (a.requestAdapterInfo ? await a.requestAdapterInfo() : {});
      say('WebGPU: yes (' + [i.vendor, i.architecture, i.device, i.description].filter(Boolean).join(' ') + '), max texture ' + a.limits.maxTextureDimension2D + ', max buffer ' + Math.round(a.limits.maxBufferSize / 1048576) + ' MB');
    } catch (e) { say('WebGPU: offered, adapter request failed (' + e.message + ')'); }
  }
  // one way of drawing, timed while the head turns
  async function phase(name, setup) {
    const fc = window.__fc, hf = window.__hairFidelity, R = fc.renderer, gl = R.getContext();
    status('timing: ' + name + '...'); setup(); await sleep(400);
    let az = 30; const turn = () => { az += STEP_DEG; fc.VIEWS._bench = { az: az, el: 5, dist: 44, ty: 0.15 }; fc.setView('_bench', true); if (hf.oitWhileMoving) hf.oitWhileMoving(true); };
    const gaps = []; let last = 0, n = 0; const t0 = performance.now();
    // (the first frames of a pass compile its shaders: leave out the first 0.7 s of frames, and at least 2)
    while (n < WARM_MIN || (performance.now() - t0 < SECONDS * 1000 + WARM_MS && gaps.length < MAX_FRAMES)) { turn(); const t = await raf(); if (n >= WARM_MIN && t - t0 > WARM_MS && last) gaps.push(t - last); last = t; n++; if (QUICK && gaps.length >= MAX_FRAMES) break; }
    let sc = fc.hairMesh; while (sc.parent) sc = sc.parent;
    const px = new Uint8Array(4), draws = [];
    for (let i = 0; i < SYNC_DRAWS && (i < 2 || performance.now() - t0 < 6 * SECONDS * 1000); i++) {
      turn(); const a = performance.now(); R.render(sc, fc.camera); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); draws.push(performance.now() - a); }
    R.info.autoReset = false; R.info.reset(); turn(); R.render(sc, fc.camera); const tri = R.info.render.triangles; R.info.autoReset = true;   // (all of one draw's passes: the last pass alone is the full-screen blend)
    say(name + ': ' + (gaps.length ? (1000 / med(gaps)).toFixed(1) + ' fps (median frame ' + med(gaps).toFixed(1) + ' ms, slowest 5% ' + pct(gaps, 0.95).toFixed(1) + ' ms, ' + gaps.length + ' frames)' : 'too few frames to time') +
      '; one finished draw ' + med(draws).toFixed(1) + ' ms' + (draws.length > 2 ? ' (first ' + draws[0].toFixed(1) + ')' : '') + '; ' + tri.toLocaleString() + ' triangles in one draw');
  }
  async function run() {
    $('gb-copy').disabled = $('gb-again').disabled = true; lines = []; $('gb-copied').textContent = '';
    const fc = window.__fc, hf = window.__hairFidelity;
    try {
      device(); await webgpu();
      status('building the ponytail groom...');
      fc.P.hairStyle = 'ponytail'; const h = document.getElementById('sel-hair'); if (h) h.value = 'ponytail'; fc.update(); hf.set('strands');
      const t0 = performance.now();
      while (!(hf.built.ponytail && document.getElementById('busy').hidden)) { await sleep(100); if (performance.now() - t0 > 120000) throw new Error('the groom did not build in 2 minutes'); }
      const b = hf.built.ponytail;
      say('groom: low ponytail r63c, ' + b.segs.toLocaleString() + ' segments' + (b.vol ? ', density volume ' + b.vol.n.join(' x ') : '') + ', built in ' + ((performance.now() - t0) / 1000).toFixed(1) + ' s');
      for (let i = 0; i < 6; i++) await raf();
      await phase('smooth (coverage renderer)', () => { hf.set('strands'); hf.oit(true); });
      await phase('speckled (one-pass strands)', () => { hf.set('strands'); hf.oit(false); });
      await phase('plain page (sculpted hair, no strands)', () => { hf.oit(false); hf.set('creator'); });
      hf.set('strands'); hf.oit(true);
      const err = fc.renderer.getContext().getError(); if (err) say('WebGL error flag after the run: ' + err);
      status('done. Copy the results and paste them into the project chat.');
    } catch (e) { say('FAILED: ' + e.message); status('failed'); }
    $('gb-copy').disabled = $('gb-again').disabled = false; window.__benchDone = true;
  }
  $('gb-again').onclick = run;
  window.addEventListener('error', e => say('page error: ' + e.message));
  (function wait() { if (window.__fc && window.__hairFidelity && document.getElementById('busy').hidden) run(); else setTimeout(wait, 300); })();
})();
