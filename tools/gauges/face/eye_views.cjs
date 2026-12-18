// Close clay views of one eye (the face's left eye, x > 0): front, 3/4 (35 deg), profile (90 deg), from below
// (-25 deg elevation, to read the lower lid's curve round the ball) and from above (+30 deg, the upper lid's), in clay
// and a raking key, orthographic, the camera fixed on the eye's own centre so before and after line up pixel for pixel.
//
//   node tools/gauges/face/eye_views.cjs <face-creator.html> <out dir> [Ranger,...] [settings JSON] [half-size in IPDs]
//
// Writes <out>/<face>-eye.png (one sheet: rows clay and key, columns the five views) and one PNG per panel.
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const [page_, out, facesArg, extra, halfArg] = process.argv.slice(2);
  const faces = (facesArg || 'Ranger').split(','), HALF = +(halfArg || 0.36);
  fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 900, height: 700 } });
  p.on('pageerror', (e) => console.log('page error:', e.message));
  await p.goto('file://' + path.resolve(page_));
  const idle = () => window.__fc && window.__fc.head.geometry.attributes.position && document.getElementById('busy').hidden && (!window.__nt || !__nt.NT.on || __nt.NT.ready);
  await p.waitForFunction(idle, null, { timeout: 600000 });
  for (const nm of faces) {
    await p.click(`button[data-face="${nm}"]`); await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 });
    // (settings may carry "__lidtab": [upper table, lower table], 401 heights over the corner line each, to preview lid
    // curves drawn outside the creator; make the page with tools/face-creator/eye-curves/preview_page.py)
    if (extra && extra !== '-') { await p.evaluate((x) => { const o = JSON.parse(x); if (o.__lidtab) { window.__LIDTAB = o.__lidtab; window.__LIDTAB_ID = Date.now(); delete o.__lidtab; } Object.assign(__fc.P, o); __fc.update(); }, extra); await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 }); }
    await p.waitForTimeout(500);
    const shots = await p.evaluate(async (HALF) => {
      const FC = window.__fc, head = FC.head, scene = head.parent, R = FC.renderer;
      const THREE = await import('https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js');
      // (the page draws the retopologized head in the old head's place when it is on: the views show what the page shows)
      const NTm = window.__nt && __nt.NT.on && __nt.sync() ? __nt.mesh : null, headWas = head.visible;
      if (NTm) { NTm.material = head.material; NTm.onBeforeRender = head.onBeforeRender; NTm.visible = true; head.visible = false; }
      const keep = new Set([NTm || head, ...FC.eyeMeshes]), hidden = [];
      scene.traverse((m) => {
        if (!m.isMesh || !m.visible) return;
        const mat = Array.isArray(m.material) ? m.material[0] : m.material, n = m.geometry.attributes.position ? m.geometry.attributes.position.count : 0;
        const hair = mat === FC.hairCapMat || (mat && mat.alphaMap) || /hair/i.test(m.name || '');
        if (keep.has(m) || (m.userData && m.userData.lash) || (!hair && n > 5000 && n < 20000)) return;      // (the grown lashes stay: apply-lash-strands.py)
        m.visible = false; hidden.push(m);
      });
      function matcap(kind) {
        const c = document.createElement('canvas'); c.width = c.height = 256; const g = c.getContext('2d'), D = g.createImageData(256, 256);
        const L = kind === 'key' ? [-0.55, 0.6, 0.58] : [-0.25, 0.35, 0.9], l = Math.hypot(...L);
        for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
          const nx = (x + 0.5) / 128 - 1, ny = 1 - (y + 0.5) / 128, r2 = nx * nx + ny * ny, k = (y * 256 + x) * 4;
          if (r2 > 1) { D.data[k + 3] = 255; continue; }
          const nz = Math.sqrt(1 - r2), d = Math.max(0, (nx * L[0] + ny * L[1] + nz * L[2]) / l);
          const v = kind === 'key' ? 0.1 + 0.85 * Math.pow(d, 1.6) : 0.28 + 0.55 * d + 0.17 * Math.pow(nz, 3);
          D.data[k] = 255 * v * 0.86; D.data[k + 1] = 255 * v * 0.8; D.data[k + 2] = 255 * v * 0.74; D.data[k + 3] = 255;
        }
        g.putImageData(D, 0, 0); const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
      }
      const mats = { clay: new THREE.MeshMatcapMaterial({ matcap: matcap('clay') }), key: new THREE.MeshMatcapMaterial({ matcap: matcap('key') }) };
      const eyes = FC.eyeMeshes.map((e) => { e.geometry.computeBoundingBox(); const q = new THREE.Vector3(); e.geometry.boundingBox.getCenter(q); return q.applyMatrix4(e.matrixWorld); });
      eyes.sort((a, c) => c.x - a.x);
      const ec = eyes[0], ipd = eyes[0].distanceTo(eyes[1]), half = HALF * ipd;
      const W = 640, H = 480, old = new THREE.Vector2(); R.getSize(old); const oldPR = R.getPixelRatio();
      R.setPixelRatio(1); R.setSize(W, H, false);
      const cam = new THREE.OrthographicCamera(-half * W / H, half * W / H, half, -half, 0.1, 100);
      const views = [['front', 0, 0], ['3q', 35, 0], ['side', 90, 0], ['below', 20, -25], ['above', 20, 30]];
      const outp = {}, bg = scene.background; scene.background = new THREE.Color(0x1d1f24);
      for (const sh of ['clay', 'key', 'tex']) {
        scene.overrideMaterial = mats[sh] || null;      // ('tex': the creator's own materials, for joins that only show in colour)
        for (const [name, az, el] of views) {
          const a = az * Math.PI / 180, e = el * Math.PI / 180;
          cam.position.set(ec.x + 30 * Math.sin(a) * Math.cos(e), ec.y + 30 * Math.sin(e), ec.z + 30 * Math.cos(a) * Math.cos(e)); cam.up.set(0, 1, 0); cam.lookAt(ec);
          R.render(scene, cam); outp[sh + '-' + name] = R.domElement.toDataURL('image/png');
        }
      }
      scene.overrideMaterial = null; scene.background = bg; hidden.forEach((m) => { m.visible = true; });
      if (NTm) { NTm.visible = false; head.visible = headWas; }
      R.setPixelRatio(oldPR); R.setSize(old.x, old.y, false);
      return outp;
    }, HALF);
    const files = [];
    for (const k in shots) { const f = path.join(out, `${nm}-eye-${k}.png`); fs.writeFileSync(f, Buffer.from(shots[k].split(',')[1], 'base64')); files.push(f); }
    console.log(nm, files.length, 'panels');
  }
  await b.close();
})();
