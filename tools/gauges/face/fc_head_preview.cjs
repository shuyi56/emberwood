// The Face Creator's own skin render (Warden) with a generated head (eye_region.py / eye_mould.py geo.json) drawn in place of
// its retopologized head; new points take the page's attributes (uv, skin zones, margin) from the nearest old point.
//   node tools/gauges/face/fc_head_preview.cjs face-creator.html GEO.json OUTDIR [front,three,profile,eyes,eyes34,below]
// EXPERIMENTAL preview: the painted brows and the lashes still follow the old head.
const { chromium } = require('playwright'); const path = require('path'), fs = require('fs');
(async () => {
  const [page_, geo, out] = process.argv.slice(2); fs.mkdirSync(out, { recursive: true }); const G = JSON.parse(fs.readFileSync(geo, 'utf8'));
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 1000, height: 1000 } }); p.on('pageerror', (e) => console.log('page error:', e.message));
  await p.goto('file://' + path.resolve(page_));
  const idle = () => window.__fc && window.__fc.head.geometry.attributes.position && document.getElementById('busy').hidden && (!window.__nt || !__nt.NT.on || __nt.NT.ready);
  await p.waitForFunction(idle, null, { timeout: 600000 });
  await p.click('button[data-face="Warden"]'); await p.waitForTimeout(500); await p.waitForFunction(idle, null, { timeout: 600000 });
  await p.waitForTimeout(800);
  const info = await p.evaluate(async ([G, process_mat]) => {
    const THREE = await import('https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js');
    __nt.sync(); const m = __nt.mesh, g0 = m.geometry, n0 = g0.attributes.position.count, P0 = g0.attributes.position.array;
    const V = new Float32Array(G.nt.v), n = V.length / 3, F = G.nt.f;
    // each new point takes the page's attributes of the nearest point of the page's own head (a grid of 1 page unit cells)
    const cell = 0.25, grid = new Map(), key = (x, y, z) => Math.floor(x / cell) + ',' + Math.floor(y / cell) + ',' + Math.floor(z / cell);
    for (let i = 0; i < n0; i++) { const k = key(P0[3 * i], P0[3 * i + 1], P0[3 * i + 2]); if (!grid.has(k)) grid.set(k, []); grid.get(k).push(i); }
    const near = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      if (i < n0) { near[i] = i; continue; }
      const x = V[3 * i], y = V[3 * i + 1], z = V[3 * i + 2]; let best = -1, bd = 1e9;
      for (let R = 1; R <= 6 && best < 0; R++) for (let a = -R; a <= R; a++) for (let b2 = -R; b2 <= R; b2++) for (let c = -R; c <= R; c++) {
        const L = grid.get((Math.floor(x / cell) + a) + ',' + (Math.floor(y / cell) + b2) + ',' + (Math.floor(z / cell) + c)); if (!L) continue;
        for (const j of L) { const d = (P0[3 * j] - x) ** 2 + (P0[3 * j + 1] - y) ** 2 + (P0[3 * j + 2] - z) ** 2; if (d < bd) { bd = d; best = j; } }
      }
      near[i] = best < 0 ? 0 : best;
    }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(V, 3));
    for (const k of Object.keys(g0.attributes)) {
      if (k === 'position' || k === 'normal') continue; const A = g0.attributes[k], s = A.itemSize, src = A.array, dst = new src.constructor(n * s);
      for (let i = 0; i < n; i++) for (let q = 0; q < s; q++) dst[i * s + q] = src[near[i] * s + q];
      if (k === 'skinRest') for (let i = n0; i < n; i++) for (let q = 0; q < 3; q++) dst[i * 3 + q] = V[i * 3 + q];      // (new points rest where they are)
      g.setAttribute(k, new THREE.BufferAttribute(dst, s, A.normalized));
    }
    g.setIndex(F); g.computeVertexNormals(); g.computeBoundingSphere(); g.computeBoundingBox(); const nm = new THREE.Mesh(g, process_mat === 'normal' ? new THREE.MeshNormalMaterial() : __fc.head.material); nm.onBeforeRender = __fc.head.onBeforeRender; m.parent.add(nm); m.visible = false; window.__NEW = nm;
    // the eyeballs where the build put them
    __fc.eyeMeshes.forEach((em, k) => { const e = G.eyes[k]; if (e && e.v.length === em.geometry.attributes.position.array.length) { em.geometry.attributes.position.array.set(e.v); em.geometry.attributes.position.needsUpdate = true; em.geometry.computeBoundingSphere(); } });
    return { n0, n, faces: F.length / 3 };
  }, [G, process.env.MAT || '']);
  console.log(JSON.stringify(info));
  const only = process.argv[5]; const views0 = { front: [0, 4, 34, 0.5], three: [35, 6, 34, 0.5], profile: [88, 3, 34, 0.5], eyes: [0, 3, 13, 0.53], eyes34: [35, 3, 13, 0.53], below: [10, -25, 14, 0.53] };
  const views = only ? Object.fromEntries(Object.entries(views0).filter(([k]) => only.split(',').includes(k))) : views0; for (const [k, v] of Object.entries(views)) {
    await p.evaluate((v) => {
      const FC = __fc; FC.head.visible = false; __nt.mesh.visible = false; window.__NEW.visible = true;
      FC.VIEWS.tmp = { az: v[0], el: v[1], dist: v[2], ty: v[3] }; FC.setView('tmp', true);
    }, v);
    await p.waitForTimeout(1500); const cv = await p.$('canvas'); await cv.screenshot({ path: `${out}/${k}.png` });
  }
  await b.close();
})();
