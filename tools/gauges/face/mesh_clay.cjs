// Clay views of one eye of a mesh dump (the generated eye region, or any geo.json with nt {v, f} and eyes).
//   node tools/gauges/face/mesh_clay.cjs GEO.json OUT.png [side 1|-1] [half-size mm] [mid]      (mid: centre on the face's midline, for both eyes; use a half-size of about 60)
// Five views in one row: front, 3/4, side, from below, from above. Flat grey, one key light and a sky fill, no
// textures: for judging form. Page units are turned to mm (219 / 8.6).
const fs = require('fs');
const { chromium } = require('playwright');
(async () => {
  const [geo, out, sideArg, halfArg, midArg] = process.argv.slice(2); const mid = midArg === 'mid';
  const side = +(sideArg || 1), half = +(halfArg || 24);
  const d = JSON.parse(fs.readFileSync(geo, 'utf8'));
  const b = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 2000, height: 400 } });
  p.on('pageerror', (e) => console.log('page error', e.message));
  await p.setContent('<canvas id="c" width="2000" height="400"></canvas><script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"}}</script>');
  await p.addScriptTag({ type: 'module', content: 'import * as THREE from "three"; window.THREE = THREE;' });
  await p.waitForFunction(() => window.THREE, null, { timeout: 60000 });
  await p.evaluate(({ d, side, half, mid }) => {
    const T = window.THREE, K = 219 / 8.6, r = new T.WebGLRenderer({ canvas: document.getElementById('c'), antialias: true, preserveDrawingBuffer: true });
    r.setClearColor(0x8a8680); const sc = new T.Scene();
    const mk = (v, f, col) => { const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(new Float32Array(v.map((x) => x * K)), 3)); g.setIndex(f); g.computeVertexNormals(); const m = new T.Mesh(g, new T.MeshStandardMaterial({ color: col, roughness: 0.85, side: T.DoubleSide })); sc.add(m); return m; };
    mk(d.nt.v, d.nt.f, 0xb8b0a6); let c = null;
    d.eyes.forEach((e) => { const m = mk(e.v, e.f, 0xd8d4cc); m.geometry.computeBoundingSphere(); const s = m.geometry.boundingSphere.center; if (Math.sign(s.x) === side) c = s.clone(); });
    sc.add(new T.HemisphereLight(0xffffff, 0x5a544c, 0.9)); const key = new T.DirectionalLight(0xffffff, 2.2); sc.add(key);
    const views = [[0, 0], [-40 * side, 0], [80 * side, 0], [0, -40], [0, 40]], tgt = c.clone().add(new T.Vector3(0, 0, 8)); if (mid) tgt.x = 0;
    r.setScissorTest(true);
    views.forEach(([yaw, pitch], i) => {
      const cam = new T.OrthographicCamera(-half, half, half, -half, 1, 1000), ya = yaw * Math.PI / 180, pa = pitch * Math.PI / 180;
      const dir = new T.Vector3(Math.sin(ya) * Math.cos(pa), Math.sin(pa), Math.cos(ya) * Math.cos(pa));
      cam.position.copy(tgt).addScaledVector(dir, 300); cam.lookAt(tgt);
      key.position.copy(tgt).add(new T.Vector3(-120 * side, 220, 260));
      r.setViewport(i * 400, 0, 400, 400); r.setScissor(i * 400, 0, 400, 400); r.render(sc, cam);
    });
  }, { d: { nt: d.nt, eyes: d.eyes }, side, half, mid });
  const url = await p.evaluate(() => document.getElementById('c').toDataURL('image/png'));
  fs.writeFileSync(out, Buffer.from(url.split(',')[1], 'base64')); console.log('wrote', out);
  await b.close();
})();
