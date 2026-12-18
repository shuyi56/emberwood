// Close-ups of one Face Creator eye (front, 3/4 from the temporal side, from slightly above) with the creator's own
// materials and lights, plus the eye's painted texture, for the sclera gauge (sclera_gauge.py).
//
//   node tools/gauges/face/render_eye.cjs <face-creator.html> <out dir> [Face]
//
// Writes <out>/<face>-front.png, -q34.png, -down.png (900 x 700, fov 2.4 deg) and <face>-tex.png. Headless Chromium.
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const [page_, out, face] = process.argv.slice(2);
  fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 900, height: 700 } });
  p.on('pageerror', (e) => console.log('page error:', e.message));
  await p.goto('file://' + path.resolve(page_));
  const idle = () => window.__fc && window.__fc.head.geometry.attributes.position && document.getElementById('busy').hidden;
  await p.waitForFunction(idle, null, { timeout: 600000 });
  if (face) { await p.click(`button[data-face="${face}"]`); await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 }); }
  await p.waitForTimeout(800);
  const res = await p.evaluate(async () => {
    const FC = window.__fc, R = FC.renderer, scene = FC.head.parent;
    const THREE = await import('https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js');
    const out = {};
    // texture
    const tex = FC.eyeMeshes[0].material.map.image; out.tex = tex.toDataURL('image/png');
    out.mat = (({roughness, clearcoat, clearcoatRoughness, ior, specularIntensity}) => ({roughness, clearcoat, clearcoatRoughness, ior, specularIntensity}))(FC.eyeMeshes[0].material);
    const e = FC.eyeMeshes[0]; e.geometry.computeBoundingBox(); const c = new THREE.Vector3(); e.geometry.boundingBox.getCenter(c);
    const sz = new THREE.Vector3(); e.geometry.boundingBox.getSize(sz); out.size = sz.toArray(); out.c = c.toArray();
    const cam = FC.camera, ctl = FC.controls; ctl.enabled = false;
    const views = { front: [0, 0, 1], q34: [0.6, 0, 0.8], down: [0, 0.35, 0.94] };
    const W = 900, H = 700; out.shots = {};
    const fov0 = cam.fov;
    for (const [k, d] of Object.entries(views)) {
      const dist = sz.x * 3.2; const dir = new THREE.Vector3(...d).normalize();
      const s = c.x > 0 ? 1 : -1; dir.x *= s;
      cam.position.copy(c).addScaledVector(dir, dist * 8); cam.fov = 2.4; cam.updateProjectionMatrix(); cam.lookAt(c);
      R.render(scene, cam); out.shots[k] = R.domElement.toDataURL('image/png');
    }
    cam.fov = fov0; cam.updateProjectionMatrix();
    return out;
  });
  fs.writeFileSync(path.join(out, (face||'default') + '-tex.png'), Buffer.from(res.tex.split(',')[1], 'base64'));
  for (const [k, v] of Object.entries(res.shots)) fs.writeFileSync(path.join(out, (face||'default') + '-' + k + '.png'), Buffer.from(v.split(',')[1], 'base64'));
  delete res.tex; delete res.shots; console.log(JSON.stringify(res));
  await b.close();
})();
