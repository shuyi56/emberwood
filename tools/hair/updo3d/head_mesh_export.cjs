// The face creator's own skin as a mesh (every vertex and the triangle index), in the hair's frame and units (head
// heights; x across, y back, z up from the chin). rq_hair_export.cjs keeps every 5th point and no triangles, which is
// enough for a collider and not for a head to draw: the jaw and face came out as loose points (b07).
// usage: node head_mesh_export.cjs <face-creator.html> <out.json.gz> [head preset]
const { chromium } = require('playwright');
const zlib = require('zlib'), fs = require('fs'), path = require('path');
(async () => {
  const [page, out, face] = process.argv.slice(2);
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 320, height: 240 } });
  p.on('pageerror', e => { console.log('pageerror:', e.message); process.exit(1); });
  await p.goto('file://' + path.resolve(page));
  await p.waitForFunction(() => document.getElementById('busy').hidden, null, { timeout: 300000 });
  if (face) {
    await p.locator(`[data-face="${face}"]`).click();
    await p.waitForTimeout(500);
    await p.waitForFunction(() => document.getElementById('busy').hidden, null, { timeout: 300000 });
  }
  const head = await p.evaluate(() => {
    const HH = 8.6, q = v => Math.round(v * 1e5) / 1e5, frame = __fc.hairMesh.parent;
    let root = frame; while (root.parent) root = root.parent;
    root.updateMatrixWorld(true);
    const inv = frame.matrixWorld.clone().invert(), parts = [];
    root.traverse(m => {
      if (!(m.isMesh && m.visible && m.material && m.material.type === 'MeshPhysicalMaterial' && m.geometry.attributes.position) || m === __fc.hairMesh) return;      // skin, ears, eyes (the creator's hair is the Standard and Basic meshes)
      const g = m.geometry, P = g.attributes.position, e = inv.clone().multiply(m.matrixWorld).elements, o = { name: m.name || '', mat: m.material.type, p: [], f: [] };
      for (let i = 0; i < P.count; i++) {
        const x = P.getX(i), y = P.getY(i), z = P.getZ(i);
        const X = e[0] * x + e[4] * y + e[8] * z + e[12], Y = e[1] * x + e[5] * y + e[9] * z + e[13], Z = e[2] * x + e[6] * y + e[10] * z + e[14];
        o.p.push(q(X / HH), q(-Z / HH), q(Y / HH));
      }
      if (g.index) o.f = Array.from(g.index.array); else for (let i = 0; i < P.count; i++) o.f.push(i);
      parts.push(o);
    });
    return parts;
  });
  fs.writeFileSync(out, zlib.gzipSync(JSON.stringify({ parts: head }), { level: 9 }));
  for (const o of head) console.log(o.name, o.mat, o.p.length / 3, 'points', o.f.length / 3, 'triangles');
  await b.close();
})();
