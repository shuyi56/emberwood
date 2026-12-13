// The creator's skin paint per vertex (John 2026-12-11: Blender is the single source of truth; the Blender head is the
// creator's own head, so its paint is the creator's own, read at each vertex, with no transfer between meshes).
// Writes the colour map (the skin's albedo canvas, sRGB) as PNG and every skin vertex's uv, for blender/face/guide_paint.py.
//   node tools/face-creator/export-skin-paint.cjs <face-creator.html> <out dir> [face] [settings JSON]
// The default settings JSON is BARE: no makeup and no painted lashes (the project's bare-face render rule), brows kept.
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const [page, out, face, extra] = process.argv.slice(2);
  const BARE = { skinDensity: 0 /* (Blender applies its own: skin_density.py) */, shadowStrength: 0, shadowInner: 0, smoke: 0, lower: 0, liner: 0, wing: 0, lipstickAmt: 0, lipGloss: 0, blush: 0, contour: 0, highlight: 0, lashUp: 0, lashLow: 0, lashLen: 0 }; fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 320, height: 240 } });
  p.on('pageerror', e => { console.log('pageerror:', e.message); process.exit(1); });
  await p.goto('file://' + path.resolve(page));
  const idle = () => document.getElementById('busy').hidden;
  await p.waitForFunction(idle, null, { timeout: 300000 });
  if (face) { await p.click(`button[data-face="${face}"]`); await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 300000 }); }
  await p.evaluate(S => { Object.assign(__fc.P, S); __fc.update(); }, extra ? JSON.parse(extra) : BARE); await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 300000 });
  const r = await p.evaluate(() => {
    const m = __fc.head.material, g = __fc.head.geometry, ch = m.map.channel || 0, uv = g.attributes[ch ? 'uv' + ch : 'uv'];
    return { png: m.map.image.toDataURL('image/png'), flipY: m.map.flipY, n: uv.count, uv: Array.from(uv.array, v => Math.round(v * 1e6) / 1e6) };
  });
  fs.writeFileSync(path.join(out, 'skin_map.png'), Buffer.from(r.png.split(',')[1], 'base64'));
  fs.writeFileSync(path.join(out, 'skin_uv.json'), JSON.stringify({ n: r.n, flipY: r.flipY, uv: r.uv }));
  console.log('skin map and', r.n, 'uvs, flipY', r.flipY); await b.close();
})();
