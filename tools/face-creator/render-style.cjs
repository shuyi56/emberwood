// Renders one hairstyle of the face creator from fixed cameras, for comparing it with a Blender groom.
// usage: node render-style.cjs <face-creator.html> <out dir> <style> [face preset] [views] [size]
//   views: comma list of name:az (degrees as the Blender views: 0 the front, 270 her left side), default
//   front:0,front34L:315,sideL:270,back34L:225,back:180
// Writes OUT/<style>-<view>.png and OUT/<style>.json (build time, mesh count).
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const [page, out, style, face, viewsArg, sizeArg] = process.argv.slice(2);
  const size = +(sizeArg || 700);
  const views = (viewsArg || 'front:0,front34L:315,sideL:270,back34L:225,back:180').split(',').map(v => v.split(':'));
  fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: size, height: size } });
  p.on('pageerror', e => console.log('pageerror:', e.message));
  await p.goto('file://' + path.resolve(page));
  await p.waitForFunction(() => document.getElementById('busy').hidden, null, { timeout: 300000 });
  if (face) {
    await p.locator(`[data-face="${face}"]`).first().click();
    await p.waitForTimeout(500);
    await p.waitForFunction(() => document.getElementById('busy').hidden, null, { timeout: 300000 });
  }
  const t0 = Date.now();
  const info = await p.evaluate(style => {
    if (!__fc.HAIR_STYLES[style]) return { error: 'no style ' + style };
    __fc.P.hairStyle = style; try { __fc.update(); } catch (e) { return { error: String(e.stack).slice(0, 1500) }; }
    let n = 0; __fc.renderer.info.reset();
    return { ok: true, name: __fc.HAIR_STYLES[style].name };
  }, style);
  await p.waitForTimeout(300);
  await p.waitForFunction(() => document.getElementById('busy').hidden, null, { timeout: 300000 });
  info.build_s = (Date.now() - t0) / 1000;
  // the view alone, square: the panels stay where they are and the shot is of the canvas
  await p.setViewportSize({ width: size * 2, height: size });
  await p.evaluate(() => window.dispatchEvent(new Event('resize')));
  console.log(JSON.stringify(info));
  for (const [name, az] of views) {
    await p.evaluate(az => {
      __fc.VIEWS.__shot = { az: az, el: 2, dist: 28, ty: 0.42 };
      __fc.setView('__shot', true);
    }, +az);
    await p.waitForTimeout(400);
    await p.locator('#gl').screenshot({ path: path.join(out, `${style}-${name}.png`) });
  }
  info.meshes = await p.evaluate(() => { let n = 0; __fc.hairMesh.parent.traverse(m => { if (m.isMesh) n++; }); return n; });
  fs.writeFileSync(path.join(out, style + '.json'), JSON.stringify(info, null, 1));
  console.log(JSON.stringify(info));
  await b.close();
})();
