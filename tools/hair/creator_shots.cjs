// Shots of a groom in the Face Creator's hair fidelity mode (the page made by apply-hair-fidelity.py), from fixed
// cameras, so a before and an after can be laid side by side (the shots the hair threads have been sending John).
//
//   node tools/hair/creator_shots.cjs PAGE.html OUT_PREFIX STYLE [FACE] [MODE] [VIEWS]
//
// MODE: strands (default) | creator | lod0 ... ; VIEWS: comma list of name=az/el/dist/ty or a preset name
// (front, three, profile, back3q, back, drape, close3q, closeback). Writes OUT_PREFIX-<view>.png at 900 x 900.
const { chromium } = require('playwright');
const path = require('path');
const PRESET = {
  front: { az: 0, el: 4, dist: 44, ty: 0.15 }, three: { az: 40, el: 6, dist: 44, ty: 0.15 },
  profile: { az: 90, el: 3, dist: 44, ty: 0.15 }, back3q: { az: 140, el: 6, dist: 44, ty: 0.15 },
  back: { az: 180, el: 4, dist: 44, ty: 0.15 }, drape: { az: 35, el: 10, dist: 62, ty: -0.25 },
  close3q: { az: 50, el: 4, dist: 24, ty: 0.3 }, closeback: { az: 160, el: 2, dist: 26, ty: 0.05 },
};
(async () => {
  const [page, prefix, style, face, mode0, views0] = process.argv.slice(2);
  const mode = mode0 || 'strands';
  const views = (views0 || 'front,three,profile,back3q,back').split(',');
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1300, height: 950 }, deviceScaleFactor: +(process.env.SCALE || 1) });   // SCALE=2: supersampled (scale the shot down to average sub-pixel hair)
  p.on('pageerror', e => console.log('pageerror:', e.message));
  await p.goto('file://' + path.resolve(page));
  await p.waitForFunction(() => document.getElementById('busy').hidden, null, { timeout: 600000 });
  if (face && face !== '-') {
    await p.locator(`[data-face="${face}"]`).click();
    await p.waitForTimeout(500);
    await p.waitForFunction(() => document.getElementById('busy').hidden, null, { timeout: 600000 });
  }
  await p.evaluate(s => { __fc.P.hairStyle = s; const h = document.getElementById('sel-hair'); if (h) h.value = s; __fc.update(); }, style);
  // HAIR_TONE=#rrggbb: the groom's own colour (e.g. a blonde's lengths) instead of the face preset's
  if (process.env.HAIR_TONE) await p.evaluate(t => { __fc.P.hairTone = t; __fc.update(); }, process.env.HAIR_TONE);
  await p.waitForFunction(() => document.getElementById('busy').hidden && window.__hairFidelity, null, { timeout: 600000 });
  await p.evaluate(m => window.__hairFidelity.set(m), mode);
  // OIT=0: the one-pass strand LoD path instead of the coverage renderer (OIT is too slow in the headless software renderer for a big groom)
  if (process.env.OIT === '0') await p.evaluate(() => window.__hairFidelity.oit && window.__hairFidelity.oit(false));
  // LIGHT_RIG=rig.json (tools/face-creator/mannequin_light.py rig): the mannequin's light in place of the creator's own.
  // The creator's key, rim and fill take the rig's Key, Rim and Fill (the order the hair's baked light keeps), the floor
  // bounce is a fourth directional light (drawn with the hair's ambient channel), the hemisphere light is the grey
  // world, the room environment is taken away (the mannequin's world is that uniform grey) and the view is AgX.
  if (process.env.LIGHT_RIG) {
    const R = JSON.parse(require('fs').readFileSync(process.env.LIGHT_RIG, 'utf8'));
    await p.evaluate(R => {
      const sc = __fc.hairMesh.parent, H = R.head_page, by = n => R.lights.find(L => L.name === n);
      const dl = sc.children.filter(o => o.isDirectionalLight), hemi = sc.children.find(o => o.isHemisphereLight);
      const put = (o, L) => { o.position.set(H[0] + L.dir_page[0], H[1] + L.dir_page[1], H[2] + L.dir_page[2]);
        o.target.position.set(H[0], H[1], H[2]); o.target.updateMatrixWorld(); if (!o.target.parent) sc.add(o.target);
        o.color.setRGB(L.colour[0], L.colour[1], L.colour[2]); o.intensity = L.intensity; };
      put(dl[0], by('Key')); put(dl[1], by('Rim')); put(dl[2], by('Fill'));
      const b = dl[2].clone(); b.castShadow = false; b.target = dl[2].target.clone(); sc.add(b); put(b, by('Bounce'));
      if (hemi) { hemi.color.setRGB(...R.world.colour); hemi.groundColor.setRGB(...R.world.colour); hemi.intensity = R.world.intensity; }
      sc.environment = null; __fc.renderer.toneMapping = 6; __fc.renderer.toneMappingExposure = R.exposure;   // (6: THREE.AgXToneMapping, r160)
      sc.traverse(o => { if (o.material) [].concat(o.material).forEach(m => { m.needsUpdate = true; }); });
      __fc.controls.dispatchEvent({ type: 'change' });
    }, R);
  }
  await p.waitForTimeout(4000);
  for (const v of views) {
    let name = v, cam = PRESET[v];
    if (v.includes('=')) { const [n, s] = v.split('='); const [az, el, dist, ty] = s.split('/').map(Number); name = n; cam = { az, el, dist, ty }; }
    await p.evaluate(c => { __fc.VIEWS._shot = c; __fc.setView('_shot', true); }, cam);
    await p.waitForTimeout(2500);
    await p.locator('#gl').screenshot({ path: `${prefix}-${name}.png`, timeout: +(process.env.SHOT_TIMEOUT || 30000) });
    console.log(`${prefix}-${name}.png`);
  }
  await b.close();
})();
