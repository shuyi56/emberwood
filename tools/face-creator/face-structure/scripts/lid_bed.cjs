// node lid_bed.cjs ../../face-creator.html ../warden-lid-bed.json
// The creator's own bed for the lids (orbitBed: the ball, then the straight sling to the canthal anchors) and the floor the
// caruncle lies on, for the base eye (sculptEyeFrame().S0), on a front-view grid: mm from the globe's centre (x toward the
// temple, z up), forward in mm from the cornea's apex. canthus.py seats the sculpt's inner corner on it.
const { chromium } = require('playwright'); const path = require('path'); const fs = require('fs'); const os = require('os');
(async () => {
  const [page_, out] = process.argv.slice(2);
  // (the page's functions are not global: a copy of the page with one line that hands them out)
  const a = '/* sculpt study (apply-sculpt-study.py) */ function sculptShapeKeys()'; let s = fs.readFileSync(page_, 'utf8');
  if (s.split(a).length !== 2) throw new Error('lid_bed: anchor not found');
  s = s.replace(a, 'window.__dbg = { F: function () { return sculptEyeFrame(); }, bed: function (S, x, z, k) { return orbitBed(S, x, z, k); }, T: function () { return HEADT; }, HH: function () { return HH; } };\n' + a);
  const tmp = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'lidbed-')), 'page.html'); fs.writeFileSync(tmp, s);
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage(); p.on('pageerror', (e) => console.log('page error:', e.message)); await p.goto('file://' + tmp);
  const idle = () => window.__fc && window.__fc.head.geometry.attributes.position && document.getElementById('busy').hidden;
  await p.waitForFunction(idle, null, { timeout: 600000 });
  await p.click('button[data-face="Warden"]'); await p.waitForTimeout(500); await p.waitForFunction(idle, null, { timeout: 600000 });
  const r = await p.evaluate(() => {
    var D = window.__dbg, HH = D.HH(), HEADT = D.T(), F6 = D.F(), S0 = F6.S0, EG2 = HEADT.eyes, MM = 219 / HH; S0.cx = EG2.x; S0.cz = EG2.z; S0.cy = EG2.apex_y + S0.apex;
    var xs = [], zs = [], bed = [], fl = [], q = function (v) { return Math.round(v * 1000) / 1000; };
    for (var x = -26; x <= 10.001; x += 0.25) xs.push(x); for (var z = -14; z <= 14.001; z += 0.25) zs.push(z);
    zs.forEach(function (z) { xs.forEach(function (x) { bed.push(q((-D.bed(S0, S0.cx + x / MM, S0.cz + z / MM) + EG2.apex_y) * MM)); fl.push(q((-D.bed(S0, S0.cx + x / MM, S0.cz + z / MM, 'floor') + EG2.apex_y) * MM)); }); });
    return { xs: xs, zs: zs, bed: bed, floor: fl, S0: { r: S0.r * MM, med: S0.med * MM, lat: S0.lat * MM, canthus_med_fwd: S0.canthus_med_fwd * MM, margin_t: S0.margin_t * MM, lid_t: S0.lid_t * MM, caruncle_w: S0.caruncle_w * MM } };
  });
  fs.writeFileSync(out, JSON.stringify(r)); console.log(JSON.stringify(r.S0));
  await b.close();
})();
