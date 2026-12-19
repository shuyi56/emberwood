// Brow close-ups and the brow's measured structure, for "why do the brows read flat" (docs/faces/brow-study.md).
//
//   node tools/gauges/face/brow_shots.cjs PAGE.html OUT_DIR FACE [VARIANTS_JSON] [VIEWS]
//
// Hides the scalp hair only (the brow and lash strands stay), frames the face's left brow (x > 0) from its own centre,
// and shoots each variant from each view: VIEWS is a comma list of name=az/el (default front=0/0,q34=35/0,side=80/0,
// low=15/-25: from below, where a brow with no volume shows nothing). BROW_FRAME=DIR/VARIANT-frame.json (written by every
// run) frames on an earlier run's brow box, so before and after share one camera. BROW_EVAL=JS runs in the page before
// the shots (a probe, such as one light switched off). Also writes OUT_DIR/brow_geo.json: per brow hair
// its root, length, height above the skin along it (the canopy), its direction against the brow's line, and the brow's
// counts and extents, read from the strand mesh. A variant already on disk and newer than PAGE is skipped.
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path'), os = require('os');
(async () => {
  const [page_, out, face, varJ, views0] = process.argv.slice(2);
  const variants = JSON.parse(varJ || '{"current":{}}');
  const views = (views0 || 'front=0/0,q34=35/0,side=80/0,low=15/-25').split(',').map((v) => { const [n, s] = v.split('='); const [az, el] = s.split('/').map(Number); return { n, az, el }; });
  fs.mkdirSync(out, { recursive: true });
  const pm = fs.statSync(page_).mtimeMs, fresh = (f) => fs.existsSync(f) && fs.statSync(f).mtimeMs > pm;
  const todo = Object.keys(variants).filter((k) => views.some((v) => !fresh(path.join(out, `${k}-${v.n}.png`))));
  if (!todo.length) { console.log('all shots cached'); return; }
  let s = fs.readFileSync(page_, 'utf8'); const a = 'window.__fc = {';
  if (s.split(a).length !== 2) throw new Error('anchor window.__fc not found once');
  s = s.replace(a, 'window.__bs = { STRANDS: STRANDS, BLENDER_HEAD: BLENDER_HEAD, strandSurface: strandSurface, state: state, lidTop: lidTop, browCentre: browCentre, K: { RX: RX, HH: HH } };\n' + a);
  const pb = 'function paintBrows(eyes) {';
  if (s.split(pb).length !== 2) throw new Error('anchor paintBrows not found once');
  s = s.replace(pb, pb + ' window.__browEyes = eyes;');      // (the brow's own frame per eye: E.x, E.ez, E.s)
  const tmp = path.join(os.tmpdir(), 'brow-shots-' + process.pid + '.html'); fs.writeFileSync(tmp, s);
  const t0 = Date.now();
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 900, height: 600 } });
  p.on('pageerror', (e) => console.log('page error:', e.message));
  await p.goto('file://' + tmp);
  const idle = () => window.__fc && window.__fc.head.geometry.attributes.position && document.getElementById('busy').hidden;
  await p.waitForFunction(idle, null, { timeout: 600000 });
  await p.click(`button[data-face="${face}"]`); await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 });
  console.log('page ready', ((Date.now() - t0) / 1000).toFixed(1), 's');
  const base = await p.evaluate(() => JSON.stringify(window.__fc.P));
  for (const k of todo) {
    await p.evaluate(([b0, s]) => { Object.assign(__fc.P, JSON.parse(b0), s); __fc.update(); }, [base, variants[k]]);
    await p.waitForTimeout(400); await p.waitForFunction(idle, null, { timeout: 600000 }); await p.waitForTimeout(600);
    if (process.env.BROW_EVAL) await p.evaluate(process.env.BROW_EVAL);      // (a probe: JS run before the shots, e.g. one light off)
    const geo = await p.evaluate(() => {
      const FC = window.__fc, M = window.__bs.STRANDS.mesh; if (!M) return null;
      FC.head.parent.traverse((m) => { if (!m.isMesh) return; const mat = [].concat(m.material)[0];
        if (m === FC.hairMesh || mat === FC.hairCapMat || mat.alphaMap || mat.type === 'MeshBasicMaterial' || /hair/i.test(m.name || '')) m.visible = false; });      // (the scalp hair's cards and caps; the strand mesh is a ShaderMaterial and stays)
      // the brow strands (aKind 1) of the face's left brow: the ribbon's two sides averaged per point
      const g = M.geometry, P = g.attributes.position.array, K = g.attributes.aKind.array, T = g.attributes.aT.array, n = K.length, pts = [];
      for (let i = 0; i < n; i += 2) if (K[i] > 0.5) pts.push([(P[i * 3] + P[i * 3 + 3]) / 2, (P[i * 3 + 1] + P[i * 3 + 4]) / 2, (P[i * 3 + 2] + P[i * 3 + 5]) / 2, T[i]]);
      const hairs = []; let cur = null;
      for (const q of pts) { if (q[3] === 0 || !cur) { cur = []; hairs.push(cur); } cur.push(q); }
      const left = hairs.filter((h) => h[0][0] > 0);
      const S = window.__bs.strandSurface(FC.head.geometry), mm = window.__bs.BLENDER_HEAD.scale;
      const rec = left.map((h) => { const hs = h.map((q) => { const pr = S.project([q[0], q[1], q[2]]); return pr ? +(pr.d / mm).toFixed(3) : null; });
        let L = 0; for (let i = 1; i < h.length; i++) L += Math.hypot(h[i][0] - h[i - 1][0], h[i][1] - h[i - 1][1], h[i][2] - h[i - 1][2]);
        return { pts: h.map((q) => [+q[0].toFixed(5), +q[1].toFixed(5), +q[2].toFixed(5)]), root: h[0].slice(0, 3).map((v) => +(v / mm).toFixed(2)), tip: h[h.length - 1].slice(0, 3).map((v) => +(v / mm).toFixed(2)), len: +(L / mm).toFixed(2), h: hs }; });
      let bb = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; left.forEach((h) => h.forEach((q) => { for (let j = 0; j < 3; j++) { bb[j] = Math.min(bb[j], q[j]); bb[j + 3] = Math.max(bb[j + 3], q[j]); } }));
      window.__browBB = bb;
      // the eye corners on the skin: each eye's opening ends (u = -1, 1) in the creator's front frame, carried onto the head
      const B = window.__bs, Pp = FC.P, canthi = B.state.eyes.map((E) => [-1, 1].map((u) => { const xm = E.ox + u * B.K.RX * E.k * E.s, zm = E.oz + (B.lidTop(u) + u * B.K.RX * Pp.tilt) * E.k;
        const pr = S.fromUV(xm / B.K.HH + 0.5, (zm / B.K.HH + 0.13) / 1.13); return pr ? { u, s: E.s, p: pr.q } : null; }));      // (inner or outer: told apart by |x| downstream)
      // the brow's frame carried onto the skin: per eye, a grid over (ub, dz) in paintBrows' own coordinates (ub = u RX / 1.1,
      // dz from E.ez less the tilt) with the skin point under each node, and browCentre along it (brow_place.py inverts this)
      const frames = window.__browEyes.map((E) => { const ubs = [], dzs = [], q = [], cen = [];
        for (let ub = -0.8; ub <= 1.45; ub += 0.05) ubs.push(+ub.toFixed(3)); for (let dz = -0.4; dz <= 0.8; dz += 0.02) dzs.push(+dz.toFixed(3));
        for (const ub of ubs) { const u = ub * 1.1 / B.K.RX; cen.push(B.browCentre(u)); for (const dz of dzs) { const xm = E.x + E.s * u * B.K.RX, zm = E.ez + dz + u * B.K.RX * Pp.tilt;
          const pr = S.fromUV(xm / B.K.HH + 0.5, (zm / B.K.HH + 0.13) / 1.13); q.push(pr ? pr.q.map((v) => +v.toFixed(5)) : null); } }
        return { s: E.s, x: E.x, ez: E.ez, ubs, dzs, q, centre: cen }; });
      const brows = ['browThick', 'browArch', 'browHeight', 'browLen', 'browDensity', 'tilt', 'sex', 'sculpt'].reduce((o, k) => (o[k] = Pp[k], o), {});
      return { canthi, frames, brows, mm, nHairs: hairs.length, nLeft: left.length, bbMM: bb.map((v) => +(v / mm).toFixed(2)), hairs: rec };
    });
    if (geo) fs.writeFileSync(path.join(out, `${k}-brow_geo.json`), JSON.stringify(geo));
    // a fixed camera for before and after: BROW_FRAME=OTHER_DIR/VARIANT-frame.json frames on that run's brow box, not this one's
    if (process.env.BROW_FRAME) await p.evaluate((bb) => { window.__browBB = bb; }, JSON.parse(fs.readFileSync(process.env.BROW_FRAME, 'utf8')));
    fs.writeFileSync(path.join(out, `${k}-frame.json`), JSON.stringify(await p.evaluate(() => window.__browBB)));
    // the head and the eyeballs, world space, in face_flow.py's dump format (face_flow.trace_model reads the landmarks)
    const dump = await p.evaluate(() => { const FC = window.__fc, b64 = (a) => { const u = new Uint8Array(a.buffer, a.byteOffset, a.byteLength); let s = ''; for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode.apply(null, u.subarray(i, i + 32768)); return btoa(s); };
      const one = (m, role) => { m.updateMatrixWorld(); const g = m.geometry, P = g.attributes.position, N = g.attributes.normal, n = P.count, W = new Float32Array(n * 3), NW = new Float32Array(n * 3), v = new FC.camera.position.constructor(), nm = new (FC.camera.position.constructor)();
        const M3 = m.matrixWorld.elements; for (let i = 0; i < n; i++) { v.fromBufferAttribute(P, i).applyMatrix4(m.matrixWorld); W[i * 3] = v.x; W[i * 3 + 1] = v.y; W[i * 3 + 2] = v.z;
          if (N) { nm.fromBufferAttribute(N, i).transformDirection(m.matrixWorld); NW[i * 3] = nm.x; NW[i * 3 + 1] = nm.y; NW[i * 3 + 2] = nm.z; } }
        const I = g.index ? Uint32Array.from(g.index.array) : Uint32Array.from({ length: n }, (_, i) => i); return { role, P: b64(W), N: b64(NW), I: b64(I) }; };
      return { face: 'Warden', mm: window.__bs.BLENDER_HEAD.scale, meshes: [one(FC.head, 'head')].concat(FC.eyeMeshes.map((m) => one(m, 'eye'))) }; });
    fs.writeFileSync(path.join(out, `${k}-dump.json`), JSON.stringify(dump));
    for (const v of views) {
      await p.evaluate((v) => { const FC = window.__fc, bb = window.__browBB, THREE_V = FC.camera.position.constructor;
        const c = new THREE_V((bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2, (bb[2] + bb[5]) / 2), span = Math.max(bb[3] - bb[0], bb[4] - bb[1]) * 1.25;
        const az = v.az * Math.PI / 180, el = v.el * Math.PI / 180, d = span / (2 * Math.tan(FC.camera.fov * Math.PI / 360)) * 1.1;
        FC.camera.position.set(c.x + d * Math.sin(az) * Math.cos(el), c.y + d * Math.sin(el), c.z + d * Math.cos(az) * Math.cos(el));
        FC.controls.target.copy(c); FC.controls.update(); FC.renderer.render(FC.head.parent, FC.camera); }, v);
      await p.waitForTimeout(1200);
      await p.locator('#gl').screenshot({ path: path.join(out, `${k}-${v.n}.png`) });
      console.log(k, v.n, ((Date.now() - t0) / 1000).toFixed(1), 's');
    }
  }
  await b.close(); fs.unlinkSync(tmp);
})();
