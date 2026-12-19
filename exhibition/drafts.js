// The drafts, in one room: every draft image as a layer in depth, the eye's lane on the left and the hair's on the
// right, in the order they were made. The button walks the camera from layer to layer.
(() => {
  const T = window.THREE, stage = document.getElementById('dr-stage'), canvas = document.getElementById('dr-canvas');
  if (!T || !stage) return;
  const L = [   // lane, image, room, caption
    ['fin', 'fin-eye', 'The finished form', 'Build T1: twelve pieces joined at nine interfaces, the iris from our own model, the limbus smooth. Every layer behind it is a draft that led here.', 'what is left in the corner once everything it touches is built.'],
    ['eye', 'a01-painted-front', 'Room 1', 'The first awkward form: an opaque ball, the iris and its light painted on', 'No answer: painted, the corner never had to be filled.'],
    ['eye', 'a02-side-diptych', 'Room 4', 'Traced as optics: the painted iris against the recessed one', 'Its light: a wet body read through the tear film.'],
    ['eye', 'e05-lid-support', 'Room 5', 'The bed under the lid, before and after', 'Its walls: where the two lids end.'],
    ['eye', 'e06-inner-corner-crop', 'Room 6', 'Four rounds on one corner: the square pink plica', 'What it is not: a placed shape makes seams.'],
    ['eye', 'e08-loft-ripples', 'Room 7', 'The wrong face: loft ripples on the plain head', 'Where it is: the corner belongs to the face.'],
    ['eye', 'e09-accepted-face', 'Room 7', 'The eye traced in the accepted head', 'Where it is: corners 26.7 mm apart, on the norm.'],
    ['eye', 'e11-corner-modellers', 'Room 8', "The corner before and after the modellers' build", 'What it is made of: the face\'s own skin.'],
    ['eye', 'e12-lashes-brows', 'Room 9', 'Built and never rendered: lashes and brows as hairs', 'Its neighbours: the margins that end at the ducts.'],
    ['eye', 'r03-2d-fold', 'Room 10', 'One lining: the fold close-ups', 'Its size, from the gap one lining leaves.'],
    ['eye', 't1-trace-eye', 'Room 11', 'Build T1, ray traced', 'Measured: 3.0 by 3.2 by 1.5 mm against 3 by 5 by 1.5.'],
    ['eye', 't1-corner-before-after', 'Room 11', 'The inner corner, the build before against T1', 'It reads as its own body.'],
    ['eye', 'f02-carve-reordered', 'Room 13', "The face cut in a carver's order", 'Its setting: placed by the face around it.'],
    ['eye', 'l04-natural', 'The hall', 'The lashes grown from the lid margin, natural', 'No lashes grow medial of the ducts, beside it.'],
    ['eye', 'l04-curled', 'The hall', 'The lashes curled to the makeup guides', 'No lashes grow medial of the ducts, beside it.'],
    ['hair', 'h01-ref-measure', 'Room 14', 'The thick waves: the reference, measured first'],
    ['hair', 'h02-round1-clay', 'Room 14', 'Round 1, in clay'],
    ['hair', 'h03-round2-guides-vs-all', 'Room 14', 'Round 2: guides against every strand'],
    ['hair', 'h04-round4-aimed', 'Room 14', 'Round 4: the waves aimed'],
    ['hair', 'h05-field-view', 'Room 14', 'The growth field seen'],
    ['hair', 'h06-ends-diagnosis', 'Room 14', 'The ends, diagnosed'],
    ['hair', 'h08-filtered-back', 'Room 14', 'Filtered, from the back'],
    ['hair', 'h09-side', 'Room 14', 'From the side'],
    ['hair', 'c01-full-vs-guides', 'Room 15', 'Curls are contact: the full solve against guides'],
    ['hair', 'p01-fields', 'Room 16', 'The whorl as a field: seven root patterns'],
    ['hair', 'c04-swatch', 'Room 17', 'Colour as a table: the dye swatch'],
  ];
  const GAP = 1.6, BOX_W = 1.5, BOX_H = 1.05, LANE = {eye: -0.85, hair: 0.85, fin: 0.3};
  const ren = new T.WebGLRenderer({canvas, antialias: true}); ren.setPixelRatio(Math.min(devicePixelRatio, 2)); ren.outputEncoding = T.sRGBEncoding;
  const scene = new T.Scene(); scene.background = new T.Color(0x0d0b0f); scene.fog = new T.Fog(0x0d0b0f, 2.5, 14);
  const cam = new T.PerspectiveCamera(38, 1, 0.05, 60);
  const loader = new T.TextureLoader(), layers = [];
  const count = {eye: 1, hair: 1};   // the drafts start one layer behind the headliner
  L.forEach(([lane, img], i) => {
    const z = lane === 'fin' ? 0.9 : -count[lane]++ * GAP - (lane === 'hair' ? GAP / 2 : 0);
    const mat = new T.MeshBasicMaterial({color: 0xffffff, transparent: true, opacity: 0, side: T.DoubleSide, depthWrite: false});
    const m = new T.Mesh(new T.PlaneGeometry(1, 1), mat); m.position.set(LANE[lane], 0, z); scene.add(m);
    const frame = new T.LineSegments(new T.EdgesGeometry(new T.PlaneGeometry(1, 1)), new T.LineBasicMaterial({color: 0xa99bff, transparent: true, opacity: 0}));
    m.add(frame); layers.push({m, frame, z, lane});
    loader.load('img/' + img + '.jpg', t => { t.encoding = T.sRGBEncoding; const a = t.image.width / t.image.height, k = lane === 'fin' ? 1.45 : 1, s = Math.min(BOX_W * k / a, BOX_H * k); m.scale.set(s * a, s, 1); mat.map = t; mat.needsUpdate = true; req(); });
  });
  // the room: a floor line per lane and a faint grid, so depth reads
  const grid = new T.GridHelper(40, 80, 0x2a252d, 0x1a171d); grid.position.set(0, -0.75, -15); scene.add(grid);
  let cur = 0, from = null, t0 = 0, dirty = true; const DUR = 900;
  const camAt = i => { const l = layers[i], dist = (l.lane === 'fin' ? 3.0 : 2.15) * Math.max(1, 1.6 / cam.aspect); return {p: new T.Vector3(l.m.position.x * 0.55, 0.12, l.z + dist), t: new T.Vector3(l.m.position.x * 0.8, 0, l.z - 1.2)}; };
  let yaw = 0; const look = new T.Vector3();
  function place(k) {
    const a = from || camAt(cur), b = camAt(cur), e = k < 1 ? 0.5 - 0.5 * Math.cos(Math.PI * k) : 1;
    cam.position.lerpVectors(a.p, b.p, e); look.lerpVectors(a.t, b.t, e);
    cam.position.x += Math.sin(yaw) * 1.2; cam.lookAt(look);
    const cz = cam.position.z;
    const zc = layers[cur].z + 0.25 + (from ? 0 : 0);
    layers.forEach((l, i) => { const d = cz - l.z, on = i === cur;
      l.m.material.opacity = d < 0.3 || l.z > zc ? 0 : on ? 1 : Math.max(0.12, 0.75 - 0.06 * Math.abs(i - cur));
      l.frame.material.opacity = on ? 0.9 : 0; });
  }
  function label() {
    const [lane, , room, cap, ans] = L[cur];
    document.getElementById('dr-label').innerHTML = `<div class="lab-no">${cur + 1} / ${L.length} · ${lane === 'eye' ? 'the eye' : lane === 'hair' ? 'the hair' : 'headliner'}</div><h3>${room}</h3><p>${cap}</p>${ans ? `<p class="dr-ans">The caruncle: ${ans}</p>` : ''}`;
    document.getElementById('dr-next').textContent = cur === L.length - 1 ? 'Back to the finished form' : cur === 0 ? 'Walk back through the drafts' : 'Next draft';
  }
  function go(i) { from = {p: cam.position.clone(), t: look.clone()}; cur = (i + L.length) % L.length; t0 = performance.now(); label(); req(); }
  let raf = 0; function req() { if (!raf) raf = requestAnimationFrame(frame); }
  function frame(now) { raf = 0; let k = from ? (now - t0) / DUR : 1; if (k >= 1) { k = 1; } place(k); ren.render(scene, cam); if (from && k < 1) req(); else from = null; }
  function resize() { const w = canvas.clientWidth, h = canvas.clientHeight; ren.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); req(); }
  new ResizeObserver(resize).observe(canvas);
  document.getElementById('dr-next').addEventListener('click', () => go(cur === L.length - 1 ? 0 : cur + 1));
  document.getElementById('dr-prev').addEventListener('click', () => go(cur - 1));
  document.getElementById('dr-eye').addEventListener('click', () => go(1));
  document.getElementById('dr-hair').addEventListener('click', () => go(L.findIndex(l => l[0] === 'hair')));
  stage.addEventListener('keydown', e => { if (e.key === 'ArrowRight') go(cur + 1); if (e.key === 'ArrowLeft') go(cur - 1); });
  let drag = null; canvas.addEventListener('pointerdown', e => { drag = {x: e.clientX, y: yaw}; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', e => { if (!drag) return; yaw = Math.max(-0.6, Math.min(0.6, drag.y - (e.clientX - drag.x) / 400)); req(); });
  canvas.addEventListener('pointerup', () => { drag = null; });
  window.draftsGo = go; label(); resize();
})();
