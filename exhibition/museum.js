// The museum: nine rooms on one rail. Each room is four flat planes in depth (pillars, a stack of drafts, the titled wall, the next room),
// and the camera only slides along the rail. Drafts of one kind hang one behind another; a click brings one forward and opens its story.
import * as THREE from './three.webgpu.min.js';

const TAGS = {M: 'measured', S: 'sourced', I: 'inferred', G: 'guessed', O: 'still open'};
// room: [title, [exhibits]]; exhibit: [image, title, what it was (50 words or fewer), its answer, [[number, tag]...]]
const ROOMS = [
  ['First we painted it', [
    ['a01-painted-front', 'The painted eye', 'An opaque ball with the iris and its light painted on. It looked like an eye from the front and like a sticker from the side.',
      'No answer. Painted, the corner never had to be filled. The question could not come up until the eye had depth.',
      [['Painted light 0.57 iris radii out at 10:35. A traced light lands at 0.52 at 10:40', 'M'], ['Gloss coat 0.04 against the tear film’s 0.021, twice too strong', 'I']]],
    ['a02-side-diptych', 'The eye traced as optics', 'Tear film as a mirror, a clear cornea, an iris recessed behind it. In profile the painted iris is a sticker on the dome and the traced one sits behind glass.',
      'Its light, not its shape. The caruncle is wet, so what makes it read is the tear film over it. A caruncle painted pink would never shine.',
      [['The tear film returns 2.1% of a source', 'I'], ['Traced back focus 31.068 mm against the thick-lens 31.071', 'M'], ['Method from Nishino and Nayar 2006', 'S']]],
  ]],
  ['Then we built its walls', [
    ['e05-lid-support', 'The bed under the lid', 'A tight band over a ball lies in a plane, so each lid margin became a cone from a corner. Two other beds were rejected on the section sheet before any render.',
      'Its walls. The two lids end at the inner corner on straight lines from the corner point, and the caruncle lives in the space those lines leave.',
      [['Wrong-way bend along the margin: radial swell 8% and 12%, plane cuts 14% and 14%, tight cones 2% and 2%', 'M']]],
    ['e06-inner-corner-crop', 'Four rounds on one corner', 'The corner assembled from pieces joined by blends. A fillet made a snout 9 mm past the corner, lids wrapped round a caruncle made a drum, and one floor turned the plica into a square pad.',
      'What it is not. A body that touches everything cannot be added after everything else: every blend round it made a seam.',
      [['Wrong-way bend rose from 2% to 13.8% and 14.9%. Stopped at round four', 'M']]],
  ]],
  ['Then we found where it sits', [
    ['e09-accepted-face', 'The accepted head', 'The eye traced in the head from the whole-face solve. Its opening already met the norm.',
      'Where it is. The caruncle sits at the corner point, and that point belongs to the face.',
      [['Corners 26.7 mm apart', 'M'], ['Norm 26.7 ± 1.8 mm, van den Bosch 1999', 'S']]],
    ['e08-loft-ripples', 'The wrong face', 'The eye lofted into the plain head. The loft pulled the skin along rays from the eye and dragged the nose wall into ridges.',
      'Where it is not. A wrong head moves the corner and everything in it.',
      [['The gauge read 21.0 mm because it stopped 3.5 mm short of the corner. Withdrawn', 'M']]],
    ['e11-corner-modellers', 'The modellers’ corner', 'Three plica forms failed: a tube, a raised skin, a lobe. Production modellers agree on the rule we had missed: nothing in the corner has an edge.',
      'What it is made of. The caruncle is the face’s own skin, the plica is a thin sheet, and a tear ribbon hides the join between skin and eye.',
      [['Tear ribbon 0.267 mm above and 0.339 mm below, Wang 2008', 'S'], ['Chris Jones, Epic’s Digital Humans, Reallusion, a meniscus patent', 'S']]],
  ]],
  ['Then its neighbours', [
    ['l04-natural', 'The lashes, natural', 'The lashes grown from the lid margin, counted and measured, each leaving the margin straight out from the eye.',
      'None grow beside it. The part of the lid between the tear ducts and the corner carries no lashes.',
      [['Upper 140 lashes in a range of 90 to 160. Lower 78 in a range of 75 to 80', 'M'], ['About 8 mm long at the middle, 61 µm thick', 'M'], ['Every lash passes at least 2.2 mm clear of the eye', 'M']]],
    ['l04-curled', 'The lashes, curled', 'The same lashes curled to the published curl guides and held off the skin.',
      'The curl changes nothing at the corner. The lash row still stops at the ducts.',
      [['Unheld, the curl sends 89 of 140 lashes through the skin under the brow', 'M'], ['Lift, curl and fan', 'G']]],
    ['l05-section', 'The cut through the lid', 'The upper lid cut through the pupil. It shows why curled lashes hit the skin: the lid crease sits close above the lash line.',
      'No direct answer. It shows the method: judge a form from a cut, not from the render.',
      [['Crease 3 mm above the lash line', 'M'], ['Putterman measures 8 to 11 mm', 'S']]],
    ['e12-lashes-brows', 'Built and never rendered', 'Lashes and brows grown as hairs, and lids with proper margins that had sat in the tracer all along.',
      'Its neighbours. The lid margins end at the tear ducts, either side of the caruncle.',
      [['A hair this thin holds its shape over about 45 mm, five times a lash’s length, so gravity cannot reshape it', 'I']]],
  ]],
  ['It is what is left over', [
    ['t1-trace-eye', 'Build T1, measured', 'The final build, ray traced and held against 17 published measurements until measured and modelled agreed.',
      'A measured one. Breadth and depth are on the norm and the height is short. The answer is close and says where it is not.',
      [['Caruncle 3.0 by 3.2 by 1.5 mm', 'M'], ['Norm 3 by 5 by 1.5 mm', 'S'], ['Upper lid 1.68 mm below the top of the iris, norm 1.5 to 2.0', 'M'], ['Lid margin 2.21 mm thick, norm about 2', 'M']]],
    ['t1-corner-before-after', 'The corner, before and after', 'The inner corner ray traced: the build before on the left, build T1 on the right.',
      'It reads as its own body, with no edge drawn round it.',
      [['Lids meet at the inner corner at 59°, norm 60', 'M'], ['Lacus 5.02 mm long, norm 5 to 5.4', 'M']]],
    ['r03-2d-fold', 'One lining', 'Shaped parts kept failing, so the corner was restated as six rules for one closed lining and solved in Rust: slack so the eye can turn, contact with ball and caruncle, anchored lid edges, tears in every groove.',
      'Its size, from the gap. The caruncle is sized from the gap the lining leaves. This was the first answer of the right kind.',
      [['Energy rose 13% per 1,000 steps until the tear bridges were held in pairs', 'M'], ['Then it converges in 1,356 steps, 15.9 s down to 7.0 s', 'M'], ['Rupture at twice the capture distance', 'G']]],
  ]],
  ['Its room is a tangent', [
    ['g01-tangent', 'A guess became a tangent', 'The depth of the inner corner was a guessed constant. Asked why, it became a tangent from a point to a ball, and the tangent predicts where the tear ducts are.',
      'Its room. The lacus runs from the corner to the ducts and the caruncle takes 0.6 of it. A corner 3 mm deeper shrank the caruncle, so that fix was dropped.',
      [['√(D² − r²) with D 15.0 and r 12.1 mm: a taut lid meets the eye 8.9 mm from the corner', 'I'], ['A 0.3 mm tear bridge brings that to 6.2 mm', 'I'], ['Ducts at 6.0 and 6.5 mm, Messiha 2017', 'S'], ['Lower lid 0.27 mm off the eye at its duct against 0.3 predicted', 'M']]],
    ['f02-carve-reordered', 'The carver’s order', 'The face recut the way woodcarvers work: away from the nose, big planes first, nostrils last.',
      'Its setting. Big planes come first and small features inside them after, so the caruncle is placed by the face around it, never the other way round.',
      [['Nose saddle from 148° to 134°, inside the range of 115 to 135', 'M'], ['A jowl cut sized from a gauge’s fitted arc, a flat 1.5 mm dent, rejected', 'M']]],
  ]],
  ['What the blink predicts', [
    ['b02-turn', 'Turn the plates', 'A plate lying on a ball moves without strain only by turning about the ball’s centre. With both corners held still, the upper plate comes down and in, the path measured in real blinks.',
      'The geometry found the tear pump. The soft part beside the caruncle has to shorten 31%, which is the muscle that drains tears in every blink. Nothing in the model put it there.',
      [['Upper plate down 9.9 mm and 1.1 mm toward the nose, zero strain', 'M'], ['Path from Evinger 1984. Still corners from Fatt and Weissman 1992', 'S'], ['Soft inner part 9.83 to 6.81 mm', 'I'], ['Driven by muscles, worst stretch 10%, under the tarsus limit of 15.8%, Flinders', 'M']]],
    ['b01-redraw', 'Redraw the edge', 'The rules say where each lid’s edge lies, not what a lid is made of. So the first blink redrew the edges lower, frame by frame, and a strain gauge read the stiff plate inside the lid.',
      'A position is not a material. The same holds at the corner: knowing where the caruncle is does not say what it is.',
      [['Shut, 99% of the upper plate is strained past 3%', 'M'], ['95th percentile stretch 43%', 'M']]],
  ]],
  ['A dome, its shells and its awnings', [
    ['x01-opera', 'One sphere for every shell', 'Utzon’s free-drawn opera house shells had no geometry anyone could build. In 1961 every shell became a section of one sphere, and the roof could be cast from a few moulds.',
      'An analogy, not an identity. One surface gave the builders one geometry, which is what the eyeball gives the corner.',
      [['Sphere radius 246 ft, about 75 m, AIP', 'S'], ['1,498 standard rib segments of 12 types, plus 280 others, AIP', 'S'], ['1,056,006 tiles, Sydney Opera House', 'S'], ['Arup’s page gives 75 m as the diameter, which contradicts the others', 'S']]],
    ['x02-lid', 'One sphere for the lid', 'The Warden’s lid plate drawn the same way. Each plate lies on one sphere, the eyeball, so the lid’s path and the blink both come from that one surface.',
      'The cost goes to the soft membrane in the corner, which shortens while the plates turn. That membrane is the caruncle’s neighbour.',
      [['Eyeball radius 12.1 mm, about 6,200 times smaller than the opera house sphere', 'M'], ['The membrane shortens 31%', 'I']]],
  ]],
  ['The finished form', [
    ['fin-eye', 'Build T1', 'Twelve pieces joined at nine interfaces, the iris from our own colour model, the limbus smooth. Every draft in the rooms behind led here.',
      'The caruncle is what is left in the corner once everything it touches is built.',
      [['Caruncle 3.2 mm high against a norm of 5', 'O'], ['Lids stand 0.61 and 0.40 mm off the eye at the ducts against 0.3', 'O'], ['The plica has no measurement of its own yet', 'O']]],
  ]],
];

const $ = id => document.getElementById(id);
const canvas = $('stage'), PITCH = 9.5, FOV = 32, TAN = Math.tan(FOV * Math.PI / 360);
const TINT = [1, 0.46, 0.3, 0.22, 0.17], still = matchMedia('(prefers-reduced-motion:reduce)').matches;
let renderer;
try { renderer = new THREE.WebGPURenderer({canvas, antialias: true, forceWebGL: /[?&]gl=1/.test(location.search)}); await renderer.init(); }
catch (e) { $('fail').style.display = 'grid'; throw e; }
$('be').textContent = renderer.backend && renderer.backend.isWebGPUBackend ? 'WebGPU' : 'WebGL 2';
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
let hold = false, probe = !!(renderer.backend && renderer.backend.isWebGPUBackend);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0a090c);
const cam = new THREE.PerspectiveCamera(FOV, 1, 0.1, 80);
const N = ROOMS.length, span = PITCH * (N + 1);
const flat = (w, h, color, o = {}) => new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({color, ...o}));
// the back wall and floor run the whole rail
const wall = flat(span + 20, 9, 0x211d25); wall.position.set(span / 2 - PITCH, 1.2, -2.6); scene.add(wall);
const floor = flat(span + 20, 14, 0x131116); floor.rotation.x = -Math.PI / 2; floor.position.set(span / 2 - PITCH, -1.9, 2); scene.add(floor);
const skirt = flat(span + 20, 0.05, 0x3a3440); skirt.position.set(span / 2 - PITCH, -1.87, -2.58); scene.add(skirt);
// pillars between rooms, in front of the stacks: the foreground plane
for (let i = 0; i <= N; i++) { const p = flat(0.5, 9, 0x060507); p.position.set((i - 0.5) * PITCH, 1.2, 1.7); scene.add(p); }

const text = (w, h, draw) => { const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h); const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; };
const wrap = (g, s, max) => { const out = []; let line = ''; for (const w of s.split(' ')) { const t = line ? line + ' ' + w : w; if (g.measureText(t).width > max && line) { out.push(line); line = w; } else line = t; } out.push(line); return out; };
const SERIF = '"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif';
const glowTex = text(256, 256, (g, w) => { const r = g.createRadialGradient(w / 2, w / 2, 0, w / 2, w / 2, w / 2); r.addColorStop(0, 'rgba(255,236,205,.34)'); r.addColorStop(.55, 'rgba(255,236,205,.09)'); r.addColorStop(1, 'rgba(255,236,205,0)'); g.fillStyle = r; g.fillRect(0, 0, w, w); });

const loader = new THREE.TextureLoader(), rooms = [], picks = [];
ROOMS.forEach(([title, list], r) => {
  const g = new THREE.Group(); g.position.x = r * PITCH; scene.add(g);
  const sign = flat(1, 1, 0xffffff, {transparent: true, map: text(1024, 560, (c, w) => {
    c.fillStyle = '#d9b26a'; c.font = '600 34px system-ui,sans-serif'; c.fillText(('ROOM ' + (r + 1)).split('').join('\u200a\u200a'), 6, 60);
    c.fillStyle = '#eee6df'; c.font = '400 104px ' + SERIF; wrap(c, title, w - 20).forEach((l, i) => c.fillText(l, 0, 180 + i * 112));
    c.fillStyle = '#8d858c'; c.font = '400 104px ' + SERIF; const ls = wrap(c, title, w - 20); c.font = '400 36px system-ui,sans-serif'; c.fillText(list.length > 1 ? list.length + ' drafts. Swipe up to fan, sideways to step through.' : 'One piece hangs here. Tap it.', 6, 150 + ls.length * 112);
  })});
  g.add(sign);
  const glow = flat(7, 7, 0xffffff, {map: glowTex, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false}); g.add(glow);
  const ex = list.map(([img, name, what, ans, nums], i) => {
    const grp = new THREE.Group(), mat = flat(1, 1, 0xe9e2d6), pic = flat(1, 1, 0xffffff); pic.position.z = 0.004; grp.add(mat, pic); g.add(grp);
    const e = {r, img, name, what, ans, nums, grp, mat, pic, a: 1.4, w: 2, h: 1.4, tint: 0, slot: i, F: 0, fo: 0, dimf: 1, to: {slot: i, F: 0, fo: 0, dimf: 1}}; pic.userData.e = e; mat.userData.e = e; picks.push(pic, mat);
    loader.load('img/' + img + '.jpg', t => { t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; e.a = t.image.width / t.image.height; pic.material.map = t; pic.material.needsUpdate = true; size(e); wake(); });
    return e;
  });
  rooms.push({g, sign, glow, ex, order: ex.map((_, i) => i)});
});

let fan = 0, turn = 0, zoomT = 0, W = 1, H = 1, wide = true, room = -1, focus = null, camX = -PITCH, camTo = -PITCH, par = {x: 0, y: 0}, parTo = {x: 0, y: 0}, dim = 1, dimTo = 1, running = false;
const box = () => wide ? {w: 2.7, h: 2.0} : {w: 2.9, h: 2.1};
function size(e) { const b = box(), h = Math.min(b.h, b.w / e.a), w = h * e.a; e.pic.scale.set(w, h, 1); e.mat.scale.set(w + 0.16, h + 0.16, 1); e.w = w; e.h = h; }
function layout() {
  rooms.forEach(R => {
    if (wide) { R.sign.scale.set(3.5, 1.91, 1); R.sign.position.set(-2.35, 0.1, -2.55); R.glow.position.set(1.4, 0.1, -2.5); }
    else { R.sign.scale.set(3.5, 1.91, 1); R.sign.position.set(0.05, 2.35, -2.55); R.glow.position.set(0.2, -0.3, -2.5); }
    R.ex.forEach(size);
    const F = R === rooms[room] ? fan : 0, T = R === rooms[room] ? turn : 0, n = R.order.length, sp = wide ? 2.75 : 1.1;
    R.order.forEach((i, k) => { const e = R.ex[i], u = n > 1 ? (k - (n - 1) / 2) / ((n - 1) / 2) : 0;
      // three places a draft can be: its slot on the carousel, its place in the fan, and the reading position
      e.fanTo = {x: wide ? 0.1 + sp * u : 0.6 * u, y: wide ? -0.1 - 0.3 * u * u : -0.2 - 1.35 * u, z: 0.3 - 0.06 * k, s: Math.min((wide ? Math.min(2.1, 2.5 * sp / Math.max(1, n - 1)) : 2.5) / e.w, (wide ? 1.9 : 1.7) / e.h), rot: -0.14 * u};
      e.readTo = wide ? {x: -1.3, y: 0.1, z: 0.9, s: Math.min(3.0 / e.w, 2.4 / e.h)} : {x: 0, y: 1.35, z: 0.9, s: Math.min(3.5 / e.w, 2.2 / e.h)};
      e.to = {slot: k - T, F, fo: e === focus ? 1 : 0, dimf: focus && e !== focus ? 0.03 : 1}; });
  });
  dimTo = focus ? 0.4 : 1 - 0.8 * fan; document.body.classList.toggle('reading', !!focus); wake();
}
function resize() {
  W = innerWidth; H = innerHeight; wide = W / H > 1; renderer.setSize(W, H, false); cam.aspect = W / H;
  const vw = wide ? 8.2 : 4.6, vh = wide ? 4.3 : 6.4;           // what must fit on the stack plane
  cam.position.z = Math.max(vw / (2 * TAN * cam.aspect), vh / (2 * TAN)); cam.updateProjectionMatrix(); layout();
}
function frame() {
  const k = still ? 1 : 0.11; let moving = 0; const step = (a, b) => { const d = (b - a) * k; if (Math.abs(b - a) > 0.0015) moving++; return a + d; };
  camX = step(camX, camTo); par.x = step(par.x, parTo.x); par.y = step(par.y, parTo.y); dim = step(dim, dimTo);
  cam.position.x = camX + par.x * 0.28; cam.position.y = (wide ? 0.12 : 0.55) + par.y * 0.14; cam.lookAt(camX + par.x * 0.05, wide ? 0.05 : 0.5, -2.6);
  wall.material.color.setRGB(0.13 * dim, 0.114 * dim, 0.145 * dim, THREE.SRGBColorSpace);
  rooms.forEach(R => { R.sign.material.color.setScalar(dim * dim * dim); R.glow.material.color.setScalar(dim); R.ex.forEach(e => { const p = e.grp.position, t = e.to, mx = (a, b, w) => a + (b - a) * w;
    e.slot = step(e.slot, t.slot); e.F = step(e.F, t.F); e.fo = step(e.fo, t.fo); e.dimf = step(e.dimf, t.dimf);
    // the carousel: slots sit on a ring about a vertical axis, so a change of slot is a turn of the ring
    const ph = e.slot * 0.3, rr = wide ? 3.0 : 2.4, cx = (wide ? 1.15 : -0.25) + rr * Math.sin(ph), cy = (wide ? -0.05 : -0.45) + 0.14 * e.slot, cz = -rr * (1 - Math.cos(ph)) - 0.16 * Math.abs(e.slot);
    const f = e.fanTo, r = e.readTo, q = e.fo * e.fo * (3 - 2 * e.fo), sl = Math.max(0, e.slot), i0 = Math.min(TINT.length - 1, Math.floor(sl)), i1 = Math.min(TINT.length - 1, i0 + 1);
    p.set(mx(mx(cx, f.x, e.F), r.x, q), mx(mx(cy, f.y, e.F), r.y, q), mx(mx(cz, f.z, e.F), r.z, q)); e.grp.scale.setScalar(mx(mx(1, f.s, e.F), r.s, q));
    e.grp.rotation.set(0, -ph * 0.9 * (1 - e.F) * (1 - q), f.rot * e.F * (1 - q)); e.tint = mx(mx(mx(TINT[i0], TINT[i1], sl - i0), 1, e.F) * e.dimf, 1, q);
    e.pic.material.color.setScalar(e.tint); e.mat.material.color.setRGB(0.91 * e.tint, 0.886 * e.tint, 0.84 * e.tint, THREE.SRGBColorSpace); }); });
  renderer.render(scene, cam);
  if (probe) { probe = false; const c = document.createElement('canvas'); c.width = c.height = 16; const g = c.getContext('2d'); g.drawImage(canvas, 0, 0, 16, 16); if (!g.getImageData(0, 0, 16, 16).data.some(v => v)) { location.replace(location.pathname + '?gl=1'); return; } }   // a WebGPU device that draws nothing: fall back to WebGL 2
  if (moving && !still && !hold) requestAnimationFrame(frame); else running = false;
}
function wake() { if (!running) { running = true; requestAnimationFrame(frame); } }

// the story card
function show(e) {
  const R = rooms[e.r], n = R.order.indexOf(R.ex.indexOf(e));
  $('c-k').textContent = 'Room ' + (e.r + 1) + (R.ex.length > 1 ? ' · draft ' + (R.ex.indexOf(e) + 1) + ' of ' + R.ex.length : '');
  $('c-t').textContent = e.name; $('c-w').textContent = e.what; $('c-a').textContent = e.ans;
  $('c-n').replaceChildren(...e.nums.map(([t, tag]) => { const li = document.createElement('li'); li.textContent = t; const s = document.createElement('span'); s.className = 'tag ' + tag; s.textContent = TAGS[tag]; li.append(' ', s); return li; }));
  $('c-d').open = false; const row = $('c-r'); row.replaceChildren();
  if (R.ex.length > 1) { const b = document.createElement('button'); b.type = 'button'; b.className = 'pri'; b.textContent = 'The draft behind it →'; b.onclick = () => { const o = R.order, i = o.indexOf(R.ex.indexOf(e)); open(R.ex[o[(i + 1) % o.length]]); }; row.append(b); }
  if (e.r === N - 1) { const a = document.createElement('a'); a.href = 'catalogue.html'; a.className = 'pri'; a.textContent = 'Take the eye apart in the catalogue →'; row.append(a); }
  $('card').hidden = false; $('card').scrollTop = 0;
}
// a draft comes to you in two beats: the carousel turns until it is at the front, then it zooms in to be read
function open(e) { clearTimeout(zoomT); const R = rooms[e.r], i = R.ex.indexOf(e), at = R.order.indexOf(i), turned = at !== 0 || focus;
  focus = null; $('card').hidden = true; R.order = [...R.order.slice(at), ...R.order.slice(0, at)]; turn = 0; fan = 0; layout(); chrome();
  const zoom = () => { focus = e; show(e); layout(); chrome(); }; if (turned && !still) zoomT = setTimeout(zoom, 480); else zoom(); }
function close() { clearTimeout(zoomT); if (!focus) return; focus = null; $('card').hidden = true; layout(); chrome(); }

function chrome() {
  $('prev').disabled = false; $('next').disabled = room >= N - 1;
  $('cat').hidden = !(room === N - 1 && !focus);
  $('lab').innerHTML = room < 0 ? '' : '<b>Room ' + (room + 1) + ' of ' + N + '</b> · ' + ROOMS[room][0];
  [...$('dots').children].forEach((d, i) => d.setAttribute('aria-current', i === room + 1));
}
function go(r) {
  r = Math.max(-1, Math.min(N - 1, r)); clearTimeout(zoomT); if (focus) close(); if (r !== room) { fan = 0; turn = 0; } room = r; layout();
  $('poster').classList.toggle('gone', r >= 0); camTo = r * PITCH; chrome(); wake();
}
for (let i = -1; i < N; i++) { const b = document.createElement('button'); b.type = 'button'; b.setAttribute('aria-label', i < 0 ? 'Poster' : 'Room ' + (i + 1) + ': ' + ROOMS[i][0]); b.onclick = () => go(i); $('dots').append(b); }
$('enter').onclick = () => go(0); $('next').onclick = () => go(room + 1); $('prev').onclick = () => go(room - 1); $('home').onclick = () => go(-1); $('x').onclick = close;
addEventListener('keydown', e => { if (e.key === 'ArrowRight') go(room + 1); else if (e.key === 'ArrowLeft') go(room - 1); else if (e.key === 'Escape') close(); else if (e.key === 'Enter' && room < 0) go(0); });

// picking: the nearest draft under the pointer, in this room only
const ray = new THREE.Raycaster(), ptr = new THREE.Vector2();
const hit = ev => { const b = canvas.getBoundingClientRect(); ptr.set((ev.clientX - b.left) / b.width * 2 - 1, -(ev.clientY - b.top) / b.height * 2 + 1); ray.setFromCamera(ptr, cam); const h = ray.intersectObjects(picks, false).find(h => h.object.userData.e.r === room); return h ? h.object.userData.e : null; };
// two gestures, two motions: an upward swipe fans the room's stack out (downward gathers it), a sideways swipe brings the next draft into focus
let down = null;
canvas.addEventListener('pointerdown', ev => { down = {x: ev.clientX, y: ev.clientY, fan, axis: ''}; canvas.setPointerCapture(ev.pointerId); });
canvas.addEventListener('pointermove', ev => { if (!down || room < 0) return; const dx = ev.clientX - down.x, dy = ev.clientY - down.y;
  if (!down.axis && Math.hypot(dx, dy) > 12) down.axis = Math.abs(dx) > Math.abs(dy) ? 'x' : 'y';
  if (down.axis === 'y' && !focus && rooms[room].ex.length > 1) { fan = Math.max(0, Math.min(1, down.fan - dy / Math.min(H * 0.25, 240))); layout(); }
  if (down.axis === 'x' && rooms[room].ex.length > 1) { turn = Math.max(-1, Math.min(1, -dx / Math.min(W * 0.3, 260))); layout(); } });
const lift = ev => { const d = down; down = null; if (!d || room < 0) return; const dx = ev.clientX - d.x, dy = ev.clientY - d.y, R = rooms[room];
  if (d.axis === 'y') { if (focus) { if (dy > 40) close(); } else { fan = (d.fan < 0.5 ? fan > 0.3 : fan > 0.7) ? 1 : 0; layout(); } return; }
  if (d.axis === 'x') { const n = R.ex.length; if (n > 1 && Math.abs(dx) > 40 && ev.type !== 'pointercancel') { const cur = focus ? R.ex.indexOf(focus) : R.order[0], nx = R.order[(R.order.indexOf(cur) + (dx < 0 ? 1 : n - 1)) % n];
      R.ex.forEach(e => { e.slot = e.to.slot; }); open(R.ex[nx]); if (dx > 0) R.ex[nx].slot = -1; } else { turn = 0; layout(); } return; }
  if (ev.type === 'pointercancel') return; const e = hit(ev); if (e && e !== focus) open(e); else close(); };
canvas.addEventListener('pointerup', lift); canvas.addEventListener('pointercancel', lift);
canvas.addEventListener('pointermove', ev => { if (ev.pointerType === 'mouse') { parTo = {x: ev.clientX / W * 2 - 1, y: -(ev.clientY / H * 2 - 1)}; canvas.style.cursor = room >= 0 && hit(ev) ? 'pointer' : ''; wake(); } });
addEventListener('resize', resize);
resize(); chrome();
window.museum = {fan: v => { fan = v; layout(); }, go, open: (r, i) => open(rooms[r].ex[i]), close, settle: () => { hold = true; camX = camTo; for (let i = 0; i < 120; i++) frame(); hold = false; }};
