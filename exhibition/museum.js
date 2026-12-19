// The museum: nine rooms on one rail. Each room is four flat planes in depth (pillars, a stack of drafts, the titled wall, the next room),
// and the camera only slides along the rail. Drafts of one kind hang one behind another; a click brings one forward and opens its story.
import * as THREE from './three.webgpu.min.js';

import {TAGS, ROOMS} from './rooms.js';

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
ROOMS.forEach(([title, , list], r) => {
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
