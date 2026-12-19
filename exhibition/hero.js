/* The hero: the Warden's eye from the face thread's latest build (eye-catchlight/final-eye, build T1),
   lit as a gallery object, then taken apart one part at a time like a watch movement. Geometry in mm, eye frame:
   origin at the eyeball's centre, z along the eye's own axis, y up. */
{
const T = window.THREE;
const stage = document.getElementById('hero-stage');
const canvas = document.getElementById('hero-canvas');
const label = document.getElementById('hero-label');
const leader = document.getElementById('hero-leader');
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

const STEPS = window.HERO_STEPS;
let info, step = 0, playing = false, t0 = performance.now(), anim = null;

const renderer = new T.WebGLRenderer({canvas, antialias: true, alpha: true, preserveDrawingBuffer: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputEncoding = T.sRGBEncoding;
renderer.toneMapping = T.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.85;
renderer.physicallyCorrectLights = true;

const scene = new T.Scene();
const pm = new T.PMREMGenerator(renderer);
scene.environment = pm.fromScene(new T.RoomEnvironment(), 0.04).texture;

const cam = new T.PerspectiveCamera(24, 1, 1, 600);
const controls = new T.OrbitControls(cam, canvas);
controls.enableDamping = true; controls.enablePan = false; controls.minDistance = 40; controls.maxDistance = 220;
controls.target.set(2, 0, 4);

// gallery light: one warm key from upper left (the page's own key direction), a cool fill, a rim from behind
const key = new T.DirectionalLight(0xfff1e2, 2.7); key.position.set(-9.8, 11.9, 18.4).multiplyScalar(4); scene.add(key);
const fill = new T.DirectionalLight(0xdfe8ff, 0.9); fill.position.set(10, 1.9, 21.7).multiplyScalar(4); scene.add(fill);
const rim = new T.DirectionalLight(0xffffff, 2.2); rim.position.set(18, 26, -40); scene.add(rim);
scene.add(new T.HemisphereLight(0xfff6ee, 0x221a20, 0.35));

const group = new T.Group(); scene.add(group);
const parts = {};

function mesh(name, buf, mat) {
  const {nv, nf} = info.parts[name];
  const pos = new Float32Array(buf, 0, nv * 3), idx = new Uint32Array(buf, nv * 12, nf * 3);
  const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(pos, 3)); g.setIndex(new T.BufferAttribute(idx, 1));
  g.computeVertexNormals();
  const m = new T.Mesh(g, mat); m.userData.base = new T.Vector3(); return m;
}

function irisTexture() {
  const s = 512, c = document.createElement('canvas'); c.width = c.height = s; const x = c.getContext('2d');
  const g = x.createRadialGradient(s / 2, s / 2, s * 0.17, s / 2, s / 2, s / 2);
  g.addColorStop(0, '#2a1f55'); g.addColorStop(0.25, '#6b5bd6'); g.addColorStop(0.7, '#8f82ee'); g.addColorStop(0.92, '#4a3c9a'); g.addColorStop(1, '#1c1638');
  x.fillStyle = g; x.fillRect(0, 0, s, s);
  for (let i = 0; i < 900; i++) {          // radial fibres
    const a = Math.random() * Math.PI * 2, r0 = s * (0.18 + Math.random() * 0.05), r1 = s * (0.35 + Math.random() * 0.14);
    x.strokeStyle = `rgba(${Math.random() < .5 ? '220,214,255' : '40,30,90'},${0.06 + Math.random() * 0.12})`; x.lineWidth = 1 + Math.random() * 1.5;
    x.beginPath(); x.moveTo(s / 2 + Math.cos(a) * r0, s / 2 + Math.sin(a) * r0); x.lineTo(s / 2 + Math.cos(a + (Math.random() - .5) * .08) * r1, s / 2 + Math.sin(a) * r1); x.stroke();
  }
  x.fillStyle = '#050407'; x.beginPath(); x.arc(s / 2, s / 2, s * 0.171, 0, Math.PI * 2); x.fill();
  const t = new T.CanvasTexture(c); t.encoding = T.sRGBEncoding; return t;
}

function irisMap() {   // the iris from our own model (iris_tex structure, iris_colour layered melanin, hazel preset); the violet canvas stays as a fallback
  const t = new T.TextureLoader().load('img/iris-model-hazel.jpg', undefined, undefined, () => { parts.iris.material.map = irisTexture(); parts.iris.material.needsUpdate = true; });
  t.encoding = T.sRGBEncoding; return t;
}

function label3(text) { return text; }

async function build() {
  info = await (await fetch('geo2/eye-parts.json')).json();   // each part's float32 points then uint32 triangles, base64
  const unb = s => { const t = atob(s), u = new Uint8Array(t.length); for (let i = 0; i < t.length; i++) u[i] = t.charCodeAt(i); return u.buffer; };
  const B = Object.fromEntries(Object.keys(info.parts).map(n => [n, unb(info.bin[n])])); delete info.bin;
  const wet = {clearcoat: 1, clearcoatRoughness: 0.05};
  const skinMat = (c) => new T.MeshPhysicalMaterial({color: c, roughness: 0.6, envMapIntensity: 0.35, side: T.DoubleSide, transparent: true});
  parts.skin = mesh('skin_around', B.skin_around, skinMat(0xa66a55));
  { // the crop is a display edge, not anatomy: fade the skin out into the dark wall, like a vignette
    const P = parts.skin.geometry.attributes.position, fade = new Float32Array(P.count);
    for (let i = 0; i < P.count; i++) { const rho = Math.hypot(P.getX(i) - 1.5, 1.2 * P.getY(i)) / 20.5, t = Math.min(1, Math.max(0, (0.8 - rho) / 0.24)); fade[i] = t * t * (3 - 2 * t); }
    parts.skin.geometry.setAttribute('fade', new T.BufferAttribute(fade, 1));
    parts.skin.material.premultipliedAlpha = true;
    parts.skin.material.onBeforeCompile = sh => {
      sh.vertexShader = 'attribute float fade;\nvarying float vFade;\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvFade = fade;');
      sh.fragmentShader = 'varying float vFade;\n' + sh.fragmentShader.replace('#include <dithering_fragment>', '#include <dithering_fragment>\ngl_FragColor.rgb *= vFade; gl_FragColor *= vFade;');
    }; }
  parts.plateU = mesh('upper_lid_plate', B.upper_lid_plate, skinMat(0xa66a55));
  parts.plateL = mesh('lower_lid_plate', B.lower_lid_plate, skinMat(0xa66a55));
  parts.edgeU = mesh('upper_lid_edge', B.upper_lid_edge, new T.MeshPhysicalMaterial({color: 0xa8685a, roughness: 0.45, ...wet, clearcoat: 0.4, side: T.DoubleSide, transparent: true}));
  parts.edgeL = mesh('lower_lid_edge', B.lower_lid_edge, new T.MeshPhysicalMaterial({color: 0xa8685a, roughness: 0.45, ...wet, clearcoat: 0.4, side: T.DoubleSide, transparent: true}));
  parts.tendon = mesh('tendon_band', B.tendon_band, new T.MeshPhysicalMaterial({color: 0xe8dcc6, roughness: 0.5, side: T.DoubleSide, transparent: true, polygonOffset: true, polygonOffsetFactor: -2}));
  parts.lining = mesh('lining', B.lining, new T.MeshPhysicalMaterial({color: 0xc07468, roughness: 0.3, ...wet, side: T.DoubleSide, transparent: true}));
  parts.plica = mesh('plica_approx', B.plica_approx, new T.MeshPhysicalMaterial({color: 0xd08a7e, roughness: 0.25, ...wet, side: T.DoubleSide, transparent: true, polygonOffset: true, polygonOffsetFactor: -1}));
  parts.caruncle = mesh('caruncle', B.caruncle, new T.MeshPhysicalMaterial({color: 0xbe6352, roughness: 0.3, ...wet, side: T.DoubleSide, transparent: true, polygonOffset: true, polygonOffsetFactor: -2}));
  parts.meniscus = mesh('tear_meniscus', B.tear_meniscus, new T.MeshPhysicalMaterial({color: 0xd6ecff, roughness: 0.03, ...wet, envMapIntensity: 1.5, side: T.DoubleSide, transparent: true, opacity: 0.7, depthWrite: false}));
  parts.sclera = mesh('eyeball', B.eyeball, new T.MeshPhysicalMaterial({color: 0xeee6df, roughness: 0.3, ...wet, transparent: true}));
  // the cornea drawn as reflection only, so the iris shows through and the catchlights sit on the wet surface
  parts.cornea = mesh('cornea', B.cornea, new T.MeshPhysicalMaterial({color: 0x000000, roughness: 0.03, metalness: 0, ...wet, envMapIntensity: 1.6, transparent: true, depthWrite: false, blending: T.CustomBlending, blendEquation: T.AddEquation, blendSrc: T.SrcAlphaFactor, blendDst: T.OneFactor, blendSrcAlpha: T.ZeroFactor, blendDstAlpha: T.OneFactor}));
  parts.cornea.renderOrder = 2;
  // iris: a disc 3.6 mm behind the cornea's apex, limbus radius 5.85 mm (eye-catchlight-study.md)
  const iz = info.apexZ - 3.6;
  // the iris from the eye ray tracer: refracted through the cornea per pixel (iris_rt.js)
  const rt = window.irisRT(T, info.apexZ); parts.iris = rt.mesh; parts.iris.userData.rtUpdate = rt.update;
  // the limbus: the cornea joins the sclera in a band 1 to 1.5 mm wide, and the iris's edge is seen through it as a dark
  // limbal ring. Drawn as one smooth band on the ball (rho 5.25 to 6.5 mm) over the mesh's polygonal seam
  parts.sclera.add((() => {
    const R = info.r, n = 256, m = 14, r0 = 5.25, r1 = 6.5, pos = [], uv = [], idx = [];
    for (let j = 0; j <= m; j++) { const rho = r0 + (r1 - r0) * j / m, z = Math.sqrt(R * R - rho * rho) + 0.2;
      for (let i = 0; i <= n; i++) { const a = 2 * Math.PI * i / n; pos.push(rho * Math.cos(a), rho * Math.sin(a), z); uv.push(j / m, 0.5); } }
    for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) { const a = j * (n + 1) + i, b = a + n + 1; idx.push(a, b, a + 1, a + 1, b, b + 1); }
    const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new T.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals();
    const c = document.createElement('canvas'); c.width = 256; c.height = 4; const x = c.getContext('2d'), gr = x.createLinearGradient(0, 0, 256, 0);
    const f = rho => (rho - r0) / (r1 - r0);
    gr.addColorStop(0, 'rgba(46,44,54,0)'); gr.addColorStop(f(5.36), 'rgba(46,44,54,1)'); gr.addColorStop(f(5.85), 'rgba(70,66,74,1)');
    gr.addColorStop(f(6.15), 'rgba(238,230,223,1)'); gr.addColorStop(f(6.35), 'rgba(238,230,223,1)'); gr.addColorStop(1, 'rgba(238,230,223,0)');
    x.fillStyle = gr; x.fillRect(0, 0, 256, 4); const t = new T.CanvasTexture(c); t.encoding = T.sRGBEncoding;
    const mat = new T.MeshPhysicalMaterial({map: t, roughness: 0.3, clearcoat: 1, clearcoatRoughness: 0.05, transparent: true, side: T.DoubleSide, polygonOffset: true, polygonOffsetFactor: -4});
    return new T.Mesh(g, mat);
  })());
  // interfaces drawn as marks: the wet contact line, the tear ducts and the lids' touch points
  const marks = new T.Group();
  const wetC = new T.CatmullRomCurve3(info.wet.map(p => new T.Vector3(...p)), true, 'centripetal');
  marks.add(new T.Mesh(new T.TubeGeometry(wetC, 400, 0.09, 6, true), new T.MeshBasicMaterial({color: 0x6fc3ff, transparent: true})));
  const pin = (p, col, rad) => { const m = new T.Mesh(new T.SphereGeometry(rad, 20, 14), new T.MeshBasicMaterial({color: col, transparent: true})); m.position.set(...p); marks.add(m); };
  pin(info.ducts.upper_lid, 0xd0705c, 0.32); pin(info.ducts.lower_lid, 0xd0705c, 0.32);
  pin(info.touches.upper_lid, 0xb9adff, 0.28); pin(info.touches.lower_lid, 0xb9adff, 0.28);
  parts.marks = marks;
  // tangent cone from the corner to the ball: every line from the corner meets the ball on one circle (t 9.83 mm, half angle 50.9 degrees)
  const C = new T.Vector3(...info.corner);
  const D = C.length(), r = info.r, u = C.clone().normalize(), rc = r * Math.sqrt(D * D - r * r) / D, cc = u.clone().multiplyScalar(r * r / D);
  const cone = new T.Group();
  const cg = new T.ConeGeometry(rc, D - r * r / D, 96, 1, true); cg.translate(0, -(D - r * r / D) / 2, 0);
  const cm = new T.Mesh(cg, new T.MeshBasicMaterial({color: 0x9d8cff, transparent: true, opacity: 0.2, side: T.DoubleSide, depthWrite: false}));
  cm.position.copy(C); cm.quaternion.setFromUnitVectors(new T.Vector3(0, -1, 0), u.clone().negate()); cone.add(cm);
  const ring = (rad, centre, col) => { const g = new T.TorusGeometry(rad, 0.11, 8, 200); const m = new T.Mesh(g, new T.MeshBasicMaterial({color: col, transparent: true})); m.position.copy(centre); m.lookAt(centre.clone().add(u)); return m; };
  cone.add(ring(rc, cc, 0xb9adff));
  const dot = new T.Mesh(new T.SphereGeometry(0.42, 24, 16), new T.MeshBasicMaterial({color: 0xff4d5e, transparent: true})); dot.position.copy(C); cone.add(dot);
  parts.cone = cone;
  for (const m of Object.values(parts)) { m.userData.base = m.position.clone(); group.add(m); }
  // label anchors: each part's centroid, plus the named interface points
  info.anchors = {corner: C, ductU: new T.Vector3(...info.ducts.upper_lid), ductL: new T.Vector3(...info.ducts.lower_lid), touchU: new T.Vector3(...info.touches.upper_lid)};
  for (const [k, m] of Object.entries(parts)) if (m.geometry) { m.geometry.computeBoundingBox(); info.anchors[k] = m.geometry.boundingBox.getCenter(new T.Vector3()).add(m.position); }
  resize(); go(0, true); stage.classList.add('ready'); requestAnimationFrame(loop);
}

// Each step names: which parts show, how far each is lifted out (mm, eye frame), opacity, and the camera.
function pose(i) { return STEPS[i]; }
const cur = {}; // part -> {off:Vector3, op}
function go(i, instant) {
  step = (i + STEPS.length) % STEPS.length; const s = pose(step);
  const from = {}, to = {};
  for (const k of Object.keys(parts)) {
    const m = parts[k], o = s.parts[k] || {show: 0};
    from[k] = {off: m.position.clone().sub(m.userData.base), op: m.userData.op ?? 1};
    to[k] = {off: new T.Vector3(...(o.off || [0, 0, 0])), op: o.show ?? 1};
  }
  const camFrom = cam.position.clone(), tgFrom = controls.target.clone();
  const camTo = new T.Vector3(...s.cam), tgTo = new T.Vector3(...s.target);
  anim = {t: performance.now(), dur: instant || reduce ? 1 : 1500, from, to, camFrom, camTo, tgFrom, tgTo};
  showLabel(s);
  document.querySelectorAll('#hero-steps button').forEach((b, j) => b.setAttribute('aria-current', j === step));
}
function ease(x) { return x < .5 ? 4 * x * x * x : 1 - (-2 * x + 2) ** 3 / 2; }
function setOp(m, op) { m.visible = op > 0.01; m.traverse(o => { if (o.material) { o.material.opacity = (o.userData.op0 ?? (o.userData.op0 = o.material.opacity)) * op; } }); m.userData.op = op; }
function loop(now) {
  if (anim) {
    const a = Math.min(1, (now - anim.t) / anim.dur), e = ease(a);
    for (const k of Object.keys(parts)) {
      const m = parts[k], f = anim.from[k], t = anim.to[k];
      m.position.copy(m.userData.base).add(f.off.clone().lerp(t.off, e));
      setOp(m, f.op + (t.op - f.op) * e);
    }
    cam.position.lerpVectors(anim.camFrom, anim.camTo, e); controls.target.lerpVectors(anim.tgFrom, anim.tgTo, e);
    if (a >= 1) anim = null;
  }
  if (playing && !anim && now - t0 > (STEPS[step].hold || 5200)) { t0 = now; go(step + 1); }
  if (!anim && !reduce) group.rotation.y = Math.sin(now / 5200) * 0.12;
  controls.update();
  if (parts.iris && parts.iris.userData.rtUpdate) { const c = parts.cornea, ir = parts.iris, off = c && c.userData.base && ir.userData.base ? c.position.clone().sub(c.userData.base).distanceTo(ir.position.clone().sub(ir.userData.base)) : 0;
    parts.iris.userData.rtUpdate(cam, [key, fill, rim], c && c.visible ? Math.max(0, 1 - off / 1.5) * (c.userData.op ?? 1) : 0); }
  renderer.render(scene, cam); drawLeader();
  requestAnimationFrame(loop);
}
function showLabel(s) {
  label.innerHTML = `<div class="lab-no">${s.no}</div><h3>${s.title}</h3><p>${s.text}</p>${s.src ? `<p class="lab-src">${s.src}</p>` : ''}`;
}
function drawLeader() {
  const s = STEPS[step]; if (!s.anchor || anim) { leader.setAttribute('d', ''); document.getElementById('hero-dot').setAttribute('cx', -10); return; }
  const ap = parts[s.anchorPart || s.anchor] || parts.skin; const p = (typeof s.anchor === 'string' ? info.anchors[s.anchor].clone() : new T.Vector3(...s.anchor)).add(ap.position.clone().sub(ap.userData.base));
  p.applyMatrix4(group.matrixWorld).project(cam);
  const R = canvas.getBoundingClientRect(), S = stage.getBoundingClientRect(), L = label.getBoundingClientRect();
  const x = (p.x + 1) / 2 * R.width + R.left - S.left, y = (1 - p.y) / 2 * R.height + R.top - S.top;
  const lx = L.left - S.left + (L.left > R.left + R.width / 2 ? 0 : L.width), ly = L.top - S.top + 28;
  leader.setAttribute('d', `M${lx},${ly} L${x},${y}`); document.getElementById('hero-dot').setAttribute('cx', x); document.getElementById('hero-dot').setAttribute('cy', y);
}
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight; renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix();
  document.getElementById('hero-svg').setAttribute('viewBox', `0 0 ${stage.clientWidth} ${stage.clientHeight}`);
}
const ro = new ResizeObserver(resize); ro.observe(canvas);
document.getElementById('hero-prev').addEventListener('click', () => { playing = false; setPlay(); go(step - 1); setPlay(); });
document.getElementById('hero-next').addEventListener('click', () => { playing = false; go(step + 1); setPlay(); });
const pb = document.getElementById('hero-play');
function setPlay() { const last = step === STEPS.length - 1; pb.textContent = step === 0 ? 'Take it apart' : last ? 'Put it back together' : 'Next piece'; pb.removeAttribute('aria-pressed'); }
pb.addEventListener('click', () => { go(step === STEPS.length - 1 ? 0 : step + 1); setPlay(); });
document.getElementById('hero-steps').innerHTML = STEPS.map((s, j) => `<button aria-label="${s.title}">${s.no}</button>`).join('');
document.querySelectorAll('#hero-steps button').forEach((b, j) => b.addEventListener('click', () => { playing = false; go(j); setPlay(); }));
stage.addEventListener('keydown', e => { if (e.key === 'ArrowRight') { go(step + 1); setPlay(); } if (e.key === 'ArrowLeft') { go(step - 1); setPlay(); } });
setPlay();
window.heroGo = (i) => { playing = false; go(i, true); setPlay(); };
build().catch(e => { stage.classList.add('failed'); label.innerHTML = '<p>The 3D model could not load in this viewer. The images above show the same build.</p>'; console.error(e); });
}
