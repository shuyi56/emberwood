// The eye's inner corner as a generative model: parameters in, pieces and contact lines out. EXPERIMENTAL.
//
//     import { eye, DEFAULTS, toOBJ } from './eye_generative.mjs'
//     const e = eye({ D: 15.0, reach: 0.305 })      // every key optional; see DEFAULTS
//     node tools/solvers/face/eye_generative.mjs [key=value ...] [--obj OUTDIR]      // prints the numbers
//
// A pure function with no solver and no state (a call takes under a millisecond, so there is nothing to cache). It is
// the closed-form core of the eye build (eye_region.py: seatString, seatPunctum, seatCone, enTip), kept to the
// relations that were checked against the solved head (build T1, docs in final-eye/HANDOFF.md):
//
//   1. A lid tied at the inner corner A and lying on the eyeball is a tangent line to a sphere. Every tangent from A
//      has the same length t = sqrt(D^2 - r^2), D = |A - centre|; s mm short of the touch point the lid stands
//      sqrt(r^2 + s^2) - r off the ball.
//   2. All the tangents from A make a cone about the line to the centre, half angle asin(r / D). The two lids are two
//      of its lines, meetAngle apart.
//   3. The puncta dip into the tear lake: a meniscus bridges `reach` mm, so D can be derived from the puncta's
//      stations instead of given: t = punctum + sqrt((r + reach)^2 - r^2), D = hypot(r, t)  (derive: true).
//   4. The lacus runs from the corner to the puncta along the corner's axis: punctum * cos(meetAngle / 2); the
//      caruncle takes carShare of it.
// Past its touch point each lid edge is a smooth line on the ball through its apex to the outer corner: that part is
// the design's (the Face Creator's opening), drawn here as a Hermite curve pressed onto the sphere, not derived.
//
// Frame: mm, origin at the eyeball's centre, x toward the nose, y up, z forward. Mirror x for the other eye.

export const DEFAULTS = {
  r: 12.1,                     // eyeball radius (measured: axial length about 24 mm)
  D: 15.59,                    // inner corner's distance from the centre (build T1; Gao's 59 women give 15.0 pupil to corner)
  derive: false,               // true: D from the puncta and the meniscus (relation 3) instead of the value above
  cornerDir: [14.57, -3.10, 4.61],      // direction from the centre to the inner corner (design; build T1)
  meetAngle: 60,               // degrees between the lids at the inner corner, seen from the front (measured, Entokey)
  tilt: 0,                     // degrees: turns the pair of lids about the corner-to-centre line (design; fitted to T1 below)
  punctumUp: 6.0, punctumLo: 6.5,       // mm from the corner along each lid (measured, eyeplastics.com)
  reach: 0.305,                // mm a tear meniscus bridges (measured, Wang 2008: 0.27 to 0.34)
  apexUp: [0.44, 4.17], apexLo: [-0.40, -5.71],      // x, y of each lid edge's highest and lowest point (design)
  outer: [-11.16, -1.57],      // x, y of the outer corner, on the ball (design)
  outerAngle: 38,              // degrees between the lids at the outer corner (measured, Gao: 38.2)
  margin: 2.0,                 // mm, the lid edge's thickness (measured, Entokey)
  film: 0.15,                  // mm of tear film under the lid (guessed)
  carShare: 0.6,               // the caruncle's share of the lacus (measured: 3 mm beside a 2 mm plica)
  carStand: 1.5,               // mm the caruncle stands (measured, Valencia 2019)
  steps: 24,                   // points per stretch of a lid line
}
const TILT_T1 = 0.8      // degrees: the tilt at which the two lines pass nearest build T1's lids where they come onto the ball (fitted; they pass within 1.8 mm, T1's lids being rounded at the tip)

const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const len = a => Math.hypot(a[0], a[1], a[2]), unit = a => mul(a, 1 / len(a))
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const rad = d => d * Math.PI / 180, deg = x => x * 180 / Math.PI

function onBall(xy, r) { return [xy[0], xy[1], Math.sqrt(Math.max(r * r - xy[0] * xy[0] - xy[1] * xy[1], 0))] }
function hermite(p0, m0, p1, m1, n, r) {      // a Hermite curve pressed onto the ball (its end points are on it already)
  const out = []
  for (let i = 1; i <= n; i++) {
    const s = i / n, a = 2 * s ** 3 - 3 * s ** 2 + 1, b = s ** 3 - 2 * s ** 2 + s, c = -2 * s ** 3 + 3 * s ** 2, d = s ** 3 - s ** 2
    out.push(mul(unit(add(add(mul(p0, a), mul(m0, b)), add(mul(p1, c), mul(m1, d)))), r))
  }
  return out
}

export function eye(params = {}) {
  const p = { ...DEFAULTS, ...params }, r = p.r
  const tOf = L => L + Math.sqrt((r + p.reach) ** 2 - r * r)      // (relation 3)
  const D = p.derive ? Math.hypot(r, tOf(0.5 * (p.punctumUp + p.punctumLo))) : Math.max(p.D, r + 1e-6)
  const t = Math.sqrt(D * D - r * r), alpha = Math.asin(r / D)      // (relations 1 and 2)
  const A = mul(unit(p.cornerDir), D), ch = mul(A, -1 / D)
  const n1 = unit(sub([0, 0, 1], mul(ch, ch[2]))), n2 = cross(ch, n1)      // (n1: the cone's forward side, toward the viewer)
  const line = psi => add(mul(ch, Math.cos(alpha)), mul(add(mul(n1, Math.cos(psi)), mul(n2, Math.sin(psi))), Math.sin(alpha)))
  const psi0 = rad(p.tilt + TILT_T1), seen = d => { const a = line(psi0 + d), b = line(psi0 - d); return deg(Math.acos((a[0] * b[0] + a[1] * b[1]) / Math.hypot(a[0], a[1]) / Math.hypot(b[0], b[1]))) }
  let lo = 0, hi = 0.5 * Math.PI      // (meetAngle is the angle seen from the front, as it is measured on photographs: two cone lines 2 * delta apart in azimuth, delta found by halving)
  for (let i = 0; i < 40; i++) { const m = 0.5 * (lo + hi); if (seen(m) < p.meetAngle) lo = m; else hi = m }
  const delta = 0.5 * (lo + hi)
  let gs = [line(psi0 + delta), line(psi0 - delta)]; if (gs[0][1] < gs[1][1]) gs.reverse()      // (upper first)
  const E = onBall(p.outer, r), half = rad(0.5 * p.outerAngle), lids = {}
  for (const [name, g, apexXY, L, sgn] of [['upper', gs[0], p.apexUp, p.punctumUp, 1], ['lower', gs[1], p.apexLo, p.punctumLo, -1]]) {
    const T = add(A, mul(g, t)), apex = onBall(apexXY, r), pts = [], gap = [], along = []
    for (let i = 0; i <= p.steps; i++) { const s = t * i / p.steps, q = add(A, mul(g, s)); pts.push(q); gap.push(len(q) - r); along.push(s) }      // (the straight part: corner to touch point)
    const reachT = len(sub(apex, T)), reachE = len(sub(E, apex)), nE = unit(E)
    const lat = unit(sub([-1, 0, 0], mul(unit(apex), -unit(apex)[0])))      // (along the ball toward the outer corner at the apex)
    const inE = unit(sub(sub(E, apex), mul(nE, dot(sub(E, apex), nE)))), upE = cross(nE, inE)
    const tE = add(mul(inE, Math.cos(half)), mul(upE, -sgn * Math.sin(half) * Math.sign(upE[1] || 1)))      // (the two lids close on the outer corner at outerAngle)
    for (const q of [...hermite(T, mul(g, reachT), apex, mul(lat, reachT), p.steps, r), ...hermite(apex, mul(lat, reachE), E, mul(tE, reachE), p.steps, r)]) {
      along.push(along[along.length - 1] + len(sub(q, pts[pts.length - 1]))); pts.push(q); gap.push(0)
    }
    const P = add(A, mul(g, Math.min(L, t)))
    lids[name] = { line: pts, gap, along, direction: g, touch: { point: T, along: t }, apex, punctum: { point: P, along: L, gap: L < t ? Math.hypot(r, t - L) - r : 0 } }
  }
  // pieces as meshes
  const edge = name => {      // (the lid edge: a strip `margin` thick standing off the surface, wet row on a tear film)
    const l = lids[name], v = [], f = [], n = l.line.length
    for (const q of l.line) { const u = unit(q); v.push(add(q, mul(u, p.film)), add(q, mul(u, p.film + p.margin))) }
    for (let i = 0; i < n - 1; i++) f.push([2 * i, 2 * i + 2, 2 * i + 3], [2 * i, 2 * i + 3, 2 * i + 1])
    return { v, f }
  }
  const meniscus = name => {      // (from the lid's line to its foot on the ball, where a meniscus can bridge)
    const l = lids[name], v = [], f = []; let k = 0
    for (let i = 0; i < l.line.length - 1; i++) {
      if (l.gap[i] > 2 * p.reach || l.gap[i + 1] > 2 * p.reach) continue
      const a = l.line[i], b = l.line[i + 1]; v.push(a, b, mul(unit(b), r), mul(unit(a), r)); f.push([k, k + 1, k + 2], [k, k + 2, k + 3]); k += 4
    }
    return { v, f }
  }
  const bis = unit(add(gs[0], gs[1])), across = unit(sub(gs[0], gs[1])), out = cross(bis, across)
  const lacus = 0.5 * (p.punctumUp + p.punctumLo) * Math.cos(rad(0.5 * p.meetAngle))      // (relation 4)
  const ca = 0.5 * p.carShare * lacus, cc = add(A, mul(bis, p.reach + ca))
  const cb = Math.max((p.reach + ca) * Math.tan(Math.acos(Math.min(1, dot(bis, gs[0])))) - p.reach, 0.3)      // (half the room between the lids at its middle, less a meniscus each side)
  const car = { centre: cc, axes: [ca, cb, Math.min(p.carStand, ca, cb)], frame: [bis, across, Math.sign(out[2] || 1) > 0 ? out : mul(out, -1)], v: [], f: [] }
  const nu = 12, nv = 8
  for (let j = 0; j <= nv; j++) for (let i = 0; i < nu; i++) {
    const th = 2 * Math.PI * i / nu, ph = Math.PI * j / nv
    car.v.push(add(cc, add(add(mul(car.frame[0], car.axes[0] * Math.sin(ph) * Math.cos(th)), mul(car.frame[1], car.axes[1] * Math.sin(ph) * Math.sin(th))), mul(car.frame[2], car.axes[2] * Math.cos(ph)))))
  }
  for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) { const a = j * nu + i, b = j * nu + (i + 1) % nu; car.f.push([a, b, b + nu], [a, b + nu, a + nu]) }
  return {
    params: p, eyeball: { centre: [0, 0, 0], r },
    corner: { point: A, D, tangentLength: t, coneHalfAngle: deg(alpha), gap: D - r, axis: ch },
    outerCorner: E, lids,
    lacus: { length: lacus, caruncleBreadth: 2 * ca, caruncleHeight: 2 * cb },
    pieces: { upper_lid_edge: edge('upper'), lower_lid_edge: edge('lower'), tear_meniscus_upper: meniscus('upper'), tear_meniscus_lower: meniscus('lower'), caruncle: { v: car.v, f: car.f } },
    caruncle: { centre: car.centre, axes: car.axes, frame: car.frame },
    numbers: {
      tangentLength: t, coneHalfAngle: deg(alpha), cornerGap: D - r,
      gapAtUpperPunctum: lids.upper.punctum.gap, gapAtLowerPunctum: lids.lower.punctum.gap,
      meetAngleInSpace: deg(Math.acos(dot(gs[0], gs[1]))), meetAngleSeen: seen(delta), lacus,
    },
  }
}

export function lidSheet(e, name, height, ns = 40, nv = 8) {
  // the lid's stiff plate (tarsus) as a grid on the ball: ns + 1 stations along the edge from where it touches the ball to
  // the outer corner (even in length), nv + 1 rows up to `height` mm from the edge along the ball, away from the opening.
  // Row and station are the plate's own coordinates, so the same call on another pose gives the same material points
  const l = e.lids[name], r = e.eyeball.r, i0 = e.params.steps, P = l.line.slice(i0), L = [0]
  for (let i = 1; i < P.length; i++) L.push(L[i - 1] + len(sub(P[i], P[i - 1])))
  const at = u => { let i = 1; while (i < L.length - 1 && L[i] < u) i++; const f = (u - L[i - 1]) / Math.max(L[i] - L[i - 1], 1e-9); return mul(unit(add(mul(P[i - 1], 1 - f), mul(P[i], f))), r) }
  const sgn = name === 'upper' ? 1 : -1, grid = [], tot = L[L.length - 1]
  for (let j = 0; j <= nv; j++) grid.push([])
  for (let i = 0; i <= ns; i++) {
    const u = tot * i / ns, q = at(u), a = at(Math.max(u - 0.05, 0)), b = at(Math.min(u + 0.05, tot)), n = unit(q)
    let w = unit(cross(n, sub(b, a))); if (w[1] * sgn < 0) w = mul(w, -1)      // (along the ball, square to the edge, away from the opening)
    for (let j = 0; j <= nv; j++) { const ang = height * j / nv / r; grid[j].push(add(mul(q, Math.cos(ang)), mul(w, r * Math.sin(ang)))) }
  }
  return { grid, edgeLength: tot }
}

export function blink(b, params = {}) {
  // EXPERIMENTAL: the model closed by a share b (0 open, 1 shut). The upper lid does the travel (aperture 9.8 mm shut in
  // a blink, PMC4043155); the lower lid's rise (closeRise, 1 mm) is GUESSED. The angles at both corners close with b
  const p = { ...DEFAULTS, ...params }, rise = params.closeRise ?? 1.0, yc = p.apexLo[1] + rise
  return eye({ ...p, apexUp: [p.apexUp[0] + (p.apexLo[0] - p.apexUp[0]) * b, p.apexUp[1] + (yc - p.apexUp[1]) * b], apexLo: [p.apexLo[0], p.apexLo[1] + rise * b],
    meetAngle: Math.max(p.meetAngle * (1 - b), 0.5), outerAngle: Math.max(p.outerAngle * (1 - b), 0.5) })
}

export function toOBJ(mesh, name = 'piece') {
  return `# ${name}, mm, origin at the eyeball's centre, x toward the nose, y up, z forward\n` + mesh.v.map(q => `v ${q.map(x => x.toFixed(4)).join(' ')}`).join('\n') + '\n' + mesh.f.map(q => `f ${q.map(i => i + 1).join(' ')}`).join('\n') + '\n'
}

if (typeof process !== 'undefined' && process.argv[1] && import.meta.url.endsWith(process.argv[1].split('/').pop())) {
  const a = process.argv.slice(2), kv = {}, oi = a.indexOf('--obj')
  for (const x of a) if (x.includes('=')) { const [k, v] = x.split('='); kv[k] = v === 'true' ? true : v === 'false' ? false : Number(v) }
  const bi = a.indexOf('--blink')
  if (bi >= 0) {      // --blink N OUT.json: N + 1 poses from open to shut, each lid's plate as a grid (upper 10 mm, lower 4 mm: PMC6486383, 8 to 12 and 3 to 5)
    const fs = await import('node:fs'), N = Number(a[bi + 1]), frames = []
    for (let i = 0; i <= N; i++) {
      const e = blink(i / N, kv), f = { b: i / N, numbers: e.numbers, corner: e.corner.point, r: e.eyeball.r, lids: {} }
      for (const [nm, h] of [['upper', kv.tarsusUp ?? 10], ['lower', kv.tarsusLo ?? 4]]) f.lids[nm] = { ...lidSheet(e, nm, h), line: e.lids[nm].line, touch: e.lids[nm].touch.point, direction: e.lids[nm].direction }
      frames.push(f)
    }
    fs.writeFileSync(a[bi + 2], JSON.stringify(frames)); console.log('blink:', N + 1, 'poses to', a[bi + 2])
  }
  const e = eye(kv); console.log(JSON.stringify(e.numbers, (k, v) => typeof v === 'number' ? +v.toFixed(3) : v, 1))
  if (oi >= 0) {
    const fs = await import('node:fs'); fs.mkdirSync(a[oi + 1], { recursive: true })
    for (const [k, m] of Object.entries(e.pieces)) fs.writeFileSync(`${a[oi + 1]}/${k}.obj`, toOBJ(m, k))
  }
}
