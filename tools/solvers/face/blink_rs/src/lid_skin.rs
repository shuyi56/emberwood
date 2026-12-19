//! The lid's skin in a blink, solved: an elastic membrane from the moving tarsal plates to the orbital rim. EXPERIMENTAL.
//!
//!     lid_skin SKIN.json OUT.json [cache=DIR]
//!
//! SKIN.json (written by blink_render.py --skin): the face's mesh round the eye (V, F), the vertices tied to the plates
//! (`pinned`, with their place in every pose: the skin over the tarsus is held to it, the pretarsal skin is firmly
//! adherent), the vertices held still (`fixed`, the skin at the orbital rim and beyond), the ball (c, r) and the poses.
//! The rest of the skin is free: struts on the mesh's edges for stretch, and a hinge on each interior edge for bending
//! (the discrete shell of Grinspun, Hirani, Desbrun and Schroeder 2003: energy (D / 2) 3 |e|^2 / A_e (theta - theta0)^2,
//! D = E h^3 / 12, the dihedral's gradient from Bridson, Marino and Fedkiw 2003), its rest shape the open eye's, kept
//! off the ball by `clear` mm. That hinge bending is EXPERIMENTAL and only with `bend=hinge`: on the folded lid (eye_region
//! pocket=1) its L-BFGS stalls after about 100 steps from the second pose (2026-12-19). The default is still a strut across
//! each pair of triangles, about 0.13 of the membrane's stiffness: across a 1 mm fold it holds the fold's curl like a
//! hoop, so the fold's edge stays rolled while the lid shuts. The true bending stiffness of 0.5 mm skin flattens a 1 mm
//! roll for the energy of about 8 % stretch over 10 mm. Skin: shear modulus 2.32 kPa (Weickenmeier
//! et al. 2015, suction on the face, inverse FE), so E = 3 mu = 7 kPa; 0.5 mm thick (the eyelid's skin, the body's
//! thinnest: MEASURED range 0.4 to 0.6). Each pose starts from the one before and is cached on its inputs.
use serde_json::{json, Value};
use std::{collections::HashMap, fs, path::PathBuf, time::Instant};
mod lbfgs;
mod pd;
use lbfgs::{lbfgs_capped, lbfgs_pre, V3};

const E_SKIN: f64 = 0.007; // MPa (3 x 2.32 kPa)
const H_SKIN: f64 = 0.5; // mm
const HINGE_SHAPE: f64 = 0.05; // a hinge needs both triangles at least this area over its edge squared (E)
const STEP_CAP: f64 = 0.1; // (bend=hinge only) mm, the most a point moves in one L-BFGS step (E: a quarter of the mesh's 0.4 mm edge, so no triangle flips in one step)
const CLEAR: f64 = 0.3; // mm off the ball (GUESSED)
const GAP: f64 = 0.2; // mm, skin on skin: the fold's underside is kept this far off the lid skin it lies on (`contact`), the gap eye_region leaves between them (POCKET_GAP, E)
const REACH: f64 = 0.6; // mm: a contact point is held off a lid vertex's tangent plane only within this distance of it across the plane (E: about 1.5 edges of the 0.4 mm mesh)
const CONTACT_RAMP: f64 = 0.001; // the contact's stiffness in the first round, as a share of the last (E: penalty continuation)
const ROUNDS: usize = 8;
const SLACK_ALONG: f64 = 0.09; // skin's in vivo pre-stretch along its tension lines, taken up before it resists shortening: excised human skin shrinks 9 % parallel to Langer's lines (Ridge and Wright, via Destrade et al.); on the upper lid the lines run along the lid
const SLACK_ACROSS: f64 = 0.05; // the same across the lines: 5 % (same source) // contact pairs are found again this many times a pose, the L-BFGS run in between (E)
const SRC: &str = include_str!("lid_skin.rs");

fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn norm(a: V3) -> f64 { (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() }
fn v3(v: &Value) -> V3 { let a = v.as_array().unwrap(); [a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()] }
fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
/// the dihedral angle at edge x3 x4 between triangles (x1, x3, x4) and (x2, x4, x3)
fn dihedral(x: &[V3], h: [usize; 4]) -> f64 {
    let (x1, x2, x3, x4) = (x[h[0]], x[h[1]], x[h[2]], x[h[3]]); let e = sub(x4, x3);
    let n1 = cross(sub(x1, x3), sub(x1, x4)); let n2 = cross(sub(x2, x4), sub(x2, x3));
    (dot(cross(n1, n2), e) / norm(e).max(1e-12)).atan2(dot(n1, n2))
}
/// its gradient (Bridson, Marino and Fedkiw 2003; sign checked against finite differences): d theta / d x_i
fn dihedral_grad(x: &[V3], h: [usize; 4]) -> [V3; 4] {
    let (x1, x2, x3, x4) = (x[h[0]], x[h[1]], x[h[2]], x[h[3]]); let e = sub(x4, x3); let l = norm(e).max(1e-12);
    let n1 = cross(sub(x1, x3), sub(x1, x4)); let n2 = cross(sub(x2, x4), sub(x2, x3)); let q1 = dot(n1, n1).max(1e-18); let q2 = dot(n2, n2).max(1e-18);
    let a1 = [n1[0] / q1, n1[1] / q1, n1[2] / q1]; let a2 = [n2[0] / q2, n2[1] / q2, n2[2] / q2];
    let sc = |a: V3, k: f64| [a[0] * k, a[1] * k, a[2] * k]; let ad = |a: V3, b: V3| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    let u1 = sc(a1, l); let u2 = sc(a2, l); let u3 = ad(sc(a1, dot(sub(x1, x4), e) / l), sc(a2, dot(sub(x2, x4), e) / l)); let u4 = ad(sc(a1, -dot(sub(x1, x3), e) / l), sc(a2, -dot(sub(x2, x3), e) / l));
    [sc(u1, -1.0), sc(u2, -1.0), sc(u3, -1.0), sc(u4, -1.0)]
}
fn fnv(h: u64, b: &[u8]) -> u64 { let mut h = h; for x in b { h ^= *x as u64; h = h.wrapping_mul(0x100000001b3); } h }

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let js: Value = serde_json::from_str(&fs::read_to_string(&a[0]).unwrap()).unwrap();
    let v0: Vec<V3> = js["V"].as_array().unwrap().iter().map(v3).collect(); let n = v0.len();
    let rest_len: HashMap<(usize, usize), (f64, f64)> = js.get("rest_len").and_then(|v| v.as_array()).map(|v| v.iter().map(|e| { let e = e.as_array().unwrap(); let (p, q) = (e[0].as_u64().unwrap() as usize, e[1].as_u64().unwrap() as usize); ((p.min(q), p.max(q)), (e[2].as_f64().unwrap(), e.get(3).and_then(|k| k.as_f64()).unwrap_or(1.0))) }).collect()).unwrap_or_default();      // (an optional 4th entry: the edge's stiffness times this, for a tape sewn along it: blink_render's bridle)      // (rest lengths cut to a pattern, not read off the mesh: blink_render's fold rows at their unrolled length)
    let f: Vec<[usize; 3]> = js["F"].as_array().unwrap().iter().map(|t| { let t = t.as_array().unwrap(); [t[0].as_u64().unwrap() as usize, t[1].as_u64().unwrap() as usize, t[2].as_u64().unwrap() as usize] }).collect();
    let pinned: Vec<usize> = js["pinned"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let fixed: Vec<usize> = js["fixed"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let c = v3(&js["c"]); let r = js["r"].as_f64().unwrap();
    // kind: 0 free, 1 pinned, 2 fixed
    let ids = |k: &str| -> Vec<usize> { js.get(k).and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_u64().unwrap() as usize).collect()).unwrap_or_default() };
    let con = ids("contact"); let con_on = ids("contact_on");
    let self_i = ids("self_i"); let self_on = ids("self_on"); let selfgap: f64 = a.iter().find_map(|s| s.strip_prefix("selfgap=").and_then(|v| v.parse().ok())).unwrap_or(0.0);      // (the fold on itself: its front (self_i) kept selfgap off its underside's (self_on) tangent plane, as the fold keeps off the lid: a fold is skin and orbicularis turned on itself, two skin-orbicularis layers thick at least (2 x 0.57 mm at the crease, PMID 26914446))
    let mut vf_: Vec<Vec<usize>> = vec![vec![]; n]; for (ti, t) in f.iter().enumerate() { for &v in t { vf_[v].push(ti); } }
    let vnorm = |pos: &dyn Fn(usize) -> V3, b: usize| -> V3 { let mut nn = [0.0f64; 3]; for &ti in &vf_[b] { let t = f[ti]; let c_ = cross(sub(pos(t[1]), pos(t[0])), sub(pos(t[2]), pos(t[0]))); for c3 in 0..3 { nn[c3] += c_[c3]; } } let l = norm(nn).max(1e-12); [nn[0] / l, nn[1] / l, nn[2] / l] };
    let (self_sg, self_g): (HashMap<usize, f64>, HashMap<usize, f64>) = {      // (each underside vertex's side, from the open eye: its normal turned toward the front above it; each front point's gap, selfgap or less where the open eye has them closer)
        let p0 = |i: usize| v0[i]; let mut sg = HashMap::new(); let mut gg = HashMap::new();
        if selfgap > 0.0 { for &b in &self_on { let (mut bd, mut bf) = (f64::INFINITY, usize::MAX); for &i in &self_i { let d = sub(v0[i], v0[b]); let q = dot(d, d); if q < bd { bd = q; bf = i; } } if bf != usize::MAX { let nb = vnorm(&p0, b); sg.insert(b, if dot(nb, sub(v0[bf], v0[b])) >= 0.0 { 1.0 } else { -1.0 }); } }
            for &i in &self_i { let (mut bd, mut bb) = (f64::INFINITY, usize::MAX); for &b in &self_on { let d = sub(v0[i], v0[b]); let q = dot(d, d); if q < bd { bd = q; bb = b; } } if bb != usize::MAX { let nb = vnorm(&p0, bb); let sn = sg[&bb] * dot(sub(v0[i], v0[bb]), nb); gg.insert(i, selfgap.min(sn - 0.01)); } } }
        (sg, gg) };      // (skin on skin: the points kept off (contact) the lid skin they lie on (contact_on); blink_render --pencil: the fold's own skin over the pretarsal band)
    let gap0: HashMap<usize, f64> = {      // (each contact point's own gap: GAP, or less where the open eye already lies closer (the pocket flattened onto the plate toward the corners): the open eye is the rest and must cost nothing)
        let mut nr0 = vec![[0.0f64; 3]; n]; for t in &f { let nn = cross(sub(v0[t[1]], v0[t[0]]), sub(v0[t[2]], v0[t[0]])); for &v in t { for c3 in 0..3 { nr0[v][c3] += nn[c3]; } } }
        let cc = v3(&js["c"]);
        con.iter().map(|&i| { let (mut bd, mut bb) = (f64::INFINITY, usize::MAX); for &b in &con_on { let d = sub(v0[i], v0[b]); let q = dot(d, d); if q < bd { bd = q; bb = b; } }
            if bb == usize::MAX { return (i, GAP); } let l = norm(nr0[bb]).max(1e-12); let mut nv = [nr0[bb][0] / l, nr0[bb][1] / l, nr0[bb][2] / l]; if dot(nv, sub(v0[bb], cc)) < 0.0 { nv = [-nv[0], -nv[1], -nv[2]]; }
            (i, GAP.min(dot(sub(v0[i], v0[bb]), nv) - 0.01)) }).collect() };
    let mut kind = vec![0u8; n]; for &i in &pinned { kind[i] = 1; } for &i in &fixed { kind[i] = 2; }
    let free: Vec<usize> = (0..n).filter(|&i| kind[i] == 0).collect(); let mut slot = vec![usize::MAX; n]; for (k, &i) in free.iter().enumerate() { slot[i] = k; }
    // struts: edges (stretch) and the opposite corners of each edge's two triangles (bending)
    let mut edges: HashMap<(usize, usize), Vec<(usize, usize, usize)>> = HashMap::new();
    for t in &f { for k in 0..3 { let (p, q, o) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]); edges.entry((p.min(q), p.max(q))).or_default().push((p, q, o)); } }
    let lid_dir: Vec<V3> = js.get("lid_dir").and_then(|v| v.as_array()).map(|a| a.iter().map(v3).collect()).unwrap_or_default();      // (per vertex, the direction along the lid, its skin tension lines; zero where unknown: there the smaller slack. Absent: no slack, skin resists any shortening as before)
    let mut slk: Vec<f64> = vec![];      // (per strut: the share of its length it may lose for free, the skin's pre-stretch relaxing; tension field theory, Stein and Hedgepeth 1961: a membrane carries no compression, it goes slack)
    let stiff_k: f64 = js.get("stiff_k").and_then(|v| v.as_f64()).unwrap_or(1.0); let mut stiff = vec![false; n]; for i in ids("stiff") { stiff[i] = true; } let stiff_kb: f64 = js.get("stiff_kb").and_then(|v| v.as_f64()).unwrap_or(1.0); let mut sw = vec![1.0f64; n]; if let Some(a_) = js.get("stiff_w").and_then(|v| v.as_array()) { for (q, w) in ids("stiff").iter().zip(a_.iter()) { sw[*q] = w.as_f64().unwrap(); } }      // (stiff_w, parallel to stiff: each plate point's share of the plate, 0..1; an edge takes the smaller of its ends', and its stiffness is the skin's times stiff_k to that power, so the plate's edge fades into the skin in even steps, as a tailor grades a canvas's edge)      // (the plate's bending struts, all four corners in it: times stiff_kb)      // (a plate in the sheet: an edge with both ends in `stiff` has its membrane stiffness times stiff_k and no slack. blink_render --pencil: the tarsus, which keeps its length)
    let mut st: Vec<(usize, usize, f64, f64)> = vec![]; let ks = E_SKIN * H_SKIN; let dflex = E_SKIN * H_SKIN.powi(3) / 12.0;
    let mut soft = vec![false; n]; if let Some(fl) = js.get("fold").and_then(|v| v.as_array()) { for x in fl { soft[x.as_u64().unwrap() as usize] = true; } }
    let foldbend: f64 = a.iter().find_map(|s| s.strip_prefix("foldbend=").and_then(|v| v.parse().ok())).unwrap_or(1.0);      // (the fold's own skin, eye_region pocket=1: its bending struts times this)
    let hinge_mode = a.iter().any(|s| s == "bend=hinge"); let quad_mode = a.iter().any(|s| s == "bend=quad"); let mut quads: Vec<([usize; 4], [f64; 4], f64)> = vec![]; let mean_e: f64 = edges.keys().map(|&(p, q)| norm(sub(v0[p], v0[q]))).sum::<f64>() / edges.len() as f64; let kb = dflex / (mean_e * mean_e);
    let hs: f64 = std::env::var("HINGE_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);      // (diagnostics only: the hinges' stiffness times this)
    if let Some(t_) = js.get("ties").and_then(|v| v.as_array()) { for e in t_ { let e = e.as_array().unwrap(); let (p, q) = (e[0].as_u64().unwrap() as usize, e[1].as_u64().unwrap() as usize); if kind[p] != 0 && kind[q] != 0 { continue; } st.push((p, q, e[2].as_f64().unwrap(), ks * e[3].as_f64().unwrap())); slk.push(0.0); } }      // (ties: struts between points not joined by the mesh, [a, b, rest length, stiffness over the skin's]: blink_render's levator fibres from the crease to the tarsus's top)
    let tense: f64 = a.iter().find_map(|s| s.strip_prefix("tense=").and_then(|v| v.parse().ok())).unwrap_or(0.0);      // (tense=F: the fold's skin (both ends in `fold`) carries its in vivo pre-stretch as tension: its natural length is its length here less the slack share times F, and it has no free slack. As slack, the pre-stretch let the fold shorten for nothing, so it went limp and crumpled where it broke; skin lies along its tension lines in vivo, stretched 9 % along them and 5 % across (Ridge and Wright, via Destrade et al.), and is tense, not slack)
    let padstitch: f64 = a.iter().find_map(|s| s.strip_prefix("padstitch=").and_then(|v| v.parse().ok())).unwrap_or(0.0);
    let mut hinges: Vec<([usize; 4], f64, f64)> = vec![];      // (x1, x2 the opposite corners, x3, x4 the edge; theta0; stiffness)
    for (&(p, q), opp) in &edges {
        if kind[p] != 0 && kind[q] != 0 && opp.iter().all(|e| kind[e.2] != 0) { continue; }
        if !(kind[p] != 0 && kind[q] != 0) { let tp = stiff[p] && stiff[q]; let we = if tp { sw[p].min(sw[q]) } else { 0.0 }; let (l0_, kt_) = *rest_len.get(&(p.min(q), p.max(q))).unwrap_or(&(norm(sub(v0[p], v0[q])), 1.0)); st.push((p, q, l0_, ks * stiff_k.powf(we) * kt_));
            slk.push((1.0 - we) * if lid_dir.is_empty() { 0.0 } else { let e_ = sub(v0[q], v0[p]); let l_ = norm(e_).max(1e-12); let mut d_ = [lid_dir[p][0] + lid_dir[q][0], lid_dir[p][1] + lid_dir[q][1], lid_dir[p][2] + lid_dir[q][2]];
                if dot(d_, d_) < 1e-12 { SLACK_ACROSS } else { if dot(lid_dir[p], lid_dir[q]) < 0.0 { d_ = sub(lid_dir[p], lid_dir[q]); } let c2 = (dot(e_, d_) / (l_ * norm(d_).max(1e-12))).powi(2); SLACK_ALONG * c2 + SLACK_ACROSS * (1.0 - c2) } }); }
        if opp.len() == 2 && !hinge_mode && !quad_mode {      // (default: a strut across each pair of triangles, about 0.13 of the membrane's stiffness)
            let (o1, o2) = (opp[0].2, opp[1].2); if !(kind[p] != 0 && kind[q] != 0) && !(kind[o1] != 0 && kind[o2] != 0) { st.push((o1, o2, norm(sub(v0[o1], v0[o2])), if soft[o1] || soft[o2] || soft[p] || soft[q] { kb * foldbend } else if stiff[o1] && stiff[o2] && stiff[p] && stiff[q] { kb * stiff_kb.powf(sw[o1].min(sw[o2]).min(sw[p]).min(sw[q])) } else { kb })); slk.push(0.0); }
        }
        if opp.len() == 2 && quad_mode {      // (Bergou, Wardetzky, Harmon, Zorin and Grinspun 2006, "A quadratic bending model for inextensible surfaces": per interior edge x0 x1 with opposite corners x2, x3, the energy (D / 2) 3 / A_e |sum K_i x_i|^2 with cotangent weights K from the rest mesh. The rest is flat, as skin cut free is: the energy is quadratic, so the solve is smooth and never stalls)
            let (x0, x1, x2) = opp[0]; let x3 = opp[1].2;
            let ar = |i: usize, j: usize, k: usize| 0.5 * norm(cross(sub(v0[j], v0[i]), sub(v0[k], v0[i])));
            let el = norm(sub(v0[x1], v0[x0])); let (t1, t2) = (ar(x2, x0, x1), ar(x3, x0, x1));
            if t1.min(t2) < HINGE_SHAPE * el * el { continue; }
            let cot = |a: usize, b: usize, c: usize| { let (u, w) = (sub(v0[b], v0[a]), sub(v0[c], v0[a])); dot(u, w) / norm(cross(u, w)).max(1e-12) };      // (the cotangent of the angle at a)
            let (c01, c02, c03, c04) = (cot(x0, x1, x2), cot(x0, x1, x3), cot(x1, x0, x2), cot(x1, x0, x3));
            quads.push(([x0, x1, x2, x3], [c03 + c04, c01 + c02, -c01 - c03, -c02 - c04], 0.5 * dflex * 3.0 / (t1 + t2) * hs));
        }
        if opp.len() == 2 && padstitch > 0.0 && !hinge_mode && (soft[p] || soft[q]) && !(kind[p] != 0 && kind[q] != 0) {      // (padstitch=K: the fold's skin also gets a signed hinge with its rest dihedral, the way pad stitching sets a lapel's roll into its canvas. The distance struts cannot tell a curl from its mirror, so the roll turned inside out across the middle of the lid at shut (signed loop area +3 at rest, -3.5 at shut in columns 30 to 57, its ends still +) and tore at the inflections. Only the polish sees it: the projections run on the struts)
            let (a, b, o1) = opp[0]; let o2 = opp[1].2; let ids = [o1, o2, a, b];
            let ar = |i: usize, j: usize, k: usize| 0.5 * norm(cross(sub(v0[j], v0[i]), sub(v0[k], v0[i])));
            let el = norm(sub(v0[b], v0[a])); let (t1, t2) = (ar(o1, a, b), ar(o2, a, b)); let area = t1 + t2;
            if t1.min(t2) >= HINGE_SHAPE * el * el { hinges.push((ids, dihedral(&v0, ids), padstitch * 0.5 * dflex * 3.0 * el * el / area * hs)); }
        }
        if opp.len() == 2 && hinge_mode {
            let (a, b, o1) = opp[0]; let o2 = opp[1].2; let ids = [o1, o2, a, b];
            let ar = |i: usize, j: usize, k: usize| 0.5 * norm(cross(sub(v0[j], v0[i]), sub(v0[k], v0[i])));
            let el = norm(sub(v0[b], v0[a])); let (t1, t2) = (ar(o1, a, b), ar(o2, a, b)); let area = t1 + t2;
            if t1.min(t2) < HINGE_SHAPE * el * el { continue; }      // (a sliver's dihedral is ill-defined: the fold's pocket flattened to a speck on the lower lid, rows 0.004 mm apart; there the membrane alone holds the skin)
            hinges.push((ids, dihedral(&v0, ids), 0.5 * dflex * 3.0 * el * el / area * hs));
        }
    }
    let fast: Option<f64> = a.iter().find_map(|s| s.strip_prefix("fast=").and_then(|v| v.parse().ok()));      // (fast=RTOL: the preconditioned solve, lbfgs_pre, stopped when the energy falls by less than RTOL of itself over WIN iterations; the floors in one round when there is no contact)
    let mut dinv = vec![0.0f64; 3 * free.len()]; { let mut kd = vec![0.0f64; n]; for &(p, q, l0, k) in &st { kd[p] += k / l0; kd[q] += k / l0; } for (s_, &i) in free.iter().enumerate() { let v = 1.0 / kd[i].max(1e-12); for c3 in 0..3 { dinv[3 * s_ + c3] = v; } } }
    assert_eq!(st.len(), slk.len()); if tense > 0.0 { let ne = st.len(); for k in 0..ne { if k < slk.len() { let (p, q, l0, kk) = st[k]; if soft[p] && soft[q] && slk[k] > 0.0 { st[k] = (p, q, l0 * (1.0 - tense * slk[k]), kk); slk[k] = 0.0; } } } }
    let pdtol: Option<f64> = a.iter().find_map(|s| s.strip_prefix("pd=").and_then(|v| v.parse().ok()));      // (pd=TOL mm: projective dynamics (pd.rs), iterated until no point moves TOL in a step; used when the sheet is struts and floors only)
    let pdpolish: usize = a.iter().find_map(|s| s.strip_prefix("polish=").and_then(|v| v.parse().ok())).unwrap_or(0);
    let pd_perm: Vec<usize> = if pdtol.is_some() { let mut adj = vec![vec![]; free.len()]; for &(p, q, _, _) in &st { let (a_, b_) = (slot[p], slot[q]); if a_ != usize::MAX && b_ != usize::MAX && a_ != b_ { adj[a_].push(b_); adj[b_].push(a_); } } pd::rcm(&adj) } else { vec![] };
    let kball = 1000.0 * ks; let floor0: Vec<f64> = free.iter().map(|&i| (r + CLEAR).min(norm(sub(v0[i], c)))).collect();
    let cornea: Option<(V3, f64)> = js.get("cornea").and_then(|v| v.as_array()).map(|q| ([q[0].as_f64().unwrap(), q[1].as_f64().unwrap(), q[2].as_f64().unwrap()], q[3].as_f64().unwrap()));      // (the eye's front: the cornea, a second sphere bulging through the ball's; the floor is the union of the two. blink_render --pencil fits it from the eye build)
    let cfloor0: Vec<f64> = match cornea { Some((cc, rc)) => free.iter().map(|&i| (rc + CLEAR).min(norm(sub(v0[i], cc)))).collect(), None => vec![] };      // (no point is asked to sit further off the ball than it does in the open eye: the lining lies on it)
    let poses = js["poses"].as_array().unwrap(); let cache: PathBuf = a.iter().find_map(|s| s.strip_prefix("cache=").map(PathBuf::from)).unwrap_or(PathBuf::from(format!("{}.cache", a[1])));
    fs::create_dir_all(&cache).unwrap();
    let mut key = fnv(0xcbf29ce484222325, SRC.as_bytes()); key = fnv(key, fs::read(&a[0]).unwrap().as_slice());
    let nsub: usize = a.iter().find_map(|s| s.strip_prefix("sub=").and_then(|v| v.parse().ok())).unwrap_or(1); key = fnv(key, format!("{} {} {}", nsub, a.iter().filter(|s| s.starts_with("foldbend=") || s.starts_with("tense=") || s.starts_with("selfgap=") || s.starts_with("fast=") || s.starts_with("pd=") || s.starts_with("polish=") || s.starts_with("predict=") || s.starts_with("predpolish=") || s.starts_with("padstitch=")).cloned().collect::<Vec<_>>().join(" "), a.iter().filter(|s| s.starts_with("bend=")).cloned().collect::<Vec<_>>().join(" ")).as_bytes());
    let mut x: Vec<V3> = v0.clone(); let mut out = vec![]; let mut times = vec![];
    let predict = a.iter().any(|s| s == "predict=1"); let mut hist: Vec<Vec<V3>> = vec![]; let predpolish: usize = a.iter().find_map(|s| s.strip_prefix("predpolish=").and_then(|v| v.parse().ok())).unwrap_or(0);      // (predict=1: from the third pose on, each pose starts from the straight line through the last two solved poses, a secant predictor (Allgower & Georg, Introduction to Numerical Continuation Methods, ch. 2). The blink is one path through closure and the skin moves smoothly along it: measured on the solved poses the predictor lands within 0.05 mm (median) of the answer, the closed-form rolled shape 1.65 mm)
    for (pi, pose) in poses.iter().enumerate() {
        let tg: Vec<V3> = pose["pinned"].as_array().unwrap().iter().map(v3).collect(); let prev: Vec<V3> = pinned.iter().map(|&i| x[i]).collect(); for (k, &i) in pinned.iter().enumerate() { x[i] = tg[k]; }
        key = fnv(key, &(pi as u64).to_le_bytes()); let fc = cache.join(format!("skin_{:016x}.bin", key)); let t0 = Instant::now();
        let hit = if let Ok(b) = fs::read(&fc) { let y: Vec<f64> = b.chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(); for (k, &i) in free.iter().enumerate() { x[i] = [y[3 * k], y[3 * k + 1], y[3 * k + 2]]; } true } else {
            if let (Some(gi), Some(gx)) = (pose.get("guess_i").and_then(|v| v.as_array()), pose.get("guess_x").and_then(|v| v.as_array())) {      // (a starting shape for some free points in this pose, from a closed-form model: the solve relaxes it instead of the last pose's shape. blink_render --pencil: the fold rolled by lid_pencil.roll)
                for (q, gv) in gi.iter().zip(gx.iter()) { let i = q.as_u64().unwrap() as usize; if kind[i] == 0 { x[i] = v3(gv); } }
            }
            if predict && hist.len() >= 2 { let hard: std::collections::HashSet<usize> = pose.get("guess_hard").and_then(|v| v.as_array()).map(|v| v.iter().map(|q| q.as_u64().unwrap() as usize).collect()).unwrap_or_default();
                let (p1, p2) = (&hist[hist.len() - 1], &hist[hist.len() - 2]); for &i in free.iter() { if hard.contains(&i) { continue; } for c3 in 0..3 { x[i][c3] = 2.0 * p1[i][c3] - p2[i][c3]; } } }
            let mut z: Vec<V3> = free.iter().map(|&i| x[i]).collect();
            for ss in 1..=nsub {      // (sub=N: the plates' move split into N steps, each solved from the last)
            let mut xs = x.clone(); let tt = ss as f64 / nsub as f64; for (k, &i) in pinned.iter().enumerate() { for c3 in 0..3 { xs[i][c3] = prev[k][c3] + (tg[k][c3] - prev[k][c3]) * tt; } }
            let mut nrm = vec![[0.0f64; 3]; n];      // (the lid skin's vertex normals in this pose, outward from the ball: the contact's planes)
            if !con.is_empty() { for t in &f { let nn = cross(sub(xs[t[1]], xs[t[0]]), sub(xs[t[2]], xs[t[0]])); for &v in t { for c3 in 0..3 { nrm[v][c3] += nn[c3]; } } }
                for &b in &con_on { let l = norm(nrm[b]).max(1e-12); let mut nv = [nrm[b][0] / l, nrm[b][1] / l, nrm[b][2] / l]; if dot(nv, sub(xs[b], c)) < 0.0 { nv = [-nv[0], -nv[1], -nv[2]]; } nrm[b] = nv; } }
            let layer: Vec<(usize, usize, f64)> = match (pose.get("layer_i").and_then(|v| v.as_array()), pose.get("layer_b").and_then(|v| v.as_array()), pose.get("layer_g").and_then(|v| v.as_array())) {      // (a floor riding on the sheet itself: the fold's skin kept its gap off the lid skin under it, wherever the solve puts that lid; blink_render --pencil DEEP_LAYER 2)
                (Some(li), Some(lb), Some(lg)) => li.iter().zip(lb.iter()).zip(lg.iter()).filter_map(|((i, b_), g_)| { let i = i.as_u64().unwrap() as usize; if slot[i] == usize::MAX { None } else { Some((slot[i], b_.as_u64().unwrap() as usize, g_.as_f64().unwrap())) } }).collect(), _ => vec![] };
            let mut floor = floor0.clone(); let mut deep = !layer.is_empty();      // (a pose may raise some points' floors: the tissue under the fold, blink_render --pencil's deep layer)
            if let (Some(fi), Some(fr)) = (pose.get("floor_i").and_then(|v| v.as_array()), pose.get("floor_r").and_then(|v| v.as_array())) {
                for (q, rv) in fi.iter().zip(fr.iter()) { let i = q.as_u64().unwrap() as usize; if slot[i] != usize::MAX { floor[slot[i]] = floor[slot[i]].max(rv.as_f64().unwrap()); deep = true; } }
            }
            let nr_ = if con.is_empty() && (!deep || fast.is_some() || pdtol.is_some()) { 1 } else { ROUNDS };
            for rd in 0..nr_ {
            let kc = if nr_ > 1 { kball * CONTACT_RAMP.powf((nr_ - 1 - rd) as f64 / (nr_ - 1) as f64) } else { kball };      // (the contact stiffened round by round: a fold that starts up to 1.8 mm through the lid, shoved out at full stiffness at once, crushed its triangles (stretch to 3147 %) and the line search thrashed)      // (contact: each fold point paired with the nearest lid vertex under it, again every round as the fold moves)
            let pairs: Vec<(usize, V3, V3, f64)> = con.iter().filter_map(|&i| { let k = slot[i]; if k == usize::MAX { return None; } let p = z[k];
                let (mut bd, mut bb) = (f64::INFINITY, usize::MAX); for &b in &con_on { let d = sub(p, xs[b]); let q = dot(d, d); if q < bd { bd = q; bb = b; } }
                if bb != usize::MAX && bd.sqrt() < 3.0 * REACH { Some((k, xs[bb], nrm[bb], gap0[&i])) } else { None } }).collect();
            let spairs: Vec<(usize, usize, f64, f64)> = if selfgap > 0.0 { self_i.iter().filter_map(|&i| { let k = slot[i]; if k == usize::MAX { return None; } let g_ = *self_g.get(&i)?; if g_ <= 0.0 { return None; } let p = z[k];
                let (mut bd, mut bb) = (f64::INFINITY, usize::MAX); for &b in &self_on { let pb = if slot[b] != usize::MAX { z[slot[b]] } else { xs[b] }; let d = sub(p, pb); let q = dot(d, d); if q < bd { bd = q; bb = b; } }
                if bb != usize::MAX && bd.sqrt() < 3.0 * REACH { Some((k, bb, g_, self_sg[&bb])) } else { None } }).collect() } else { vec![] };      // (the fold on itself: each front point with the nearest underside vertex as the pose starts)
            let flc = std::cell::RefCell::new(floor.clone());      // (the floors the polish sees: the pose's, then the fat's as the projections left them)
            let fg = |zz: &[V3], g: &mut [V3]| -> f64 {
                for v in g.iter_mut() { *v = [0.0; 3]; }
                let at = |i: usize| if slot[i] != usize::MAX { zz[slot[i]] } else { xs[i] }; let mut e = 0.0;
                for (si, &(p, q, l0, k)) in st.iter().enumerate() {
                    let d = sub(at(p), at(q)); let l = norm(d).max(1e-12); let lo = l0 * (1.0 - slk[si]); let dl = if l >= l0 { l - l0 } else if l >= lo { 0.0 } else { l - lo };
                    let fr = k * dl / l0; e += 0.5 * k * dl * dl / l0;
                    for c3 in 0..3 { let gd = fr / l * d[c3]; if slot[p] != usize::MAX { g[slot[p]][c3] += gd; } if slot[q] != usize::MAX { g[slot[q]][c3] -= gd; } }
                }
                let xa: Vec<V3> = (0..n).map(|i| at(i)).collect();
                for &(h, w, kq) in &quads {
                    let mut v = [0.0; 3]; for j in 0..4 { let p_ = xa[h[j]]; for c3 in 0..3 { v[c3] += w[j] * p_[c3]; } }
                    e += kq * dot(v, v); for j in 0..4 { let s_ = slot[h[j]]; if s_ != usize::MAX { for c3 in 0..3 { g[s_][c3] += 2.0 * kq * w[j] * v[c3]; } } }
                }
                for &(h, t0, kh) in &hinges {
                    { let (x1, x2, x3, x4) = (xa[h[0]], xa[h[1]], xa[h[2]], xa[h[3]]); let l2 = dot(sub(x4, x3), sub(x4, x3)); let n1 = cross(sub(x1, x3), sub(x1, x4)); let n2 = cross(sub(x2, x4), sub(x2, x3));
                      if dot(n1, n1).min(dot(n2, n2)) < 1e-4 * l2 * l2 { continue; } }      // (a triangle squeezed to a sliver by the plate's move: its dihedral is undefined, the membrane holds it)
                    let mut d = dihedral(&xa, h) - t0; while d > std::f64::consts::PI { d -= 2.0 * std::f64::consts::PI; } while d < -std::f64::consts::PI { d += 2.0 * std::f64::consts::PI; }
                    e += kh * d * d; let gr = dihedral_grad(&xa, h);
                    for j in 0..4 { let s_ = slot[h[j]]; if s_ != usize::MAX { for c3 in 0..3 { g[s_][c3] += 2.0 * kh * d * gr[j][c3]; } } }
                }
                for &(k, b, gk, sgb) in &spairs {      // (the fold's front off its own underside's tangent plane, the plane moving with the underside)
                    let pb = at(b); let nb0 = vnorm(&|i: usize| at(i), b); let nb = [sgb * nb0[0], sgb * nb0[1], sgb * nb0[2]]; let d = sub(zz[k], pb); let sn = dot(d, nb); let tq = sub(d, [nb[0] * sn, nb[1] * sn, nb[2] * sn]);
                    if sn < gk && sn > gk - 2.0 && dot(tq, tq) < REACH * REACH { let pen = gk - sn; e += kc * pen * pen; for c3 in 0..3 { g[k][c3] -= 2.0 * kc * pen * nb[c3]; } if slot[b] != usize::MAX { for c3 in 0..3 { g[slot[b]][c3] += 2.0 * kc * pen * nb[c3]; } } }
                }
                for &(k, pb, nb, gk) in &pairs {      // (skin on skin: the fold held its gap off the lid's tangent plane where it lies over it)
                    let d = sub(zz[k], pb); let sn = dot(d, nb); let tq = sub(d, [nb[0] * sn, nb[1] * sn, nb[2] * sn]);
                    if sn < gk && sn > gk - 2.0 && dot(tq, tq) < REACH * REACH { let pen = gk - sn; e += kc * pen * pen; for c3 in 0..3 { g[k][c3] -= 2.0 * kc * pen * nb[c3]; } }
                }
                let flb = flc.borrow(); for (k, z_) in zz.iter().enumerate() { let d = sub(*z_, c); let l = norm(d); let pen = flb[k] - l; if pen > 0.0 { let kf = if deep { kc } else { kball }; e += kf * pen * pen; for c3 in 0..3 { g[k][c3] -= 2.0 * kf * pen * d[c3] / l; } } }
                for &(k, bv, gp) in &layer {      // (the riding floor, both ways: it pushes the fold out and the lid under it in)
                    let xb = at(bv); let db = sub(xb, c); let lb = norm(db); let df = sub(zz[k], c); let lf = norm(df); let pen = lb + gp - lf;
                    if pen > 0.0 { e += kball * pen * pen; for c3 in 0..3 { g[k][c3] -= 2.0 * kball * pen * df[c3] / lf; if slot[bv] != usize::MAX { g[slot[bv]][c3] += 2.0 * kball * pen * db[c3] / lb; } } }
                }
                if let Some((cc, _)) = cornea { for (k, z_) in zz.iter().enumerate() { let d = sub(*z_, cc); let l = norm(d); let pen = cfloor0[k] - l; if pen > 0.0 { e += kball * pen * pen; for c3 in 0..3 { g[k][c3] -= 2.0 * kball * pen * d[c3] / l; } } } }
                e
            };
            if std::env::var("CONTACT_DEBUG").is_ok() {      // (diagnostics: the deepest contacts unmet, by vertex)
                let mut v_: Vec<(f64, usize)> = pairs.iter().filter_map(|&(k, pb, nb, gk)| { let d = sub(z[k], pb); let sn = dot(d, nb); let tq = sub(d, [nb[0] * sn, nb[1] * sn, nb[2] * sn]); if sn < gk && sn > gk - 2.0 && dot(tq, tq) < REACH * REACH { Some((gk - sn, free[k])) } else { None } }).collect();
                v_.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()); eprintln!("  unmet {}: {:?}", v_.len(), &v_[..v_.len().min(12)]);
            }
            if let (Some(tl), true) = (pdtol, con.is_empty() && (hinges.is_empty() || padstitch > 0.0) && quads.is_empty()) {
                let fat = match (pose.get("fat_u").and_then(|v| v.as_array()), pose.get("fat_r").and_then(|v| v.as_array()), pose.get("fat_i").and_then(|v| v.as_array()), pose.get("fat_reach").and_then(|v| v.as_f64())) {
                    (Some(fu), Some(fr), Some(fi), Some(re)) => Some((fu.iter().map(v3).collect::<Vec<V3>>(), fr.iter().map(|v| v.as_f64().unwrap()).collect::<Vec<f64>>(), fi.iter().filter_map(|q| { let i = q.as_u64().unwrap() as usize; if slot[i] == usize::MAX { None } else { Some(slot[i]) } }).collect::<Vec<usize>>(), re)), _ => None };
                let fl = pd::Floors { c, r: floor.clone(), cornea: cornea.map(|(cc, _)| (cc, cfloor0.clone())), layer: layer.clone(), fat, selfc: None };
                let mut rr = floor.clone();
                let (it_, mv) = pd::solve(&mut z, &mut rr, &xs, &slot, &st, &slk, &fl, 2.0 * kball, &pd_perm, 20000 / nr_, tl);
                *flc.borrow_mut() = rr.clone();
                let mut gtmp = vec![[0.0; 3]; z.len()]; let fe0 = fg(&z, &mut gtmp);
                let (fe_, it2) = if pdpolish > 0 { lbfgs_capped(&fg, &mut z, 20, if predict && hist.len() >= 2 && predpolish > 0 { predpolish } else { pdpolish }, f64::INFINITY) } else { (fe0, 0) };      // (the projections find the sheet's broad shape in a few hundred cheap steps; L-BFGS then settles the fine one, which it does fast)
                eprintln!("  energy {:.6e} after {} projective steps (last move {:.1e} mm), {:.6e} after {} L-BFGS steps", fe0, it_, mv, fe_, it2); continue;
            }
            let (fe_, it_) = match fast { Some(rt) => lbfgs_pre(fg, &mut z, 20, 20000 / nr_, &dinv, rt, 25), None => lbfgs_capped(fg, &mut z, 20, 20000 / nr_, if hinge_mode { STEP_CAP } else { f64::INFINITY }) }; eprintln!("  energy {:.6e} after {} iterations{}", fe_, it_, if con.is_empty() { String::new() } else { format!(", {} contact pairs", pairs.len()) });
            }
            }
            for (k, &i) in free.iter().enumerate() { x[i] = z[k]; }
            fs::write(&fc, z.iter().flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes())).collect::<Vec<u8>>()).unwrap(); false
        };
        let worst = st.iter().filter(|s| s.3 == ks).map(|&(p, q, l0, _)| norm(sub(x[p], x[q])) / l0 - 1.0).fold((0.0f64, 0.0f64), |m, s| (m.0.max(s), m.1.min(s)));
        let inside = free.iter().enumerate().filter(|&(k, &i)| norm(sub(x[i], c)) < floor0[k] - 0.05).count();
        println!("pose {}: skin stretch up to {:+.0} %, squash to {:+.0} %; {} free points sunk over {} mm toward the ball; {:.2} s {}", pi, 100.0 * worst.0, 100.0 * worst.1, inside, CLEAR, t0.elapsed().as_secs_f64(), if hit { "(cached)" } else { "" });
        times.push(t0.elapsed().as_secs_f64()); out.push(json!(x)); if pi > 0 { hist.push(x.clone()); }
    }
    fs::write(&a[1], serde_json::to_string(&json!({"V": out})).unwrap()).unwrap(); println!("free {} pinned {} fixed {}; struts {}, hinges {}, quadratic hinges {}", free.len(), pinned.len(), fixed.len(), st.len(), hinges.len(), quads.len());
}
