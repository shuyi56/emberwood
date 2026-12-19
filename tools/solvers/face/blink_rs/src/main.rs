//! The elastic blink in Rust. EXPERIMENTAL. The model, its sources and tags are in ../blink_elastic.py, which is the
//! reference this mirrors (same energy, constraints, pairing and output); `check.py` compares the two.
//!
//!     cargo build --release --manifest-path tools/solvers/face/blink_rs/Cargo.toml
//!     tools/solvers/face/blink_rs/target/release/blink_elastic TURN.json OUT.json [steps=8] [drop=1.0] [quick=1] [cache=DIR]
//!
//! Stages: one per pose, cached on disk keyed on the rest shape, the settings, this file and the pose before it.
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::PathBuf, time::Instant};

const E_TARSUS: f64 = 1.73; // MPa, Flinders (tarsus elastic modulus 1.73 +- 0.61)
const H_TARSUS: f64 = 1.0; // mm, the tarsus's thickness
const E_SOFT: f64 = 0.14; // MPa, the tarsus's toe modulus, for the soft inner band (INFERRED)
const A_SOFT: f64 = 1.0; // mm^2 (INFERRED)
const STIFF: f64 = 100.0; // constraints as penalties, this many times the plate's stretch stiffness
const A_LCT: f64 = 3.0; // mm^2, lateral canthal tendon section (INFERRED)
const L_LCT: f64 = 7.0; // mm, its length (INFERRED)
const SRC: &str = include_str!("main.rs");

type V3 = [f64; 3];
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn norm(a: V3) -> f64 { dot(a, a).sqrt() }

struct Lid { nv: usize, ns: usize, p0: Vec<V3>, s: Vec<(usize, usize, f64)>, b: Vec<(usize, usize, f64)>, ks: f64, kb: f64 }

impl Lid {
    fn new(g: &[Vec<V3>]) -> Lid {
        let (nv, ns) = (g.len(), g[0].len());
        let p0: Vec<V3> = g.iter().flatten().cloned().collect();
        let id = |j: usize, i: usize| j * ns + i;
        let mut s = vec![]; let mut b = vec![];
        let mut push = |v: &mut Vec<(usize, usize, f64)>, a: usize, c: usize| v.push((a, c, norm(sub(p0[a], p0[c]))));
        for j in 0..nv { for i in 0..ns - 1 { push(&mut s, id(j, i), id(j, i + 1)); } }
        for j in 0..nv - 1 { for i in 0..ns { push(&mut s, id(j, i), id(j + 1, i)); } }
        for j in 0..nv - 1 { for i in 0..ns - 1 { push(&mut s, id(j, i), id(j + 1, i + 1)); } }
        for j in 0..nv - 1 { for i in 1..ns { push(&mut s, id(j, i), id(j + 1, i - 1)); } }
        for j in 0..nv { for i in 0..ns - 2 { push(&mut b, id(j, i), id(j, i + 2)); } }
        for j in 0..nv - 2 { for i in 0..ns { push(&mut b, id(j, i), id(j + 2, i)); } }
        let med = |mut x: Vec<f64>| { x.sort_by(|a, b| a.partial_cmp(b).unwrap()); let n = x.len(); if n % 2 == 1 { x[n / 2] } else { 0.5 * (x[n / 2 - 1] + x[n / 2]) } };
        let du = med((0..nv).flat_map(|j| (0..ns - 1).map(move |i| (j, i))).map(|(j, i)| norm(sub(g[j][i + 1], g[j][i]))).collect());
        let dv = med((0..nv - 1).flat_map(|j| (0..ns).map(move |i| (j, i))).map(|(j, i)| norm(sub(g[j + 1][i], g[j][i]))).collect());
        Lid { nv, ns, p0, s, b, ks: E_TARSUS * H_TARSUS, kb: E_TARSUS * H_TARSUS.powi(3) / 12.0 / (du * dv) }
    }
    fn n(&self) -> usize { self.nv * self.ns }
}

fn springs(p: &[V3], st: &[(usize, usize, f64)], k: f64, g: &mut [V3]) -> f64 {
    let mut e = 0.0;
    for &(a, c, l0) in st {
        let d = sub(p[a], p[c]); let l = norm(d); let f = k * (l - l0) / l0; e += 0.5 * k * (l - l0) * (l - l0) / l0;
        for q in 0..3 { let gd = f / l * d[q]; g[a][q] += gd; g[c][q] -= gd; }
    }
    e
}

/// each lower margin station paired with the point of the upper margin straight across it (same x)
fn pair_margins(u: &[V3], lw: &[V3], ns: usize) -> Vec<(usize, f64, usize)> {
    let mut out = vec![];
    for il in 0..ns {
        let x = lw[il][0];
        for i0 in 0..ns - 1 {
            let (a, b) = (u[i0][0], u[i0 + 1][0]);
            if a.min(b) <= x && x <= a.max(b) && (b - a).abs() > 1e-9 { out.push((i0, (x - a) / (b - a), il)); break; }
        }
    }
    out
}

struct Pose<'a> { lids: &'a [Lid; 2], r: f64, a: V3, t: f64, targets: [f64; 2], tie: bool, pairs: Vec<(usize, f64, usize)>, outer0: [V3; 2] }

impl<'a> Pose<'a> {
    fn fg(&self, x: &[V3], g: &mut [V3]) -> f64 {
        for v in g.iter_mut() { *v = [0.0; 3]; }
        let kc = STIFF * E_TARSUS * H_TARSUS; let ksoft = E_SOFT * A_SOFT / self.t; let klct = E_TARSUS * A_LCT / L_LCT;
        let n0 = self.lids[0].n(); let mut e = 0.0;
        for (li, lid) in self.lids.iter().enumerate() {
            let off = if li == 0 { 0 } else { n0 }; let (p, gp) = (&x[off..off + lid.n()], &mut g[off..off + lid.n()]);
            e += springs(p, &lid.s, lid.ks, gp) + springs(p, &lid.b, lid.kb, gp);
            for (k, q) in p.iter().enumerate() { let rr = norm(*q); e += kc * (rr - self.r).powi(2); for c in 0..3 { gp[k][c] += 2.0 * kc * (rr - self.r) / rr * q[c]; } }
            let o = lid.ns - 1; let d = sub(p[o], self.outer0[li]); e += 0.5 * klct * dot(d, d); for c in 0..3 { gp[o][c] += klct * d[c]; }
            let d = sub(p[0], self.a); let l = norm(d); let ex = (l - self.t).max(0.0); e += 0.5 * ksoft * ex * ex; for c in 0..3 { gp[0][c] += ksoft * ex * d[c] / l; }
            let m = lid.ns / 2; let dy = p[m][1] - self.targets[li]; e += kc * dy * dy; gp[m][1] += 2.0 * kc * dy;
        }
        for &(i0, w, il) in &self.pairs {
            let (u0, u1, lo) = (x[i0], x[i0 + 1], x[n0 + il]);
            let d = [(1.0 - w) * u0[0] + w * u1[0] - lo[0], (1.0 - w) * u0[1] + w * u1[1] - lo[1], (1.0 - w) * u0[2] + w * u1[2] - lo[2]];
            if self.tie {
                e += kc * dot(d, d);
                for c in 0..3 { g[i0][c] += 2.0 * kc * (1.0 - w) * d[c]; g[i0 + 1][c] += 2.0 * kc * w * d[c]; g[n0 + il][c] -= 2.0 * kc * d[c]; }
            } else if d[1] < 0.0 {
                e += kc * d[1] * d[1]; g[i0][1] += 2.0 * kc * (1.0 - w) * d[1]; g[i0 + 1][1] += 2.0 * kc * w * d[1]; g[n0 + il][1] -= 2.0 * kc * d[1];
            }
        }
        e
    }
}

/// L-BFGS with a backtracking Armijo line search; stops on the gradient (gtol) or a flat energy (ftol), as L-BFGS-B
fn lbfgs(pose: &Pose, x: &mut Vec<V3>, m: usize, maxit: usize) -> (f64, usize) {
    let n = x.len() * 3; let flat = |v: &[V3]| -> Vec<f64> { v.iter().flat_map(|q| q.iter().cloned()).collect() };
    let mut g = vec![[0.0; 3]; x.len()]; let mut f = pose.fg(x, &mut g); let mut gf = flat(&g); let mut xf = flat(x);
    let (mut sh, mut yh, mut rh): (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>) = (vec![], vec![], vec![]);
    let mut it = 0;
    while it < maxit {
        if gf.iter().fold(0.0f64, |a, v| a.max(v.abs())) < 1e-9 { break; }
        let mut q = gf.clone(); let k = sh.len(); let mut al = vec![0.0; k];
        for i in (0..k).rev() { al[i] = rh[i] * sh[i].iter().zip(&q).map(|(a, b)| a * b).sum::<f64>(); for j in 0..n { q[j] -= al[i] * yh[i][j]; } }
        let gam = if k > 0 { sh[k - 1].iter().zip(&yh[k - 1]).map(|(a, b)| a * b).sum::<f64>() / yh[k - 1].iter().map(|a| a * a).sum::<f64>() } else { 1e-3 / gf.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-12) };
        for v in q.iter_mut() { *v *= gam; }
        for i in 0..k { let be = rh[i] * yh[i].iter().zip(&q).map(|(a, b)| a * b).sum::<f64>(); for j in 0..n { q[j] += sh[i][j] * (al[i] - be); } }
        let mut dg: f64 = -q.iter().zip(&gf).map(|(a, b)| a * b).sum::<f64>();
        if dg >= 0.0 { sh.clear(); yh.clear(); rh.clear(); q = gf.iter().map(|v| v * 1e-3).collect(); dg = -q.iter().zip(&gf).map(|(a, b)| a * b).sum::<f64>(); }
        let mut step = 1.0; let mut xn = vec![0.0; n]; let mut gn = vec![[0.0; 3]; x.len()]; let mut fnew;
        loop {
            for j in 0..n { xn[j] = xf[j] - step * q[j]; }
            let xv: Vec<V3> = xn.chunks(3).map(|c| [c[0], c[1], c[2]]).collect(); fnew = pose.fg(&xv, &mut gn);
            if fnew <= f + 1e-4 * step * dg || step < 1e-20 { break; }
            step *= 0.5;
        }
        let gnf = flat(&gn); let s: Vec<f64> = (0..n).map(|j| xn[j] - xf[j]).collect(); let y: Vec<f64> = (0..n).map(|j| gnf[j] - gf[j]).collect();
        let sy: f64 = s.iter().zip(&y).map(|(a, b)| a * b).sum();
        if sy > 1e-16 { if sh.len() == m { sh.remove(0); yh.remove(0); rh.remove(0); } sh.push(s); yh.push(y); rh.push(1.0 / sy); }
        let flat_e = (f - fnew).abs() <= 1e-14 * f.abs().max(fnew.abs()).max(1.0);
        xf = xn; gf = gnf; f = fnew; it += 1;
        if flat_e { break; }
    }
    *x = xf.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    (f, it)
}

fn fnv(h: u64, bytes: &[u8]) -> u64 { let mut h = h; for b in bytes { h ^= *b as u64; h = h.wrapping_mul(0x100000001b3); } h }

fn grid(v: &Value) -> Vec<Vec<V3>> {
    v.as_array().unwrap().iter().map(|row| row.as_array().unwrap().iter().map(|p| { let a = p.as_array().unwrap(); [a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()] }).collect()).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let kv: BTreeMap<String, String> = a[2..].iter().filter_map(|s| s.split_once('=').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
    let steps: usize = kv.get("steps").map_or(8, |s| s.parse().unwrap()); let drop: f64 = kv.get("drop").map_or(1.0, |s| s.parse().unwrap()); let quick = kv.get("quick").map_or(false, |s| s == "1");
    let turn: Vec<Value> = serde_json::from_str(&fs::read_to_string(&a[0]).unwrap()).unwrap(); let f0 = &turn[0];
    let r = f0["r"].as_f64().unwrap(); let ca: Vec<f64> = f0["corner"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect(); let am: V3 = [ca[0], ca[1], ca[2]]; let t = (dot(am, am) - r * r).sqrt();
    let g0 = [grid(&f0["lids"]["upper"]["grid"]), grid(&f0["lids"]["lower"]["grid"])]; let lids = [Lid::new(&g0[0]), Lid::new(&g0[1])]; let ns = lids[0].ns; let n0 = lids[0].n();
    let outer0 = [g0[0][0][ns - 1], g0[1][0][ns - 1]]; let (mu, ml) = (g0[0][0][ns / 2][1], g0[1][0][ns / 2][1]);
    let cache: PathBuf = kv.get("cache").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(&a[1]).canonicalize().unwrap_or(PathBuf::from(&a[1])).parent().map(|p| p.join("cache_elastic_rs")).unwrap_or(PathBuf::from("cache_elastic_rs")));
    fs::create_dir_all(&cache).unwrap();
    let mut key = fnv(0xcbf29ce484222325, SRC.as_bytes()); for g in &g0 { for row in g { for p in row { for c in p { key = fnv(key, &c.to_le_bytes()); } } } }
    for v in [r, am[0], am[1], am[2], drop] { key = fnv(key, &v.to_le_bytes()); }
    let bs: Vec<f64> = if quick { vec![0.0, 0.5, 1.0] } else { (0..=steps).map(|i| i as f64 / steps as f64).collect() };
    let mut x: Vec<V3> = lids[0].p0.iter().chain(lids[1].p0.iter()).cloned().collect(); let mut out = vec![]; let mut times = BTreeMap::new();
    for &b in &bs {
        let lo_t = ml - drop * ((b - 0.75) / 0.25).max(0.0); let up_t = mu + (ml - drop - mu) * b; let tie = b >= 1.0 - 1e-9;
        let seed = turn.iter().min_by(|p, q| (p["b"].as_f64().unwrap() - b).abs().partial_cmp(&(q["b"].as_f64().unwrap() - b).abs()).unwrap()).unwrap();
        if b > 0.0 { let su: Vec<V3> = grid(&seed["lids"]["upper"]["grid"]).into_iter().flatten().collect(); x[..n0].copy_from_slice(&su); }
        key = fnv(key, format!("{:.4}", b).as_bytes()); let f = cache.join(format!("pose_{:016x}.bin", key)); let t0 = Instant::now();
        let hit = if let Ok(bytes) = fs::read(&f) { x = bytes.chunks(24).map(|c| { let r_ = |k: usize| f64::from_le_bytes(c[8 * k..8 * k + 8].try_into().unwrap()); [r_(0), r_(1), r_(2)] }).collect(); true } else {
            for _ in 0..4 {
                let pairs = if tie || b >= 0.75 { pair_margins(&x[..ns], &x[n0..n0 + ns], ns) } else { vec![] }; let none = pairs.is_empty();
                let pose = Pose { lids: &lids, r, a: am, t, targets: [up_t, lo_t], tie, pairs, outer0 }; lbfgs(&pose, &mut x, 30, 20000);
                if none { break; }
            }
            fs::write(&f, x.iter().flat_map(|p| p.iter().flat_map(|c| c.to_le_bytes())).collect::<Vec<u8>>()).unwrap(); false
        };
        times.insert(format!("pose {:.2}", b), json!([(t0.elapsed().as_secs_f64() * 100.0).round() / 100.0, if hit { "cached" } else { "run" }]));
        let mut fr = json!({"b": b, "r": r, "corner": am, "numbers": f0["numbers"].clone(), "lids": {}}); let mut dirs = vec![];
        for (li, nm) in ["upper", "lower"].iter().enumerate() {
            let p = &x[li * n0..(li + 1) * n0]; let g: Vec<Vec<V3>> = p.chunks(ns).map(|c| c.to_vec()).collect(); let tn = g[0][0]; let soft = sub(tn, am); let ls = norm(soft);
            let line: Vec<V3> = (0..13).map(|k| { let s = k as f64 / 12.0; [am[0] + soft[0] * s, am[1] + soft[1] * s, am[2] + soft[2] * s] }).chain(g[0].iter().cloned()).collect();
            let dir = [soft[0] / ls, soft[1] / ls, soft[2] / ls]; dirs.push(dir);
            let edge: f64 = g[0].windows(2).map(|w| norm(sub(w[1], w[0]))).sum();
            fr["lids"][*nm] = json!({"grid": g, "edgeLength": edge, "line": line, "touch": tn, "direction": dir, "band_length": ls, "band_strain_pct": 100.0 * (ls / t - 1.0), "outer_end_moved": norm(sub(g[0][ns - 1], g0[li][0][ns - 1]))});
            let pu = if li == 0 { 6.0 } else { 6.5 }; let pp = [am[0] + dir[0] * pu, am[1] + dir[1] * pu, am[2] + dir[2] * pu];
            fr["numbers"][format!("gapAt{}Punctum", if li == 0 { "Upper" } else { "Lower" })] = json!((norm(pp) - r).max(0.0));
        }
        let (da, db) = (dirs[0], dirs[1]); let c2 = (da[0] * db[0] + da[1] * db[1]) / ((da[0] * da[0] + da[1] * da[1]).sqrt() * (db[0] * db[0] + db[1] * db[1]).sqrt());
        fr["numbers"]["meetAngleSeen"] = json!(c2.clamp(-1.0, 1.0).acos().to_degrees());
        let (u, lw) = (&x[..ns], &x[n0..n0 + ns]); let pr = pair_margins(u, lw, ns);
        let gap = pr.iter().map(|&(i, w, j)| norm([(1.0 - w) * u[i][0] + w * u[i + 1][0] - lw[j][0], (1.0 - w) * u[i][1] + w * u[i + 1][1] - lw[j][1], (1.0 - w) * u[i][2] + w * u[i + 1][2] - lw[j][2]])).fold(f64::NAN, f64::max);
        fr["numbers"]["margin_gap_max"] = if pr.is_empty() { Value::Null } else { json!(gap) }; fr["numbers"]["edges_apart_mid"] = json!(u[ns / 2][1] - lw[ns / 2][1]);
        println!("{:3.0} % shut: margins {:.2} mm apart at the middle, widest gap along the line {:.2} mm; soft band upper {:+.1} %, lower {:+.1} %; outer ends moved {:.2} / {:.2} mm",
            100.0 * b, u[ns / 2][1] - lw[ns / 2][1], if pr.is_empty() { -1.0 } else { gap }, fr["lids"]["upper"]["band_strain_pct"].as_f64().unwrap(), fr["lids"]["lower"]["band_strain_pct"].as_f64().unwrap(),
            fr["lids"]["upper"]["outer_end_moved"].as_f64().unwrap(), fr["lids"]["lower"]["outer_end_moved"].as_f64().unwrap());
        out.push(fr);
    }
    fs::write(&a[1], serde_json::to_string(&out).unwrap()).unwrap(); println!("stages (seconds): {}", serde_json::to_string(&times).unwrap());
}
