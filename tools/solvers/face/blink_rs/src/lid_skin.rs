//! The lid's skin in a blink, solved: an elastic membrane from the moving tarsal plates to the orbital rim. EXPERIMENTAL.
//!
//!     lid_skin SKIN.json OUT.json [cache=DIR]
//!
//! SKIN.json (written by blink_render.py --skin): the face's mesh round the eye (V, F), the vertices tied to the plates
//! (`pinned`, with their place in every pose: the skin over the tarsus is held to it, the pretarsal skin is firmly
//! adherent), the vertices held still (`fixed`, the skin at the orbital rim and beyond), the ball (c, r) and the poses.
//! The rest of the skin is free: struts on the mesh's edges for stretch, struts across each pair of triangles for
//! bending, its rest shape the open eye's, kept off the ball by `clear` mm. Skin: shear modulus 2.32 kPa (Weickenmeier
//! et al. 2015, suction on the face, inverse FE), so E = 3 mu = 7 kPa; 0.5 mm thick (the eyelid's skin, the body's
//! thinnest: MEASURED range 0.4 to 0.6). Each pose starts from the one before and is cached on its inputs.
use serde_json::{json, Value};
use std::{collections::HashMap, fs, path::PathBuf, time::Instant};
mod lbfgs;
use lbfgs::{lbfgs, V3};

const E_SKIN: f64 = 0.007; // MPa (3 x 2.32 kPa)
const H_SKIN: f64 = 0.5; // mm
const CLEAR: f64 = 0.3; // mm off the ball (GUESSED)
const SRC: &str = include_str!("lid_skin.rs");

fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn norm(a: V3) -> f64 { (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() }
fn v3(v: &Value) -> V3 { let a = v.as_array().unwrap(); [a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()] }
fn fnv(h: u64, b: &[u8]) -> u64 { let mut h = h; for x in b { h ^= *x as u64; h = h.wrapping_mul(0x100000001b3); } h }

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let js: Value = serde_json::from_str(&fs::read_to_string(&a[0]).unwrap()).unwrap();
    let v0: Vec<V3> = js["V"].as_array().unwrap().iter().map(v3).collect(); let n = v0.len();
    let f: Vec<[usize; 3]> = js["F"].as_array().unwrap().iter().map(|t| { let t = t.as_array().unwrap(); [t[0].as_u64().unwrap() as usize, t[1].as_u64().unwrap() as usize, t[2].as_u64().unwrap() as usize] }).collect();
    let pinned: Vec<usize> = js["pinned"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let fixed: Vec<usize> = js["fixed"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let c = v3(&js["c"]); let r = js["r"].as_f64().unwrap();
    // kind: 0 free, 1 pinned, 2 fixed
    let mut kind = vec![0u8; n]; for &i in &pinned { kind[i] = 1; } for &i in &fixed { kind[i] = 2; }
    let free: Vec<usize> = (0..n).filter(|&i| kind[i] == 0).collect(); let mut slot = vec![usize::MAX; n]; for (k, &i) in free.iter().enumerate() { slot[i] = k; }
    // struts: edges (stretch) and the opposite corners of each edge's two triangles (bending)
    let mut edges: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for t in &f { for k in 0..3 { let (p, q, o) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]); edges.entry((p.min(q), p.max(q))).or_default().push(o); } }
    let mut st: Vec<(usize, usize, f64, f64)> = vec![]; let mean_e: f64 = edges.keys().map(|&(p, q)| norm(sub(v0[p], v0[q]))).sum::<f64>() / edges.len() as f64;
    let ks = E_SKIN * H_SKIN; let kb = E_SKIN * H_SKIN.powi(3) / 12.0 / (mean_e * mean_e);
    for (&(p, q), opp) in &edges {
        if kind[p] != 0 && kind[q] != 0 { continue; }
        st.push((p, q, norm(sub(v0[p], v0[q])), ks));
        if opp.len() == 2 && !(kind[opp[0]] != 0 && kind[opp[1]] != 0) { st.push((opp[0], opp[1], norm(sub(v0[opp[0]], v0[opp[1]])), kb)); }
    }
    let kball = 1000.0 * ks; let floor: Vec<f64> = free.iter().map(|&i| (r + CLEAR).min(norm(sub(v0[i], c)))).collect();      // (no point is asked to sit further off the ball than it does in the open eye: the lining lies on it)
    let poses = js["poses"].as_array().unwrap(); let cache: PathBuf = a.iter().find_map(|s| s.strip_prefix("cache=").map(PathBuf::from)).unwrap_or(PathBuf::from(format!("{}.cache", a[1])));
    fs::create_dir_all(&cache).unwrap();
    let mut key = fnv(0xcbf29ce484222325, SRC.as_bytes()); key = fnv(key, fs::read(&a[0]).unwrap().as_slice());
    let mut x: Vec<V3> = v0.clone(); let mut out = vec![]; let mut times = vec![];
    for (pi, pose) in poses.iter().enumerate() {
        let tg: Vec<V3> = pose["pinned"].as_array().unwrap().iter().map(v3).collect(); for (k, &i) in pinned.iter().enumerate() { x[i] = tg[k]; }
        key = fnv(key, &(pi as u64).to_le_bytes()); let fc = cache.join(format!("skin_{:016x}.bin", key)); let t0 = Instant::now();
        let hit = if let Ok(b) = fs::read(&fc) { let y: Vec<f64> = b.chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(); for (k, &i) in free.iter().enumerate() { x[i] = [y[3 * k], y[3 * k + 1], y[3 * k + 2]]; } true } else {
            let mut z: Vec<V3> = free.iter().map(|&i| x[i]).collect(); let xs = x.clone();
            let fg = |zz: &[V3], g: &mut [V3]| -> f64 {
                for v in g.iter_mut() { *v = [0.0; 3]; }
                let at = |i: usize| if slot[i] != usize::MAX { zz[slot[i]] } else { xs[i] }; let mut e = 0.0;
                for &(p, q, l0, k) in &st {
                    let d = sub(at(p), at(q)); let l = norm(d).max(1e-12); let fr = k * (l - l0) / l0; e += 0.5 * k * (l - l0) * (l - l0) / l0;
                    for c3 in 0..3 { let gd = fr / l * d[c3]; if slot[p] != usize::MAX { g[slot[p]][c3] += gd; } if slot[q] != usize::MAX { g[slot[q]][c3] -= gd; } }
                }
                for (k, z_) in zz.iter().enumerate() { let d = sub(*z_, c); let l = norm(d); let pen = floor[k] - l; if pen > 0.0 { e += kball * pen * pen; for c3 in 0..3 { g[k][c3] -= 2.0 * kball * pen * d[c3] / l; } } }
                e
            };
            lbfgs(fg, &mut z, 20, 20000);
            for (k, &i) in free.iter().enumerate() { x[i] = z[k]; }
            fs::write(&fc, z.iter().flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes())).collect::<Vec<u8>>()).unwrap(); false
        };
        let worst = st.iter().filter(|s| s.3 == ks).map(|&(p, q, l0, _)| norm(sub(x[p], x[q])) / l0 - 1.0).fold((0.0f64, 0.0f64), |m, s| (m.0.max(s), m.1.min(s)));
        let inside = free.iter().enumerate().filter(|&(k, &i)| norm(sub(x[i], c)) < floor[k] - 0.05).count();
        println!("pose {}: skin stretch up to {:+.0} %, squash to {:+.0} %; {} free points sunk over {} mm toward the ball; {:.2} s {}", pi, 100.0 * worst.0, 100.0 * worst.1, inside, CLEAR, t0.elapsed().as_secs_f64(), if hit { "(cached)" } else { "" });
        times.push(t0.elapsed().as_secs_f64()); out.push(json!(x));
    }
    fs::write(&a[1], serde_json::to_string(&json!({"V": out})).unwrap()).unwrap(); println!("free {} pinned {} fixed {}; struts {}", free.len(), pinned.len(), fixed.len(), st.len());
}
