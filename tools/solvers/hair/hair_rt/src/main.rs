//! hair_rt: a path tracer for hair.
//!
//!     hair_rt SCENE_DIR OUT_PREFIX     render (SCENE_DIR/scene.json and raw arrays, written by tools/hair/hair_rt_scene.py)
//!     hair_rt --furnace                the hair model's white furnace and sampling tests
//!
//! Fibres are round linear segments (a ray hits one where it passes within the strand's radius of the segment's axis) in
//! a BVH; the head and the body are triangles in a second BVH. Each fibre scatters by Chiang et al. 2016 (hair.rs) with
//! its own sigma_a per point; the clay surfaces are Lambertian. Light: a sun (a cone, sampled directly) and a sky
//! (reached by escaping paths). Paths run to MAX_DEPTH bounces with Russian roulette after 4, because light in blonde
//! hair travels through many fibres (Moon and Marschner 2006: most of a light-coloured hair's look is multiple
//! scattering). Output: linear RGB float32, row-major from the top, OUT_PREFIX.rgb.f32, and OUT_PREFIX.json.
//!
//! Built on eye_rt's vector module and the same BVH plan (PR 152, tools/solvers/face/eye_rt).

mod bvh;
mod hair;
mod vec;

use bvh::Bvh;
use hair::Hair;
use rayon::prelude::*;
use serde_json::Value;
use std::f64::consts::PI;
use std::path::Path;
use vec::{cone_dir, cosine_dir, v3, Rng, V3};

/// the hair's forward-scattering loss per mm on a grid (hair_rt_light_features.py --trans), per channel
struct TauGrid {
    lo: V3,
    vox: f64,
    n: [usize; 3],
    v: Vec<f32>,
}

impl TauGrid {
    fn at(&self, c: usize, q: V3) -> f64 {
        let g = (q - self.lo) / self.vox;
        let (fx, fy, fz) = (g.x.floor(), g.y.floor(), g.z.floor());
        if fx < 0.0 || fy < 0.0 || fz < 0.0 {
            return 0.0;
        }
        let (i, j, k) = (fx as usize, fy as usize, fz as usize);
        if i + 1 >= self.n[0] || j + 1 >= self.n[1] || k + 1 >= self.n[2] {
            return 0.0;
        }
        let (tx, ty, tz) = (g.x - fx, g.y - fy, g.z - fz);
        let idx = |a: usize, b: usize, cc: usize| ((c * self.n[2] + cc) * self.n[1] + b) * self.n[0] + a;
        let mut s = 0.0;
        for (dk, wk) in [(0, 1.0 - tz), (1, tz)] {
            for (dj, wj) in [(0, 1.0 - ty), (1, ty)] {
                for (di, wi) in [(0, 1.0 - tx), (1, tx)] {
                    s += self.v[idx(i + di, j + dj, k + dk)] as f64 * wi * wj * wk;
                }
            }
        }
        s
    }

    /// the forward transmittance exp(-integral of the loss) from p along d, to the grid's edge
    fn trans(&self, p: V3, d: V3) -> V3 {
        let ext = (self.n[0].max(self.n[1]).max(self.n[2]) as f64) * self.vox * 1.8;
        let step = self.vox * 0.5;
        let mut t = step * 0.5;
        let mut acc = [0.0f64; 3];
        while t < ext {
            let q = p + d * t;
            for (c, a) in acc.iter_mut().enumerate() {
                *a += self.at(c, q) * step;
            }
            t += step;
        }
        v3((-acc[0]).exp(), (-acc[1]).exp(), (-acc[2]).exp())
    }
}

struct Scene {
    tau: Option<TauGrid>,
    hair_shadow: u32,
    tv: Vec<V3>,
    tf: Vec<[u32; 3]>,
    tc: Vec<V3>,
    cp: Vec<V3>,
    csig: Vec<V3>,
    crad: Vec<f64>,
    seg_a: Vec<u32>,
    seg_strand: Vec<u32>,
    cstart: Vec<u32>,
    nbr: Vec<u32>,
    tb: Bvh,
    sb: Bvh,
    sun_dir: V3,
    sun_rad: V3,
    sun_cos: f64,
    sky_top: V3,
    sky_hor: V3,
    ground: V3,
    eta: f64,
    beta_m: f64,
    beta_n: f64,
    alpha: f64,
}

fn read_f32(dir: &Path, name: &str) -> Vec<f32> {
    let b = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{}: {}", name, e));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn read_u32(dir: &Path, name: &str) -> Vec<u32> {
    let b = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{}: {}", name, e));
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn v3s(a: &[f32]) -> Vec<V3> {
    a.chunks_exact(3).map(|c| v3(c[0] as f64, c[1] as f64, c[2] as f64)).collect()
}
fn jv(v: &Value) -> V3 {
    v3(v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap())
}

/// the base path's second vertex, kept so the gradient-domain partners can reconnect to it
struct Vertex2 {
    wi: V3,
    pdf1: f64,
    r: f64,
    kind: V2Kind,
}
enum V2Kind {
    Dead,
    Sky(V3),
    Tri { k: u32, p: V3, n: V3, rest: V3 },
    Fibre { k: u32, tp: f64, h: f64, p: V3, wl: V3, vis: bool, wi2: V3, pdf2: f64, l3: V3 },
}

static V2STAT: std::sync::Mutex<Vec<f32>> = std::sync::Mutex::new(Vec::new());

enum Hit {
    Tri(u32, f64, f64),
    Seg(u32),
}

impl Scene {
    fn load(dir: &Path, js: &Value) -> Scene {
        let f = &js["files"];
        let tv = v3s(&read_f32(dir, f["tri_v"].as_str().unwrap()));
        let tf: Vec<[u32; 3]> = read_u32(dir, f["tri_f"].as_str().unwrap()).chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let tc = v3s(&read_f32(dir, f["tri_c"].as_str().unwrap()));
        let cp = v3s(&read_f32(dir, f["crv_p"].as_str().unwrap()));
        let csig = v3s(&read_f32(dir, f["crv_sig"].as_str().unwrap()));
        let cs = read_u32(dir, f["crv_start"].as_str().unwrap());
        let crad: Vec<f64> = read_f32(dir, f["crv_r"].as_str().unwrap()).iter().map(|&x| x as f64).collect();
        let mut seg_a = Vec::new();
        let mut seg_strand = Vec::new();
        for k in 0..cs.len() - 1 {
            for i in cs[k]..cs[k + 1] - 1 {
                seg_a.push(i);
                seg_strand.push(k as u32);
            }
        }
        let t0 = std::time::Instant::now();
        let tboxes: Vec<([f32; 3], [f32; 3])> = tf
            .iter()
            .map(|t| {
                let (a, b, c) = (tv[t[0] as usize], tv[t[1] as usize], tv[t[2] as usize]);
                let lo = a.min(b).min(c);
                let hi = a.max(b).max(c);
                ([lo.x as f32, lo.y as f32, lo.z as f32], [hi.x as f32, hi.y as f32, hi.z as f32])
            })
            .collect();
        let sboxes: Vec<([f32; 3], [f32; 3])> = seg_a
            .iter()
            .zip(&seg_strand)
            .map(|(&a, &s)| {
                let (p, q) = (cp[a as usize], cp[a as usize + 1]);
                let r = crad[s as usize];
                let lo = p.min(q) - v3(r, r, r);
                let hi = p.max(q) + v3(r, r, r);
                ([lo.x as f32, lo.y as f32, lo.z as f32], [hi.x as f32, hi.y as f32, hi.z as f32])
            })
            .collect();
        let tb = Bvh::build(&tboxes);
        let sb = Bvh::build(&sboxes);
        eprintln!("bvh: {} triangles, {} segments of {} strands, {:.1} s", tf.len(), seg_a.len(), cs.len() - 1, t0.elapsed().as_secs_f64());
        let l = &js["light"];
        let h = &js["hair"];
        let tau = js.get("hair_tau").and_then(|t| if t.is_null() { None } else { Some(t) }).map(|t| {
            let n: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            TauGrid { lo: jv(&t["lo"]), vox: t["vox"].as_f64().unwrap(), n: [n[0], n[1], n[2]], v: read_f32(dir, t["file"].as_str().unwrap()) }
        });
        Scene {
            hair_shadow: js["hair_shadow"].as_u64().unwrap_or(0) as u32,
            tau,
            nbr: f.get("crv_nbr").and_then(|v| v.as_str()).map(|n| read_u32(dir, n)).unwrap_or_default(),
            tv, tf, tc, cp, csig, crad, seg_a, seg_strand, cstart: cs.clone(), tb, sb,
            sun_dir: jv(&l["sun_dir"]).norm(),
            sun_rad: jv(&l["sun_radiance"]),
            sun_cos: (l["sun_half_deg"].as_f64().unwrap()).to_radians().cos(),
            sky_top: jv(&l["sky_top"]),
            sky_hor: jv(&l["sky_horizon"]),
            ground: jv(&l["ground"]),
            eta: h["eta"].as_f64().unwrap(),
            beta_m: h["beta_m"].as_f64().unwrap(),
            beta_n: h["beta_n"].as_f64().unwrap(),
            alpha: h["alpha_deg"].as_f64().unwrap(),
        }
    }

    fn sky(&self, d: V3) -> V3 {
        if d.z >= 0.0 {
            self.sky_hor + (self.sky_top - self.sky_hor) * d.z
        } else {
            self.ground
        }
    }

    fn tri_hit(&self, i: u32, o: V3, d: V3, tmax: f64) -> Option<(f64, f64, f64)> {
        let t = self.tf[i as usize];
        let (a, b, c) = (self.tv[t[0] as usize], self.tv[t[1] as usize], self.tv[t[2] as usize]);
        let e1 = b - a;
        let e2 = c - a;
        let p = d.cross(e2);
        let det = e1.dot(p);
        if det.abs() < 1e-14 {
            return None;
        }
        let inv = 1.0 / det;
        let s = o - a;
        let u = s.dot(p) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = d.dot(q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let tt = e2.dot(q) * inv;
        if tt > 1e-6 && tt < tmax { Some((tt, u, v)) } else { None }
    }

    /// closest approach of the ray to segment i: (ray t at entry, offset vector axis->ray, axis param 0..1)
    fn seg_geom(&self, i: u32, o: V3, d: V3) -> Option<(f64, V3, f64)> {
        let a = self.cp[self.seg_a[i as usize] as usize];
        let b = self.cp[self.seg_a[i as usize] as usize + 1];
        let r = self.crad[self.seg_strand[i as usize] as usize];
        let u = b - a;
        let l = u.len();
        if l < 1e-12 {
            return None;
        }
        let tt = u / l;
        let w = o - a;
        let bb = d.dot(tt);
        let cc = d.dot(w);
        let ee = tt.dot(w);
        let den = 1.0 - bb * bb;
        if den < 1e-10 {
            return None;
        }
        let s = (bb * ee - cc) / den;
        let t = ee + s * bb;
        if t < 0.0 || t > l {
            return None;
        }
        let q = w + d * s - tt * t;
        let dist2 = q.dot(q);
        if dist2 >= r * r {
            return None;
        }
        let th = s - ((r * r - dist2) / den).sqrt();
        Some((th, q, t / l))
    }

    fn skip(&self, i: u32, skip: Option<u32>) -> bool {
        match skip {
            Some(k) => {
                self.seg_strand[i as usize] == self.seg_strand[k as usize] && (i as i64 - k as i64).abs() <= 1
            }
            None => false,
        }
    }

    fn intersect(&self, o: V3, d: V3, skip: Option<u32>, tmax: f64, any: bool) -> Option<(f64, Hit)> {
        let oa = [o.x, o.y, o.z];
        let da = [d.x, d.y, d.z];
        let mut best: Option<(f64, Hit)> = None;
        let mut tm = tmax;
        let mut uv = (0.0, 0.0);
        if let Some((t, i)) = self.tb.trace(oa, da, tm, any, |i, tmx| {
            self.tri_hit(i, o, d, tmx).map(|(t, u, v)| {
                uv = (u, v);
                t
            })
        }) {
            // (the closure's last uv is not the best's when several hit: recompute)
            let (_, u, v) = self.tri_hit(i, o, d, t * 1.0000001 + 1e-9).unwrap_or((t, uv.0, uv.1));
            tm = t;
            best = Some((t, Hit::Tri(i, u, v)));
            if any {
                return best;
            }
        }
        if let Some((t, i)) = self.sb.trace(oa, da, tm, any, |i, tmx| {
            if self.skip(i, skip) {
                return None;
            }
            self.seg_geom(i, o, d).and_then(|(t, _, _)| if t > 1e-7 && t < tmx { Some(t) } else { None })
        }) {
            best = Some((t, Hit::Seg(i)));
        }
        best
    }

    /// blocked by the head or body only (the hair is taken as transmittance)
    fn tri_occluded(&self, o: V3, d: V3) -> bool {
        let oa = [o.x, o.y, o.z];
        let da = [d.x, d.y, d.z];
        self.tb.trace(oa, da, 1e9, true, |i, tmx| self.tri_hit(i, o, d, tmx).map(|(t, _, _)| t)).is_some()
    }

    fn occluded(&self, o: V3, d: V3, skip: Option<u32>) -> bool {
        self.intersect(o, d, skip, 1e9, true).is_some()
    }

    /// the segment and its parameter at position s (0 root .. 1 tip) along strand st
    fn at(&self, st: u32, s: f64) -> (u32, f64) {
        let a0 = self.cstart[st as usize] as f64;
        let n = self.cstart[st as usize + 1] as f64 - a0;
        let u = (s.clamp(0.0, 1.0) * (n - 1.0)).min(n - 1.0 - 1e-9);
        let k = u.floor();
        ((a0 + k) as u32 - st, u - k)
    }

    /// the fibre frame and BSDF at segment i, tpar, offset h, seen from wo: (axis point, x, y, z, Hair)
    fn fibre(&self, i: u32, tpar: f64, h: f64, wo: V3) -> (V3, V3, V3, V3, Hair) {
        let ia = self.seg_a[i as usize] as usize;
        let (pa, pb) = (self.cp[ia], self.cp[ia + 1]);
        let x = (pb - pa).norm();
        let z = (wo - x * wo.dot(x)).norm();
        let y = z.cross(x);
        let sig = self.csig[ia] * (1.0 - tpar) + self.csig[ia + 1] * tpar;
        (pa + (pb - pa) * tpar, x, y, z, Hair::new(h, self.eta, sig, self.beta_m, self.beta_n, self.alpha))
    }

    /// light leaving fibre segment i at tpar, offset h, toward wo: (the sun directly, the rest bounced, and the base
    /// path's second vertex, which the gradient-domain partners reconnect to: Kettunen et al. 2015, sec. 4.2)
    fn shade_fibre(&self, i: u32, tpar: f64, h: f64, wo: V3, rng: &mut Rng, max_depth: usize) -> (V3, V3, Vertex2) {
        let (axis, x, y, z, hr) = self.fibre(i, tpar, h, wo);
        let loc = |v: V3| v3(v.dot(x), v.dot(y), v.dot(z));
        let wol = loc(wo);
        let omega = 2.0 * PI * (1.0 - self.sun_cos);
        let wl = cone_dir(self.sun_dir, self.sun_cos, rng);
        let mut direct = v3(0.0, 0.0, 0.0);
        if !self.occluded(axis, wl, Some(i)) {
            direct = hr.f(wol, loc(wl)).mul(self.sun_rad) * omega;
        }
        let zero = v3(0.0, 0.0, 0.0);
        let none = Vertex2 { wi: zero, pdf1: 0.0, r: 0.0, kind: V2Kind::Dead };
        let (wil, f, pdf) = hr.sample(wol, [rng.f(), rng.f(), rng.f(), rng.f()]);
        if !(pdf > 0.0) || !pdf.is_finite() {
            return (direct, zero, none);
        }
        let d = (x * wil.x + y * wil.y + z * wil.z).norm();
        let (kind, r) = match self.intersect(axis, d, Some(i), 1e9, false) {
            None => (V2Kind::Sky(self.sky(d)), 0.0),
            Some((t, Hit::Tri(k, u, v))) => {
                let tri = self.tf[k as usize];
                let (a, b, c) = (self.tv[tri[0] as usize], self.tv[tri[1] as usize], self.tv[tri[2] as usize]);
                let mut n = (b - a).cross(c - a).norm();
                if n.dot(d) > 0.0 {
                    n = -n;
                }
                let alb = self.tc[tri[0] as usize] * (1.0 - u - v) + self.tc[tri[1] as usize] * u + self.tc[tri[2] as usize] * v;
                let p = axis + d * t + n * 1e-3;
                let wl2 = cone_dir(self.sun_dir, self.sun_cos, rng);
                let c2 = n.dot(wl2);
                let mut rest = zero;
                if c2 > 0.0 && !self.occluded(p, wl2, None) {
                    rest += alb.mul(self.sun_rad) * (c2 / PI * omega);
                }
                let d2 = cosine_dir(n, rng);
                let (l3, _) = self.path(p, d2, None, 2, rng, max_depth);
                rest += alb.mul(l3);
                (V2Kind::Tri { k, p, n, rest }, t)
            }
            Some((_, Hit::Seg(k))) => match self.seg_geom(k, axis, d) {
                None => (V2Kind::Dead, 0.0),
                Some((_, q, tp2)) => {
                    let (ax2, x2, y2, z2, _) = self.fibre(k, tp2, 0.0, -d);
                    let r2 = self.crad[self.seg_strand[k as usize] as usize];
                    let h2 = (q.dot(y2) / r2).clamp(-0.999, 0.999);
                    let hr2 = self.fibre(k, tp2, h2, -d).4;
                    let loc2 = |v: V3| v3(v.dot(x2), v.dot(y2), v.dot(z2));
                    let wl2 = cone_dir(self.sun_dir, self.sun_cos, rng);
                    let vis = !self.occluded(ax2, wl2, Some(k));
                    let (wil2, _f2, pdf2) = hr2.sample(loc2(-d), [rng.f(), rng.f(), rng.f(), rng.f()]);
                    if !(pdf2 > 0.0) || !pdf2.is_finite() {
                        (V2Kind::Fibre { k, tp: tp2, h: h2, p: ax2, wl: wl2, vis, wi2: zero, pdf2: 0.0, l3: zero }, (ax2 - axis).len())
                    } else {
                        let wi2 = (x2 * wil2.x + y2 * wil2.y + z2 * wil2.z).norm();
                        let (l3, _) = self.path(ax2, wi2, Some(k), 2, rng, max_depth);
                        (V2Kind::Fibre { k, tp: tp2, h: h2, p: ax2, wl: wl2, vis, wi2, pdf2, l3 }, (ax2 - axis).len())
                    }
                }
            },
        };
        let v2 = Vertex2 { wi: d, pdf1: pdf, r, kind };
        if std::env::var_os("HAIR_RT_V2STAT").is_some() {
            let code = match v2.kind { V2Kind::Dead => 0.0, V2Kind::Sky(_) => -1.0, V2Kind::Tri { .. } => -2.0, V2Kind::Fibre { .. } => r };
            V2STAT.lock().unwrap().push(code as f32);
        }
        let ind = (f / pdf).mul(self.v2_out(&v2.kind, -d));
        let ind = if ind.x.is_finite() && ind.y.is_finite() && ind.z.is_finite() { ind } else { zero };
        (direct, ind, v2)
    }

    /// the light the second vertex sends toward wo2 (its sun term, plus the base path's own continuation)
    fn v2_out(&self, kind: &V2Kind, wo2: V3) -> V3 {
        let zero = v3(0.0, 0.0, 0.0);
        match kind {
            V2Kind::Dead => zero,
            V2Kind::Sky(l) => *l,
            V2Kind::Tri { rest, .. } => *rest,
            V2Kind::Fibre { k, tp, h, wl, vis, wi2, pdf2, l3, .. } => {
                let (_, x, y, z, hr) = self.fibre(*k, *tp, *h, wo2);
                let loc = |v: V3| v3(v.dot(x), v.dot(y), v.dot(z));
                let omega = 2.0 * PI * (1.0 - self.sun_cos);
                let mut o = zero;
                if *vis {
                    o += hr.f(loc(wo2), loc(*wl)).mul(self.sun_rad) * omega;
                }
                if *pdf2 > 0.0 {
                    o += (hr.f(loc(wo2), loc(*wi2)) / *pdf2).mul(*l3);
                }
                o
            }
        }
    }

    /// the reconnection shift: the bounced light at fibre i, tpar (same h, wo) carried by a path that leaves toward
    /// the base path's second vertex and then follows the base path unchanged. Returns None where the shift fails
    /// (the vertex is hidden, behind a surface, or the Jacobian is extreme): that pair is then left out of the solve.
    fn shift_reconnect(&self, i: u32, tpar: f64, h: f64, wo: V3, off: V3, v2: &Vertex2) -> Option<V3> {
        let (axis, x, y, z, hr) = self.fibre(i, tpar, h, wo);
        let axis = axis + off;
        let loc = |v: V3| v3(v.dot(x), v.dot(y), v.dot(z));
        let wol = loc(wo);
        let zero = v3(0.0, 0.0, 0.0);
        let (d, jac) = match &v2.kind {
            V2Kind::Dead => return Some(zero),
            V2Kind::Sky(_) => {
                // an escaping base path: keep its direction (solid-angle Jacobian 1); valid if the sky is open here too
                if self.occluded(axis, v2.wi, Some(i)) {
                    return None;
                }
                (v2.wi, 1.0)
            }
            V2Kind::Tri { k, p, n, .. } => {
                let e = *p - axis;
                let r1 = e.len();
                let d = e / r1;
                if n.dot(d) >= 0.0 {
                    return None;
                }
                match self.intersect(axis, d, Some(i), 1e9, false) {
                    Some((_, Hit::Tri(k2, _, _))) if k2 == *k => {}
                    _ => return None,
                }
                // area measure on a surface: G = |cos| / r^2
                (d, (n.dot(d).abs() / n.dot(v2.wi).abs().max(1e-6)) * (v2.r * v2.r) / (r1 * r1))
            }
            V2Kind::Fibre { k, p, .. } => {
                let e = *p - axis;
                let r1 = e.len();
                let d = e / r1;
                let st2 = self.seg_strand[*k as usize];
                match self.intersect(axis, d, Some(i), 1e9, false) {
                    Some((_, Hit::Seg(k2))) if self.seg_strand[k2 as usize] == st2 && (k2 as i64 - *k as i64).abs() <= 1 => {}
                    _ => return None,
                }
                // length measure on a thin cylinder: a ray meets the fibre with probability ~ 2R sin(theta) dl / r^2
                let ia = self.seg_a[*k as usize] as usize;
                let t2 = (self.cp[ia + 1] - self.cp[ia]).norm();
                let sn = |w: V3| w.cross(t2).len().max(1e-6);
                (d, (sn(d) / sn(v2.wi)) * (v2.r * v2.r) / (r1 * r1))
            }
        };
        if !(0.1..=10.0).contains(&jac) {
            return None;
        }
        let f1 = hr.f(wol, loc(d));
        let out = (f1 / v2.pdf1).mul(self.v2_out(&v2.kind, -d)) * jac;
        if out.x.is_finite() && out.y.is_finite() && out.z.is_finite() { Some(out) } else { None }
    }

    /// the path's radiance, and when the camera ray hits a fibre: (strand, position along it 0..1, the radiance
    /// before the first bounce: the direct sun at the primary hit) so the bounced remainder can be denoised along strands
    fn radiance(&self, o: V3, d: V3, rng: &mut Rng, max_depth: usize) -> (V3, Option<(u32, f32, V3)>) {
        self.path(o, d, None, 0, rng, max_depth)
    }

    fn path(&self, mut o: V3, mut d: V3, skip0: Option<u32>, depth0: usize, rng: &mut Rng, max_depth: usize) -> (V3, Option<(u32, f32, V3)>) {
        let mut rec: Option<(u32, f32, V3)> = None;
        let mut l = v3(0.0, 0.0, 0.0);
        let mut beta = v3(1.0, 1.0, 1.0);
        let mut skip: Option<u32> = skip0;
        let mut after_body = false;
        let omega = 2.0 * PI * (1.0 - self.sun_cos);
        for depth in depth0..max_depth {
            let hit = self.intersect(o, d, skip, 1e9, false);
            match hit {
                None => {
                    l += beta.mul(self.sky(d));
                    if depth == 0 && d.dot(self.sun_dir) >= self.sun_cos {
                        l += beta.mul(self.sun_rad);
                    }
                    break;
                }
                Some((t, Hit::Tri(i, u, v))) => {
                    let tri = self.tf[i as usize];
                    let (a, b, c) = (self.tv[tri[0] as usize], self.tv[tri[1] as usize], self.tv[tri[2] as usize]);
                    let mut n = (b - a).cross(c - a).norm();
                    if n.dot(d) > 0.0 {
                        n = -n;
                    }
                    let alb = self.tc[tri[0] as usize] * (1.0 - u - v) + self.tc[tri[1] as usize] * u + self.tc[tri[2] as usize] * v;
                    let p = o + d * t + n * 1e-3;
                    let wl = cone_dir(self.sun_dir, self.sun_cos, rng);
                    let c = n.dot(wl);
                    match &self.tau {
                        // the sun reaches the body through the hair as forward transmittance; hair met anywhere later on
                        // this path then takes no sun of its own, or that light would be counted twice (taking it only
                        // at the first hair vertex left the chains through sparse ends that made the specks: 58 left
                        // of 116; all of them: 2)
                        Some(tg) => {
                            if c > 0.0 && !self.tri_occluded(p, wl) {
                                l += beta.mul(alb).mul(self.sun_rad).mul(tg.trans(p, wl)) * (c / PI * omega);
                            }
                        }
                        None => {
                            if c > 0.0 && !self.occluded(p, wl, None) {
                                l += beta.mul(alb).mul(self.sun_rad) * (c / PI * omega);
                            }
                        }
                    }
                    d = cosine_dir(n, rng);
                    beta = beta.mul(alb);
                    o = p;
                    skip = None;
                    after_body = self.tau.is_some();
                }
                Some((_, Hit::Seg(i))) => {
                    let (_, q, tpar) = match self.seg_geom(i, o, d) {
                        Some(g) => g,
                        None => break,
                    };
                    let ia = self.seg_a[i as usize] as usize;
                    let (pa, pb) = (self.cp[ia], self.cp[ia + 1]);
                    let x = (pb - pa).norm();
                    let r = self.crad[self.seg_strand[i as usize] as usize];
                    let wo = -d;
                    let z = (wo - x * wo.dot(x)).norm();
                    let y = z.cross(x);
                    let h = (q.dot(y) / r).clamp(-0.999, 0.999);
                    let sig = self.csig[ia] * (1.0 - tpar) + self.csig[ia + 1] * tpar;
                    let hr = Hair::new(h, self.eta, sig, self.beta_m, self.beta_n, self.alpha);
                    let loc = |v: V3| v3(v.dot(x), v.dot(y), v.dot(z));
                    let axis = pa + (pb - pa) * tpar;
                    let wol = loc(wo);
                    let wl = cone_dir(self.sun_dir, self.sun_cos, rng);
                    // hair-to-hair shadowing: 0 binary (a fibre blocks or not), 1 the camera's fibre through the grid and
                    // the rest none, 2 every fibre through the grid, 3 the camera's fibre through the grid, the rest binary
                    let tm = if self.tau.is_some() { self.hair_shadow } else { 0 };
                    if !after_body {
                        let grid = match tm { 1 | 3 => depth == 0, 2 => true, _ => false };
                        if grid {
                            if !self.tri_occluded(axis, wl) {
                                let tg = self.tau.as_ref().unwrap();
                                l += beta.mul(hr.f(wol, loc(wl))).mul(self.sun_rad).mul(tg.trans(axis, wl)) * omega;
                            }
                        } else if !(tm == 1 && depth > 0) && !self.occluded(axis, wl, Some(i)) {
                            l += beta.mul(hr.f(wol, loc(wl))).mul(self.sun_rad) * omega;
                        }
                    }
                    if depth == 0 {
                        let st = self.seg_strand[i as usize];
                        let a0 = self.cstart[st as usize];
                        let n = (self.cstart[st as usize + 1] - a0) as f64;
                        let sp = ((ia as f64 - a0 as f64) + tpar) / (n - 1.0).max(1.0);
                        rec = Some((st, sp as f32, l));
                    }
                    let (wil, f, pdf) = hr.sample(wol, [rng.f(), rng.f(), rng.f(), rng.f()]);
                    if !(pdf > 0.0) || !pdf.is_finite() {
                        break;
                    }
                    beta = beta.mul(f) / pdf;
                    d = (x * wil.x + y * wil.y + z * wil.z).norm();
                    o = axis;
                    skip = Some(i);
                }
            }
            if depth >= 4 {
                let m = beta.x.max(beta.y).max(beta.z);
                let pc = m.clamp(0.05, 0.95);
                if rng.f() > pc {
                    break;
                }
                beta = beta / pc;
            }
            if !(beta.x.is_finite() && beta.y.is_finite() && beta.z.is_finite()) {
                break;
            }
        }
        (l, rec)
    }
}

/// the share of light a fibre passes on forward (into the half-space it was travelling toward), and its total
/// albedo, for each scalar sigma_a: the per-crossing forward transmittance of dual scattering (Zinke et al. 2008).
/// Averaged over h and over directions; by reciprocity the mean over outgoing directions equals the mean over
/// incident ones.
fn forward_albedo(args: &[String]) {
    let eta: f64 = args[0].parse().unwrap();
    let bm: f64 = args[1].parse().unwrap();
    let bn: f64 = args[2].parse().unwrap();
    let al: f64 = args[3].parse().unwrap();
    let mut rng = Rng::new(11, 3);
    let mut out = Vec::new();
    for a in &args[4..] {
        let sg: f64 = a.parse().unwrap();
        let n = 400_000;
        let (mut fw, mut tot) = (0.0, 0.0);
        for _ in 0..n {
            let h = -1.0 + 2.0 * rng.f();
            let hr = Hair::new(h, eta, v3(sg, sg, sg), bm, bn, al);
            let zo = 1.0 - 2.0 * rng.f();
            let wo = v3(zo, 0.0, (1.0 - zo * zo).sqrt());
            let (wi, fs, pdf) = hr.sample(wo, [rng.f(), rng.f(), rng.f(), rng.f()]);
            if pdf > 0.0 && pdf.is_finite() {
                let e = fs.x / pdf;
                tot += e;
                if wo.dot(wi) < 0.0 {
                    fw += e;
                }
            }
        }
        out.push(format!("[{}, {:.5}, {:.5}]", sg, fw / n as f64, tot / n as f64));
    }
    println!("[{}]", out.join(", "));
}

fn furnace() {
    let mut rng = Rng::new(7, 1);
    println!("white furnace (sigma_a 0): integral of f over the sphere, uniform and importance sampled; integral of pdf");
    for &bm in &[0.1, 0.3, 0.6, 1.0] {
        for &bn in &[0.1, 0.3, 0.6, 1.0] {
            let n = 200_000;
            let (mut uni, mut imp, mut pdfi) = (0.0, 0.0, 0.0);
            for _ in 0..n {
                let h = -1.0 + 2.0 * rng.f();
                let hr = Hair::new(h, 1.55, v3(0.0, 0.0, 0.0), bm, bn, 2.0);
                let zo = 1.0 - 2.0 * rng.f();
                let po = 2.0 * PI * rng.f();
                let so = (1.0 - zo * zo).sqrt();
                // a wo with positive frame z, as the tracer builds it (z toward the viewer)
                let wo = v3(zo, so * po.cos() * 0.0, so);
                let _ = po;
                let zi = 1.0 - 2.0 * rng.f();
                let pi_ = 2.0 * PI * rng.f();
                let si = (1.0 - zi * zi).sqrt();
                let wi = v3(zi, si * pi_.cos(), si * pi_.sin());
                let f = hr.f(wo, wi);
                uni += (f.x + f.y + f.z) / 3.0 * 4.0 * PI;
                pdfi += hr.pdf(wo, wi) * 4.0 * PI;
                let (_, fs, pdf) = hr.sample(wo, [rng.f(), rng.f(), rng.f(), rng.f()]);
                if pdf > 0.0 {
                    imp += (fs.x + fs.y + fs.z) / 3.0 / pdf;
                }
            }
            println!(
                "beta_m {:.1} beta_n {:.1}: uniform {:.4}  sampled {:.4}  pdf {:.4}",
                bm, bn, uni / n as f64, imp / n as f64, pdfi / n as f64
            );
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 && args[1] == "--forward-albedo" {
        forward_albedo(&args[2..]);
        return;
    }
    if args.len() > 1 && args[1] == "--furnace" {
        furnace();
        return;
    }
    let dir = Path::new(&args[1]);
    let out = &args[2];
    let js: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("scene.json")).unwrap()).unwrap();
    let sc = Scene::load(dir, &js);
    let cam = &js["camera"];
    let (w, h) = (cam["w"].as_u64().unwrap() as usize, cam["h"].as_u64().unwrap() as usize);
    let fwd = jv(&cam["forward"]).norm();
    let up = jv(&cam["up"]).norm();
    let right = fwd.cross(up).norm();
    let bx: Vec<f64> = cam["box"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let spp = js["spp"].as_u64().unwrap() as usize;
    let depth = js["max_depth"].as_u64().unwrap() as usize;
    let seed = js["seed"].as_u64().unwrap_or(1);
    let t0 = std::time::Instant::now();
    let grad = js["gradient"].as_bool().unwrap_or(false);
    // the shift step in mm for the small-shift gradient (0: shift a whole edge)
    let delta = js["shift_mm"].as_f64().unwrap_or(0.0);
    // the hybrid shift (Lin et al. 2022): reconnect at the first base edge longer than reconnect_k times the shift
    let hybrid = js["hybrid"].as_bool().unwrap_or(false);
    let reconnect_k = js["reconnect_k"].as_f64().unwrap_or(1.0);
    let records = js["records"].as_bool().unwrap_or(false) || grad;
    let rows: Vec<(Vec<f32>, Vec<f32>, Vec<u8>, [u64; 13])> = (0..h)
        .into_par_iter()
        .map(|j| {
            let mut row = vec![0f32; 3 * w];
            let mut drow = vec![0f32; 3 * w];
            let mut recs: Vec<u8> = Vec::new();
            let mut mstat = [0u64; 13];
            for i in 0..w {
                let mut rng = Rng::new(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ ((j * w + i) as u64), (j * w + i) as u64);
                let mut acc = v3(0.0, 0.0, 0.0);
                let mut dacc = v3(0.0, 0.0, 0.0);
                for _ in 0..spp {
                    let sx = bx[0] + (bx[1] - bx[0]) * ((i as f64 + rng.f()) / w as f64);
                    let sz = bx[3] - (bx[3] - bx[2]) * ((j as f64 + rng.f()) / h as f64);
                    let o = right * sx + up * sz - fwd * 2000.0;
                    if grad {
                        // the camera ray; on a fibre, the base sample and its two shifted partners share random numbers
                        match sc.intersect(o, fwd, None, 1e9, false) {
                            Some((_, Hit::Seg(si))) => {
                                if let Some((_, q, tpar)) = sc.seg_geom(si, o, fwd) {
                                    let ia = sc.seg_a[si as usize] as usize;
                                    let x = (sc.cp[ia + 1] - sc.cp[ia]).norm();
                                    let wo = -fwd;
                                    let z = (wo - x * wo.dot(x)).norm();
                                    let y = z.cross(x);
                                    let st = sc.seg_strand[si as usize];
                                    let hh = (q.dot(y) / sc.crad[st as usize]).clamp(-0.999, 0.999);
                                    let a0 = sc.cstart[st as usize];
                                    let n = (sc.cstart[st as usize + 1] - a0) as f64;
                                    let sp = ((ia as f64 - a0 as f64) + tpar) / (n - 1.0);
                                    if hybrid {
                                        // the base path, recorded whole; its partners copy its random numbers and
                                        // reconnect at its first edge longer than the shift
                                        let (p0, fx, fy, fz, hr) = sc.fibre(si, tpar, hh, wo);
                                        let loc = |v: V3| v3(v.dot(fx), v.dot(fy), v.dot(fz));
                                        let omega = 2.0 * PI * (1.0 - sc.sun_cos);
                                        let wl = cone_dir(sc.sun_dir, sc.sun_cos, &mut rng);
                                        let dl = if !sc.occluded(p0, wl, Some(si)) { hr.f(loc(wo), loc(wl)).mul(sc.sun_rad) * omega } else { v3(0.0, 0.0, 0.0) };
                                        let rng0 = rng.clone();
                                        let (wil, f1, pdf1) = hr.sample(loc(wo), [rng.f(), rng.f(), rng.f(), rng.f()]);
                                        let (path, lo) = if pdf1 > 0.0 && pdf1.is_finite() {
                                            let d1 = (fx * wil.x + fy * wil.y + fz * wil.z).norm();
                                            let pth = sc.walk(p0, d1, Some(si), 1, &mut rng, depth, f1 / pdf1, None, None);
                                            let lo = sc.louts(&pth);
                                            (pth, lo)
                                        } else {
                                            (Vec::new(), vec![v3(0.0, 0.0, 0.0)])
                                        };
                                        let il = if path.is_empty() { v3(0.0, 0.0, 0.0) } else { (f1 / pdf1).mul(lo[0]) };
                                        let il = if il.x.is_finite() && il.y.is_finite() && il.z.is_finite() { il } else { v3(0.0, 0.0, 0.0) };
                                        acc += dl + il;
                                        dacc += dl;
                                        let ds = 1.0 / (n - 1.0);
                                        let nb = if sc.nbr.is_empty() { u32::MAX } else { sc.nbr[st as usize] };
                                        let zero = v3(0.0, 0.0, 0.0);
                                        let mut shift = |s2: u32, t2: f64| -> Option<V3> {
                                            let lmin = (sc.fibre(s2, t2, hh, wo).0 - p0).len() * reconnect_k;
                                            let r = sc.shift_hybrid(s2, t2, zero, hh, wo, p0, pdf1, &path, &lo, &rng0, depth, lmin);
                                            let mm = match r { Ok((_, m)) => m.min(7), Err(e) => 8 + e };  // 7: full replay (or vertex 7+)
                                            mstat[mm] += 1;
                                            r.ok().map(|v| v.0)
                                        };
                                        let a1 = if sp + ds <= 1.0 { let (s2, t2) = sc.at(st, sp + ds); shift(s2, t2) } else { None };
                                        let a2 = if nb != u32::MAX { let (s3, t3) = sc.at(nb, sp); shift(s3, t3) } else { None };
                                        let i1 = a1.unwrap_or(il);
                                        let i2 = a2.unwrap_or(il);
                                        let px = (j * w + i) as u32;
                                        let ok: u32 = if a1.is_some() { 1 } else { 0 } | if a2.is_some() { 2 } else { 0 };
                                        for v in [px.to_le_bytes(), st.to_le_bytes(), (sp as f32).to_le_bytes(), ok.to_le_bytes()] {
                                            recs.extend_from_slice(&v);
                                        }
                                        for v in [il, i1 - il, i2 - il] {
                                            for c in [v.x, v.y, v.z] {
                                                recs.extend_from_slice(&(c as f32).to_le_bytes());
                                            }
                                        }
                                        continue;
                                    }
                                    let (dl, il, v2) = sc.shade_fibre(si, tpar, hh, wo, &mut rng, depth);
                                    acc += dl + il;
                                    dacc += dl;
                                    // shift along the strand by one node, and to the neighbour strand across the lock
                                    // (same s): both reconnect to the base path's second vertex
                                    let ds = 1.0 / (n - 1.0);
                                    let nb = if sc.nbr.is_empty() { u32::MAX } else { sc.nbr[st as usize] };
                                    let zero = v3(0.0, 0.0, 0.0);
                                    let (a1, a2) = if delta > 0.0 {
                                        // small-shift derivative: move the point delta (well under the first bounce),
                                        // reconnect, and scale the difference to the edge length (node spacing along,
                                        // the distance to the neighbour strand across)
                                        let (p0, ..) = sc.fibre(si, tpar, hh, wo);
                                        let (sn, tn) = sc.at(st, (sp + ds).min(1.0));
                                        let along = sc.fibre(sn, tn, hh, wo).0 - p0;
                                        let a1 = if sp + ds <= 1.0 && along.len() > 1e-9 {
                                            let k = along.len() / delta;
                                            sc.shift_reconnect(si, tpar, hh, wo, along.norm() * delta, &v2).map(|v| il + (v - il) * k)
                                        } else {
                                            None
                                        };
                                        let a2 = if nb != u32::MAX {
                                            let (s3, t3) = sc.at(nb, sp);
                                            let across = sc.fibre(s3, t3, hh, wo).0 - p0;
                                            if across.len() > 1e-9 {
                                                let k = across.len() / delta;
                                                sc.shift_reconnect(si, tpar, hh, wo, across.norm() * delta, &v2).map(|v| il + (v - il) * k)
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        };
                                        (a1, a2)
                                    } else {
                                        let (s2, t2) = sc.at(st, (sp + ds).min(1.0));
                                        let a1 = if sp + ds <= 1.0 { sc.shift_reconnect(s2, t2, hh, wo, zero, &v2) } else { None };
                                        let a2 = if nb != u32::MAX {
                                            let (s3, t3) = sc.at(nb, sp);
                                            sc.shift_reconnect(s3, t3, hh, wo, zero, &v2)
                                        } else {
                                            None
                                        };
                                        (a1, a2)
                                    };
                                    let i1 = a1.unwrap_or(il);
                                    let i2 = a2.unwrap_or(il);
                                    let px = (j * w + i) as u32;
                                    let ok: u32 = if a1.is_some() { 1 } else { 0 } | if a2.is_some() { 2 } else { 0 };
                                    for v in [px.to_le_bytes(), st.to_le_bytes(), (sp as f32).to_le_bytes(), ok.to_le_bytes()] {
                                        recs.extend_from_slice(&v);
                                    }
                                    for v in [il, i1 - il, i2 - il] {
                                        for c in [v.x, v.y, v.z] {
                                            recs.extend_from_slice(&(c as f32).to_le_bytes());
                                        }
                                    }
                                    continue;
                                }
                                let (lr, _) = sc.radiance(o, fwd, &mut rng, depth);
                                acc += lr;
                                dacc += lr;
                            }
                            _ => {
                                let (lr, _) = sc.radiance(o, fwd, &mut rng, depth);
                                acc += lr;
                                dacc += lr;
                            }
                        }
                        continue;
                    }
                    let (lr, rec) = sc.radiance(o, fwd, &mut rng, depth);
                    acc += lr;
                    match rec {
                        Some((st, sp, l0)) if records => {
                            dacc += l0;
                            let ind = lr - l0;
                            let px = (j * w + i) as u32;
                            for v in [px.to_le_bytes(), st.to_le_bytes(), sp.to_le_bytes(), (ind.x as f32).to_le_bytes(),
                                      (ind.y as f32).to_le_bytes(), (ind.z as f32).to_le_bytes()] {
                                recs.extend_from_slice(&v);
                            }
                        }
                        _ => dacc += lr,
                    }
                }
                acc = acc / spp as f64;
                dacc = dacc / spp as f64;
                drow[3 * i] = dacc.x as f32;
                drow[3 * i + 1] = dacc.y as f32;
                drow[3 * i + 2] = dacc.z as f32;
                row[3 * i] = acc.x as f32;
                row[3 * i + 1] = acc.y as f32;
                row[3 * i + 2] = acc.z as f32;
            }
            (row, drow, recs, mstat)
        })
        .collect();
    let secs = t0.elapsed().as_secs_f64();
    if hybrid {
        let mut ms = [0u64; 13];
        for r in &rows {
            for k in 0..13 {
                ms[k] += r.3[k];
            }
        }
        eprintln!("hybrid shifts ok by reconnection vertex 0..6, full replay; failed: replay diverged, first edge hidden, prefix diverged, joint hidden, other: {:?}", ms);
    }
    let mut bytes = Vec::with_capacity(w * h * 12);
    for r in &rows {
        for v in &r.0 {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(format!("{}.rgb.f32", out), bytes).unwrap();
    if records {
        let mut db = Vec::with_capacity(w * h * 12);
        for r in &rows {
            for v in &r.1 {
                db.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(format!("{}.direct.f32", out), db).unwrap();
        let mut f = std::fs::File::create(format!("{}.rec", out)).unwrap();
        use std::io::Write;
        for r in &rows {
            f.write_all(&r.2).unwrap();
        }
    }
    std::fs::write(format!("{}.json", out), format!("{{\"w\": {}, \"h\": {}, \"spp\": {}, \"seconds\": {:.2}}}", w, h, spp, secs)).unwrap();
    eprintln!("rendered {}x{} at {} spp in {:.1} s", w, h, spp, secs);
    if std::env::var_os("HAIR_RT_V2STAT").is_some() {
        let v = V2STAT.lock().unwrap();
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("{}.v2stat.f32", out), b).unwrap();
    }
}

/// one vertex of a recorded path (the hybrid shift: Lin et al. 2022, "Generalized resampled importance sampling",
/// sec. 7: copy the random numbers until a long enough edge, then reconnect)
#[derive(Clone)]
enum VK {
    Sky(V3),
    Tri { k: u32, n: V3, alb: V3 },
    Fib { k: u32, tp: f64, h: f64 },
}
#[derive(Clone)]
struct Vx {
    kind: VK,
    p: V3,
    din: V3,
    wl: V3,
    vis: bool,
    wi: Option<(V3, f64)>,
    rr: f64,
}

impl VK {
    fn same(&self, o: &VK) -> bool {
        matches!((self, o), (VK::Sky(_), VK::Sky(_)) | (VK::Tri { .. }, VK::Tri { .. }) | (VK::Fib { .. }, VK::Fib { .. }))
    }
}

impl Scene {
    /// trace a path from o along d, recording every vertex. With `base`, Russian roulette copies the base path's
    /// decisions (so the copied random numbers stay in step) and the walk stops after vertex `stop`.
    #[allow(clippy::too_many_arguments)]
    fn walk(&self, mut o: V3, mut d: V3, mut skip: Option<u32>, depth0: usize, rng: &mut Rng, max_depth: usize, mut beta: V3,
            stop: Option<usize>, base: Option<&[Vx]>) -> Vec<Vx> {
        let mut out: Vec<Vx> = Vec::new();
        for (idx, depth) in (depth0..max_depth).enumerate() {
            let vx = match self.intersect(o, d, skip, 1e9, false) {
                None => {
                    out.push(Vx { kind: VK::Sky(self.sky(d)), p: o, din: d, wl: d, vis: false, wi: None, rr: 1.0 });
                    break;
                }
                Some((t, Hit::Tri(k, u, v))) => {
                    let tri = self.tf[k as usize];
                    let (a, b, c) = (self.tv[tri[0] as usize], self.tv[tri[1] as usize], self.tv[tri[2] as usize]);
                    let mut n = (b - a).cross(c - a).norm();
                    if n.dot(d) > 0.0 {
                        n = -n;
                    }
                    let alb = self.tc[tri[0] as usize] * (1.0 - u - v) + self.tc[tri[1] as usize] * u + self.tc[tri[2] as usize] * v;
                    let p = o + d * t + n * 1e-3;
                    let wl = cone_dir(self.sun_dir, self.sun_cos, rng);
                    let vis = n.dot(wl) > 0.0 && !self.occluded(p, wl, None);
                    let d2 = cosine_dir(n, rng);
                    let pdf = n.dot(d2).max(1e-9) / PI;
                    beta = beta.mul(alb);
                    skip = None;
                    Vx { kind: VK::Tri { k, n, alb }, p, din: d, wl, vis, wi: Some((d2, pdf)), rr: 1.0 }
                }
                Some((_, Hit::Seg(k))) => {
                    let (_, q, tp) = match self.seg_geom(k, o, d) {
                        Some(g) => g,
                        None => break,
                    };
                    let (axis, x, y, z, _) = self.fibre(k, tp, 0.0, -d);
                    let r = self.crad[self.seg_strand[k as usize] as usize];
                    let h = (q.dot(y) / r).clamp(-0.999, 0.999);
                    let hr = self.fibre(k, tp, h, -d).4;
                    let loc = |v: V3| v3(v.dot(x), v.dot(y), v.dot(z));
                    let wl = cone_dir(self.sun_dir, self.sun_cos, rng);
                    let vis = !self.occluded(axis, wl, Some(k));
                    let (wil, f, pdf) = hr.sample(loc(-d), [rng.f(), rng.f(), rng.f(), rng.f()]);
                    skip = Some(k);
                    if !(pdf > 0.0) || !pdf.is_finite() {
                        out.push(Vx { kind: VK::Fib { k, tp, h }, p: axis, din: d, wl, vis, wi: None, rr: 1.0 });
                        break;
                    }
                    let dn = (x * wil.x + y * wil.y + z * wil.z).norm();
                    beta = beta.mul(f) / pdf;
                    Vx { kind: VK::Fib { k, tp, h }, p: axis, din: d, wl, vis, wi: Some((dn, pdf)), rr: 1.0 }
                }
            };
            let (p, dn) = (vx.p, vx.wi.map(|w| w.0));
            out.push(vx);
            if stop == Some(idx) {
                break;
            }
            if depth >= 4 {
                let m = beta.x.max(beta.y).max(beta.z);
                let pc = m.clamp(0.05, 0.95);
                let u = rng.f();
                let rr = match base {
                    Some(b) => b.get(idx).map(|v| v.rr).unwrap_or(0.0),
                    None => if u > pc { 0.0 } else { 1.0 / pc },
                };
                out.last_mut().unwrap().rr = rr;
                if rr == 0.0 {
                    break;
                }
                beta = beta * rr;
            }
            match dn {
                Some(dn) => {
                    o = p;
                    d = dn;
                }
                None => break,
            }
            if !(beta.x.is_finite() && beta.y.is_finite() && beta.z.is_finite()) {
                break;
            }
        }
        out
    }

    fn vx_f(&self, v: &Vx, wo: V3, wi: V3) -> V3 {
        match &v.kind {
            VK::Sky(_) => v3(0.0, 0.0, 0.0),
            VK::Tri { n, alb, .. } => {
                if n.dot(wo) <= 0.0 {
                    return v3(0.0, 0.0, 0.0);
                }
                *alb * (n.dot(wi).max(0.0) / PI)
            }
            VK::Fib { k, tp, h } => {
                let (_, x, y, z, hr) = self.fibre(*k, *tp, *h, wo);
                let loc = |u: V3| v3(u.dot(x), u.dot(y), u.dot(z));
                hr.f(loc(wo), loc(wi))
            }
        }
    }

    /// the light vertex v sends toward wo: its sun term, and lnext arriving along its sampled direction
    fn vx_out(&self, v: &Vx, wo: V3, lnext: V3) -> V3 {
        if let VK::Sky(l) = v.kind {
            return l;
        }
        let omega = 2.0 * PI * (1.0 - self.sun_cos);
        let mut o = v3(0.0, 0.0, 0.0);
        if v.vis {
            o += self.vx_f(v, wo, v.wl).mul(self.sun_rad) * omega;
        }
        if let Some((w, p)) = v.wi {
            if v.rr > 0.0 {
                o += (self.vx_f(v, wo, w) / p * v.rr).mul(lnext);
            }
        }
        o
    }

    /// light leaving each recorded vertex back along its incoming edge, from the end of the path
    fn louts(&self, path: &[Vx]) -> Vec<V3> {
        let mut l = vec![v3(0.0, 0.0, 0.0); path.len() + 1];
        for j in (0..path.len()).rev() {
            l[j] = self.vx_out(&path[j], -path[j].din, l[j + 1]);
        }
        l
    }

    /// the measure a ray arriving along w over distance r meets vertex v with (area for a surface, length for a fibre,
    /// solid angle for the sky)
    fn vx_g(&self, v: &Vx, w: V3, r: f64) -> f64 {
        match &v.kind {
            VK::Sky(_) => 1.0,
            VK::Tri { n, .. } => n.dot(w).abs() / (r * r),
            VK::Fib { k, .. } => {
                let ia = self.seg_a[*k as usize] as usize;
                let t = (self.cp[ia + 1] - self.cp[ia]).norm();
                w.cross(t).len().max(1e-6) / (r * r)
            }
        }
    }

    /// from point p (skipping fibre segment `skip`), can vertex v be reached, and along which direction and distance
    fn vx_reach(&self, p: V3, skip: Option<u32>, v: &Vx) -> Option<(V3, f64)> {
        match &v.kind {
            VK::Sky(_) => {
                if self.occluded(p, v.din, skip) { None } else { Some((v.din, 0.0)) }
            }
            VK::Tri { k, n, .. } => {
                let e = v.p - p;
                let r = e.len();
                let d = e / r;
                if n.dot(d) >= 0.0 {
                    return None;
                }
                match self.intersect(p, d, skip, 1e9, false) {
                    Some((_, Hit::Tri(k2, _, _))) if k2 == *k => Some((d, r)),
                    _ => None,
                }
            }
            VK::Fib { k, .. } => {
                let e = v.p - p;
                let r = e.len();
                let d = e / r;
                let st = self.seg_strand[*k as usize];
                match self.intersect(p, d, skip, 1e9, false) {
                    Some((_, Hit::Seg(k2))) if self.seg_strand[k2 as usize] == st && (k2 as i64 - *k as i64).abs() <= 1 => Some((d, r)),
                    _ => None,
                }
            }
        }
    }

    /// the hybrid shift of a base sample at fibre point x1 (sampled direction d1 with pdf1, recorded path, its louts)
    /// to fibre i, tpar (plus off) with the same h and wo: copy the random numbers (rng0, positioned where the base
    /// drew its first direction) until the first base edge longer than lmin, then reconnect to that vertex.
    /// Returns the shifted bounced light, or None where the shift fails.
    #[allow(clippy::too_many_arguments)]
    fn shift_hybrid(&self, i: u32, tpar: f64, off: V3, h: f64, wo: V3, x1: V3, pdf1: f64, path: &[Vx], lo: &[V3],
                    rng0: &Rng, max_depth: usize, lmin: f64) -> Result<(V3, usize), usize> {
        if path.is_empty() {
            return Ok((v3(0.0, 0.0, 0.0), 0));
        }
        let (axis, x, y, z, hr) = self.fibre(i, tpar, h, wo);
        let axis = axis + off;
        let loc = |v: V3| v3(v.dot(x), v.dot(y), v.dot(z));
        let wol = loc(wo);
        // the reconnection vertex: the first one reached by a long edge (the sky counts as infinitely far)
        let mut m = None;
        let mut prev = x1;
        for (j, v) in path.iter().enumerate() {
            let long = matches!(v.kind, VK::Sky(_)) || (v.p - prev).len() > lmin;
            if long {
                m = Some(j);
                break;
            }
            prev = v.p;
        }
        let fin = |v: V3| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
        let m = match m {
            Some(m) => m,
            None => {
                // no long edge: copy the random numbers along the whole path (pure random replay)
                let mut rng = rng0.clone();
                let (wil, f1, p1) = hr.sample(wol, [rng.f(), rng.f(), rng.f(), rng.f()]);
                if !(p1 > 0.0) || !p1.is_finite() {
                    return Err(0);
                }
                let d1 = (x * wil.x + y * wil.y + z * wil.z).norm();
                let sv = self.walk(axis, d1, Some(i), 1, &mut rng, max_depth, f1 / p1, None, Some(path));
                if sv.len() != path.len() || sv.iter().zip(path).any(|(a, b)| !a.kind.same(&b.kind)) {
                    return Err(0);
                }
                let val = (f1 / p1).mul(self.louts(&sv)[0]);
                return if fin(val) { Ok((val, 7)) } else { Err(4) };
            }
        };
        let elen = |j: usize| if j == 0 { (path[0].p - x1).len() } else { (path[j].p - path[j - 1].p).len() };
        if m == 0 {
            let (c, r) = self.vx_reach(axis, Some(i), &path[0]).ok_or(1usize)?;
            let jac = self.vx_g(&path[0], c, r) / self.vx_g(&path[0], path[0].din, elen(0));
            if !(0.1..=10.0).contains(&jac) {
                return Err(4);
            }
            let val = (hr.f(wol, loc(c)) / pdf1).mul(self.vx_out(&path[0], -c, lo[1])) * jac;
            return if fin(val) { Ok((val, 0)) } else { Err(4) };
        }
        // copy the random numbers from x1' through vertex m-1
        let mut rng = rng0.clone();
        let (wil, f1, p1) = hr.sample(wol, [rng.f(), rng.f(), rng.f(), rng.f()]);
        if !(p1 > 0.0) || !p1.is_finite() {
            return Err(2);
        }
        let d1 = (x * wil.x + y * wil.y + z * wil.z).norm();
        let sv = self.walk(axis, d1, Some(i), 1, &mut rng, max_depth, f1 / p1, Some(m - 1), Some(path));
        if sv.len() != m || sv.iter().zip(path).any(|(a, b)| !a.kind.same(&b.kind)) {
            return Err(2);
        }
        let last = &sv[m - 1];
        let skip = match last.kind {
            VK::Fib { k, .. } => Some(k),
            _ => None,
        };
        let (c, r) = self.vx_reach(last.p, skip, &path[m]).ok_or(3usize)?;
        let jac = self.vx_g(&path[m], c, r) / self.vx_g(&path[m], path[m].din, elen(m));
        if !(0.1..=10.0).contains(&jac) {
            return Err(4);
        }
        let vm = self.vx_out(&path[m], -c, lo[m + 1]) * jac;
        // the joint vertex: its own sun term, and the reconnected edge weighted by the base's pdf for its direction
        let bp = path[m - 1].wi.map(|w| w.1).unwrap_or(0.0);
        if bp <= 0.0 {
            return Err(4);
        }
        let omega = 2.0 * PI * (1.0 - self.sun_cos);
        let wo_l = -last.din;
        let mut l = if last.vis { self.vx_f(last, wo_l, last.wl).mul(self.sun_rad) * omega } else { v3(0.0, 0.0, 0.0) };
        l += (self.vx_f(last, wo_l, c) / bp * path[m - 1].rr).mul(vm);
        for j in (0..m - 1).rev() {
            l = self.vx_out(&sv[j], -sv[j].din, l);
        }
        let val = (f1 / p1).mul(l);
        if fin(val) { Ok((val, m)) } else { Err(4) }
    }
}
