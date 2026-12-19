//! eye_rt: the solved eye ray traced.
//!
//!     eye_rt SCENE OUT [--quick] [--spp N] [--size W] [--views a,b] [--photons N] [--cache DIR] [--threads N]
//!
//! SCENE is the folder tools/solvers/face/eye_rt/scene.py writes (scene.json and raw arrays). The skin and the lashes are
//! triangles in a BVH; the eye is analytic: the globe a sphere, the cornea a conicoid cap over a spherical back, the
//! chamber, the iris a plane. A camera ray that meets the cornea splits into the tear film's mirror (Fresnel, n 1.336)
//! and the light refracted through both corneal surfaces to the iris. The iris is lit by maps of light traced forward
//! from each light through the lids, lashes and cornea (a photon map on the iris plane), which is what puts the limbus's
//! shadow, the lids' and lashes' shadows and the nasal focus of light from the temple on the iris. Everything else is a
//! path tracer: suns by next-event estimation with shadow rays, the sky and the bounce light by cosine-sampled paths.
//!
//! Stages, each cached on disk keyed on its own inputs (the scene's key, the stage's parameters, this program's source):
//! the BVH, one iris light map per light, one image per view. `--quick` draws the front views only, smaller and with
//! fewer samples. OUT/eye_rt.json has the seconds per stage and whether each was built or read from the cache.

mod bvh;
mod vec;

use bvh::{Bvh, Tris};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use vec::*;

const CODE: &[&str] = &[include_str!("main.rs"), include_str!("bvh.rs"), include_str!("vec.rs")];

fn fnv(parts: &[&[u8]]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for p in parts {
        for b in p.iter() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{:016x}", h)
}

fn code_key() -> String {
    let v: Vec<&[u8]> = CODE.iter().map(|s| s.as_bytes()).collect();
    fnv(&v)
}

fn read_f32(dir: &Path, files: &Value, name: &str) -> (Vec<f32>, Vec<usize>) {
    let f = &files[name];
    let b = fs::read(dir.join(f["file"].as_str().unwrap())).expect(name);
    let shape: Vec<usize> = f["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    (b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(), shape)
}

fn read_u32(dir: &Path, files: &Value, name: &str) -> Vec<u32> {
    let f = &files[name];
    let b = fs::read(dir.join(f["file"].as_str().unwrap())).expect(name);
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn vf(a: &Value) -> V3 {
    v3(a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap())
}

#[derive(Clone)]
struct Sun {
    name: String,
    dir: V3,
    e: f64,
    cos_half: f64,
    radiance: f64,
}

impl Sun {
    fn from(v: &Value) -> Sun {
        let half = v["angle_deg"].as_f64().unwrap().to_radians() * 0.5;
        let e = v["irradiance"].as_f64().unwrap();
        let omega = 2.0 * PI * (1.0 - half.cos());
        Sun { name: v["name"].as_str().unwrap().to_string(), dir: vf(&v["dir"]).norm(), e, cos_half: half.cos(), radiance: e / omega }
    }
}

/// what a ray meets
enum Surf {
    Mesh(bvh::Hit),
    Sclera,
    Cornea,
}

struct Eye {
    c: V3,
    r: f64,
    ex: V3,
    ey: V3,
    ez: V3,
    zl: f64,
    za: f64,
    zb: f64,
    zi: f64,
    chamber_r: f64,
    limbus_r: f64,
    cornea_r: f64,
    q: f64,
    back_r: f64,
    n_tear: f64,
    n_cornea: f64,
    n_aq: f64,
    limbus_w: f64,
    sclera: V3,
    rim: V3,
}

impl Eye {
    fn local(&self, p: V3) -> V3 {
        let d = p - self.c;
        v3(d.dot(self.ex), d.dot(self.ey), d.dot(self.ez))
    }
    fn ldir(&self, d: V3) -> V3 {
        v3(d.dot(self.ex), d.dot(self.ey), d.dot(self.ez))
    }
    fn world(&self, p: V3) -> V3 {
        self.c + self.ex * p.x + self.ey * p.y + self.ez * p.z
    }
    fn wdir(&self, d: V3) -> V3 {
        self.ex * d.x + self.ey * d.y + self.ez * d.z
    }
    /// nearest hit with the cap x^2 + y^2 + (1+Q) w^2 - 2 R w = 0, w = za - z, inside radius rmax (local frame)
    fn hit_conic(o: V3, d: V3, za: f64, rr: f64, q: f64, rmax: f64, zmin: f64) -> Option<f64> {
        let w0 = za - o.z;
        let a = d.x * d.x + d.y * d.y + (1.0 + q) * d.z * d.z;
        let b = 2.0 * (o.x * d.x + o.y * d.y) - 2.0 * (1.0 + q) * w0 * d.z + 2.0 * rr * d.z;
        let c = o.x * o.x + o.y * o.y + (1.0 + q) * w0 * w0 - 2.0 * rr * w0;
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 || a.abs() < 1e-300 {
            return None;
        }
        let s = disc.sqrt();
        let mut best: Option<f64> = None;
        for t in [(-b - s) / (2.0 * a), (-b + s) / (2.0 * a)] {
            let w = w0 - t * d.z;
            let x = o.x + t * d.x;
            let y = o.y + t * d.y;
            if t > 1e-7 && w >= -1e-9 && w <= rr / (1.0 + q).max(1e-9) && x * x + y * y <= rmax * rmax && za - w >= zmin && best.map_or(true, |b0| t < b0) {
                best = Some(t);
            }
        }
        best
    }
    fn conic_normal(p: V3, za: f64, rr: f64, q: f64) -> V3 {
        let w = za - p.z;
        v3(p.x, p.y, rr - (1.0 + q) * w).norm()
    }
    fn sag(&self, r: f64) -> f64 {
        let r2 = r * r;
        r2 / self.cornea_r / (1.0 + (1.0 - (1.0 + self.q) * r2 / (self.cornea_r * self.cornea_r)).max(0.0).sqrt())
    }
    /// the globe as a sphere, first hit from outside (world frame)
    fn hit_sphere(&self, o: V3, d: V3) -> Option<f64> {
        let oc = o - self.c;
        let b = oc.dot(d);
        let c = oc.dot(oc) - self.r * self.r;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let t = -b - disc.sqrt();
        if t > 1e-6 { Some(t) } else { None }
    }
    /// 1 where the cornea is clear, 0 where the white has lapped over it, by the front surface's radius
    fn clear(&self, r: f64) -> f64 {
        1.0 - sstep(self.limbus_r - self.limbus_w, self.limbus_r, r)
    }
}

/// a ray in the cornea: where it lands on the iris plane (local x, y), the share transmitted, its direction in the
/// aqueous; or, past the chamber, where it meets the limbus's wall from inside (the corneo-limbal junction, where
/// light from the temple focuses: King-Smith et al. 2020), with x, y on that wall
enum Inside {
    Iris { x: f64, y: f64, t: f64, d: V3 },
    Rim { t: f64, at: Option<(f64, f64)> },
}

/// where a ray from p along d first reaches radius r about the axis (local frame)
fn reach_radius(p: V3, d: V3, r: f64) -> Option<(f64, f64)> {
    let a = d.x * d.x + d.y * d.y;
    if a < 1e-12 {
        return None;
    }
    let b = p.x * d.x + p.y * d.y;
    let c = p.x * p.x + p.y * p.y - r * r;
    let disc = b * b - a * c;
    if disc < 0.0 {
        return None;
    }
    let t = (-b + disc.sqrt()) / a;
    if t < 0.0 {
        return None;
    }
    Some((p.x + d.x * t, p.y + d.y * t))
}

fn through_cornea(e: &Eye, p: V3, d: V3, n1: V3) -> Inside {
    let ci = -d.dot(n1);
    let t1 = 1.0 - fresnel(ci, 1.0, e.n_tear);
    let d1 = match refract(d, n1, 1.0 / e.n_cornea) {
        Some(x) => x,
        None => return Inside::Rim { t: 0.0, at: None },
    };
    let tb = match Eye::hit_conic(p, d1, e.zb, e.back_r, 0.0, e.chamber_r, e.zi) {
        Some(t) => t,
        None => return Inside::Rim { t: t1, at: reach_radius(p, d1, e.limbus_r) },
    };
    let p2 = p + d1 * tb;
    let n2 = Eye::conic_normal(p2, e.zb, e.back_r, 0.0);
    let t2 = 1.0 - fresnel(-d1.dot(n2), e.n_cornea, e.n_aq);
    let d2 = match refract(d1, n2, e.n_cornea / e.n_aq) {
        Some(x) => x,
        None => return Inside::Rim { t: 0.0, at: None },
    };
    if d2.z > -1e-9 {
        return Inside::Rim { t: t1 * t2, at: reach_radius(p2, d2, e.chamber_r) };
    }
    let ti = (e.zi - p2.z) / d2.z;
    let q = p2 + d2 * ti;
    if q.x * q.x + q.y * q.y > e.chamber_r * e.chamber_r {
        // it crosses the chamber's rim before the plane: the angle, where iris root, cornea and limbus meet
        return Inside::Rim { t: t1 * t2, at: reach_radius(p2, d2, e.chamber_r) };
    }
    Inside::Iris { x: q.x, y: q.y, t: t1 * t2, d: d2 }
}

struct Iris {
    n: usize,
    half: f64,
    albedo: Vec<f32>,
    height: Vec<f32>,
    pupil_r: f64,
    relief_mm: f64,
}

impl Iris {
    fn bil(&self, a: &[f32], ch: usize, nc: usize, x: f64, y: f64) -> f64 {
        let n = self.n;
        let fi = ((x + self.half) / (2.0 * self.half) * (n - 1) as f64).clamp(0.0, (n - 1) as f64 - 1e-6);
        let fj = ((y + self.half) / (2.0 * self.half) * (n - 1) as f64).clamp(0.0, (n - 1) as f64 - 1e-6);
        let (i0, j0) = (fi as usize, fj as usize);
        let (u, v) = (fi - i0 as f64, fj - j0 as f64);
        let g = |j: usize, i: usize| a[(j * n + i) * nc + ch] as f64;
        g(j0, i0) * (1.0 - u) * (1.0 - v) + g(j0, i0 + 1) * u * (1.0 - v) + g(j0 + 1, i0) * (1.0 - u) * v + g(j0 + 1, i0 + 1) * u * v
    }
    fn albedo(&self, x: f64, y: f64) -> V3 {
        v3(self.bil(&self.albedo, 0, 3, x, y), self.bil(&self.albedo, 1, 3, x, y), self.bil(&self.albedo, 2, 3, x, y))
    }
    /// the relief's normal (local frame, +z out of the iris)
    fn normal(&self, x: f64, y: f64) -> V3 {
        let h = 2.0 * self.half / (self.n - 1) as f64;
        let hx = (self.bil(&self.height, 0, 1, x + h, y) - self.bil(&self.height, 0, 1, x - h, y)) / (2.0 * h) * self.relief_mm;
        let hy = (self.bil(&self.height, 0, 1, x, y + h) - self.bil(&self.height, 0, 1, x, y - h)) / (2.0 * h) * self.relief_mm;
        v3(-hx, -hy, 1.0).norm()
    }
}

/// the light one source puts on the iris plane, traced forward through the lids, lashes and cornea
#[derive(Clone)]
struct LightMap {
    name: String,
    res: usize,
    half: f64,
    /// red, green and blue planes (coloured: the bounce light off the lids and the white is skin-coloured)
    e: Vec<f32>,
    /// the same for light that reaches the limbus's wall from inside (past the chamber's rim), binned by where
    rim: Vec<f32>,
    /// the light's mean direction in the aqueous (toward the light), for the relief's shading
    dir: V3,
    /// irradiance a bare iris facing out along the axis would get from this light (no cornea, no lids)
    bare: f64,
    flux_in: f64,
    flux_on_iris: f64,
}

impl LightMap {
    fn at(&self, x: f64, y: f64) -> V3 {
        let p = self.res * self.res;
        v3(self.look(&self.e[..p], x, y), self.look(&self.e[p..2 * p], x, y), self.look(&self.e[2 * p..], x, y))
    }
    fn at_rim(&self, x: f64, y: f64) -> V3 {
        let p = self.res * self.res;
        v3(self.look(&self.rim[..p], x, y), self.look(&self.rim[p..2 * p], x, y), self.look(&self.rim[2 * p..], x, y))
    }
    fn look(&self, a: &[f32], x: f64, y: f64) -> f64 {
        let n = self.res;
        let fi = ((x + self.half) / (2.0 * self.half) * n as f64 - 0.5).clamp(0.0, n as f64 - 1.001);
        let fj = ((y + self.half) / (2.0 * self.half) * n as f64 - 0.5).clamp(0.0, n as f64 - 1.001);
        let (i0, j0) = (fi as usize, fj as usize);
        let (u, v) = (fi - i0 as f64, fj - j0 as f64);
        let g = |j: usize, i: usize| a[j * n + i] as f64;
        g(j0, i0) * (1.0 - u) * (1.0 - v) + g(j0, i0 + 1) * u * (1.0 - v) + g(j0 + 1, i0) * (1.0 - u) * v + g(j0 + 1, i0 + 1) * u * v
    }
    fn to_bytes(&self) -> Vec<u8> {
        let head = json!({"name": self.name, "res": self.res, "half": self.half, "dir": [self.dir.x, self.dir.y, self.dir.z],
                          "bare": self.bare, "flux_in": self.flux_in, "flux_on_iris": self.flux_on_iris}).to_string();
        let mut b = (head.len() as u32).to_le_bytes().to_vec();
        b.extend(head.as_bytes());
        for x in self.e.iter().chain(self.rim.iter()) {
            b.extend(x.to_le_bytes());
        }
        b
    }
    fn from_bytes(b: &[u8]) -> Option<LightMap> {
        let n = u32::from_le_bytes(b.get(0..4)?.try_into().ok()?) as usize;
        let h: Value = serde_json::from_slice(b.get(4..4 + n)?).ok()?;
        let mut e: Vec<f32> = b[4 + n..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let res = h["res"].as_u64()? as usize;
        if e.len() != 6 * res * res {
            return None;
        }
        let rim = e.split_off(3 * res * res);
        Some(LightMap { name: h["name"].as_str()?.to_string(), res, half: h["half"].as_f64()?, e, rim, dir: vf(&h["dir"]), bare: h["bare"].as_f64()?,
                        flux_in: h["flux_in"].as_f64()?, flux_on_iris: h["flux_on_iris"].as_f64()? })
    }
}

struct Scene {
    eye: Eye,
    iris: Iris,
    tris: Tris,
    bvh: Bvh,
    vn: Vec<V3>,
    faces: Vec<[u32; 3]>,
    mat: Vec<u8>,
    albedo: Vec<V3>,
    wet: Vec<f64>,
    lash_colour: V3,
    skin_alpha: f64,
    skin_f0: f64,
    lash_alpha: f64,
    lash_f0: f64,
    suns: Vec<Sun>,
    sky: f64,
    maps: Vec<LightMap>,
    diffuse_depth: u32,
    spec_depth: u32,
}

const K_BG: u8 = 0;
const K_SCLERA: u8 = 1;
const K_IRIS: u8 = 2;
const K_PUPIL: u8 = 3;
const K_RIM: u8 = 4;
const K_SKIN: u8 = 5;
const K_LASH: u8 = 6;
const K_WET: u8 = 7;

fn f0_of(n: f64) -> f64 {
    ((n - 1.0) / (n + 1.0)).powi(2)
}

impl Scene {
    fn intersect(&self, o: V3, d: V3) -> Option<(f64, Surf)> {
        let mut best: Option<(f64, Surf)> = None;
        if let Some(h) = self.bvh.trace(&self.tris, o, d, 1e30, false) {
            best = Some((h.t, Surf::Mesh(h)));
        }
        let e = &self.eye;
        let tmax = best.as_ref().map_or(1e30, |b| b.0);
        let lo = e.local(o);
        let ld = e.ldir(d);
        if let Some(t) = Eye::hit_conic(lo, ld, e.za, e.cornea_r, e.q, e.limbus_r, e.zl - 0.5) {
            if t < tmax {
                best = Some((t, Surf::Cornea));
            }
        }
        let tmax = best.as_ref().map_or(1e30, |b| b.0);
        if let Some(t) = e.hit_sphere(o, d) {
            if t < tmax && (lo + ld * t).z <= e.zl + 1e-9 {
                best = Some((t, Surf::Sclera));
            }
        }
        best
    }

    /// is anything between p and the light in direction w (shadow rays: the mesh and the globe)
    fn occluded(&self, p: V3, w: V3, globe: bool) -> bool {
        if self.bvh.trace(&self.tris, p, w, 1e30, true).is_some() {
            return true;
        }
        globe && self.eye.hit_sphere(p, w).is_some()
    }

    /// light arriving along a ray that left a surface: sky, and the suns when the path so far is specular
    fn escape(&self, d: V3, spec: bool) -> V3 {
        let mut l = self.sky;
        if spec {
            for s in &self.suns {
                if d.dot(s.dir) >= s.cos_half {
                    l += s.radiance;
                }
            }
        }
        v3(l, l, l)
    }

    /// the diffuse (and rough specular) part at a surface: suns by shadow rays, sky and bounce by one cosine path
    #[allow(clippy::too_many_arguments)]
    fn diffuse(&self, p: V3, n: V3, wo: V3, albedo: V3, alpha: f64, f0: f64, globe: bool, depth: u32, rng: &mut Rng) -> V3 {
        let mut l = v3(0.0, 0.0, 0.0);
        let po = p + n * 2e-4;
        for s in &self.suns {
            let w = cone_dir(s.dir, s.cos_half, rng);
            let c = n.dot(w);
            if c <= 0.0 || self.occluded(po, w, globe) {
                continue;
            }
            let spec = if f0 > 0.0 { ggx(n, wo, w, alpha, f0) } else { 0.0 };
            l += (albedo * (1.0 / PI) * (1.0 - f0) + v3(spec, spec, spec)) * (s.e * c);
        }
        // past the first bounce, Russian roulette on the albedo (unbiased: a kept path is weighted by 1 / q)
        let q = if depth >= 1 { albedo.x.max(albedo.y).max(albedo.z).clamp(0.05, 0.95) } else { 1.0 };
        if q < 1.0 && rng.f() >= q {
            return l;
        }
        let w = cosine_dir(n, rng);
        let ind = if depth < self.diffuse_depth {
            match self.intersect(po, w) {
                Some((t, surf)) => self.shade(po, w, t, surf, depth + 1, false, rng).0,
                None => self.escape(w, false),
            }
        } else {
            match self.intersect(po, w) {
                Some(_) => v3(0.0, 0.0, 0.0),
                None => self.escape(w, false),
            }
        };
        l + albedo.mul(ind) * ((1.0 - f0) / q)
    }

    fn trace(&self, o: V3, d: V3, depth: u32, spec: bool, rng: &mut Rng) -> (V3, u8, f64) {
        match self.intersect(o, d) {
            Some((t, s)) => self.shade(o, d, t, s, depth, spec, rng),
            None => (self.escape(d, spec), K_BG, 0.0),
        }
    }

    fn mirror(&self, p: V3, n: V3, d: V3, depth: u32, spec: bool, rng: &mut Rng) -> V3 {
        if depth >= self.spec_depth {
            return v3(0.0, 0.0, 0.0);
        }
        let r = reflect(d, n);
        self.trace(p + n * 2e-4, r, depth + 1, spec, rng).0
    }

    /// radiance back along d from the surface it met; the kind of surface; the tear film's mirror share of it
    fn shade(&self, o: V3, d: V3, t: f64, s: Surf, depth: u32, spec: bool, rng: &mut Rng) -> (V3, u8, f64) {
        let p = o + d * t;
        let e = &self.eye;
        match s {
            Surf::Mesh(h) => {
                let f = self.faces[h.tri as usize];
                let (a, b, c) = (f[0] as usize, f[1] as usize, f[2] as usize);
                let w0 = 1.0 - h.u - h.v;
                let mut n = (self.vn[a] * w0 + self.vn[b] * h.u + self.vn[c] * h.v).norm();
                if n.dot(d) > 0.0 {
                    n = -n;
                }
                let wo = -d;
                if self.mat[h.tri as usize] == 1 {
                    let l = self.diffuse(p, n, wo, self.lash_colour, self.lash_alpha, self.lash_f0, true, depth, rng);
                    return (l, K_LASH, 0.0);
                }
                let alb = self.albedo[a] * w0 + self.albedo[b] * h.u + self.albedo[c] * h.v;
                let wet = (self.wet[a] * w0 + self.wet[b] * h.u + self.wet[c] * h.v).clamp(0.0, 1.0);
                let base = self.diffuse(p, n, wo, alb, self.skin_alpha, self.skin_f0, true, depth, rng);
                if wet > 1e-3 {
                    let fc = fresnel(-d.dot(n), 1.0, 1.336) * wet;
                    let m = self.mirror(p, n, d, depth, spec, rng);
                    return (base * (1.0 - fc) + m * fc, if wet > 0.5 { K_WET } else { K_SKIN }, (m * fc).y);
                }
                (base, K_SKIN, 0.0)
            }
            Surf::Sclera => {
                let n = (p - e.c).norm();
                let f = fresnel(-d.dot(n), 1.0, e.n_tear);
                let m = self.mirror(p, n, d, depth, spec, rng);
                let dif = self.diffuse(p, n, -d, e.sclera, 0.0, 0.0, false, depth, rng);
                (dif * (1.0 - f) + m * f, K_SCLERA, (m * f).y)
            }
            Surf::Cornea => {
                let lp = e.local(p);
                let ld = e.ldir(d);
                let n1 = Eye::conic_normal(lp, e.za, e.cornea_r, e.q);
                let nw = e.wdir(n1);
                let f = fresnel(-ld.dot(n1), 1.0, e.n_tear);
                let m = self.mirror(p, nw, d, depth, spec, rng);
                let r = (lp.x * lp.x + lp.y * lp.y).sqrt();
                let clear = e.clear(r);
                let mut kind = K_SCLERA;
                let mut inner = v3(0.0, 0.0, 0.0);
                if clear > 0.0 {
                    match through_cornea(e, lp, ld, n1) {
                        Inside::Iris { x, y, t: tr, d: _ } => {
                            let ri = (x * x + y * y).sqrt();
                            kind = if ri < self.iris.pupil_r { K_PUPIL } else { K_IRIS };
                            // radiance over n^2 is kept along a ray across an interface: the iris's radiance in
                            // the aqueous, seen from the air, is divided by 1.336^2 (with Fresnel's share)
                            inner = self.iris_radiance(x, y) * (tr / (e.n_aq * e.n_aq));
                        }
                        Inside::Rim { t: tr, at } => {
                            kind = K_RIM;
                            let lit = match at {
                                Some((x, y)) => self.maps.iter().fold(v3(0.0, 0.0, 0.0), |a, m| a + m.at_rim(x, y)),
                                None => v3(0.0, 0.0, 0.0),
                            };
                            inner = e.rim.mul(lit) * (tr / PI / (e.n_aq * e.n_aq));
                        }
                    }
                }
                let white = if clear < 1.0 { self.diffuse(p, nw, -d, e.sclera, 0.0, 0.0, false, depth, rng) * (1.0 - f) } else { v3(0.0, 0.0, 0.0) };
                (inner * clear + white * (1.0 - clear) + m * f, kind, (m * f).y)
            }
        }
    }

    fn iris_radiance(&self, x: f64, y: f64) -> V3 {
        let alb = self.iris.albedo(x, y);
        let n = self.iris.normal(x, y);
        let mut e = v3(0.0, 0.0, 0.0);
        for m in &self.maps {
            let k = if m.dir.z > 0.05 { (n.dot(m.dir).max(0.0) / m.dir.z).min(3.0) } else { 1.0 };
            e += m.at(x, y) * k;
        }
        alb.mul(e) * (1.0 / PI)
    }
}


fn load(dir: &Path, sj: &Value, diffuse_depth: u32, spec_depth: u32, bvh_cache: &Path, timing: &mut BTreeMap<String, Value>) -> Scene {
    let t0 = Instant::now();
    let files = &sj["files"];
    let ev = &sj["eye"];
    let op = &sj["optics"];
    let g = |k: &str| ev[k].as_f64().unwrap();
    let eye = Eye {
        c: vf(&ev["centre"]), r: g("radius"), ex: vf(&ev["ex"]), ey: vf(&ev["ey"]), ez: vf(&ev["ez"]), zl: g("zl"), za: g("za"), zb: g("zb"), zi: g("zi"),
        chamber_r: g("chamber_r"), limbus_r: op["limbus_r"].as_f64().unwrap(), cornea_r: op["cornea_R"].as_f64().unwrap(), q: op["cornea_Q"].as_f64().unwrap(),
        back_r: op["back_R"].as_f64().unwrap(), n_tear: op["n_tear"].as_f64().unwrap(), n_cornea: op["n_cornea"].as_f64().unwrap(),
        n_aq: op["n_aqueous"].as_f64().unwrap(), limbus_w: op["limbus_w"].as_f64().unwrap(), sclera: vf(&op["sclera_lin"]), rim: vf(&op["rim"]),
    };
    let (alb, ash) = read_f32(dir, files, "iris_albedo");
    let (hgt, _) = read_f32(dir, files, "iris_height");
    let iv = &sj["iris"];
    let iris = Iris { n: ash[0], half: iv["half"].as_f64().unwrap(), albedo: alb, height: hgt, pupil_r: iv["pupil_r"].as_f64().unwrap(), relief_mm: op["relief_mm"].as_f64().unwrap() };
    // skin then lashes, one triangle list
    let (sv, _) = read_f32(dir, files, "skin_v");
    let sf = read_u32(dir, files, "skin_f");
    let (sa, _) = read_f32(dir, files, "skin_albedo");
    let (sw, _) = read_f32(dir, files, "skin_wet");
    let (lv, _) = read_f32(dir, files, "lash_v");
    let lf = read_u32(dir, files, "lash_f");
    let ns = sv.len() / 3;
    let mut verts: Vec<V3> = sv.chunks_exact(3).map(|c| v3(c[0] as f64, c[1] as f64, c[2] as f64)).collect();
    verts.extend(lv.chunks_exact(3).map(|c| v3(c[0] as f64, c[1] as f64, c[2] as f64)));
    let mut faces: Vec<[u32; 3]> = sf.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let nsf = faces.len();
    faces.extend(lf.chunks_exact(3).map(|c| [c[0] + ns as u32, c[1] + ns as u32, c[2] + ns as u32]));
    let mut mat = vec![0u8; nsf];
    mat.extend(vec![1u8; faces.len() - nsf]);
    let mut albedo: Vec<V3> = sa.chunks_exact(3).map(|c| v3(c[0] as f64, c[1] as f64, c[2] as f64)).collect();
    albedo.extend(vec![v3(0.0, 0.0, 0.0); verts.len() - ns]);
    let mut wet: Vec<f64> = sw.iter().map(|x| *x as f64).collect();
    wet.extend(vec![0.0; verts.len() - ns]);
    // smooth normals, area weighted; orientation is fixed per ray at shading time
    let mut vn = vec![v3(0.0, 0.0, 0.0); verts.len()];
    for f in &faces {
        let (a, b, c) = (verts[f[0] as usize], verts[f[1] as usize], verts[f[2] as usize]);
        let fn_ = (b - a).cross(c - a);
        for &k in f {
            vn[k as usize] += fn_;
        }
    }
    let vn: Vec<V3> = vn.into_iter().map(|n| n.norm()).collect();
    timing.insert("load".into(), json!({"seconds": t0.elapsed().as_secs_f64(), "how": "read"}));
    let t1 = Instant::now();
    let bvh = match fs::read(bvh_cache).ok().and_then(|b| Bvh::from_bytes(&b)) {
        Some(b) => {
            timing.insert("bvh".into(), json!({"seconds": t1.elapsed().as_secs_f64(), "how": "cached"}));
            b
        }
        None => {
            let b = Bvh::build(&Tris::new(&verts, &faces));
            let _ = fs::write(bvh_cache, b.to_bytes());
            timing.insert("bvh".into(), json!({"seconds": t1.elapsed().as_secs_f64(), "how": "built", "nodes": b.nodes.len(), "triangles": faces.len()}));
            b
        }
    };
    let tris = bvh.ordered(&verts, &faces);
    let mt = &sj["materials"];
    let lc = vf(&mt["lash"]["colour"]);
    let suns = sj["lights"].as_array().unwrap().iter().map(Sun::from).collect();
    Scene {
        eye, iris, tris, bvh, vn, faces, mat, albedo, wet, lash_colour: lc,
        skin_alpha: mt["skin"]["roughness"].as_f64().unwrap().powi(2), skin_f0: f0_of(mt["skin"]["ior"].as_f64().unwrap()),
        lash_alpha: mt["lash"]["roughness"].as_f64().unwrap().powi(2), lash_f0: f0_of(mt["lash"]["ior"].as_f64().unwrap()),
        suns, sky: sj["sky"]["radiance"].as_f64().unwrap(), maps: vec![], diffuse_depth, spec_depth,
    }
}

/// one source's light on the iris plane: photons from points on the clear cornea toward the source, shadowed by the
/// mesh (lids, lashes, nose, brow) and the globe, refracted through both corneal surfaces and binned on the plane
fn light_map(sc: &Scene, src: Option<&Sun>, sky: f64, photons: usize, res: usize, seed: u64) -> LightMap {
    let e = &sc.eye;
    let half = 6.4;
    let chunks = 64usize;
    let per = photons.div_ceil(chunks);
    let cap = PI * e.limbus_r * e.limbus_r;
    let parts: Vec<(Vec<f64>, V3, f64, f64)> = (0..chunks)
        .into_par_iter()
        .map(|ci| {
            let mut rng = Rng::new(seed ^ 0x9e3779b97f4a7c15, ci as u64 + 1);
            let mut acc = vec![0.0f64; 6 * res * res];
            let mut dsum = v3(0.0, 0.0, 0.0);
            let (mut fin, mut fout) = (0.0, 0.0);
            for _ in 0..per {
                let rr = e.limbus_r * rng.f().sqrt();
                let ph = rng.f() * std::f64::consts::TAU;
                let lp = v3(rr * ph.cos(), rr * ph.sin(), e.za - e.sag(rr));
                let n1 = Eye::conic_normal(lp, e.za, e.cornea_r, e.q);
                let da = cap / (per * chunks) as f64 / n1.z;
                let (w_l, flux) = match src {
                    Some(s) => {
                        let w = e.ldir(cone_dir(s.dir, s.cos_half, &mut rng));
                        let c = w.dot(n1);
                        if c <= 0.0 {
                            continue;
                        }
                        (w, s.e * c * da)
                    }
                    None => (cosine_dir(n1, &mut rng), PI * da),
                };
                let flux = flux * e.clear(rr);
                if flux <= 0.0 {
                    continue;
                }
                let pw = e.world(lp) + e.wdir(n1) * 2e-4;
                let ww = e.wdir(w_l);
                let flux = match src {
                    // a sun: shadowed by the mesh and the globe
                    Some(_) => {
                        if sc.bvh.trace(&sc.tris, pw, ww, 1e30, true).is_some() || e.hit_sphere(pw, ww).is_some() {
                            continue;
                        }
                        v3(flux, flux, flux)
                    }
                    // the ambient light: the sky where the direction is open, else what the surface there sends
                    // (its own light from the suns, the sky and one more bounce: the lids' and the white's glow)
                    None => match sc.intersect(pw, ww) {
                        None => v3(sky, sky, sky) * flux,
                        Some((t, surf)) => sc.shade(pw, ww, t, surf, 1, false, &mut rng).0 * flux,
                    },
                };
                fin += flux.y;
                let landed = match through_cornea(e, lp, -w_l, n1) {
                    Inside::Iris { x, y, t, d } => Some((x, y, t, -d, 0)),
                    Inside::Rim { t, at: Some((x, y)) } => Some((x, y, t, v3(0.0, 0.0, 0.0), 3 * res * res)),
                    _ => None,
                };
                if let Some((x, y, t, d, off)) = landed {
                    let i = (((x + half) / (2.0 * half)) * res as f64) as isize;
                    let j = (((y + half) / (2.0 * half)) * res as f64) as isize;
                    if i >= 0 && j >= 0 && (i as usize) < res && (j as usize) < res {
                        let k = off + j as usize * res + i as usize;
                        acc[k] += flux.x * t;
                        acc[k + res * res] += flux.y * t;
                        acc[k + 2 * res * res] += flux.z * t;
                        fout += flux.y * t;
                        dsum += d * (flux.y * t);
                    }
                }
            }
            (acc, dsum, fin, fout)
        })
        .collect();
    let mut acc = vec![0.0f64; 6 * res * res];
    let mut dsum = v3(0.0, 0.0, 0.0);
    let (mut fin, mut fout) = (0.0, 0.0);
    for (a, d, i, o) in parts {
        for k in 0..acc.len() {
            acc[k] += a[k];
        }
        dsum += d;
        fin += i;
        fout += o;
    }
    let cell = (2.0 * half / res as f64).powi(2);
    // a 5-tap binomial blur over the photon noise (0.2 mm), as eye_trace.py
    let blur = |src: &[f64]| -> Vec<f32> {
        let mut m: Vec<f64> = src.iter().map(|x| x / cell).collect();
        let k = [1.0, 4.0, 6.0, 4.0, 1.0];
        for pass in 0..2 {
            let mut o = vec![0.0; m.len()];
            for j in 0..res {
                for i in 0..res {
                    let (mut s, mut w) = (0.0, 0.0);
                    for (q, kk) in k.iter().enumerate() {
                        let off = q as isize - 2;
                        let (ii, jj) = if pass == 0 { (i as isize + off, j as isize) } else { (i as isize, j as isize + off) };
                        if ii >= 0 && jj >= 0 && (ii as usize) < res && (jj as usize) < res {
                            s += kk * m[jj as usize * res + ii as usize];
                            w += kk;
                        }
                    }
                    o[j * res + i] = s / w;
                }
            }
            m = o;
        }
        m.iter().map(|x| *x as f32).collect()
    };
    let p = res * res;
    let e_iris: Vec<f32> = (0..3).flat_map(|c| blur(&acc[c * p..(c + 1) * p])).collect();
    let e_rim: Vec<f32> = (0..3).flat_map(|c| blur(&acc[(3 + c) * p..(4 + c) * p])).collect();
    let bare = match src {
        Some(s) => s.e * s.dir.dot(e.ez).max(0.0),
        None => sky * PI,
    };
    LightMap {
        name: src.map_or("ambient".to_string(), |s| s.name.clone()), res, half, e: e_iris, rim: e_rim,
        dir: dsum.norm(), bare, flux_in: fin, flux_on_iris: fout,
    }
}

struct View {
    w: usize,
    h: usize,
    rgb: Vec<f32>,
    kind: Vec<u8>,
    spec: Vec<f32>,
}

fn render(sc: &Scene, cam: &Value, width_px: usize, spp: usize, seed: u64) -> View {
    let centre = vf(&cam["centre"]);
    let view = vf(&cam["view"]).norm();
    let wmm = cam["width"].as_f64().unwrap();
    let asp = cam["aspect"].as_f64().unwrap();
    let w = width_px;
    let h = (width_px as f64 * asp) as usize;
    let hmm = wmm * h as f64 / w as f64;
    let right = v3(0.0, 1.0, 0.0).cross(view).norm();
    let up = view.cross(right);
    let rows: Vec<(Vec<f32>, Vec<u8>, Vec<f32>)> = (0..h)
        .into_par_iter()
        .map(|j| {
            let mut rgb = vec![0f32; w * 3];
            let mut kind = vec![0u8; w];
            let mut spec = vec![0f32; w];
            for i in 0..w {
                let mut rng = Rng::new(seed, (j * w + i) as u64);
                let mut acc = v3(0.0, 0.0, 0.0);
                let mut sp = 0.0;
                let n = (spp as f64).sqrt().ceil() as usize;
                for s in 0..spp {
                    // stratified in an n x n grid, jittered
                    let (sx, sy) = ((s % n) as f64, ((s / n) % n) as f64);
                    let u = (i as f64 + (sx + rng.f()) / n as f64) / w as f64 - 0.5;
                    let v = 0.5 - (j as f64 + (sy + rng.f()) / n as f64) / h as f64;
                    let o = centre + right * (u * wmm) + up * (v * hmm) + view * 300.0;
                    let (l, k, m) = sc.trace(o, -view, 0, true, &mut rng);
                    acc += l;
                    sp += m;
                    if s == 0 {
                        kind[i] = k;
                    }
                }
                let a = acc / spp as f64;
                rgb[i * 3] = a.x as f32;
                rgb[i * 3 + 1] = a.y as f32;
                rgb[i * 3 + 2] = a.z as f32;
                spec[i] = (sp / spp as f64) as f32;
            }
            (rgb, kind, spec)
        })
        .collect();
    let mut v = View { w, h, rgb: Vec::with_capacity(w * h * 3), kind: Vec::with_capacity(w * h), spec: Vec::with_capacity(w * h) };
    for (a, b, c) in rows {
        v.rgb.extend(a);
        v.kind.extend(b);
        v.spec.extend(c);
    }
    v
}

fn f32_bytes(a: &[f32]) -> Vec<u8> {
    a.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut pos = vec![];
    let mut i = 1;
    let mut flags: BTreeMap<String, String> = BTreeMap::new();
    while i < args.len() {
        if let Some(k) = args[i].strip_prefix("--") {
            if k == "quick" {
                flags.insert(k.into(), "1".into());
            } else {
                flags.insert(k.into(), args.get(i + 1).cloned().unwrap_or_default());
                i += 1;
            }
        } else {
            pos.push(args[i].clone());
        }
        i += 1;
    }
    if pos.len() < 2 {
        eprintln!("eye_rt SCENE OUT [--quick] [--spp N] [--size W] [--views a,b] [--photons N] [--cache DIR] [--threads N] [--diffuse-depth N] [--spec-depth N] [--seed N]");
        std::process::exit(2);
    }
    let quick = flags.contains_key("quick");
    let fl = |k: &str, d: usize| flags.get(k).map_or(d, |v| v.parse().unwrap());
    if let Some(t) = flags.get("threads") {
        rayon::ThreadPoolBuilder::new().num_threads(t.parse().unwrap()).build_global().unwrap();
    }
    let spp = fl("spp", if quick { 16 } else { 64 });
    let size = fl("size", if quick { 600 } else { 1200 });
    let photons = fl("photons", if quick { 1_000_000 } else { 4_000_000 });
    let ddepth = fl("diffuse-depth", 3) as u32;
    let seed = fl("seed", 1234) as u64;
    let sdepth = fl("spec-depth", 4) as u32;
    let scene_dir = PathBuf::from(&pos[0]);
    let out = PathBuf::from(&pos[1]);
    let cache = flags.get("cache").map_or(out.join("cache"), PathBuf::from);
    fs::create_dir_all(&out).unwrap();
    fs::create_dir_all(&cache).unwrap();
    let sj: Value = serde_json::from_slice(&fs::read(scene_dir.join("scene.json")).expect("scene.json")).unwrap();
    let skey = sj["key"].as_str().unwrap().to_string();
    let code = code_key();
    let t_all = Instant::now();
    let mut timing: BTreeMap<String, Value> = BTreeMap::new();
    let bkey = fnv(&[skey.as_bytes(), code.as_bytes()]);
    let mut sc = load(&scene_dir, &sj, ddepth, sdepth, &cache.join(format!("bvh-{}.bin", bkey)), &mut timing);
    // light maps: the scene's suns and sky, and the test light from the temple
    let res = 256;
    let mut maps = vec![];
    let mut sources: Vec<(String, Option<Sun>, f64)> = sc.suns.iter().map(|s| (s.name.clone(), Some(s.clone()), 0.0)).collect();
    sources.push(("ambient".into(), None, sc.sky));
    let tests: Vec<Sun> = sj["test_lights"].as_array().map_or(vec![], |a| a.iter().map(Sun::from).collect());
    for t in &tests {
        sources.push((t.name.clone(), Some(t.clone()), 0.0));
    }
    let mut map_info = BTreeMap::new();
    for (k, (name, src, sky)) in sources.iter().enumerate() {
        let t0 = Instant::now();
        let mk = fnv(&[skey.as_bytes(), code.as_bytes(), name.as_bytes(), format!("{} {} {}", photons, res, k).as_bytes()]);
        let f = cache.join(format!("map-{}-{}.bin", name, mk));
        let (m, how) = match fs::read(&f).ok().and_then(|b| LightMap::from_bytes(&b)) {
            Some(m) => (m, "cached"),
            None => {
                let m = light_map(&sc, src.as_ref(), *sky, photons, res, 17 + k as u64);
                let _ = fs::write(&f, m.to_bytes());
                (m, "built")
            }
        };
        timing.insert(format!("map-{}", name), json!({"seconds": t0.elapsed().as_secs_f64(), "how": how, "photons": photons}));
        // gauges on the map: gain against a bare iris facing out, by ring and by side
        let e = &sc.eye;
        // the reference: a bare iris facing out along the axis; for a light behind the corneal plane (the temple test),
        // a surface square to the light, the usual reference for peripheral light focusing (King-Smith et al. 2020)
        let normal = src.as_ref().map_or(sc.sky * PI, |s| s.e);
        let (reference, ref_name) = if m.bare > 0.05 * normal { (m.bare, "bare iris facing out") } else { (normal, "surface square to the light") };
        let (mut s_all, mut c_all, mut s_nas, mut c_nas, mut s_tmp, mut c_tmp, mut s_nr, mut c_nr, mut peak) = (0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0f64);
        for j in 0..res {
            for i in 0..res {
                let x = (i as f64 + 0.5) / res as f64 * 2.0 * m.half - m.half;
                let y = (j as f64 + 0.5) / res as f64 * 2.0 * m.half - m.half;
                let r = (x * x + y * y).sqrt();
                if r < sc.iris.pupil_r || r > e.limbus_r + 0.05 {
                    continue;
                }
                let g = (m.e[res * res + j * res + i] + m.rim[res * res + j * res + i]) as f64 / reference;      // (green)
                s_all += g;
                c_all += 1;
                peak = peak.max(g);
                if x > 2.0 {
                    s_nas += g;
                    c_nas += 1;
                }
                if x < -2.0 {
                    s_tmp += g;
                    c_tmp += 1;
                }
                if x > 0.0 && r > e.chamber_r - 0.5 && y.abs() < 1.5 {
                    s_nr += g;
                    c_nr += 1;
                }
            }
        }
        let avg = |s: f64, c: i32| if c > 0 { s / c as f64 } else { 0.0 };
        map_info.insert(name.clone(), json!({
            "bare_irradiance": m.bare, "gain_reference": ref_name, "flux_on_iris_over_flux_in": m.flux_on_iris / m.flux_in.max(1e-12),
            "gain_mean": avg(s_all, c_all), "gain_nasal_half": avg(s_nas, c_nas), "gain_temporal_half": avg(s_tmp, c_tmp),
            "gain_nasal_root_band": avg(s_nr, c_nr), "gain_peak": peak, "dir_in_aqueous": [m.dir.x, m.dir.y, m.dir.z]}));
        let _ = fs::write(out.join(format!("map-{}.f32", name)), f32_bytes(&m.e));
        let _ = fs::write(out.join(format!("rim-{}.f32", name)), f32_bytes(&m.rim));
        maps.push(m);
    }
    let scene_maps: Vec<LightMap> = maps.iter().filter(|m| sc.suns.iter().any(|s| s.name == m.name) || m.name == "ambient").cloned().collect();
    let test_maps: BTreeMap<String, LightMap> = maps.iter().filter(|m| tests.iter().any(|t| t.name == m.name)).map(|m| (m.name.clone(), m.clone())).collect();
    // views
    let cams = sj["cameras"].as_array().unwrap().clone();
    let default_views = if quick { "eye,iris" } else { "eye,corner,iris,q34,side,iris-temple" };
    let want: Vec<String> = flags.get("views").map_or(default_views.to_string(), |s| s.clone()).split(',').map(|s| s.to_string()).collect();
    let mut views_info = BTreeMap::new();
    let scene_suns = sc.suns.clone();
    let scene_sky = sc.sky;
    for vname in &want {
        let (cname, test) = match vname.split_once('-') {
            Some((c, t)) => (c.to_string(), Some(t.to_string())),
            None => (vname.clone(), None),
        };
        let cam = match cams.iter().find(|c| c["name"] == cname.as_str()) {
            Some(c) => c.clone(),
            None => {
                eprintln!("no camera {}", cname);
                continue;
            }
        };
        match &test {
            Some(t) => {
                // the test light alone, no sky: what it alone puts on the eye
                sc.suns = tests.iter().filter(|s| &s.name == t).cloned().collect();
                sc.sky = 0.0;
                sc.maps = test_maps.get(t).into_iter().cloned().collect();
            }
            None => {
                sc.suns = scene_suns.clone();
                sc.sky = scene_sky;
                sc.maps = scene_maps.clone();
            }
        }
        let t0 = Instant::now();
        let vk = fnv(&[skey.as_bytes(), code.as_bytes(), vname.as_bytes(), cam.to_string().as_bytes(), format!("{} {} {} {} {} {} {}", size, spp, photons, res, ddepth, sdepth, seed).as_bytes()]);
        let base = cache.join(format!("view-{}-{}", vname, vk));
        let fr = base.with_extension("f32");
        let fk = base.with_extension("kind");
        let fs_ = base.with_extension("spec");
        let hh = (size as f64 * cam["aspect"].as_f64().unwrap()) as usize;
        let (v, how) = match (fs::read(&fr), fs::read(&fk), fs::read(&fs_)) {
            (Ok(a), Ok(b), Ok(c)) if a.len() == size * hh * 12 => (View { w: size, h: hh, rgb: bytes_f32(&a), kind: b, spec: bytes_f32(&c) }, "cached"),
            _ => {
                let v = render(&sc, &cam, size, spp, seed);
                let _ = fs::write(&fr, f32_bytes(&v.rgb));
                let _ = fs::write(&fk, &v.kind);
                let _ = fs::write(&fs_, f32_bytes(&v.spec));
                (v, "built")
            }
        };
        let secs = t0.elapsed().as_secs_f64();
        fs::write(out.join(format!("{}.f32", vname)), f32_bytes(&v.rgb)).unwrap();
        fs::write(out.join(format!("{}.kind", vname)), &v.kind).unwrap();
        fs::write(out.join(format!("{}.spec", vname)), f32_bytes(&v.spec)).unwrap();
        timing.insert(format!("view-{}", vname), json!({"seconds": secs, "how": how, "size": [v.w, v.h], "spp": spp}));
        views_info.insert(vname.clone(), json!({"w": v.w, "h": v.h, "camera": cam, "test_light": test}));
        eprintln!("{}: {} in {:.1} s ({}x{}, {} spp)", vname, how, secs, v.w, v.h, spp);
    }
    let rep = json!({
        "scene_key": skey, "code_key": code, "quick": quick, "spp": spp, "size": size, "photons": photons, "map_res": res,
        "diffuse_depth": ddepth, "spec_depth": sdepth, "seed": seed, "threads": rayon::current_num_threads(),
        "timing": timing, "total_seconds": t_all.elapsed().as_secs_f64(), "maps": map_info, "views": views_info,
        "pupil_r": sc.iris.pupil_r,
    });
    fs::write(out.join("eye_rt.json"), serde_json::to_string_pretty(&rep).unwrap()).unwrap();
    println!("{}", serde_json::to_string_pretty(&rep["timing"]).unwrap());
}
