//! A small 3-vector and a random number generator.

use std::ops::{Add, AddAssign, Div, Index, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

pub const fn v3(x: f64, y: f64, z: f64) -> V3 {
    V3 { x, y, z }
}

impl V3 {
    pub fn dot(self, o: V3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: V3) -> V3 {
        v3(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    pub fn len(self) -> f64 {
        self.dot(self).sqrt()
    }
    pub fn norm(self) -> V3 {
        let l = self.len();
        if l > 1e-300 { self / l } else { self }
    }
    pub fn mul(self, o: V3) -> V3 {
        v3(self.x * o.x, self.y * o.y, self.z * o.z)
    }
    pub fn min(self, o: V3) -> V3 {
        v3(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }
    pub fn max(self, o: V3) -> V3 {
        v3(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }
    /// an orthonormal pair perpendicular to self (self unit)
    pub fn basis(self) -> (V3, V3) {
        let a = if self.x.abs() > 0.9 { v3(0.0, 1.0, 0.0) } else { v3(1.0, 0.0, 0.0) };
        let u = self.cross(a).norm();
        (u, self.cross(u))
    }
}

impl Add for V3 {
    type Output = V3;
    fn add(self, o: V3) -> V3 {
        v3(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl AddAssign for V3 {
    fn add_assign(&mut self, o: V3) {
        self.x += o.x;
        self.y += o.y;
        self.z += o.z;
    }
}
impl Sub for V3 {
    type Output = V3;
    fn sub(self, o: V3) -> V3 {
        v3(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f64> for V3 {
    type Output = V3;
    fn mul(self, s: f64) -> V3 {
        v3(self.x * s, self.y * s, self.z * s)
    }
}
impl Div<f64> for V3 {
    type Output = V3;
    fn div(self, s: f64) -> V3 {
        v3(self.x / s, self.y / s, self.z / s)
    }
}
impl Neg for V3 {
    type Output = V3;
    fn neg(self) -> V3 {
        v3(-self.x, -self.y, -self.z)
    }
}
impl Index<usize> for V3 {
    type Output = f64;
    fn index(&self, i: usize) -> &f64 {
        match i {
            0 => &self.x,
            1 => &self.y,
            _ => &self.z,
        }
    }
}

/// PCG32 (O'Neill 2014)
#[derive(Clone)]
pub struct Rng {
    state: u64,
    inc: u64,
}

impl Rng {
    pub fn new(seed: u64, stream: u64) -> Rng {
        let mut r = Rng { state: 0, inc: (stream << 1) | 1 };
        r.next_u32();
        r.state = r.state.wrapping_add(seed);
        r.next_u32();
        r
    }
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(6364136223846793005).wrapping_add(self.inc);
        let xs = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xs.rotate_right(rot)
    }
    /// uniform in [0, 1)
    pub fn f(&mut self) -> f64 {
        (self.next_u32() as f64) * (1.0 / 4294967296.0)
    }
}

/// cosine-weighted direction about n
pub fn cosine_dir(n: V3, r: &mut Rng) -> V3 {
    let (u, v) = n.basis();
    let a = r.f() * std::f64::consts::TAU;
    let s = r.f();
    let rr = s.sqrt();
    (u * (rr * a.cos()) + v * (rr * a.sin()) + n * (1.0 - s).max(0.0).sqrt()).norm()
}

/// uniform direction in the cone of half angle `half` (radians) about axis
pub fn cone_dir(axis: V3, cos_half: f64, r: &mut Rng) -> V3 {
    let (u, v) = axis.basis();
    let ct = 1.0 - r.f() * (1.0 - cos_half);
    let st = (1.0 - ct * ct).max(0.0).sqrt();
    let a = r.f() * std::f64::consts::TAU;
    (u * (st * a.cos()) + v * (st * a.sin()) + axis * ct).norm()
}

/// unpolarised Fresnel reflectance at cos(incidence) ci, from index n1 into n2
pub fn fresnel(ci: f64, n1: f64, n2: f64) -> f64 {
    let ci = ci.clamp(0.0, 1.0);
    let st2 = (n1 / n2).powi(2) * (1.0 - ci * ci);
    if st2 >= 1.0 {
        return 1.0;
    }
    let ct = (1.0 - st2).sqrt();
    let rs = ((n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)).powi(2);
    let rp = ((n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)).powi(2);
    0.5 * (rs + rp)
}

/// d refracted at a surface of normal n (facing against d), eta = n1 / n2; None on total internal reflection
pub fn refract(d: V3, n: V3, eta: f64) -> Option<V3> {
    let ci = -d.dot(n);
    let k = 1.0 - eta * eta * (1.0 - ci * ci);
    if k <= 0.0 {
        return None;
    }
    Some((d * eta + n * (eta * ci - k.sqrt())).norm())
}

pub fn reflect(d: V3, n: V3) -> V3 {
    d - n * (2.0 * d.dot(n))
}

pub fn sstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// GGX (Trowbridge-Reitz) microfacet specular for a light: D G F / (4 cos_o), times cos_i is applied by the caller
pub fn ggx(n: V3, wo: V3, wi: V3, alpha: f64, f0: f64) -> f64 {
    let h = (wo + wi).norm();
    let nh = n.dot(h).max(0.0);
    let no = n.dot(wo).max(1e-6);
    let ni = n.dot(wi).max(1e-6);
    let a2 = alpha * alpha;
    let d = a2 / (std::f64::consts::PI * ((nh * nh) * (a2 - 1.0) + 1.0).powi(2));
    let g1 = |c: f64| 2.0 * c / (c + (a2 + (1.0 - a2) * c * c).sqrt());
    let f = f0 + (1.0 - f0) * (1.0 - wo.dot(h).max(0.0)).powi(5);
    d * g1(no) * g1(ni) * f / (4.0 * no * ni)
}
