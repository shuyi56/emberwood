//! The hair fibre's scattering: Chiang, Bitterli, Tappan and Burley 2016, "A Practical and Controllable Hair and Fur
//! Model for Production Path Tracing" (Computer Graphics Forum 35(2)), as pbrt-v3 implements it (Pharr, Jakob and
//! Humphreys, 3rd ed., 9.9 and hair.cpp). Lobes R, TT, TRT and the rest summed in one, each a longitudinal Mp (d'Eon et
//! al. 2011, Bessel I0), an attenuation Ap (Fresnel and the absorption sigma_a per fibre diameter) and an azimuthal Np
//! (a trimmed logistic). The scales tilt each lobe by alpha (Marschner et al. 2003: about 2 to 4 degrees).
//!
//! Frame: x along the fibre (root to tip), z toward the viewer across it, y = z cross x; h in [-1, 1] is the offset
//! across the fibre along y. `f` returns the scattering with the cosine already folded in (pbrt's f times |cos|), so a
//! path weight is f / pdf and a light sample adds f * L / pdf_light.

use crate::vec::{v3, V3};
use std::f64::consts::PI;

pub const P_MAX: usize = 3;

pub struct Hair {
    pub eta: f64,
    pub sigma_a: V3,
    pub h: f64,
    gamma_o: f64,
    v: [f64; P_MAX + 1],
    s: f64,
    sin2k: [f64; 3],
    cos2k: [f64; 3],
}

#[inline]
fn sq(x: f64) -> f64 {
    x * x
}
#[inline]
fn safe_sqrt(x: f64) -> f64 {
    x.max(0.0).sqrt()
}
#[inline]
fn safe_asin(x: f64) -> f64 {
    x.clamp(-1.0, 1.0).asin()
}

fn i0(x: f64) -> f64 {
    let mut val = 0.0;
    let mut x2i = 1.0;
    let mut ifact: f64 = 1.0;
    let mut i4 = 1.0;
    for i in 0..10 {
        if i > 1 {
            ifact *= i as f64;
        }
        val += x2i / (i4 * ifact * ifact);
        x2i *= x * x;
        i4 *= 4.0;
    }
    val
}

fn log_i0(x: f64) -> f64 {
    if x > 12.0 {
        x + 0.5 * (-(2.0 * PI).ln() + (1.0 / x).ln() + 1.0 / (8.0 * x))
    } else {
        i0(x).ln()
    }
}

fn mp(cti: f64, cto: f64, sti: f64, sto: f64, v: f64) -> f64 {
    let a = cti * cto / v;
    let b = sti * sto / v;
    if v <= 0.1 {
        (log_i0(a) - b - 1.0 / v + 0.6931 + (1.0 / (2.0 * v)).ln()).exp()
    } else {
        ((-b).exp() * i0(a)) / ((1.0 / v).sinh() * 2.0 * v)
    }
}

fn fr_dielectric(cos_i: f64, eta: f64) -> f64 {
    crate::vec::fresnel(cos_i.abs(), 1.0, eta)
}

fn ap(cto: f64, eta: f64, h: f64, t: V3) -> [V3; P_MAX + 1] {
    let cgo = safe_sqrt(1.0 - h * h);
    let f = fr_dielectric(cto * cgo, eta);
    let a0 = v3(f, f, f);
    let a1 = t * sq(1.0 - f);
    let a2 = a1.mul(t) * f;
    let a3 = v3(
        a2.x * f * t.x / (1.0 - t.x * f),
        a2.y * f * t.y / (1.0 - t.y * f),
        a2.z * f * t.z / (1.0 - t.z * f),
    );
    [a0, a1, a2, a3]
}

fn phi_p(p: usize, go: f64, gt: f64) -> f64 {
    2.0 * p as f64 * gt - 2.0 * go + p as f64 * PI
}

fn logistic(x: f64, s: f64) -> f64 {
    let x = x.abs();
    (-x / s).exp() / (s * sq(1.0 + (-x / s).exp()))
}
fn logistic_cdf(x: f64, s: f64) -> f64 {
    1.0 / (1.0 + (-x / s).exp())
}
fn trimmed_logistic(x: f64, s: f64, a: f64, b: f64) -> f64 {
    logistic(x, s) / (logistic_cdf(b, s) - logistic_cdf(a, s))
}
fn sample_trimmed_logistic(u: f64, s: f64, a: f64, b: f64) -> f64 {
    let k = logistic_cdf(b, s) - logistic_cdf(a, s);
    let x = -s * (1.0 / (u * k + logistic_cdf(a, s)) - 1.0).ln();
    x.clamp(a, b)
}

fn np(phi: f64, p: usize, s: f64, go: f64, gt: f64) -> f64 {
    let mut d = phi - phi_p(p, go, gt);
    while d > PI {
        d -= 2.0 * PI;
    }
    while d < -PI {
        d += 2.0 * PI;
    }
    trimmed_logistic(d, s, -PI, PI)
}

impl Hair {
    pub fn new(h: f64, eta: f64, sigma_a: V3, beta_m: f64, beta_n: f64, alpha_deg: f64) -> Hair {
        let mut v = [0.0; P_MAX + 1];
        v[0] = sq(0.726 * beta_m + 0.812 * sq(beta_m) + 3.7 * beta_m.powi(20));
        v[1] = 0.25 * v[0];
        v[2] = 4.0 * v[0];
        v[3] = v[2];
        let s = (PI / 8.0).sqrt() * (0.265 * beta_n + 1.194 * sq(beta_n) + 5.372 * beta_n.powi(22));
        let a = alpha_deg.to_radians();
        let mut sin2k = [a.sin(), 0.0, 0.0];
        let mut cos2k = [safe_sqrt(1.0 - sq(sin2k[0])), 0.0, 0.0];
        for i in 1..3 {
            sin2k[i] = 2.0 * cos2k[i - 1] * sin2k[i - 1];
            cos2k[i] = sq(cos2k[i - 1]) - sq(sin2k[i - 1]);
        }
        Hair { eta, sigma_a, h, gamma_o: safe_asin(h), v, s, sin2k, cos2k }
    }

    fn tilt(&self, p: usize, sto: f64, cto: f64) -> (f64, f64) {
        let (s, c) = match p {
            0 => (sto * self.cos2k[1] - cto * self.sin2k[1], cto * self.cos2k[1] + sto * self.sin2k[1]),
            1 => (sto * self.cos2k[0] + cto * self.sin2k[0], cto * self.cos2k[0] - sto * self.sin2k[0]),
            2 => (sto * self.cos2k[2] + cto * self.sin2k[2], cto * self.cos2k[2] - sto * self.sin2k[2]),
            _ => (sto, cto),
        };
        (s, c.abs())
    }

    fn transmittance(&self, sto: f64, cto: f64) -> (V3, f64) {
        let stt = sto / self.eta;
        let ctt = safe_sqrt(1.0 - sq(stt));
        let etap = (self.eta * self.eta - sq(sto)).sqrt() / cto;
        let sgt = self.h / etap;
        let cgt = safe_sqrt(1.0 - sq(sgt));
        let l = 2.0 * cgt / ctt;
        (v3((-self.sigma_a.x * l).exp(), (-self.sigma_a.y * l).exp(), (-self.sigma_a.z * l).exp()), safe_asin(sgt))
    }

    /// scattering times the cosine, for wo and wi in the fibre frame
    pub fn f(&self, wo: V3, wi: V3) -> V3 {
        let sto = wo.x;
        let cto = safe_sqrt(1.0 - sq(sto));
        let phio = wo.z.atan2(wo.y);
        let sti = wi.x;
        let cti = safe_sqrt(1.0 - sq(sti));
        let phii = wi.z.atan2(wi.y);
        let (t, gt) = self.transmittance(sto, cto);
        let a = ap(cto, self.eta, self.h, t);
        let phi = phii - phio;
        let mut fsum = v3(0.0, 0.0, 0.0);
        for p in 0..P_MAX {
            let (s_op, c_op) = self.tilt(p, sto, cto);
            fsum += a[p] * (mp(cti, c_op, sti, s_op, self.v[p]) * np(phi, p, self.s, self.gamma_o, gt));
        }
        fsum += a[P_MAX] * (mp(cti, cto, sti, sto, self.v[P_MAX]) / (2.0 * PI));
        fsum
    }

    fn ap_pdf(&self, cto: f64, sto: f64) -> [f64; P_MAX + 1] {
        let (t, _) = self.transmittance(sto, cto);
        let a = ap(cto, self.eta, self.h, t);
        let y: Vec<f64> = a.iter().map(|c| (c.x + c.y + c.z) / 3.0).collect();
        let sum: f64 = y.iter().sum::<f64>().max(1e-30);
        [y[0] / sum, y[1] / sum, y[2] / sum, y[3] / sum]
    }

    /// sample wi for wo with four uniforms; returns (wi, f, pdf)
    pub fn sample(&self, wo: V3, u: [f64; 4]) -> (V3, V3, f64) {
        let sto = wo.x;
        let cto = safe_sqrt(1.0 - sq(sto));
        let phio = wo.z.atan2(wo.y);
        let apdf = self.ap_pdf(cto, sto);
        let mut u0 = u[0];
        let mut p = 0;
        while p < P_MAX {
            if u0 < apdf[p] {
                break;
            }
            u0 -= apdf[p];
            p += 1;
        }
        let (s_op, c_op) = self.tilt(p, sto, cto);
        let u1 = u[1].max(1e-5);
        let ct = 1.0 + self.v[p] * (u1 + (1.0 - u1) * (-2.0 / self.v[p]).exp()).ln();
        let st = safe_sqrt(1.0 - sq(ct));
        let cphi = (2.0 * PI * u[2]).cos();
        let sti = -ct * s_op + st * cphi * c_op;
        let cti = safe_sqrt(1.0 - sq(sti));
        let (_, gt) = self.transmittance(sto, cto);
        let dphi = if p < P_MAX {
            phi_p(p, self.gamma_o, gt) + sample_trimmed_logistic(u[3], self.s, -PI, PI)
        } else {
            2.0 * PI * u[3]
        };
        let phii = phio + dphi;
        let wi = v3(sti, cti * phii.cos(), cti * phii.sin());
        let pdf = self.pdf_inner(sto, cto, sti, cti, dphi, gt, &apdf);
        (wi, self.f(wo, wi), pdf)
    }

    fn pdf_inner(&self, sto: f64, cto: f64, sti: f64, cti: f64, dphi: f64, gt: f64, apdf: &[f64; P_MAX + 1]) -> f64 {
        let mut pdf = 0.0;
        for p in 0..P_MAX {
            let (s_op, c_op) = self.tilt(p, sto, cto);
            pdf += mp(cti, c_op, sti, s_op, self.v[p]) * apdf[p] * np(dphi, p, self.s, self.gamma_o, gt);
        }
        pdf + mp(cti, cto, sti, sto, self.v[P_MAX]) * apdf[P_MAX] / (2.0 * PI)
    }

    pub fn pdf(&self, wo: V3, wi: V3) -> f64 {
        let sto = wo.x;
        let cto = safe_sqrt(1.0 - sq(sto));
        let phio = wo.z.atan2(wo.y);
        let sti = wi.x;
        let cti = safe_sqrt(1.0 - sq(sti));
        let phii = wi.z.atan2(wi.y);
        let (_, gt) = self.transmittance(sto, cto);
        let apdf = self.ap_pdf(cto, sto);
        self.pdf_inner(sto, cto, sti, cti, phii - phio, gt, &apdf)
    }
}

/// sigma_a from a target diffuse colour (Chiang et al. 2016, eq. 9), per channel, for beta_n
pub fn sigma_from_colour(c: f64, beta_n: f64) -> f64 {
    let d = 5.969 - 0.215 * beta_n + 2.532 * sq(beta_n) - 10.73 * beta_n.powi(3) + 5.574 * beta_n.powi(4)
        + 0.245 * beta_n.powi(5);
    sq(c.max(1e-6).ln() / d)
}
