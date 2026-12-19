//! The local fabric solver's woven model, compiled (tools/solvers/cloth/woven.py drives it; woven_ref.py is the
//! numpy reference it is checked against step for step).
//!
//! XPBD (Macklin, Mueller and Chentanez 2016) in small steps (Macklin et al. 2019), as blender/shared/fabric.py, with
//! these constraint kinds:
//!
//! - `Tri`: a woven triangle in its grain frame (Mueller et al. 2014, "Strain Based Dynamics"): F = [x1-x0, x2-x0] Dinv,
//!   the warp stretch |f1| - 1, the weft stretch |f2| - 1 and the normalised shear f1.f2 / |f1||f2| (sin of the shear
//!   angle), each with its own compliance; past the shear lock a one-sided lock constraint |sin shear| - sin lock >= 0
//!   adds its own stiff compliance
//!   (the jammed weave: the shear stiffness rises sharply past the locking angle, Allaoui et al. 2011).
//! - `Hinge`: the signed dihedral angle across an inner edge (Bridson, Marino and Fedkiw 2003), held at its signed rest
//!   angle. A roll line carries its side in the sign (the stored curl of the blink thread).
//! - `Tie`: a distance (kind 0: equal, 1: no longer than rest, 2: no shorter than rest).
//! - `Sew`: a point held to a point on the other edge of its seam, at the same share of each edge's length (so the
//!   longer edge's surplus is eased evenly along the whole seam), compliance ramped from loose to firm.
//! - `Floor`: a point of an outer layer kept at least `gap` outside its point on the layer beneath, along that
//!   layer's normal (one-sided; the layers slide freely along each other).
//! - the body: a surface's samples and outward normals; a point nearer than gap is pushed out along the nearest
//!   sample's normal, its slide reduced by Coulomb friction (as fabric.py).
//! - mirror points: x held at 0 (the body's mirror plane, centre front and back).

pub mod body;
#[cfg(feature = "python")]
mod python;

pub use body::Body;

pub type V3 = [f64; 3];

#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

#[derive(Clone)]
pub struct Tri {
    pub v: [usize; 3],
    pub dinv: [f64; 4], // row-major 2x2: [d00, d01, d10, d11]
    pub alpha: [f64; 4], // compliance: warp, weft, shear, lock
    pub lock: f64,       // shear lock (rad)
}

#[derive(Clone)]
pub struct Hinge {
    pub v: [usize; 4], // edge a, b; wings c (triangle a b c), d (triangle b a d)
    pub rest: f64,
    pub alpha: f64,
}

#[derive(Clone)]
pub struct Tie {
    pub i: usize,
    pub j: usize,
    pub rest: f64,
    pub alpha: f64,
    pub kind: u8,
}

#[derive(Clone)]
pub struct Sew {
    pub a: usize,
    pub b0: usize,
    pub b1: usize,
    pub t: f64,
}

#[derive(Clone)]
pub struct Floor {
    pub i: usize,
    pub j: usize,
    pub gap: f64,
}

pub struct Settings {
    pub gravity: V3,
    pub damping: f64,   // share of speed lost per 1/60 s
    pub iterations: usize,
    pub sew_lo: f64,
    pub sew_hi: f64,
    pub sew_secs: f64,
    pub floor_alpha: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { gravity: [0.0, 0.0, -9.81], damping: 0.02, iterations: 4, sew_lo: 1e-3, sew_hi: 0.0, sew_secs: 0.3,
                   floor_alpha: 0.0 }
    }
}

pub struct Sheet {
    pub x: Vec<V3>,
    pub p: Vec<V3>,
    pub w: Vec<f64>,
    pub tris: Vec<Tri>,
    pub hinges: Vec<Hinge>,
    pub ties: Vec<Tie>,
    pub sews: Vec<Sew>,
    pub floors: Vec<Floor>,
    pub floor_tris: Vec<[usize; 3]>,
    pub mirror: Vec<usize>,
    pub body: Option<Body>,
    pub s: Settings,
    pub t: f64,
    lam: Vec<f64>,
    normals: Vec<V3>,
}

impl Sheet {
    pub fn new(x: Vec<V3>, w: Vec<f64>) -> Self {
        let p = x.clone();
        Sheet { x, p, w, tris: vec![], hinges: vec![], ties: vec![], sews: vec![], floors: vec![], floor_tris: vec![],
                mirror: vec![], body: None, s: Settings::default(), t: 0.0, lam: vec![], normals: vec![] }
    }

    /// Move a point by `-w * dl * grad` for each of its stencil's points (the XPBD update).
    #[inline]
    fn apply(&mut self, idx: &[usize], grads: &[V3], c: f64, alpha_t: f64, lam: &mut f64) -> f64 {
        let mut den = alpha_t;
        for (k, &i) in idx.iter().enumerate() {
            den += self.w[i] * dot(grads[k], grads[k]);
        }
        if den < 1e-30 {
            return 0.0;
        }
        let dl = (-c - alpha_t * *lam) / den;
        *lam += dl;
        for (k, &i) in idx.iter().enumerate() {
            let wi = self.w[i];
            if wi > 0.0 {
                self.x[i] = add(self.x[i], scale(grads[k], wi * dl));
            }
        }
        dl
    }

    /// The triangle's two thread vectors f1, f2 (F's columns) and the gradient coefficients.
    #[inline]
    pub fn tri_f(&self, t: &Tri) -> (V3, V3) {
        let e1 = sub(self.x[t.v[1]], self.x[t.v[0]]);
        let e2 = sub(self.x[t.v[2]], self.x[t.v[0]]);
        let d = t.dinv;
        (add(scale(e1, d[0]), scale(e2, d[2])), add(scale(e1, d[1]), scale(e2, d[3])))
    }

    fn solve_tri(&mut self, k: usize, h2: f64) {
        let t = self.tris[k].clone();
        let d = t.dinv;
        let base = 4 * k;
        // grad of a function of f_col with respect to x1, x2: dF/dx1 = Dinv row 0, dF/dx2 = Dinv row 1
        let (c1, c2) = ([d[0], d[2]], [d[1], d[3]]); // column 0 of Dinv (warp), column 1 (weft)
        // warp and weft stretch
        for (m, col) in [(0usize, c1), (1usize, c2)] {
            let (f1, f2) = self.tri_f(&t);
            let f = if m == 0 { f1 } else { f2 };
            let l = norm(f);
            if l < 1e-12 {
                continue;
            }
            let u = scale(f, 1.0 / l);
            let g1 = scale(u, col[0]);
            let g2 = scale(u, col[1]);
            let g0 = scale(add(g1, g2), -1.0);
            let mut lam = self.lam[base + m];
            self.apply(&t.v, &[g0, g1, g2], l - 1.0, t.alpha[m] / h2, &mut lam);
            self.lam[base + m] = lam;
        }
        // normalised shear, and its lock
        for m in [2usize, 3usize] {
            let (f1, f2) = self.tri_f(&t);
            let (l1, l2) = (norm(f1), norm(f2));
            if l1 < 1e-12 || l2 < 1e-12 {
                continue;
            }
            let (u1, u2) = (scale(f1, 1.0 / l1), scale(f2, 1.0 / l2));
            // the shear as c = sin(gamma) = u1 . u2 (bounded gradient; asin's 1 / cos(gamma) threw sliver triangles near
            // 90 degrees; equal to gamma to 1 % below 14 degrees)
            let c = dot(u1, u2).clamp(-1.0, 1.0);
            let (cval, sgn) = if m == 2 {
                (c, 1.0)
            } else {
                let over = c.abs() - t.lock.sin();
                if over <= 0.0 {
                    self.lam[base + 3] = 0.0;
                    continue;
                }
                (over, c.signum())
            };
            let k = sgn;
            // d c / d f1 = (u2 - c u1) / l1, d c / d f2 = (u1 - c u2) / l2
            let df1 = scale(sub(u2, scale(u1, c)), k / l1);
            let df2 = scale(sub(u1, scale(u2, c)), k / l2);
            let g1 = add(scale(df1, c1[0]), scale(df2, c2[0]));
            let g2 = add(scale(df1, c1[1]), scale(df2, c2[1]));
            let g0 = scale(add(g1, g2), -1.0);
            let mut lam = self.lam[base + m];
            self.apply(&t.v, &[g0, g1, g2], cval, t.alpha[m] / h2, &mut lam);
            self.lam[base + m] = lam;
        }
    }

    /// The signed dihedral angle of a hinge and its gradient (Bridson, Marino and Fedkiw 2003): with the edge e from
    /// a to b and the wings c, d, theta = atan2((n1 x n2) . e^, n1 . n2); 0 is flat.
    pub fn hinge_angle(&self, v: [usize; 4]) -> Option<(f64, [V3; 4])> {
        let (x3, x4, x1, x2) = (self.x[v[0]], self.x[v[1]], self.x[v[2]], self.x[v[3]]);
        let e = sub(x4, x3);
        let el = norm(e);
        if el < 1e-12 {
            return None;
        }
        let n1 = cross(sub(x1, x3), sub(x1, x4));
        let n2 = cross(sub(x2, x4), sub(x2, x3));
        let (a1, a2) = (dot(n1, n1), dot(n2, n2));
        if a1 < 1e-24 || a2 < 1e-24 {
            return None;
        }
        let (m1, m2) = (scale(n1, 1.0 / a1.sqrt()), scale(n2, 1.0 / a2.sqrt()));
        let eh = scale(e, 1.0 / el);
        let th = dot(cross(m1, m2), eh).atan2(dot(m1, m2));
        let u1 = scale(n1, el / a1);
        let u2 = scale(n2, el / a2);
        let u3 = add(scale(n1, dot(sub(x1, x4), e) / el / a1), scale(n2, dot(sub(x2, x4), e) / el / a2));
        let u4 = scale(add(scale(n1, dot(sub(x1, x3), e) / el / a1), scale(n2, dot(sub(x2, x3), e) / el / a2)), -1.0);
        // order: a (x3), b (x4), c (x1), d (x2); the sign is fixed so the gradient is d theta / d x (checked against
        // finite differences in woven_ref.py)
        Some((th, [scale(u3, -1.0), scale(u4, -1.0), scale(u1, -1.0), scale(u2, -1.0)]))
    }

    fn solve_hinge(&mut self, k: usize, h2: f64, base: usize) {
        let hg = self.hinges[k].clone();
        if let Some((th, g)) = self.hinge_angle(hg.v) {
            let mut c = th - hg.rest;
            // the angle wraps at +-pi: take the short way round
            if c > std::f64::consts::PI {
                c -= 2.0 * std::f64::consts::PI;
            } else if c < -std::f64::consts::PI {
                c += 2.0 * std::f64::consts::PI;
            }
            let mut lam = self.lam[base + k];
            self.apply(&hg.v, &g, c, hg.alpha / h2, &mut lam);
            self.lam[base + k] = lam;
        }
    }

    fn solve_tie(&mut self, k: usize, h2: f64, base: usize) {
        let t = self.ties[k].clone();
        let d = sub(self.x[t.j], self.x[t.i]);
        let l = norm(d);
        if l < 1e-12 {
            return;
        }
        let c = l - t.rest;
        if (t.kind == 1 && c < 0.0) || (t.kind == 2 && c > 0.0) {
            self.lam[base + k] = 0.0;
            return;
        }
        let u = scale(d, 1.0 / l);
        let mut lam = self.lam[base + k];
        self.apply(&[t.i, t.j], &[scale(u, -1.0), u], c, t.alpha / h2, &mut lam);
        self.lam[base + k] = lam;
    }

    fn solve_sew(&mut self, k: usize, alpha_t: f64, base: usize) {
        let s = self.sews[k].clone();
        let q = add(scale(self.x[s.b0], 1.0 - s.t), scale(self.x[s.b1], s.t));
        let d = sub(self.x[s.a], q);
        let l = norm(d);
        if l < 1e-12 {
            return;
        }
        let u = scale(d, 1.0 / l);
        let mut lam = self.lam[base + k];
        if s.b0 == s.b1 {
            self.apply(&[s.a, s.b0], &[u, scale(u, -1.0)], l, alpha_t, &mut lam);
        } else {
            self.apply(&[s.a, s.b0, s.b1], &[u, scale(u, -(1.0 - s.t)), scale(u, -s.t)], l, alpha_t, &mut lam);
        }
        self.lam[base + k] = lam;
    }

    fn update_normals(&mut self) {
        if self.floors.is_empty() {
            return;
        }
        let n = self.x.len();
        if self.normals.len() != n {
            self.normals = vec![[0.0; 3]; n];
        }
        for v in self.normals.iter_mut() {
            *v = [0.0; 3];
        }
        for f in &self.floor_tris {
            let nr = cross(sub(self.x[f[1]], self.x[f[0]]), sub(self.x[f[2]], self.x[f[0]]));
            for &i in f {
                self.normals[i] = add(self.normals[i], nr);
            }
        }
        for v in self.normals.iter_mut() {
            let l = norm(*v);
            if l > 1e-20 {
                *v = scale(*v, 1.0 / l);
            }
        }
    }

    fn solve_floor(&mut self, k: usize, h2: f64, base: usize) {
        let f = self.floors[k].clone();
        let nrm = self.normals[f.j];
        let c = dot(sub(self.x[f.i], self.x[f.j]), nrm) - f.gap;
        if c >= 0.0 {
            self.lam[base + k] = 0.0;
            return;
        }
        let mut lam = self.lam[base + k];
        self.apply(&[f.i, f.j], &[nrm, scale(nrm, -1.0)], c, self.s.floor_alpha / h2, &mut lam);
        self.lam[base + k] = lam;
    }

    /// One step of h seconds. Returns the largest move of a point in it.
    pub fn step(&mut self, h: f64, neutral: bool) -> f64 {
        let n = self.x.len();
        let keep = (1.0 - self.s.damping).powf(h * 60.0);
        let g = self.s.gravity;
        for i in 0..n {
            if self.w[i] == 0.0 {
                continue;
            }
            let v = scale(sub(self.x[i], self.p[i]), keep);
            self.p[i] = self.x[i];
            self.x[i] = add(add(self.x[i], v), scale(g, h * h));
        }
        let (nt, nh, nti, ns, nf) = (self.tris.len(), self.hinges.len(), self.ties.len(), self.sews.len(),
                                     self.floors.len());
        let total = 4 * nt + nh + nti + ns + nf;
        self.lam.clear();
        self.lam.resize(total, 0.0);
        let h2 = h * h;
        let fr = (self.t / self.s.sew_secs.max(1e-9)).min(1.0);
        let sew_alpha = (self.s.sew_lo + (self.s.sew_hi - self.s.sew_lo) * fr) / h2;
        let (bh, bt, bs, bf) = (4 * nt, 4 * nt + nh, 4 * nt + nh + nti, 4 * nt + nh + nti + ns);
        for it in 0..self.s.iterations {
            self.update_normals();
            let fwd = it % 2 == 0;
            for kk in 0..nt {
                let k = if fwd { kk } else { nt - 1 - kk };
                self.solve_tri(k, h2);
            }
            for k in 0..nh {
                self.solve_hinge(k, h2, bh);
            }
            for k in 0..nti {
                self.solve_tie(k, h2, bt);
            }
            for k in 0..ns {
                self.solve_sew(k, sew_alpha, bs);
            }
            for k in 0..nf {
                self.solve_floor(k, h2, bf);
            }
            for &i in &self.mirror {
                self.x[i][0] = 0.0;
            }
        }
        if let Some(b) = self.body.as_ref() {
            b.collide(&mut self.x, &mut self.p, &self.w, neutral);
        }
        for &i in &self.mirror {
            self.x[i][0] = 0.0;
            self.p[i][0] = 0.0;
        }
        self.t += h;
        let mut far: f64 = 0.0;
        for i in 0..n {
            far = far.max(norm(sub(self.x[i], self.p[i])));
        }
        far
    }

    /// Run up to `most` steps, stopping once the fastest point moves less than tol in a step (checked every 10).
    /// damping overrides the settings' while it runs (settle: damped hard, the body's pushes not kept as speed).
    pub fn settle(&mut self, h: f64, most: usize, tol: f64, damping: Option<f64>) -> (usize, Vec<f64>) {
        let was = self.s.damping;
        if let Some(d) = damping {
            self.s.damping = d;
        }
        let mut hist = vec![];
        let mut k = 0;
        while k < most {
            let far = self.step(h, true);
            k += 1;
            if k % 10 == 0 {
                hist.push(far);
                if far < tol {
                    break;
                }
            }
        }
        self.s.damping = was;
        self.p = self.x.clone();
        (k, hist)
    }
}
