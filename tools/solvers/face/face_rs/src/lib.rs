//! The face solve's hot stages in Rust (docs/face/face-solve-speed.md):
//!
//! - [`Spd`]: a sparse symmetric positive definite solve by Cholesky (faer's supernodal LL', fill-reducing ordering).
//!   The pattern is analysed once and each new set of values only refactors, which is what the solves here need: the
//!   lid sheet's contact loop (lid_shell.relax_soft) and face_solve's tie loop change only the diagonal between
//!   factorizations, and SuperLU redid the whole LU each time.
//! - [`rays_parallel`]: every hit of a bundle of parallel rays on a triangle mesh (what trimesh's
//!   `ray.intersects_location` does through an R-tree), by projecting the mesh onto the plane across the rays and
//!   binning the triangles on a grid there. The front-view depth maps (face_flows.heightmap) are this with the rays
//!   along -z.
//!
//! Python keeps the reference path: tools/solvers/face/fast.py uses this module when it is installed and falls back
//! to scipy and trimesh otherwise.
use faer::linalg::solvers::SolveCore;
use faer::sparse::linalg::LltError;
use faer::sparse::linalg::solvers::{Llt, SymbolicLlt};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Side};

pub mod eye;
pub mod solve;
pub mod lining;
#[cfg(feature = "python")]
mod python;
#[cfg(target_arch = "wasm32")]
mod wasm;

/// A symmetric positive definite matrix's Cholesky factor, its pattern analysed once.
pub struct Spd {
    n: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    symbolic: SymbolicLlt<usize>,
    numeric: Option<Llt<usize, f64>>,
}

impl Spd {
    /// The pattern of an n x n matrix in compressed columns (rows sorted within each column). Both triangles may be
    /// given; only the lower one is read.
    pub fn analyse(n: usize, col_ptr: Vec<usize>, row_idx: Vec<usize>) -> Result<Spd, String> {
        let sym = SymbolicSparseColMatRef::new_checked(n, n, &col_ptr, None, &row_idx);
        let symbolic = SymbolicLlt::try_new(sym, Side::Lower).map_err(|e| format!("{e:?}"))?;
        Ok(Spd { n, col_ptr, row_idx, symbolic, numeric: None })
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    /// The values for the analysed pattern (same order as row_idx).
    pub fn factor(&mut self, vals: &[f64]) -> Result<(), String> {
        if vals.len() != self.row_idx.len() {
            return Err(format!("{} values for a pattern of {}", vals.len(), self.row_idx.len()));
        }
        let sym = SymbolicSparseColMatRef::new_checked(self.n, self.n, &self.col_ptr, None, &self.row_idx);
        let a = SparseColMatRef::new(sym, vals);
        match Llt::try_new_with_symbolic(self.symbolic.clone(), a, Side::Lower) {
            Ok(l) => {
                self.numeric = Some(l);
                Ok(())
            }
            Err(LltError::Numeric(e)) => Err(format!("not positive definite: {e:?}")),
            Err(e) => Err(format!("{e:?}")),
        }
    }

    /// Solve in place: `b` holds `k` right-hand sides, column after column (n values each).
    pub fn solve(&self, b: &mut [f64], k: usize) -> Result<(), String> {
        let l = self.numeric.as_ref().ok_or("factor() first")?;
        if b.len() != self.n * k {
            return Err("right-hand side of the wrong size".into());
        }
        let m = MatMut::from_column_major_slice_mut(b, self.n, k);
        l.solve_in_place_with_conj(Conj::No, m);
        Ok(())
    }
}

/// A triangle mesh binned for rays along one direction: the mesh projected onto the plane across the rays, its
/// triangles listed per cell of a grid there (about one triangle per cell). Built once, cast many times.
pub struct RayGrid {
    v: Vec<[f64; 3]>,
    f: Vec<[usize; 3]>,
    d: [f64; 3],
    u: [f64; 3],
    w: [f64; 3],
    pu: Vec<f64>,
    pw: Vec<f64>,
    lo: [f64; 2],
    hi: [f64; 2],
    cell: f64,
    nu: usize,
    nw: usize,
    start: Vec<usize>,
    bins: Vec<usize>,
}

fn dot(p: &[f64; 3], q: &[f64; 3]) -> f64 {
    p[0] * q[0] + p[1] * q[1] + p[2] * q[2]
}

impl RayGrid {
    pub fn new(v: Vec<[f64; 3]>, f: Vec<[usize; 3]>, d: [f64; 3]) -> RayGrid {
        let dl = dot(&d, &d).sqrt();
        let d = [d[0] / dl, d[1] / dl, d[2] / dl];
        let a = if d[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let ad = dot(&a, &d);
        let mut u = [a[0] - ad * d[0], a[1] - ad * d[1], a[2] - ad * d[2]];
        let ul = dot(&u, &u).sqrt();
        u = [u[0] / ul, u[1] / ul, u[2] / ul];
        let w = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]];
        let pu: Vec<f64> = v.iter().map(|p| dot(p, &u)).collect();
        let pw: Vec<f64> = v.iter().map(|p| dot(p, &w)).collect();
        let bb = |t: &[usize; 3]| {
            let (mut a0, mut a1, mut b0, mut b1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for &i in t { a0 = a0.min(pu[i]); a1 = a1.max(pu[i]); b0 = b0.min(pw[i]); b1 = b1.max(pw[i]); }
            (a0, a1, b0, b1)
        };
        let (mut u0, mut u1, mut w0, mut w1, mut ext) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, 0.0);
        for t in &f {
            let (a0, a1, b0, b1) = bb(t);
            u0 = u0.min(a0); u1 = u1.max(a1); w0 = w0.min(b0); w1 = w1.max(b1); ext += (a1 - a0).max(b1 - b0);
        }
        let mut g = RayGrid { v: vec![], f: vec![], d, u, w, pu: vec![], pw: vec![], lo: [u0, w0], hi: [u1, w1], cell: 1.0, nu: 1, nw: 1, start: vec![0, 0], bins: vec![] };
        if f.is_empty() || !u0.is_finite() {
            g.lo = [1.0, 1.0]; g.hi = [0.0, 0.0];
            return g;
        }
        let cell = (2.0 * ext / f.len() as f64).max(((u1 - u0) * (w1 - w0) / (4.0 * f.len() as f64)).sqrt()).max(1e-12);
        let nu = (((u1 - u0) / cell).floor() as usize + 1).min(1 << 14);
        let nw = (((w1 - w0) / cell).floor() as usize + 1).min(1 << 14);
        let cu = |x: f64| (((x - u0) / cell).floor().max(0.0) as usize).min(nu - 1);
        let cw = |x: f64| (((x - w0) / cell).floor().max(0.0) as usize).min(nw - 1);
        let mut start = vec![0usize; nu * nw + 1];
        for t in &f {
            let (a0, a1, b0, b1) = bb(t);
            for j in cw(b0)..=cw(b1) { for i in cu(a0)..=cu(a1) { start[j * nu + i + 1] += 1; } }
        }
        for k in 0..nu * nw { start[k + 1] += start[k]; }
        let mut fill = start.clone();
        let mut bins = vec![0usize; start[nu * nw]];
        for (ti, t) in f.iter().enumerate() {
            let (a0, a1, b0, b1) = bb(t);
            for j in cw(b0)..=cw(b1) { for i in cu(a0)..=cu(a1) { bins[fill[j * nu + i]] = ti; fill[j * nu + i] += 1; } }
        }
        g.cell = cell; g.nu = nu; g.nw = nw; g.start = start; g.bins = bins; g.pu = pu; g.pw = pw; g.v = v; g.f = f;
        g
    }

    /// Every hit of the rays from `o` (along the grid's direction) in front of their origins: (ray, triangle,
    /// location), ordered by ray and then by distance; with `first` only each ray's nearest. A ray through an edge or
    /// corner shared by several triangles is one hit there (the lowest triangle index), as trimesh reports it.
    pub fn cast(&self, o: &[[f64; 3]], first: bool) -> Vec<(usize, usize, [f64; 3])> {
        let (u0, w0, cell, nu, nw) = (self.lo[0], self.lo[1], self.cell, self.nu, self.nw);
        let cu = |x: f64| (((x - u0) / cell).floor().max(0.0) as usize).min(nu - 1);
        let cw = |x: f64| (((x - w0) / cell).floor().max(0.0) as usize).min(nw - 1);
        let (pu, pw, d) = (&self.pu, &self.pw, self.d);
        let one = |r: usize| -> Vec<(usize, usize, [f64; 3])> {
            let p = &o[r];
            let (qu, qw) = (dot(p, &self.u), dot(p, &self.w));
            if qu < self.lo[0] || qu > self.hi[0] || qw < self.lo[1] || qw > self.hi[1] {
                return vec![];
            }
            let mut out: Vec<(usize, usize, [f64; 3], f64)> = vec![];
            let c = cw(qw) * nu + cu(qu);
            for &ti in &self.bins[self.start[c]..self.start[c + 1]] {
                let t = &self.f[ti];
                let (au, aw, bu, bw, cu_, cw_) = (pu[t[0]], pw[t[0]], pu[t[1]], pw[t[1]], pu[t[2]], pw[t[2]]);
                let area = (bu - au) * (cw_ - aw) - (bw - aw) * (cu_ - au);
                if area.abs() < 1e-300 {
                    continue;
                }
                // barycentric weights of the ray's foot; inside (edges included, to a relative tolerance) if all >= 0
                let l0 = ((bu - qu) * (cw_ - qw) - (bw - qw) * (cu_ - qu)) / area;
                let l1 = ((cu_ - qu) * (aw - qw) - (cw_ - qw) * (au - qu)) / area;
                let l2 = 1.0 - l0 - l1;
                let tol = -1e-9;
                if l0 < tol || l1 < tol || l2 < tol {
                    continue;
                }
                let (a3, b3, c3) = (&self.v[t[0]], &self.v[t[1]], &self.v[t[2]]);
                let x = [l0 * a3[0] + l1 * b3[0] + l2 * c3[0], l0 * a3[1] + l1 * b3[1] + l2 * c3[1], l0 * a3[2] + l1 * b3[2] + l2 * c3[2]];
                let s = (x[0] - p[0]) * d[0] + (x[1] - p[1]) * d[1] + (x[2] - p[2]) * d[2];
                if s < 0.0 {
                    continue;
                }
                // the hit on the ray itself (its foot plus s along it), as trimesh reports it
                out.push((r, ti, [p[0] + s * d[0], p[1] + s * d[1], p[2] + s * d[2]], s));
            }
            out.sort_by(|a, b| a.3.partial_cmp(&b.3).unwrap().then(a.1.cmp(&b.1)));
            // a ray through an edge or corner meets each triangle there at the same point: reported once (the lowest
            // triangle index), as trimesh does
            out.dedup_by(|b, a| (b.3 - a.3).abs() <= 1e-9 * (1.0 + a.3.abs()));
            if first {
                out.truncate(1);
            }
            out.into_iter().map(|(r, t, x, _)| (r, t, x)).collect()
        };
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            (0..o.len()).into_par_iter().map(one).collect::<Vec<_>>().into_iter().flatten().collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..o.len()).flat_map(one).collect()
        }
    }
}

/// Every hit of parallel rays (origins `o`, shared direction `d`) on the triangles `f` of points `v`: RayGrid built
/// and cast once.
pub fn rays_parallel(v: &[[f64; 3]], f: &[[usize; 3]], o: &[[f64; 3]], d: [f64; 3], first: bool) -> Vec<(usize, usize, [f64; 3])> {
    RayGrid::new(v.to_vec(), f.to_vec(), d).cast(o, first)
}

/// face_planes.form's fit at each moving point: the least-squares quadratic h = c0 + c1 u + c2 v + c3 u^2 + c4 uv +
/// c5 v^2 over the point's own tangent plane (u along n x Y, v along n x u, h along n), through the source points in
/// its neighbour list, weighted by a Gaussian of distance (sigma `reach`) times how far each faces the same way
/// (clip((n_j . n - facing) / (1 - facing), 0, 1)); neighbours under 1e-4 weight left out, and points with fewer than
/// 12 left get 0. Returns c0 per point (the move along the normal). The solve is Householder QR on the weighted
/// rows, as numpy's lstsq (SVD) gives for a full-rank fit; a rank-deficient fit (R's diagonal under 1e-12 of its
/// largest) returns NaN so the caller can fall back. nb is CSR: the neighbours of point k are idx[ptr[k]..ptr[k+1]].
pub fn mls_quadric(v: &[[f64; 3]], n: &[[f64; 3]], pts: &[usize], ptr: &[usize], idx: &[usize], reach: f64, facing: f64) -> Vec<f64> {
    let one = |k: usize| -> f64 {
        let i = pts[k];
        let (p, nn) = (v[i], n[i]);
        let mut a = [nn[1] * 0.0 - nn[2] * 1.0, nn[2] * 0.0 - nn[0] * 0.0, nn[0] * 1.0 - nn[1] * 0.0];      // n x (0, 1, 0)
        let al = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() + 1e-12;
        a = [a[0] / al, a[1] / al, a[2] / al];
        let b = [nn[1] * a[2] - nn[2] * a[1], nn[2] * a[0] - nn[0] * a[2], nn[0] * a[1] - nn[1] * a[0]];
        let mut rows: Vec<[f64; 7]> = Vec::new();
        for &j in &idx[ptr[k]..ptr[k + 1]] {
            let q = v[j];
            let dd = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
            let dist = (dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2]).sqrt();
            let fac = ((n[j][0] * nn[0] + n[j][1] * nn[1] + n[j][2] * nn[2] - facing) / (1.0 - facing)).clamp(0.0, 1.0);
            let w = (-0.5 * (dist / reach) * (dist / reach)).exp() * fac;
            if w <= 1e-4 {
                continue;
            }
            let (u, vv, h) = (dd[0] * a[0] + dd[1] * a[1] + dd[2] * a[2], dd[0] * b[0] + dd[1] * b[1] + dd[2] * b[2], dd[0] * nn[0] + dd[1] * nn[1] + dd[2] * nn[2]);
            let s = w.sqrt();
            rows.push([s, s * u, s * vv, s * u * u, s * u * vv, s * vv * vv, s * h]);
        }
        if rows.len() < 12 {
            return 0.0;
        }
        // Householder QR of the m x 6 block, applied to the right-hand side (column 6)
        let m = rows.len();
        let mut rmax: f64 = 0.0;
        for c in 0..6 {
            let mut nrm = 0.0;
            for r in c..m { nrm += rows[r][c] * rows[r][c]; }
            let nrm = nrm.sqrt();
            if nrm == 0.0 { return f64::NAN; }
            let alpha = if rows[c][c] > 0.0 { -nrm } else { nrm };
            let v0 = rows[c][c] - alpha;
            let mut vn = v0 * v0;
            for r in c + 1..m { vn += rows[r][c] * rows[r][c]; }
            if vn > 0.0 {
                for cc in c + 1..7 {
                    let mut s = v0 * rows[c][cc];
                    for r in c + 1..m { s += rows[r][c] * rows[r][cc]; }
                    let f = 2.0 * s / vn;
                    rows[c][cc] -= f * v0;
                    for r in c + 1..m { let t = rows[r][c]; rows[r][cc] -= f * t; }
                }
            }
            rows[c][c] = alpha;
            rmax = rmax.max(alpha.abs());
        }
        for c in 0..6 {
            if rows[c][c].abs() < 1e-12 * rmax { return f64::NAN; }
        }
        let mut x = [0.0; 6];
        for c in (0..6).rev() {
            let mut s = rows[c][6];
            for cc in c + 1..6 { s -= rows[c][cc] * x[cc]; }
            x[c] = s / rows[c][c];
        }
        x[0]
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (0..pts.len()).into_par_iter().map(one).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..pts.len()).map(one).collect()
    }
}

/// face_planes.ride's spread: per point, the Gaussian-weighted mean (sigma `reach`) of `val` over its neighbours
/// (CSR as in mls_quadric); NaN where a point has no neighbours.
pub fn gauss_mean(v: &[[f64; 3]], val: &[f64], pts: &[usize], ptr: &[usize], idx: &[usize], reach: f64) -> Vec<f64> {
    let one = |k: usize| -> f64 {
        let p = v[pts[k]];
        let (mut sw, mut s) = (0.0, 0.0);
        for &j in &idx[ptr[k]..ptr[k + 1]] {
            let q = v[j];
            let d2 = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2);
            let w = (-0.5 * d2.sqrt().powi(2) / (reach * reach)).exp();
            sw += w;
            s += w * val[j];
        }
        if ptr[k + 1] == ptr[k] { f64::NAN } else { s / sw }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (0..pts.len()).into_par_iter().map(one).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..pts.len()).map(one).collect()
    }
}
