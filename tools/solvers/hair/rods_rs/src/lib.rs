//! Clamped hair rods in Rust: `tools/solvers/hair/clamped_rods.py`'s solve, pass for pass.
//!
//! The Python solver is the reference. This crate runs the same damped relaxation (gravity, the hair's fill of space,
//! an implicit fourth-order bending step, the tension solve, body contact with friction) with the same arithmetic
//! wherever numpy's result depends on it:
//!   - the body field and its gradient are float32 grids sampled trilinearly (scipy `map_coordinates`, order 1,
//!     mode `nearest`: the coordinate clamped to the grid), the sample rounded to float32 as scipy returns it for a
//!     float32 grid; the contact push, its normal and the penetration are float32 as numpy computes them;
//!   - the fill grid is summed node by node in numpy's order (`np.add.at` over `X[live]`), blurred by scipy's
//!     `gaussian_filter` (sigma 1, truncate 4, mode reflect, the symmetric kernel's pair sums), and its gradient is
//!     numpy's `np.gradient` (central inside, one-sided at the edges);
//!   - the tension solve is `hang_rods._lengths` (Thomas' algorithm on the segments' linearised length constraints,
//!     every node of the row including the dead ones past a strand's length, as numpy does);
//!   - the bending step solves (I + kappa K) X' = X (+ kappa K R) with the clamp's two rows held. Python multiplies by a
//!     dense inverse; here the same system is solved by a banded Cholesky factor of its free block. The two agree to
//!     rounding (K is pentadiagonal; condition about 16 kappa).
//!
//! Strands are independent within a pass except through the fill grid, so with the `parallel` feature each strand's
//! steps run on their own core and the result does not depend on the thread count.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub const HAIR_AREA_MM2: f64 = std::f64::consts::PI * 0.035 * 0.035;

/// A scalar grid in C order with its three gradient grids.
pub struct Field32 {
    pub d: Vec<f32>,
    pub g: [Vec<f32>; 3],
    pub shape: [usize; 3],
    pub lo: [f64; 3],
    pub voxel: f64,
}

#[inline]
fn idx(shape: &[usize; 3], i: usize, j: usize, k: usize) -> usize {
    (i * shape[1] + j) * shape[2] + k
}

/// numpy's `np.gradient` along one axis (unit spacing, edge_order 1), in float32 as numpy computes it for float32.
fn gradient_f32(d: &[f32], shape: &[usize; 3], axis: usize) -> Vec<f32> {
    let mut out = vec![0f32; d.len()];
    let n = shape[axis];
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                let c = [i, j, k];
                let at = |t: usize| {
                    let mut q = c;
                    q[axis] = t;
                    d[idx(shape, q[0], q[1], q[2])]
                };
                let p = c[axis];
                let v = if n < 2 {
                    0.0
                } else if p == 0 {
                    at(1) - at(0)
                } else if p == n - 1 {
                    at(n - 1) - at(n - 2)
                } else {
                    (at(p + 1) - at(p - 1)) / 2.0f32
                };
                out[idx(shape, i, j, k)] = v;
            }
        }
    }
    out
}

/// Calls f(flat index) for every cell of a box, row by row.
fn for_box<F: FnMut(usize)>(shape: &[usize; 3], b: [(usize, usize); 3], mut f: F) {
    for i in b[0].0..b[0].1 {
        for j in b[1].0..b[1].1 {
            let o = (i * shape[1] + j) * shape[2];
            for k in b[2].0..b[2].1 {
                f(o + k);
            }
        }
    }
}

fn zero_box(a: &mut [f64], shape: &[usize; 3], b: [(usize, usize); 3]) {
    for_box(shape, b, |o| a[o] = 0.0);
}

fn grow(b: [(usize, usize); 3], r: usize, shape: &[usize; 3]) -> [(usize, usize); 3] {
    let mut o = b;
    for c in 0..3 {
        o[c] = if b[c].0 >= b[c].1 { (0, 0) } else { (b[c].0.saturating_sub(r), (b[c].1 + r).min(shape[c])) };
    }
    o
}

/// numpy's `np.gradient` (float64, unit spacing, edge_order 1) inside a box only, plane by plane.
fn gradient_box(d: &[f64], shape: &[usize; 3], axis: usize, out: &mut [f64], b: [(usize, usize); 3]) {
    let n = shape[axis];
    let st = [shape[1] * shape[2], shape[2], 1][axis];
    let pl = shape[1] * shape[2];
    let f = |i: usize, op: &mut [f64]| {
        if i < b[0].0 || i >= b[0].1 {
            return;
        }
        for j in b[1].0..b[1].1 {
            let o = (i * shape[1] + j) * shape[2];
            for k in b[2].0..b[2].1 {
                let e = o + k;
                let p = [i, j, k][axis];
                op[j * shape[2] + k] = if n < 2 {
                    0.0
                } else if p == 0 {
                    d[e + st] - d[e]
                } else if p == n - 1 {
                    d[e] - d[e - st]
                } else {
                    (d[e + st] - d[e - st]) / 2.0
                };
            }
        }
    };
    #[cfg(feature = "parallel")]
    out.par_chunks_mut(pl).enumerate().for_each(|(i, o)| f(i, o));
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(pl).enumerate().for_each(|(i, o)| f(i, o));
}

/// The same in float64, over contiguous runs (numpy's own expressions per element).
pub fn gradient_f64(d: &[f64], shape: &[usize; 3], axis: usize, out: &mut [f64]) {
    let (n0, n1, n2) = (shape[0], shape[1], shape[2]);
    let n = shape[axis];
    let st = [n1 * n2, n2, 1][axis];
    let len = d.len();
    if n < 2 {
        out.iter_mut().for_each(|v| *v = 0.0);
        return;
    }
    let f = |o: usize, chunk: &mut [f64]| {
        for (q, x) in chunk.iter_mut().enumerate() {
            let e = o + q;
            let p = match axis {
                0 => e / (n1 * n2),
                1 => (e / n2) % n1,
                _ => e % n2,
            };
            *x = if p == 0 {
                d[e + st] - d[e]
            } else if p == n - 1 {
                d[e] - d[e - st]
            } else {
                (d[e + st] - d[e - st]) / 2.0
            };
        }
    };
    let _ = (n0, len);
    #[cfg(feature = "parallel")]
    out.par_chunks_mut(n2 * 8).enumerate().for_each(|(i, c)| f(i * n2 * 8, c));
    #[cfg(not(feature = "parallel"))]
    f(0, out);
}

impl Field32 {
    pub fn new(d: Vec<f32>, shape: [usize; 3], lo: [f64; 3], voxel: f64) -> Self {
        let g = [gradient_f32(&d, &shape, 0), gradient_f32(&d, &shape, 1), gradient_f32(&d, &shape, 2)];
        Field32 { d, g, shape, lo, voxel }
    }
}

/// scipy `map_coordinates(order=1, mode='nearest')` weights: the coordinate clamped to [0, n-1], its floor and the
/// fraction, the upper index clamped too.
#[inline]
fn lin(c: f64, n: usize) -> (usize, usize, f64) {
    let hi = (n - 1) as f64;
    let c = if c < 0.0 { 0.0 } else if c > hi { hi } else { c };
    let s = c.floor();
    let t = c - s;
    let s = s as usize;
    (s, (s + 1).min(n - 1), t)
}

#[inline]
fn tri<T: Copy + Into<f64>>(g: &[T], shape: &[usize; 3], w: &[(usize, usize, f64); 3]) -> f64 {
    let (i0, i1, ti) = w[0];
    let (j0, j1, tj) = w[1];
    let (k0, k1, tk) = w[2];
    let wi = [1.0 - ti, ti];
    let wj = [1.0 - tj, tj];
    let wk = [1.0 - tk, tk];
    let ii = [i0, i1];
    let jj = [j0, j1];
    let kk = [k0, k1];
    let mut t = 0.0f64;
    for a in 0..2 {
        for b in 0..2 {
            for c in 0..2 {
                let v: f64 = g[idx(shape, ii[a], jj[b], kk[c])].into();
                t += v * wi[a] * wj[b] * wk[c];
            }
        }
    }
    t
}

#[inline]
fn weights(p: &[f64], lo: &[f64; 3], vox: f64, shape: &[usize; 3]) -> [(usize, usize, f64); 3] {
    [
        lin((p[0] - lo[0]) / vox, shape[0]),
        lin((p[1] - lo[1]) / vox, shape[1]),
        lin((p[2] - lo[2]) / vox, shape[2]),
    ]
}

/// The body field's value and gradient at a point, float32 (map_coordinates on a float32 grid).
pub fn sample32(f: &Field32, q: &[f64]) -> (f32, [f32; 3]) {
    let w = weights(q, &f.lo, f.voxel, &f.shape);
    (
        tri(&f.d, &f.shape, &w) as f32,
        [tri(&f.g[0], &f.shape, &w) as f32, tri(&f.g[1], &f.shape, &w) as f32, tri(&f.g[2], &f.shape, &w) as f32],
    )
}

/// scipy's 1-D gaussian kernel (sigma, truncate 4): radius int(4 sigma + 0.5), normalised.
pub fn gauss_kernel(sigma: f64) -> Vec<f64> {
    let r = (4.0 * sigma + 0.5) as i64;
    let s2 = sigma * sigma;
    let mut w: Vec<f64> = (-r..=r).map(|x| (-0.5 / s2 * (x * x) as f64).exp()).collect();
    let sum = np_sum(&w);
    for v in w.iter_mut() {
        *v /= sum;
    }
    w
}

/// numpy's pairwise sum for a short contiguous array (eight accumulators past 8 elements, as `np.add.reduce`).
fn np_sum(a: &[f64]) -> f64 {
    if a.len() < 8 {
        return a.iter().fold(0.0, |s, v| s + v);
    }
    let mut r = [0f64; 8];
    r.copy_from_slice(&a[..8]);
    let full = a.len() - a.len() % 8;
    let mut i = 8;
    while i < full {
        for j in 0..8 {
            r[j] += a[i + j];
        }
        i += 8;
    }
    let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for v in &a[full..] {
        res += v;
    }
    res
}

/// reflect (scipy mode 'reflect': d c b a | a b c d | d c b a) of index t on 0..n
#[inline]
fn reflect(t: i64, n: i64) -> usize {
    let per = 2 * n;
    let mut u = ((t % per) + per) % per;
    if u >= n {
        u = per - 1 - u;
    }
    u as usize
}

/// One output line of the symmetric correlation from its source lines: get(0) the centre, get(j) offset -j, get(r + j)
/// offset +j, each `o.len()` contiguous values.
fn corr_line<'a>(o: &mut [f64], w: &[f64], r: usize, get: &dyn Fn(usize) -> &'a [f64]) {
    let c = get(0);
    for (x, v) in o.iter_mut().zip(c.iter()) {
        *x = v * w[r];
    }
    for j in (1..=r).rev() {
        let (lo_, hi_) = (get(j), get(r + j));
        let wj = w[r - j];
        for ((x, p), q) in o.iter_mut().zip(lo_.iter()).zip(hi_.iter()) {
            *x += (p + q) * wj;
        }
    }
}

/// scipy `gaussian_filter` (mode reflect), one axis after another, each output summed as scipy's correlate1d sums a
/// symmetric kernel: the centre first, then the pairs from the outermost in (the order of the operations per output
/// is scipy's, so the result is the same to the last bit).
///
/// `bx`: the cells that can be non-zero, per axis [lo, hi). Everything outside is zero on input; a box grown by the
/// kernel's radius on every side (clipped to the grid) then holds every non-zero output, so only it is computed. The
/// fill is hair round the head and tail: the box is about a quarter of the grid.
pub fn gaussian_filter(a: &mut Vec<f64>, shape: &[usize; 3], w: &[f64], bx: [(usize, usize); 3]) {
    let r = w.len() / 2;
    let (n0, n1, n2) = (shape[0], shape[1], shape[2]);
    let b: Vec<(usize, usize)> =
        (0..3).map(|c| (bx[c].0.saturating_sub(r), (bx[c].1 + r).min(shape[c]))).collect();
    if b.iter().any(|(l, h)| l >= h) {
        return;
    }
    let pl = n1 * n2;
    let (l2, h2) = b[2];
    let len = h2 - l2;
    let mut out = vec![0f64; a.len()];
    // axis 0: for each plane i in the box, from planes i -+ j (reflected), over the box's rows
    {
        let src = &a[..];
        let f = |i: usize, o: &mut [f64]| {
            if i < b[0].0 || i >= b[0].1 {
                return;
            }
            for j in b[1].0..b[1].1 {
                let get = |t: usize| -> &[f64] {
                    let off: i64 = if t == 0 { 0 } else if t <= r { -(t as i64) } else { (t - r) as i64 };
                    let u = reflect(i as i64 + off, n0 as i64);
                    &src[u * pl + j * n2 + l2..u * pl + j * n2 + h2]
                };
                corr_line(&mut o[j * n2 + l2..j * n2 + h2], w, r, &get);
            }
        };
        #[cfg(feature = "parallel")]
        out.par_chunks_mut(pl).enumerate().for_each(|(i, o)| f(i, o));
        #[cfg(not(feature = "parallel"))]
        out.chunks_mut(pl).enumerate().for_each(|(i, o)| f(i, o));
    }
    std::mem::swap(a, &mut out);
    // axis 1
    {
        let src = &a[..];
        let f = |i: usize, o: &mut [f64]| {
            if i < b[0].0 || i >= b[0].1 {
                return;
            }
            for j in b[1].0..b[1].1 {
                let get = |t: usize| -> &[f64] {
                    let off: i64 = if t == 0 { 0 } else if t <= r { -(t as i64) } else { (t - r) as i64 };
                    let u = reflect(j as i64 + off, n1 as i64);
                    &src[i * pl + u * n2 + l2..i * pl + u * n2 + h2]
                };
                corr_line(&mut o[j * n2 + l2..j * n2 + h2], w, r, &get);
            }
        };
        #[cfg(feature = "parallel")]
        out.par_chunks_mut(pl).enumerate().for_each(|(i, o)| f(i, o));
        #[cfg(not(feature = "parallel"))]
        out.chunks_mut(pl).enumerate().for_each(|(i, o)| f(i, o));
    }
    std::mem::swap(a, &mut out);
    // axis 2: each row padded by reflection, then the same contiguous sums
    {
        let src = &a[..];
        let f = |i: usize, o: &mut [f64]| {
            if i < b[0].0 || i >= b[0].1 {
                return;
            }
            let mut pad = vec![0f64; len + 2 * r];
            for j in b[1].0..b[1].1 {
                let row = &src[i * pl + j * n2..i * pl + (j + 1) * n2];
                for (q, p) in pad.iter_mut().enumerate() {
                    *p = row[reflect(l2 as i64 + q as i64 - r as i64, n2 as i64)];
                }
                let get = |t: usize| -> &[f64] {
                    let off: i64 = if t == 0 { 0 } else if t <= r { -(t as i64) } else { (t - r) as i64 };
                    let s0 = (r as i64 + off) as usize;
                    &pad[s0..s0 + len]
                };
                corr_line(&mut o[j * n2 + l2..j * n2 + h2], w, r, &get);
            }
        };
        #[cfg(feature = "parallel")]
        out.par_chunks_mut(pl).enumerate().for_each(|(i, o)| f(i, o));
        #[cfg(not(feature = "parallel"))]
        out.chunks_mut(pl).enumerate().for_each(|(i, o)| f(i, o));
    }
    std::mem::swap(a, &mut out);
}

/// The free block of (I + kappa D2'D2) for a strand of m nodes (rows 0 and 1 the clamp), factored by Cholesky
/// (it is pentadiagonal, so the factor has bandwidth 2), and the clamp's coupling into rows 2 and 3.
struct Bend {
    m: usize,
    l: Vec<Vec<f64>>, // the factor of the free block, dense (m is under a few hundred; made once per length)
    c: [[f64; 2]; 2], // A[2][0], A[2][1]; A[3][0], A[3][1]
}

impl Bend {
    fn new(m: usize, kappa: f64) -> Bend {
        // A = I + kappa (D2' D2), D2 the second difference (1, -2, 1) over the strand's own nodes
        let mut k = vec![vec![0f64; m]; m];
        for r in 0..m.saturating_sub(2) {
            let dr = [(r, 1.0), (r + 1, -2.0), (r + 2, 1.0)];
            for &(i, vi) in &dr {
                for &(j, vj) in &dr {
                    k[i][j] += vi * vj;
                }
            }
        }
        let a = |i: usize, j: usize| (if i == j { 1.0 } else { 0.0 }) + kappa * k[i][j];
        let f = m - 2;
        let mut l = vec![vec![0f64; f]; f];
        for i in 0..f {
            for j in i.saturating_sub(2)..=i {
                let mut s = a(i + 2, j + 2);
                for q in i.saturating_sub(2)..j {
                    s -= l[i][q] * l[j][q];
                }
                if i == j {
                    l[i][i] = s.sqrt();
                } else {
                    l[i][j] = s / l[j][j];
                }
            }
        }
        let c = [[a(2, 0), a(2, 1)], [if m > 3 { a(3, 0) } else { 0.0 }, if m > 3 { a(3, 1) } else { 0.0 }]];
        Bend { m, l, c }
    }

    /// x[0..m] (one coordinate of [m, 3]) <- A^-1 rhs, rows 0 and 1 the clamp (kept as given).
    fn solve(&self, x: &mut [f64], rhs: &[f64], comp: usize, y: &mut [f64]) {
        let f = self.m - 2;
        let x0 = rhs[comp];
        let x1 = rhs[3 + comp];
        for i in 0..f {
            let mut b = rhs[(i + 2) * 3 + comp];
            if i < 2 {
                b -= self.c[i][0] * x0 + self.c[i][1] * x1;
            }
            for q in i.saturating_sub(2)..i {
                b -= self.l[i][q] * y[q];
            }
            y[i] = b / self.l[i][i];
        }
        for i in (0..f).rev() {
            let mut b = y[i];
            for q in i + 1..(i + 3).min(f) {
                b -= self.l[q][i] * y[q];
            }
            y[i] = b / self.l[i][i];
        }
        x[comp] = x0;
        x[3 + comp] = x1;
        for i in 0..f {
            x[(i + 2) * 3 + comp] = y[i];
        }
    }
}

pub struct Params {
    pub seg: f64,
    pub passes: usize,
    pub gravity: f64,
    pub kappa: f64,
    pub clear: f64,
    pub friction: f64,
    pub damp: f64,
    pub fill_rest: f64,
    pub fill_voxel: f64,
    pub fill_push: f64,
    pub fill_every: usize,
    pub mm: f64,
    pub tol_mm: f64,
    pub stick: f64,
}

pub struct Report {
    pub passes: usize,
    pub moved_mm: f64,
    pub fill_max: Option<f64>,
    pub seconds_fill: f64,
    pub seconds_strands: f64,
}

/// `hang_rods._lengths` on one strand of `nn` nodes (all of the row, dead nodes included, as numpy), pin 2, not final.
fn lengths(x: &mut [f64], nn: usize, seg: f64, newton: usize, w: Option<&[f64]>, ws: &mut Ws) {
    let m = nn - 2; // segments pin-1 .. N-2
    if m == 0 {
        return;
    }
    let wv = |k: usize| -> f64 {
        if k < 2 {
            0.0
        } else {
            w.map_or(1.0, |w| w[k])
        }
    };
    for _ in 0..newton {
        for k in 0..m {
            let a = (k + 1) * 3;
            let b = (k + 2) * 3;
            let d = [x[b] - x[a], x[b + 1] - x[a + 1], x[b + 2] - x[a + 2]];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
            ws.u[k] = [d[0] / l, d[1] / l, d[2] / l];
            ws.cc[k] = l - seg;
            let wa = wv(k + 1);
            let wb = wv(k + 2);
            ws.wa[k] = wa;
            ws.wb[k] = wb;
            ws.dia[k] = wa + wb + 1e-9;
        }
        for k in 0..m.saturating_sub(1) {
            let (p, q) = (ws.u[k], ws.u[k + 1]);
            ws.off[k] = -(p[0] * q[0] + p[1] * q[1] + p[2] * q[2]) * ws.wb[k];
        }
        if m > 1 {
            ws.cp[0] = ws.off[0] / ws.dia[0];
        }
        ws.dp[0] = ws.cc[0] / ws.dia[0];
        for k in 1..m {
            let den = ws.dia[k] - ws.off[k - 1] * ws.cp[k - 1];
            if k < m - 1 {
                ws.cp[k] = ws.off[k] / den;
            }
            ws.dp[k] = (ws.cc[k] - ws.off[k - 1] * ws.dp[k - 1]) / den;
        }
        ws.lam[m - 1] = ws.dp[m - 1];
        for k in (0..m - 1).rev() {
            ws.lam[k] = ws.dp[k] - ws.cp[k] * ws.lam[k + 1];
        }
        // numpy: X[:, 1:-1] += mv * wa, then X[:, 2:] -= mv * wb
        for k in 0..m {
            let a = (k + 1) * 3;
            for c in 0..3 {
                x[a + c] += ws.u[k][c] * ws.lam[k] * ws.wa[k];
            }
        }
        for k in 0..m {
            let b = (k + 2) * 3;
            for c in 0..3 {
                x[b + c] -= ws.u[k][c] * ws.lam[k] * ws.wb[k];
            }
        }
    }
}

struct Ws {
    u: Vec<[f64; 3]>,
    cc: Vec<f64>,
    wa: Vec<f64>,
    wb: Vec<f64>,
    dia: Vec<f64>,
    off: Vec<f64>,
    cp: Vec<f64>,
    dp: Vec<f64>,
    lam: Vec<f64>,
    rhs: Vec<f64>,
    wn: Vec<f64>,
    y: Vec<f64>,
    gk: Vec<[f32; 3]>,
    pen: Vec<f32>,
    hit: Vec<bool>,
}

impl Ws {
    fn new(n: usize) -> Ws {
        Ws {
            u: vec![[0.0; 3]; n],
            cc: vec![0.0; n],
            wa: vec![0.0; n],
            wb: vec![0.0; n],
            dia: vec![0.0; n],
            off: vec![0.0; n],
            cp: vec![0.0; n],
            dp: vec![0.0; n],
            lam: vec![0.0; n],
            rhs: vec![0.0; 3 * n],
            wn: vec![0.0; n],
            y: vec![0.0; n],
            gk: vec![[0.0; 3]; n],
            pen: vec![0.0; n],
            hit: vec![false; n],
        }
    }
}

/// hang_rods.solve's extras (the chain model): its explicit bending and the stylist's tools. `None` in `Problem`
/// means clamped_rods (the implicit rod bending, `kappa`).
pub struct Chain<'a> {
    /// the bending pull per node [S, N] (hang_rods' kb: stiff at the root, soft at the tip)
    pub kb: &'a [f64],
    /// half the rest shape's bend at each inner node [S, N-2, 3] (0.5 R2), or none (straight)
    pub r2h: Option<&'a [f64]>,
    /// the comb: direction [S, 3], pull (steps a pass), passes, share, and the plane (normal [3], offset) or none
    pub comb: Option<Comb<'a>>,
    /// the hand: node per strand [S], point [S, 3], passes
    pub hold: Option<(&'a [usize], &'a [f64], usize)>,
    /// the groom's volume: height off the skin [S, N], weight
    pub floor: Option<(&'a [f64], f64)>,
    /// the spray: group per strand [S], weight [S, N], rest place [S, N, 3]
    pub cohere: Option<(&'a [usize], &'a [f64], &'a [f64])>,
}

pub struct Comb<'a> {
    pub dir: &'a [f64],
    pub pull: f64,
    pub passes: usize,
    pub share: f64,
    pub plane: Option<([f64; 3], f64)>,
}

pub struct Problem<'a> {
    pub x0: &'a [f64], // [S, N, 3]
    pub s: usize,
    pub nmax: usize,
    pub n: &'a [usize],
    pub hairs: &'a [f64],
    pub under_p: &'a [f64], // [k, 3]
    pub under_w: &'a [f64], // [k]
    pub kr: Option<&'a [f64]>,     // kappa K R, [S, N, 3] (clamped only)
    pub styled: Option<(&'a [f64], &'a [f64])>, // (T [S, N, 3], W [S, N])
    pub field: &'a Field32,
    pub chain: Option<Chain<'a>>,
}

#[cfg(not(target_arch = "wasm32"))]
fn now() -> std::time::Instant {
    std::time::Instant::now()
}

/// Runs `f(i, row of a, [row of b,] workspace)` for every strand, on all cores with `parallel` (one workspace per
/// worker), and collects what each returns.
macro_rules! each_strand {
    ($row:expr, $ws:expr, $f:expr, $a:expr) => {{
        #[cfg(feature = "parallel")]
        let r = $a.par_chunks_mut($row).enumerate().map_init(|| Ws::new($ws), |w, (i, a)| $f(i, a, w)).collect::<Vec<f64>>();
        #[cfg(not(feature = "parallel"))]
        let r = {
            let mut w = Ws::new($ws);
            $a.chunks_mut($row).enumerate().map(|(i, a)| $f(i, a, &mut w)).collect::<Vec<f64>>()
        };
        r
    }};
    ($row:expr, $ws:expr, $f:expr, $a:expr, $b:expr) => {{
        #[cfg(feature = "parallel")]
        let r = $a
            .par_chunks_mut($row)
            .zip($b.par_chunks_mut($row))
            .enumerate()
            .map_init(|| Ws::new($ws), |w, (i, (a, b))| $f(i, a, b, w))
            .collect::<Vec<f64>>();
        #[cfg(not(feature = "parallel"))]
        let r = {
            let mut w = Ws::new($ws);
            $a.chunks_mut($row).zip($b.chunks_mut($row)).enumerate().map(|(i, (a, b))| $f(i, a, b, &mut w)).collect::<Vec<f64>>()
        };
        r
    }};
}

/// The solve: clamped_rods.solve when `pb.chain` is None, hang_rods.solve's loop when it is given (the Python wrapper
/// does what comes after the loop: hang_rods' final length passes and the report).
pub fn solve(pb: &Problem, p: &Params) -> (Vec<f64>, Report) {
    let (s, nmax) = (pb.s, pb.nmax);
    let row = nmax * 3;
    let fd = pb.field;
    let ch = pb.chain.as_ref();
    let mut x = pb.x0.to_vec();
    let mut v = vec![0f64; x.len()];
    let mut push = vec![0f64; x.len()];
    let mut bends: Vec<Option<Bend>> = (0..=nmax).map(|_| None).collect();
    if p.kappa > 0.0 && ch.is_none() {
        for &m in pb.n {
            if bends[m].is_none() && m >= 3 {
                bends[m] = Some(Bend::new(m, p.kappa));
            }
        }
    }
    // the fill's grid (hang_rods: hi from the field's shape, gs = (hi - lo) / fill_voxel + 1, at least 2)
    let lo = fd.lo;
    let mut gs = [0usize; 3];
    for c in 0..3 {
        let hi = lo[c] + (fd.shape[c] as f64 - 1.0) * fd.voxel;
        gs[c] = (((hi - lo[c]) / p.fill_voxel) as i64 + 1).max(2) as usize;
    }
    let ng = gs[0] * gs[1] * gs[2];
    let vox_mm3 = (p.fill_voxel / p.mm).powi(3);
    let cell = |q: &[f64]| -> (usize, [usize; 3]) {
        let mut ix = [0usize; 3];
        for c in 0..3 {
            let t = ((q[c] - lo[c]) / p.fill_voxel + 0.5) as i64; // astype(int): toward zero
            ix[c] = t.clamp(0, gs[c] as i64 - 1) as usize;
        }
        (idx(&gs, ix[0], ix[1], ix[2]), ix)
    };
    let mut base = vec![0f64; ng];
    let mut base_box = [(usize::MAX, 0usize); 3];
    for (k, w) in pb.under_w.iter().enumerate() {
        let (c, ix) = cell(&pb.under_p[3 * k..3 * k + 3]);
        base[c] += *w;
        for a in 0..3 {
            base_box[a] = (base_box[a].0.min(ix[a]), base_box[a].1.max(ix[a] + 1));
        }
    }
    for b in base.iter_mut() {
        *b /= vox_mm3;
    }
    let kr = (4.0f64 + 0.5) as usize; // the blur's radius (sigma 1, truncate 4)
    let mut fbox = [(0usize, 0usize); 3];
    let mut gbox = [(0usize, 0usize); 3];
    let kern = gauss_kernel(1.0);
    let vol: Vec<f64> = pb.hairs.iter().map(|h| h * HAIR_AREA_MM2 * (p.seg / p.mm)).collect();
    let mut fgrid = vec![0f64; ng];
    let mut gr: [Vec<f64>; 3] = [vec![0f64; ng], vec![0f64; ng], vec![0f64; ng]];
    let mut fill_max = None;
    let clear32 = p.clear as f32;
    let mut moved = 0.0;
    let mut it_done = 0;
    let mut t_fill = 0.0;
    let mut t_str = 0.0;
    let comb = ch.and_then(|c| c.comb.as_ref());
    let hold = ch.and_then(|c| c.hold);
    let extra_passes = hold.map_or(0, |h| h.2) + comb.map_or(0, |c| c.passes);
    // the cohere groups (hang_rods: ng = gid.max() + 1)
    let ngrp = ch.and_then(|c| c.cohere).map_or(0, |c| c.0.iter().max().map_or(0, |m| m + 1));
    let mut cnt = vec![0f64; ngrp * nmax];
    if let Some((gid, _, _)) = ch.and_then(|c| c.cohere) {
        for i in 0..s {
            for k in 0..pb.n[i] {
                cnt[gid[i] * nmax + k] += 1.0;
            }
        }
    }
    let mut mo = vec![0f64; ngrp * nmax * 3];

    for it in 0..p.passes {
        let xo = x.clone();
        let combing = comb.is_some_and(|c| it < c.passes);
        // A: damped step, gravity; for the chain the comb and the explicit bending
        let phase_a = |i: usize, xs: &mut [f64], ws: &mut Ws| -> f64 {
            let nn = pb.n[i];
            for k in 0..nmax {
                for c in 0..3 {
                    xs[k * 3 + c] = xs[k * 3 + c] + p.damp * v[i * row + k * 3 + c];
                }
                let live = if k < nn { 1.0 } else { 0.0 };
                xs[k * 3 + 2] -= p.gravity * p.seg * live;
            }
            if let Some(chn) = ch {
                if let (Some(cb), true) = (comb, combing) {
                    let mut go = 1.0;
                    if let Some((nrm, off)) = cb.plane {
                        let t = &xs[(nn - 1) * 3..nn * 3];
                        go = if (t[0] * nrm[0] + t[1] * nrm[1]) + t[2] * nrm[2] < off { 1.0 } else { 0.0 };
                    }
                    let den = (nn as f64 - 1.0).max(1.0);
                    for k in 0..nn {
                        let t = k as f64 / den;
                        let m = if t > 1.0 - cb.share { 1.0 } else { 0.0 };
                        let f = cb.pull * p.seg * m * go;
                        for c in 0..3 {
                            xs[k * 3 + c] += cb.dir[i * 3 + c] * f;
                        }
                    }
                }
                // each node toward the middle of its neighbours, less its rest bend (Jacobi: from the old places)
                if nmax >= 3 {
                    let old = &mut ws.rhs;
                    old[..row].copy_from_slice(xs);
                    let kb = &chn.kb[i * nmax..(i + 1) * nmax];
                    for k in 0..nmax - 2 {
                        let live = if k + 2 < nn { 1.0 } else { 0.0 };
                        for c in 0..3 {
                            let r2 = chn.r2h.map_or(0.0, |r| r[(i * (nmax - 2) + k) * 3 + c]);
                            let mid = 0.5 * (old[(k + 2) * 3 + c] + old[k * 3 + c]) - r2;
                            xs[(k + 1) * 3 + c] += kb[k + 1] * (mid - old[(k + 1) * 3 + c]) * live;
                        }
                    }
                }
            }
            0.0
        };
        #[cfg(not(target_arch = "wasm32"))]
        let t1 = now();
        let _ = each_strand!(row, nmax + 2, phase_a, x);
        #[cfg(not(target_arch = "wasm32"))]
        {
            t_str += t1.elapsed().as_secs_f64();
        }
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = now();
        let do_fill = p.fill_rest != 0.0 && it % p.fill_every == 0;
        if do_fill {
            // Only a box round the hair is computed: outside it every value is exactly zero, as numpy's would be
            // (fill_rest > 0, so the excess is zero where there is no hair; the blur reaches `kr` cells; the gradient
            // one more). The box: the fixed fill's cells and this pass's nodes' cells.
            zero_box(&mut fgrid, &gs, fbox);
            let mut bx = base_box;
            for i in 0..s {
                for k in 0..pb.n[i] {
                    let o = i * row + k * 3;
                    let (c, ix) = cell(&x[o..o + 3]);
                    fgrid[c] += vol[i];
                    for a in 0..3 {
                        bx[a] = (bx[a].0.min(ix[a]), bx[a].1.max(ix[a] + 1));
                    }
                }
            }
            if p.fill_rest < 0.0 {
                bx = [(0, gs[0]), (0, gs[1]), (0, gs[2])];
            }
            for_box(&gs, bx, |o| fgrid[o] = fgrid[o] / vox_mm3 + base[o]);
            gaussian_filter(&mut fgrid, &gs, &kern, bx);
            fbox = grow(bx, kr, &gs);
            let mx0 = if fbox == [(0, gs[0]), (0, gs[1]), (0, gs[2])] { f64::NEG_INFINITY } else { 0.0 };
            let pl = gs[1] * gs[2];
            let fr = p.fill_rest;
            let fb = fbox;
            let g2 = gs[2];
            let plane = move |i: usize, a: &mut [f64]| -> f64 {
                let mut m = f64::NEG_INFINITY;
                if i >= fb[0].0 && i < fb[0].1 {
                    for j in fb[1].0..fb[1].1 {
                        for v in a[j * g2 + fb[2].0..j * g2 + fb[2].1].iter_mut() {
                            m = m.max(*v);
                            *v = (*v - fr).max(0.0);
                        }
                    }
                }
                m
            };
            #[cfg(feature = "parallel")]
            let mx = fgrid.par_chunks_mut(pl).enumerate().map(|(i, a)| plane(i, a)).reduce(|| mx0, f64::max);
            #[cfg(not(feature = "parallel"))]
            let mx = fgrid.chunks_mut(pl).enumerate().map(|(i, a)| plane(i, a)).fold(mx0, f64::max);
            fill_max = Some(mx);
            for c in 0..3 {
                zero_box(&mut gr[c], &gs, gbox);
            }
            gbox = grow(fbox, 1, &gs);
            for c in 0..3 {
                gradient_box(&fgrid, &gs, c, &mut gr[c], gbox);
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            t_fill += t0.elapsed().as_secs_f64();
        }
        #[cfg(not(target_arch = "wasm32"))]
        let t1 = now();
        let frs = p.fill_rest.max(1e-9);
        // B: the fill's push, the set
        let phase_b = |i: usize, xs: &mut [f64], ps: &mut [f64], _ws: &mut Ws| -> f64 {
            let nn = pb.n[i];
            if do_fill {
                for k in 0..nmax {
                    let q = &xs[k * 3..k * 3 + 3];
                    let w = weights(q, &lo, p.fill_voxel, &gs);
                    let mut pv = [0f64; 3];
                    for c in 0..3 {
                        pv[c] = -(tri(&gr[c], &gs, &w) / frs) * p.fill_push * p.fill_voxel;
                    }
                    let pn = (pv[0] * pv[0] + pv[1] * pv[1] + pv[2] * pv[2]).sqrt();
                    let f = (0.5 * p.seg / pn.max(1e-12)).min(1.0);
                    for c in 0..3 {
                        ps[k * 3 + c] = pv[c] * f;
                    }
                }
            }
            for k in 0..nn {
                for c in 0..3 {
                    xs[k * 3 + c] += ps[k * 3 + c];
                }
            }
            if let Some((t, w)) = pb.styled {
                let t = &t[i * row..(i + 1) * row];
                let w = &w[i * nmax..(i + 1) * nmax];
                for k in 0..nn {
                    for c in 0..3 {
                        if ch.is_some() {
                            xs[k * 3 + c] += (t[k * 3 + c] - xs[k * 3 + c]) * w[k]; // hang_rods: (T - X) (W live)
                        } else {
                            xs[k * 3 + c] += w[k] * (t[k * 3 + c] - xs[k * 3 + c]); // clamped_rods: W (T - X) live
                        }
                    }
                }
            }
            0.0
        };
        let _ = each_strand!(row, nmax + 2, phase_b, x, push);
        // the spray's group means (hang_rods: np.add.at over the strands in order)
        if let Some((gid, _, restc)) = ch.and_then(|c| c.cohere) {
            mo.iter_mut().for_each(|m| *m = 0.0);
            for i in 0..s {
                for k in 0..pb.n[i] {
                    for c in 0..3 {
                        mo[(gid[i] * nmax + k) * 3 + c] += x[i * row + k * 3 + c] - restc[i * row + k * 3 + c];
                    }
                }
            }
            for g in 0..ngrp {
                for k in 0..nmax {
                    let d = cnt[g * nmax + k].max(1.0);
                    for c in 0..3 {
                        mo[(g * nmax + k) * 3 + c] /= d;
                    }
                }
            }
        }
        let mo_r = &mo;
        // C: the spray, the floor, the clamp, the hand, the rod's bending (clamped), lengths, the body, friction
        let phase_c = |i: usize, xs: &mut [f64], vs: &mut [f64], ws: &mut Ws| -> f64 {
            let nn = pb.n[i];
            let x0 = &pb.x0[i * row..(i + 1) * row];
            let xo = &xo[i * row..(i + 1) * row];
            if let Some((gid, wc, restc)) = ch.and_then(|c| c.cohere) {
                let g = gid[i];
                for k in 0..nn {
                    for c in 0..3 {
                        let r = restc[i * row + k * 3 + c];
                        xs[k * 3 + c] += (r + mo_r[(g * nmax + k) * 3 + c] - xs[k * 3 + c]) * wc[i * nmax + k];
                    }
                }
            }
            if let Some((h, wf)) = ch.and_then(|c| c.floor) {
                for k in 0..nn {
                    let (d, g) = sample32(fd, &xs[k * 3..k * 3 + 3]);
                    let gn = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt().max(1e-9f32);
                    let f = wf * (h[i * nmax + k] - d as f64).max(0.0);
                    for c in 0..3 {
                        xs[k * 3 + c] += (g[c] / gn) as f64 * f;
                    }
                }
            }
            xs[..6].copy_from_slice(&x0[..6]);
            if let Some((hn, hp, hpass)) = hold {
                if it < hpass {
                    xs[hn[i] * 3..hn[i] * 3 + 3].copy_from_slice(&hp[i * 3..i * 3 + 3]);
                }
            }
            if let Some(b) = bends[nn].as_ref() {
                ws.rhs[..nn * 3].copy_from_slice(&xs[..nn * 3]);
                if let Some(kr) = pb.kr {
                    let kr = &kr[i * row..(i + 1) * row];
                    for j in 6..nn * 3 {
                        ws.rhs[j] += kr[j];
                    }
                }
                for c in 0..3 {
                    b.solve(xs, &ws.rhs, c, &mut ws.y);
                }
            }
            lengths(xs, nmax, p.seg, 2, None, ws);
            // the body: distance and normal (float32, as numpy computes them from the float32 field)
            let mut mv = 0.0f64;
            let (gk, pen, hit) = (&mut ws.gk, &mut ws.pen, &mut ws.hit);
            for k in 0..nmax {
                let q = &xs[k * 3..k * 3 + 3];
                let (d, g) = sample32(fd, q);
                let gn = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt().max(1e-9f32);
                gk[k] = [g[0] / gn, g[1] / gn, g[2] / gn];
                hit[k] = d < clear32 && k < nn && k >= 2;
                pen[k] = if hit[k] { (clear32 - d).max(0.0) } else { 0.0 };
            }
            for k in 0..nmax {
                for c in 0..3 {
                    xs[k * 3 + c] += (gk[k][c] * pen[k]) as f64;
                }
            }
            let hold_w = if combing { 0.0 } else { 1.0 - p.stick };
            for k in 0..nmax {
                let g = [gk[k][0] as f64, gk[k][1] as f64, gk[k][2] as f64];
                let sl = [xs[k * 3] - xo[k * 3], xs[k * 3 + 1] - xo[k * 3 + 1], xs[k * 3 + 2] - xo[k * 3 + 2]];
                let dn = sl[0] * g[0] + sl[1] * g[1] + sl[2] * g[2];
                let st = [sl[0] - g[0] * dn, sl[1] - g[1] * dn, sl[2] - g[2] * dn];
                let sn = (st[0] * st[0] + st[1] * st[1] + st[2] * st[2]).sqrt().max(1e-12);
                let fr = ((p.friction as f32 * pen[k]) as f64 / sn).min(1.0) * if hit[k] { 1.0 } else { 0.0 };
                for c in 0..3 {
                    xs[k * 3 + c] -= st[c] * fr;
                }
                let gz = (gk[k][2].clamp(0.0, 1.0)) as f64;
                ws.wn[k] = 1.0 - hold_w * if hit[k] { 1.0 } else { 0.0 } * gz;
            }
            let wn = std::mem::take(&mut ws.wn);
            lengths(xs, nmax, p.seg, 3, Some(&wn), ws);
            ws.wn = wn;
            for k in 0..nmax {
                let live = if k < nn { 1.0 } else { 0.0 };
                let mut q = 0.0;
                for c in 0..3 {
                    let d = (xs[k * 3 + c] - xo[k * 3 + c]) * live;
                    vs[k * 3 + c] = d;
                    q += d * d;
                }
                mv = mv.max(q.sqrt());
            }
            mv
        };
        let mvs = each_strand!(row, nmax + 2, phase_c, x, v);
        #[cfg(not(target_arch = "wasm32"))]
        {
            t_str += t1.elapsed().as_secs_f64();
        }
        moved = mvs.iter().cloned().fold(0.0, f64::max) / p.mm;
        it_done = it;
        if it > 50 + extra_passes && moved < p.tol_mm {
            break;
        }
    }
    let _ = (&mut t_fill, &mut t_str);
    (
        x,
        Report { passes: it_done + 1, moved_mm: moved, fill_max, seconds_fill: t_fill, seconds_strands: t_str },
    )
}

/// pony_joint.remap's walk: along each of the first `count` strands, from its first moved point on, every segment
/// set back to its length in P (the direction kept). X and P are [points, 3], n the strands' point counts, moved per
/// point. Returns the largest distance of a walked strand's point from P.
pub fn relength(x: &mut [f64], p: &[f64], n: &[usize], moved: &[bool], count: usize) -> f64 {
    let mut o = vec![0usize; n.len() + 1];
    for i in 0..n.len() {
        o[i + 1] = o[i] + n[i];
    }
    let walk = |i: usize, xs: &mut [f64]| -> f64 {
        let (a, b) = (o[i], o[i + 1]);
        let Some(j0) = (a..b).find(|&j| moved[j]) else { return 0.0 };
        for j in j0.max(a + 1)..b {
            let (q, r) = (j - a, j - 1 - a);
            let sl = {
                let d = [p[3 * j] - p[3 * j - 3], p[3 * j + 1] - p[3 * j - 2], p[3 * j + 2] - p[3 * j - 1]];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            };
            let d = [xs[3 * q] - xs[3 * r], xs[3 * q + 1] - xs[3 * r + 1], xs[3 * q + 2] - xs[3 * r + 2]];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
            for c in 0..3 {
                xs[3 * q + c] = xs[3 * r + c] + d[c] / l * sl;
            }
        }
        let mut w = 0.0f64;
        for j in a..b {
            let q = j - a;
            let d = [xs[3 * q] - p[3 * j], xs[3 * q + 1] - p[3 * j + 1], xs[3 * q + 2] - p[3 * j + 2]];
            w = w.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
        }
        w
    };
    let mut rows: Vec<&mut [f64]> = Vec::with_capacity(count);
    let mut rest = x;
    for i in 0..count {
        let (h, t) = rest.split_at_mut(3 * n[i]);
        rows.push(h);
        rest = t;
    }
    #[cfg(feature = "parallel")]
    let w = rows.into_par_iter().enumerate().map(|(i, r)| walk(i, r)).reduce(|| 0.0, f64::max);
    #[cfg(not(feature = "parallel"))]
    let w = rows.into_iter().enumerate().map(|(i, r)| walk(i, r)).fold(0.0, f64::max);
    w
}

pub mod locks;

#[cfg(feature = "python")]
mod python;

#[cfg(target_arch = "wasm32")]
mod wasm;
