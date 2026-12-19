//! tail_lock_rods.solve's iteration in Rust: Kirchhoff locks clamped at the tie (Bertails et al. 2006; Bergou et al.
//! 2008), solved by under-relaxed fixed-point iteration on the joint bends W. The setup (curl, radii, step sizes) is
//! done in Python and handed in; the report's gauges stay in Python.
//!
//! Per iteration, as the numpy loop: the load ramp, gravity on nodes 1..M, contact between nodes of different locks
//! nearer than the sum of their radii (a penalty, CONTACT_K), an optional extra force from a caller's function (the
//! head's push, or any field such as a fill: the numpy version's `head` and `force`), the moment at each joint of every
//! force below it, the bend the constitutive law asks for, the step toward it, and the frames rebuilt from the clamp.
//!
//! Contact pairs are found on a grid of cells one contact distance wide (every pair nearer than the sum of two radii
//! is in neighbouring cells), and each node gathers its own pushes, so the forces are summed in another order than
//! numpy's np.add.at: rounding differs, the check is against the numpy version's own spread (docs/hair/rust-solvers.md).

#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub struct LockParams {
    pub iters: usize,
    pub ramp: usize,
    pub step_max: f64,
    pub contact_k: f64,
    pub gj_over_ei: f64,
    pub g_dir: [f64; 3],
}

pub struct LockProblem<'a> {
    pub n: usize,
    pub m: usize,
    pub roots: &'a [f64],  // [n, 3]
    pub frames: &'a [f64], // [n, 3, 3] (columns d1, d2, t)
    pub l: &'a [f64],      // [n] segment length
    pub ei: &'a [f64],     // [n]
    pub w: &'a [f64],      // [n] weight per mm
    pub k0: &'a [f64],     // [n, m, 3] natural bend in the lock's frame
    pub rad: &'a [f64],    // [n, m + 1]
    pub alpha: &'a [f64],  // [n, m] each joint's step
    /// the head as a body field: (field, mm per field unit, clearance mm, HEAD_K); depth = rad + clear - d mm
    pub head: Option<(&'a crate::Field32, f64, f64, f64)>,
    /// warm start: the joints' bends [n, m, 3] to start from (a settle of the same locks); None starts straight
    pub w0: Option<&'a [f64]>,
}

pub struct LockOut {
    pub x: Vec<f64>,  // [n, m + 1, 3]
    pub r: Vec<f64>,  // [n, m, 3, 3]
    pub w: Vec<f64>,  // [n, m, 3]
    pub residual: f64,
    pub imbalance: f64,
}

type M3 = [[f64; 3]; 3];

#[inline]
fn matmul(a: &M3, b: &M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

/// Rodrigues, as tail_lock_rods._rot: I + sin(th) K + (1 - cos(th)) K K, k = v / max(|v|, 1e-12).
#[inline]
fn rot(v: [f64; 3]) -> M3 {
    let th = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let d = th.max(1e-12);
    let k = [v[0] / d, v[1] / d, v[2] / d];
    let kk: M3 = [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]];
    let k2 = matmul(&kk, &kk);
    let (s, c) = (th.sin(), th.cos());
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (if i == j { 1.0 } else { 0.0 }) + s * kk[i][j] + (1.0 - c) * k2[i][j];
        }
    }
    r
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// One lock's frames and nodes from its bends (tail_lock_rods._build).
fn build_one(pb: &LockProblem, i: usize, w: &[f64], x: &mut [f64], rs: &mut [f64]) {
    let m = pb.m;
    let f = &pb.frames[i * 9..i * 9 + 9];
    let mut r: M3 = [[f[0], f[1], f[2]], [f[3], f[4], f[5]], [f[6], f[7], f[8]]];
    x[..3].copy_from_slice(&pb.roots[i * 3..i * 3 + 3]);
    for k in 0..m {
        r = matmul(&rot([w[k * 3], w[k * 3 + 1], w[k * 3 + 2]]), &r);
        for a in 0..3 {
            for b in 0..3 {
                rs[k * 9 + a * 3 + b] = r[a][b];
            }
        }
        for c in 0..3 {
            x[(k + 1) * 3 + c] = x[k * 3 + c] + pb.l[i] * r[c][2];
        }
    }
}

fn build(pb: &LockProblem, w: &[f64], x: &mut [f64], rs: &mut [f64]) {
    let (m, rowx, roww, rowr) = (pb.m, (pb.m + 1) * 3, pb.m * 3, pb.m * 9);
    let _ = m;
    #[cfg(feature = "parallel")]
    x.par_chunks_mut(rowx).zip(rs.par_chunks_mut(rowr)).enumerate().for_each(|(i, (xs, r))| {
        build_one(pb, i, &w[i * roww..(i + 1) * roww], xs, r)
    });
    #[cfg(not(feature = "parallel"))]
    x.chunks_mut(rowx).zip(rs.chunks_mut(rowr)).enumerate().for_each(|(i, (xs, r))| {
        build_one(pb, i, &w[i * roww..(i + 1) * roww], xs, r)
    });
}

/// Contact pushes: for every node, the sum over nodes of other locks nearer than the two radii of
/// CONTACT_K overlap / max(dist, 1e-6) (x_a - x_b).
fn contact(pb: &LockProblem, x: &[f64], k_c: f64, f: &mut [f64]) -> usize {
    let nn = pb.n * (pb.m + 1);
    let rmax = pb.rad.iter().cloned().fold(0.0, f64::max);
    let cs = (2.0 * rmax).max(1e-9);
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in 0..nn {
        for c in 0..3 {
            lo[c] = lo[c].min(x[p * 3 + c]);
            hi[c] = hi[c].max(x[p * 3 + c]);
        }
    }
    let dims: Vec<usize> = (0..3).map(|c| (((hi[c] - lo[c]) / cs) as usize + 1).max(1)).collect();
    let cell_of = |p: usize| -> [usize; 3] {
        let mut q = [0usize; 3];
        for c in 0..3 {
            q[c] = (((x[p * 3 + c] - lo[c]) / cs) as usize).min(dims[c] - 1);
        }
        q
    };
    // A dense grid when it is small; past 4 cells a node, a hashed one (a long fall of thin locks spans hundreds of
    // millions of 1.5 mm cells, and zeroing that table every iteration was 98% of the solve: thick-waves telemetry,
    // 2026-12-19). Hashing only shares buckets, and every candidate is still tested by distance.
    let ndense = dims[0] * dims[1] * dims[2];
    let hashed = ndense > 4 * nn;
    let ncell = if hashed { (4 * nn).next_power_of_two() } else { ndense };
    let flat = |q: [usize; 3]| -> usize {
        if hashed {
            let h = (q[0] as u64).wrapping_mul(73856093) ^ (q[1] as u64).wrapping_mul(19349663) ^ (q[2] as u64).wrapping_mul(83492791);
            (h as usize) & (ncell - 1)
        } else {
            (q[0] * dims[1] + q[1]) * dims[2] + q[2]
        }
    };
    // counting sort of the nodes by cell
    let mut start = vec![0usize; ncell + 1];
    let cells: Vec<usize> = (0..nn).map(|p| flat(cell_of(p))).collect();
    for &c in &cells {
        start[c + 1] += 1;
    }
    for c in 0..ncell {
        start[c + 1] += start[c];
    }
    let mut fill = start.clone();
    let mut order = vec![0usize; nn];
    for (p, &c) in cells.iter().enumerate() {
        order[fill[c]] = p;
        fill[c] += 1;
    }
    let mp1 = pb.m + 1;
    let gather = |p: usize, out: &mut [f64]| {
        let q = cell_of(p);
        let lock = p / mp1;
        let mut acc = [0f64; 3];
        let mut seen = [usize::MAX; 27];
        let mut ns = 0usize;
        for a in q[0].saturating_sub(1)..(q[0] + 2).min(dims[0]) {
            for b in q[1].saturating_sub(1)..(q[1] + 2).min(dims[1]) {
                for c in q[2].saturating_sub(1)..(q[2] + 2).min(dims[2]) {
                    let ci = flat([a, b, c]);
                    if hashed {
                        // (two neighbour cells may share a bucket: visit it once)
                        if seen[..ns].contains(&ci) {
                            continue;
                        }
                        seen[ns] = ci;
                        ns += 1;
                    }
                    for &o in &order[start[ci]..start[ci + 1]] {
                        if o / mp1 == lock {
                            continue;
                        }
                        let d = [x[p * 3] - x[o * 3], x[p * 3 + 1] - x[o * 3 + 1], x[p * 3 + 2] - x[o * 3 + 2]];
                        let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        let over = pb.rad[p] + pb.rad[o] - dist;
                        if over > 0.0 {
                            let s = k_c * over / dist.max(1e-6);
                            for e in 0..3 {
                                acc[e] += s * d[e];
                            }
                        }
                    }
                }
            }
        }
        for e in 0..3 {
            out[e] += acc[e];
        }
    };
    #[cfg(feature = "parallel")]
    f.par_chunks_mut(3).enumerate().for_each(|(p, o)| gather(p, o));
    #[cfg(not(feature = "parallel"))]
    f.chunks_mut(3).enumerate().for_each(|(p, o)| gather(p, o));
    ncell
}

/// The iteration. `extra(x [n, m+1, 3] flat, it) -> forces [n, m+1, 3] flat` (or None) is called once per iteration.
pub fn lock_solve(
    pb: &LockProblem,
    p: &LockParams,
    extra: &mut dyn FnMut(&[f64], usize) -> Option<Vec<f64>>,
) -> LockOut {
    let (n, m) = (pb.n, pb.m);
    let mp1 = m + 1;
    let mut w = match pb.w0 {
        Some(w0) => w0.to_vec(),
        None => vec![0f64; n * m * 3],
    };
    let mut x = vec![0f64; n * mp1 * 3];
    let mut rs = vec![0f64; n * m * 9];
    build(pb, &w, &mut x, &mut rs);
    let mut xn = x.clone();
    let mut f = vec![0f64; x.len()];
    let mut res = 0.0;
    let mut eq = 0.0;
    // telemetry (HAIR_RODS_LOG_EVERY=N): every N iterations, the time spent in each part so far, residual, imbalance
    let log_every: usize = std::env::var("HAIR_RODS_LOG_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let t_start = std::time::Instant::now();
    let mut tm = [0f64; 5]; // contact, head, extra, step, build
    let mut ncell_last = 0usize;
    if log_every > 0 {
        eprintln!("[lock_solve] locks {} segments {} nodes {} iters {} ramp {} head {}", n, m, n * mp1, p.iters, p.ramp,
                  if pb.head.is_some() { "native" } else { "none/python" });
    }
    for it in 0..p.iters {
        let t0 = std::time::Instant::now();
        let lam = ((it + 1) as f64 / p.ramp as f64).min(1.0);
        for i in 0..n {
            let g = lam * (pb.w[i] * pb.l[i]);
            for k in 0..mp1 {
                for c in 0..3 {
                    f[(i * mp1 + k) * 3 + c] = if k >= 1 { g * p.g_dir[c] } else { 0.0 };
                }
            }
        }
        if p.contact_k > 0.0 {
            ncell_last = contact(pb, &x, p.contact_k, &mut f);
        }
        let t1 = std::time::Instant::now();
        tm[0] += (t1 - t0).as_secs_f64();
        if let Some((fd, mpu, clear, hk)) = pb.head {
            let push = |q: usize, o: &mut [f64]| {
                let pt = [x[q * 3] / mpu, x[q * 3 + 1] / mpu, x[q * 3 + 2] / mpu];
                let (d, g) = crate::sample32(fd, &pt);
                let gn = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt().max(1e-9f32);
                let dep = pb.rad[q] + clear - (d as f64) * mpu;
                let s = hk * dep.max(0.0);
                for c in 0..3 {
                    o[c] += s * ((g[c] / gn) as f64);
                }
            };
            #[cfg(feature = "parallel")]
            f.par_chunks_mut(3).enumerate().for_each(|(q, o)| push(q, o));
            #[cfg(not(feature = "parallel"))]
            f.chunks_mut(3).enumerate().for_each(|(q, o)| push(q, o));
        }
        let t2 = std::time::Instant::now();
        tm[1] += (t2 - t1).as_secs_f64();
        if let Some(e) = extra(&x, it) {
            for (a, b) in f.iter_mut().zip(e.iter()) {
                *a += b;
            }
        }
        let t3 = std::time::Instant::now();
        tm[2] += (t3 - t2).as_secs_f64();
        let cool = if it < p.ramp {
            1.0
        } else {
            let u = 1.0 - (it - p.ramp) as f64 / (p.iters - p.ramp).max(1) as f64;
            0.05 + 0.95 * u * u
        };
        // per lock: moments, the asked bend, the step (returns the lock's largest imbalance)
        let step = |i: usize, wl: &mut [f64]| -> f64 {
            let xs = &x[i * mp1 * 3..(i + 1) * mp1 * 3];
            let fs = &f[i * mp1 * 3..(i + 1) * mp1 * 3];
            // S0_j = sum_{k >= j} F_k, S1_j = sum_{k >= j} x_k x F_k (F at the root is zero)
            let mut s0 = [0f64; 3];
            let mut s1 = [0f64; 3];
            let mut worst = 0f64;
            let ei = pb.ei[i];
            for j in (0..m).rev() {
                let k = j + 1; // add node j + 1's force: S0, S1 now sum over nodes > j
                let fk = [fs[k * 3], fs[k * 3 + 1], fs[k * 3 + 2]];
                let xk = [xs[k * 3], xs[k * 3 + 1], xs[k * 3 + 2]];
                let cx = cross(xk, fk);
                for c in 0..3 {
                    s0[c] += fk[c];
                    s1[c] += cx[c];
                }
                let xj = [xs[j * 3], xs[j * 3 + 1], xs[j * 3 + 2]];
                let c0 = cross(xj, s0);
                let mo = [s1[0] - c0[0], s1[1] - c0[1], s1[2] - c0[2]];
                let r = &rs[(i * m + j) * 9..(i * m + j) * 9 + 9];
                let t = [r[2], r[5], r[8]];
                let mt_s = mo[0] * t[0] + mo[1] * t[1] + mo[2] * t[2];
                let kv = &pb.k0[(i * m + j) * 3..(i * m + j) * 3 + 3];
                let mut wt = [0f64; 3];
                for c in 0..3 {
                    let rk = r[c * 3] * kv[0] + r[c * 3 + 1] * kv[1] + r[c * 3 + 2] * kv[2];
                    let mtc = mt_s * t[c];
                    wt[c] = pb.l[i] * (rk + (mo[c] - mtc) / ei + mtc / (p.gj_over_ei * ei));
                }
                let wn = (wt[0] * wt[0] + wt[1] * wt[1] + wt[2] * wt[2]).sqrt();
                let sc = (p.step_max / wn.max(1e-12)).min(1.0);
                let a = pb.alpha[i * m + j];
                let mut d2 = 0.0;
                for c in 0..3 {
                    wt[c] *= sc;
                    let d = wt[c] - wl[j * 3 + c];
                    d2 += d * d;
                    wl[j * 3 + c] += cool * a * d;
                }
                worst = worst.max(d2.sqrt());
            }
            worst
        };
        #[cfg(feature = "parallel")]
        let e = w.par_chunks_mut(m * 3).enumerate().map(|(i, wl)| step(i, wl)).reduce(|| 0.0, f64::max);
        #[cfg(not(feature = "parallel"))]
        let e = w.chunks_mut(m * 3).enumerate().map(|(i, wl)| step(i, wl)).fold(0.0, f64::max);
        eq = e;
        let t4 = std::time::Instant::now();
        tm[3] += (t4 - t3).as_secs_f64();
        build(pb, &w, &mut xn, &mut rs);
        res = x.iter().zip(xn.iter()).fold(0.0f64, |a, (p, q)| a.max((p - q).abs()));
        std::mem::swap(&mut x, &mut xn);
        tm[4] += t4.elapsed().as_secs_f64();
        if log_every > 0 && ((it + 1) % log_every == 0 || it + 1 == p.iters) {
            let el = t_start.elapsed().as_secs_f64();
            let eta = el / (it + 1) as f64 * (p.iters - it - 1) as f64;
            eprintln!("[lock_solve] it {}/{} {:.1}s (eta {:.0}s) residual {:.4} imbalance {:.4} | contact {:.1}s ({} cells) head {:.1}s extra {:.1}s step {:.1}s build {:.1}s",
                      it + 1, p.iters, el, eta, res, eq, tm[0], ncell_last, tm[1], tm[2], tm[3], tm[4]);
        }
    }
    LockOut { x, r: rs, w, residual: res, imbalance: eq }
}
