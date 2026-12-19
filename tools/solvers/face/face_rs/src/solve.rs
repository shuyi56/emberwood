//! face_solve.py's solve in Rust: the cotangent Laplacian and lumped mass ([`cotan`]), and the one solve for the
//! displacement ([`face_solve`]): the lids' core fixed, x and y by the data term plus lam times the displacement's
//! bilaplacian energy, z with the goals faded inside the midface region, the ligaments as tension-only ties (an active
//! set) and each fat pad's volume held by a Lagrange multiplier (its pressure). The same formulation, order and
//! constants as face_solve.main (Sorkine et al. 2004; Botsch and Sorkine 2008; the anatomy and its sources are in
//! face_solve.py's docstrings). Python computes the targets and weights (heightmaps, the tie curves) and stays the
//! reference (`FACE_BACKEND=python`).
use crate::Spd;
use std::collections::BTreeMap;

pub type V3 = [f64; 3];

/// face_solve.cotan: (L as CSR rows (col, value) sorted by column, positive semidefinite; the lumped area mass)
pub fn cotan(v: &[V3], f: &[[usize; 3]]) -> (Vec<Vec<(usize, f64)>>, Vec<f64>) {
    let n = v.len();
    let mut w: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n];
    let mut a = vec![0.0; n];
    let sub = |p: V3, q: V3| [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
    let cr = |p: V3, q: V3| [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
    let nm = |p: V3| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let area: Vec<f64> = f.iter().map(|t| 0.5 * nm(cr(sub(v[t[1]], v[t[0]]), sub(v[t[2]], v[t[0]])))).collect();
    for k in 0..3 {
        for (fi, t) in f.iter().enumerate() {
            let (i, j, o) = (t[(k + 1) % 3], t[(k + 2) % 3], t[k]);
            let (u, q) = (sub(v[i], v[o]), sub(v[j], v[o]));
            let c = (0.5 * (u[0] * q[0] + u[1] * q[1] + u[2] * q[2]) / nm(cr(u, q)).max(1e-12)).clamp(-5.0, 5.0);
            *w[i].entry(j).or_insert(0.0) += c;
            *w[j].entry(i).or_insert(0.0) += c;
            a[o] += area[fi] / 3.0;
        }
    }
    let l = w.into_iter().enumerate().map(|(i, row)| {
        let s: f64 = row.values().sum();
        let mut r: Vec<(usize, f64)> = row.into_iter().map(|(j, x)| (j, -x)).collect();
        match r.binary_search_by(|e| e.0.cmp(&i)) { Ok(p) => r[p].1 += s, Err(p) => r.insert(p, (i, s)) }
        r
    }).collect();
    (l, a.into_iter().map(|x| x.max(1e-6)).collect())
}

pub struct Out { pub d: Vec<V3>, pub mu: Vec<f64>, pub changes: Vec<usize>, pub ties_active: usize }

/// Solve A x = b for a small dense A (partial pivoting).
fn dense_solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap()).unwrap();
        a.swap(c, p); b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n { a[r][k] -= f * a[c][k]; }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for c in (0..n).rev() { let s: f64 = (c + 1..n).map(|k| a[c][k] * x[k]).sum(); x[c] = (b[c] - s) / a[c][c]; }
    x
}

/// face_solve.main's solve. `l`: the Laplacian's rows (from [`cotan`]); per point: used, lid, w, t (target
/// displacement), r (the base), su (the midface region's share), kt, zt (the ties); `pads` (one row of n per pad) and
/// gv (their volume changes); lam, goal_cut.
#[allow(clippy::too_many_arguments)]
pub fn face_solve(l: &[Vec<(usize, f64)>], m: &[f64], used: &[bool], lid: &[f64], w: &[f64], t: &[V3], r: &[V3], su: &[f64],
                  pads: &[Vec<f64>], kt: &[f64], zt: &[f64], gv: &[f64], lam: f64, goal_cut: f64) -> Out {
    let n = m.len();
    let u: Vec<usize> = (0..n).filter(|&i| used[i]).collect();
    let nu = u.len();
    let mut pos = vec![usize::MAX; n];
    for (a, &i) in u.iter().enumerate() { pos[i] = a; }
    // Lu = L[u][:, u] (rows in u's order)
    let lu: Vec<Vec<(usize, f64)>> = u.iter().map(|&i| l[i].iter().filter(|e| pos[e.0] != usize::MAX).map(|e| (pos[e.0], e.1)).collect()).collect();
    let mu_: Vec<f64> = u.iter().map(|&i| m[i]).collect();
    // Bi = lam Lu' diag(1/Mu) Lu (Lu symmetric)
    let mut bi: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nu];
    for k in 0..nu {
        let s = lam / mu_[k];
        for &(i, li) in &lu[k] { for &(j, lj) in &lu[k] { *bi[i].entry(j).or_insert(0.0) += s * li * lj; } }
    }
    let fx: Vec<bool> = u.iter().map(|&i| lid[i] > 0.999).collect();
    let mut fpos = vec![usize::MAX; nu];
    let fr: Vec<usize> = (0..nu).filter(|&a| !fx[a]).collect();
    for (b, &a) in fr.iter().enumerate() { fpos[a] = b; }
    let nf = fr.len();
    // Aff's pattern (Bi restricted to the free points, with every diagonal) and where each diagonal sits
    let mut col_ptr = vec![0usize; nf + 1];
    let mut row_idx = vec![];
    let mut bvals = vec![];
    let mut diag = vec![0usize; nf];
    for (b, &a) in fr.iter().enumerate() {
        let mut row = bi[a].clone();
        row.entry(a).or_insert(0.0);
        for (j, x) in row { if fpos[j] != usize::MAX { if j == a { diag[b] = row_idx.len(); } row_idx.push(fpos[j]); bvals.push(x); } }
        col_ptr[b + 1] = row_idx.len();
    }
    let mut spd = Spd::analyse(nf, col_ptr, row_idx).expect("face_solve pattern");
    // Afc @ x[fx], from Bi's free-to-fixed entries (the diagonal never couples a free point to a fixed one)
    let afc = |x: &dyn Fn(usize) -> f64| -> Vec<f64> {
        fr.iter().map(|&a| bi[a].iter().filter(|(j, _)| fx[**j]).map(|(j, v)| v * x(*j)).sum()).collect()
    };
    let tu: Vec<V3> = u.iter().map(|&i| t[i]).collect();
    let wu: Vec<f64> = u.iter().map(|&i| w[i]).collect();
    let mut d: Vec<V3> = t.to_vec();
    let factor = |spd: &mut Spd, dg: &dyn Fn(usize) -> f64| {
        let mut v = bvals.clone();
        for (b, &a) in fr.iter().enumerate() { v[diag[b]] += dg(a); }
        spd.factor(&v).expect("face_solve: not positive definite");
    };
    factor(&mut spd, &|a| mu_[a] * wu[a]);
    for c in 0..2 {
        let ac = afc(&|j| tu[j][c]);
        let mut rhs: Vec<f64> = fr.iter().enumerate().map(|(b, &a)| mu_[a] * wu[a] * tu[a][c] - ac[b]).collect();
        spd.solve(&mut rhs, 1).unwrap();
        for (b, &a) in fr.iter().enumerate() { d[u[a]][c] = rhs[b]; }
    }
    // depth
    let suu: Vec<f64> = u.iter().map(|&i| su[i]).collect();
    let wz: Vec<f64> = (0..nu).map(|a| wu[a] * (1.0 - suu[a]) + goal_cut * suu[a]).collect();
    let rz: Vec<f64> = u.iter().map(|&i| r[i][2]).collect();
    let lrz: Vec<f64> = lu.iter().map(|row| row.iter().map(|&(j, x)| x * rz[j]).sum()).collect();
    let inner: Vec<f64> = (0..nu).map(|a| suu[a] * lrz[a] / mu_[a]).collect();
    let bz: Vec<f64> = (0..nu).map(|a| mu_[a] * wz[a] * tu[a][2] - lam * lu[a].iter().map(|&(j, x)| x * inner[j]).sum::<f64>()).collect();
    let np = pads.len();
    let cm: Vec<Vec<f64>> = pads.iter().map(|pd| u.iter().map(|&i| pd[i] * m[i]).collect()).collect();
    let ktu: Vec<f64> = u.iter().map(|&i| kt[i] * m[i]).collect();
    let ztu: Vec<f64> = (0..nu).map(|a| zt[u[a]] - rz[a]).collect();
    let mut act: Vec<bool> = (0..nu).map(|a| ktu[a] > 0.0 && rz[a] + tu[a][2] > zt[u[a]]).collect();
    let mut hist = vec![];
    let mut mu = vec![0.0; np];
    let mut dzu: Vec<f64> = tu.iter().map(|q| q[2]).collect();
    let afz = afc(&|j| tu[j][2]);
    for _ in 0..8 {
        factor(&mut spd, &|a| mu_[a] * wz[a] + if act[a] { ktu[a] } else { 0.0 });
        let mut d0: Vec<f64> = fr.iter().enumerate().map(|(b, &a)| bz[a] + if act[a] { ktu[a] * ztu[a] } else { 0.0 } - afz[b]).collect();
        spd.solve(&mut d0, 1).unwrap();
        let dz: Vec<f64> = if np > 0 {
            let mut y: Vec<f64> = (0..np).flat_map(|p_| fr.iter().map(move |&a| (p_, a))).map(|(p_, a)| cm[p_][a]).collect();
            spd.solve(&mut y, np).unwrap();
            let sm: Vec<Vec<f64>> = (0..np).map(|i| (0..np).map(|j| fr.iter().enumerate().map(|(b, &a)| cm[i][a] * y[j * nf + b]).sum()).collect()).collect();
            let rhs: Vec<f64> = (0..np).map(|i| {
                let cd: f64 = fr.iter().enumerate().map(|(b, &a)| cm[i][a] * d0[b]).sum();
                let cx: f64 = (0..nu).filter(|&a| fx[a]).map(|a| cm[i][a] * tu[a][2]).sum();
                cd - (gv[i] - cx)
            }).collect();
            mu = dense_solve(sm, rhs);
            (0..nf).map(|b| d0[b] - (0..np).map(|j| y[j * nf + b] * mu[j]).sum::<f64>()).collect()
        } else { d0 };
        dzu = tu.iter().map(|q| q[2]).collect();
        for (b, &a) in fr.iter().enumerate() { dzu[a] = dz[b]; }
        let new: Vec<bool> = (0..nu).map(|a| ktu[a] > 0.0 && rz[a] + dzu[a] > zt[u[a]] - 1e-3).collect();
        hist.push((0..nu).filter(|&a| new[a] != act[a]).count());
        if new == act { break; }
        act = new;
    }
    for a in 0..nu { d[u[a]][2] = dzu[a]; }
    Out { d, mu, changes: hist, ties_active: act.iter().filter(|&&x| x).count() }
}
