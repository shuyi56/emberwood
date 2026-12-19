//! L-BFGS shared by the blink solvers.
pub type V3 = [f64; 3];

/// L-BFGS with a backtracking Armijo line search; stops on the gradient (gtol) or a flat energy (ftol), as L-BFGS-B
pub fn lbfgs<F: Fn(&[V3], &mut [V3]) -> f64>(fg: F, x: &mut Vec<V3>, m: usize, maxit: usize) -> (f64, usize) { lbfgs_capped(fg, x, m, maxit, f64::INFINITY) }

/// the same with no point moved more than `cap` (mm) in one step: a trust region for energies that are not smooth
/// everywhere (a hinge's dihedral jumps when a triangle passes through zero area, so a long step can tunnel through it)
pub fn lbfgs_capped<F: Fn(&[V3], &mut [V3]) -> f64>(fg: F, x: &mut Vec<V3>, m: usize, maxit: usize, cap: f64) -> (f64, usize) {
    let n = x.len() * 3; let flat = |v: &[V3]| -> Vec<f64> { v.iter().flat_map(|q| q.iter().cloned()).collect() };
    let mut g = vec![[0.0; 3]; x.len()]; let mut f = fg(x, &mut g); let mut gf = flat(&g); let mut xf = flat(x);
    let (mut sh, mut yh, mut rh): (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>) = (vec![], vec![], vec![]);
    let mut it = 0;
    while it < maxit {
        if gf.iter().fold(0.0f64, |a, v| a.max(v.abs())) < 1e-9 { break; }
        let mut q = gf.clone(); let k = sh.len(); let mut al = vec![0.0; k];
        for i in (0..k).rev() { al[i] = rh[i] * sh[i].iter().zip(&q).map(|(a, b)| a * b).sum::<f64>(); for j in 0..n { q[j] -= al[i] * yh[i][j]; } }
        let gam = if k > 0 { sh[k - 1].iter().zip(&yh[k - 1]).map(|(a, b)| a * b).sum::<f64>() / yh[k - 1].iter().map(|a| a * a).sum::<f64>() } else { 1e-3 / gf.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-12) };
        for v in q.iter_mut() { *v *= gam; }
        for i in 0..k { let be = rh[i] * yh[i].iter().zip(&q).map(|(a, b)| a * b).sum::<f64>(); for j in 0..n { q[j] += sh[i][j] * (al[i] - be); } }
        let mut dg: f64 = -q.iter().zip(&gf).map(|(a, b)| a * b).sum::<f64>();
        if dg >= 0.0 { sh.clear(); yh.clear(); rh.clear(); q = gf.iter().map(|v| v * 1e-3).collect(); dg = -q.iter().zip(&gf).map(|(a, b)| a * b).sum::<f64>(); }
        let mx = q.iter().fold(0.0f64, |a, v| a.max(v.abs())); if mx > cap { let k_ = cap / mx; for v in q.iter_mut() { *v *= k_; } dg *= k_; }
        let mut step = 1.0; let mut xn = vec![0.0; n]; let mut gn = vec![[0.0; 3]; x.len()]; let mut fnew;
        loop {
            for j in 0..n { xn[j] = xf[j] - step * q[j]; }
            let xv: Vec<V3> = xn.chunks(3).map(|c| [c[0], c[1], c[2]]).collect(); fnew = fg(&xv, &mut gn);
            if fnew <= f + 1e-4 * step * dg || step < 1e-20 { break; }
            step *= 0.5;
        }
        let gnf = flat(&gn); let s: Vec<f64> = (0..n).map(|j| xn[j] - xf[j]).collect(); let y: Vec<f64> = (0..n).map(|j| gnf[j] - gf[j]).collect();
        let sy: f64 = s.iter().zip(&y).map(|(a, b)| a * b).sum();
        if sy > 1e-16 { if sh.len() == m { sh.remove(0); yh.remove(0); rh.remove(0); } sh.push(s); yh.push(y); rh.push(1.0 / sy); }
        let flat_e = (f - fnew).abs() <= 1e-14 * f.abs().max(fnew.abs()).max(1.0);
        xf = xn; gf = gnf; f = fnew; it += 1;
        if flat_e { break; }
    }
    *x = xf.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    (f, it)
}

