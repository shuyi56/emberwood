//! Projective dynamics for a static sheet of struts on floors (Bouaziz, Martin, Liu, Kavan and Pauly 2014, "Projective
//! Dynamics: Fusing Constraint Projections for Fast Simulation"): each strut's energy 0.5 k (l - l0)^2 / l0 is exactly
//! 0.5 w |(x_p - x_q) - t|^2 with w = k / l0 and t the strut's direction at its own rest length, so the solve alternates a
//! local step (each strut projected to its length, each floor point to its sphere) with a global step whose matrix is
//! the sheet's weighted graph Laplacian: it depends only on the mesh and the stiffnesses, so it is factored once and
//! every iteration is a back-substitution. The stiff tarsus and the soft skin sit in the same matrix, so the contrast
//! between them costs nothing, where L-BFGS crawled through it. Floors enter the matrix only where active (an active set,
//! refactored when it changes), so a floor far from its point does not hold it back.
use crate::lbfgs::V3;

/// a symmetric positive definite matrix in envelope (skyline) form after a reverse Cuthill-McKee ordering
pub struct Sky { perm: Vec<usize>, first: Vec<usize>, start: Vec<usize>, val: Vec<f64> }

pub fn rcm(adj: &[Vec<usize>]) -> Vec<usize> {
    let n = adj.len(); let mut seen = vec![false; n]; let mut order = Vec::with_capacity(n);
    let deg: Vec<usize> = adj.iter().map(|a| a.len()).collect();
    loop {
        let s = match (0..n).filter(|&i| !seen[i]).min_by_key(|&i| deg[i]) { Some(s) => s, None => break };
        let mut q = std::collections::VecDeque::new(); q.push_back(s); seen[s] = true;
        while let Some(v) = q.pop_front() { order.push(v); let mut nb: Vec<usize> = adj[v].iter().cloned().filter(|&u| !seen[u]).collect(); nb.sort_unstable(); nb.dedup(); nb.sort_by_key(|&u| deg[u]); for u in nb { seen[u] = true; q.push_back(u); } }      // (dedup: two struts on one pair (a tie beside a mesh edge) listed a neighbour twice and queued it twice)
    }
    order.reverse(); order
}

impl Sky {
    /// entries (i, j, v) of the lower triangle and diagonal in the original numbering (repeats are summed)
    pub fn factor(n: usize, perm: &[usize], ent: &[(usize, usize, f64)]) -> Sky {
        let mut inv = vec![0; n]; for (k, &p) in perm.iter().enumerate() { inv[p] = k; }
        let mut first: Vec<usize> = (0..n).collect();
        for &(i, j, _) in ent { let (a, b) = (inv[i], inv[j]); let (r, c) = if a >= b { (a, b) } else { (b, a) }; if c < first[r] { first[r] = c; } }
        let mut start = vec![0usize; n + 1]; for r in 0..n { start[r + 1] = start[r] + (r - first[r] + 1); }
        let mut val = vec![0.0; start[n]];
        for &(i, j, v) in ent { let (a, b) = (inv[i], inv[j]); let (r, c) = if a >= b { (a, b) } else { (b, a) }; val[start[r] + c - first[r]] += v; }
        // Cholesky in place, row by row: L[r][c] = (A[r][c] - sum_k L[r][k] L[c][k]) / L[c][c]
        for r in 0..n {
            let fr = first[r];
            for c in fr..=r {
                let fc = first[c]; let k0 = fr.max(fc);
                let mut s = val[start[r] + c - fr];
                let (ro, co) = (start[r] - fr, start[c] - fc);
                for k in k0..c { s -= val[ro + k] * val[co + k]; }
                if c == r { val[ro + r] = s.max(1e-300).sqrt(); } else { val[ro + c] = s / val[co + c]; }
            }
        }
        Sky { perm: perm.to_vec(), first, start, val }
    }
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.perm.len(); let mut y: Vec<f64> = self.perm.iter().map(|&p| b[p]).collect();
        for r in 0..n { let fr = self.first[r]; let ro = self.start[r] - fr; let mut s = y[r]; for k in fr..r { s -= self.val[ro + k] * y[k]; } y[r] = s / self.val[ro + r]; }
        for r in (0..n).rev() { let fr = self.first[r]; let ro = self.start[r] - fr; y[r] /= self.val[ro + r]; let yr = y[r]; for k in fr..r { y[k] -= self.val[ro + k] * yr; } }
        let mut x = vec![0.0; n]; for (k, &p) in self.perm.iter().enumerate() { x[p] = y[k]; } x
    }
}

pub struct SelfC { pub front: Vec<(usize, f64)>, pub on: Vec<(usize, usize, usize, f64)>, pub reach: f64 }      // (the fold on itself: front points (slot, gap) kept gap off the tangent plane of the nearest underside vertex (b, two corners of a face at b, the side's sign), as a projection like the floors: Bouaziz et al. 2014 handle collisions as constraint projections)
pub struct Floors { pub c: V3, pub r: Vec<f64>, pub cornea: Option<(V3, Vec<f64>)>, pub layer: Vec<(usize, usize, f64)>, pub fat: Option<(Vec<V3>, Vec<f64>, Vec<usize>, f64)>, pub selfc: Option<SelfC> }      // (fat: unit directions from the centre and radii of the fat's surface, the slots it floors, and the reach (radians): each of those slots' floor is the fat's radius in its current direction, looked up afresh with the active set)      // (layer: (free slot, vertex under it, gap): a floor that rides on another part of the sheet, its radius that vertex's own plus the gap, read afresh every step)

/// one pose: z (the free points, by slot) relaxed against the struts (p, q, l0, k, slack share) with the others at xs
pub fn solve(z: &mut Vec<V3>, rr: &mut Vec<f64>, xs: &[V3], slot: &[usize], st: &[(usize, usize, f64, f64)], slk: &[f64], fl: &Floors, kfloor: f64, perm: &[usize], maxit: usize, tol: f64) -> (usize, f64) {
    let nf = z.len(); let sub = |a: V3, b: V3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; let nrm = |a: V3| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let mut base: Vec<(usize, usize, f64)> = vec![]; let mut dg = vec![0.0; nf];
    for &(p, q, l0, k) in st { let w = k / l0; let (a, b) = (slot[p], slot[q]); if a != usize::MAX { dg[a] += w; } if b != usize::MAX { dg[b] += w; } if a != usize::MAX && b != usize::MAX { base.push((a.max(b), a.min(b), -w)); } }
    let at = |z: &Vec<V3>, i: usize| if slot[i] != usize::MAX { z[slot[i]] } else { xs[i] };
    *rr = fl.r.clone();
    let fatup = |z: &Vec<V3>, rr: &mut Vec<f64>| { if let Some((fu, fr, fs, reach)) = &fl.fat { let cr_ = reach.cos(); for &k in fs { let d = sub(z[k], fl.c); let l = nrm(d).max(1e-12); let u = [d[0] / l, d[1] / l, d[2] / l];
        let mut best = (-2.0f64, 0.0f64); for (q, w) in fu.iter().enumerate() { let cd = u[0] * w[0] + u[1] * w[1] + u[2] * w[2]; if cd > best.0 { best = (cd, fr[q]); } }
        rr[k] = if best.0 > cr_ { fl.r[k].max(best.1) } else { fl.r[k] }; } } };
    fatup(z, rr);
    let active = |z: &Vec<V3>, rr: &Vec<f64>| -> Vec<u8> { (0..nf).map(|k| { let mut m = 0u8; if nrm(sub(z[k], fl.c)) < rr[k] + 0.05 { m |= 1; } if let Some((cc, cr)) = &fl.cornea { if nrm(sub(z[k], *cc)) < cr[k] + 0.05 { m |= 2; } } m }).collect() };
    let mut lay: Vec<Option<(usize, f64)>> = vec![None; nf]; for &(k, bv, gp) in &fl.layer { lay[k] = Some((bv, gp)); }
    let lrad = |z: &Vec<V3>, k: usize| -> f64 { match lay[k] { Some((bv, gp)) => nrm(sub(at(z, bv), fl.c)) + gp, None => 0.0 } };
    let active = |z: &Vec<V3>, rr: &Vec<f64>| -> Vec<u8> { let mut a = active(z, rr); for k in 0..nf { if lay[k].is_some() && nrm(sub(z[k], fl.c)) < lrad(z, k) + 0.05 { a[k] |= 4; } } a };
    let mut sp: Vec<Option<usize>> = vec![None; fl.selfc.as_ref().map(|s| s.front.len()).unwrap_or(0)];      // (each front point's underside vertex, by index into on)
    let spair = |z: &Vec<V3>, sp: &mut Vec<Option<usize>>| { if let Some(sc) = &fl.selfc { for (q, &(k, _)) in sc.front.iter().enumerate() { let (mut bd, mut bb) = (f64::INFINITY, usize::MAX); for (o, &(b, _, _, _)) in sc.on.iter().enumerate() { let d = sub(z[k], at(z, b)); let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]; if dd < bd { bd = dd; bb = o; } } sp[q] = if bb != usize::MAX && bd.sqrt() < 3.0 * sc.reach { Some(bb) } else { None }; } } };
    let splane = |z: &Vec<V3>, o: usize| -> (V3, V3) { let sc = fl.selfc.as_ref().unwrap(); let (b, n1, n2, sg) = sc.on[o]; let pb = at(z, b); let e1 = sub(at(z, n1), pb); let e2 = sub(at(z, n2), pb); let nn = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]]; let l = nrm(nn).max(1e-12); (pb, [sg * nn[0] / l, sg * nn[1] / l, sg * nn[2] / l]) };
    let sact = |z: &Vec<V3>, sp: &Vec<Option<usize>>, a: &mut Vec<u8>| { if let Some(sc) = &fl.selfc { for (q, &(k, g)) in sc.front.iter().enumerate() { if let Some(o) = sp[q] { let (pb, nb) = splane(z, o); let d = sub(z[k], pb); let sn = d[0] * nb[0] + d[1] * nb[1] + d[2] * nb[2]; let tq = [d[0] - nb[0] * sn, d[1] - nb[1] * sn, d[2] - nb[2] * sn]; if sn < g + 0.05 && sn > g - 2.0 && nrm(tq) < sc.reach { a[k] |= 8; } } } } };
    spair(z, &mut sp);
    let mut act = active(z, rr); sact(z, &sp, &mut act); let mut sky: Option<Sky> = None; let mut it = 0; let mut last = f64::INFINITY;
    while it < maxit {
        if sky.is_none() {
            let mut ent = base.clone(); for k in 0..nf { let a = act[k].count_ones() as f64; ent.push((k, k, dg[k] + kfloor * a + 1e-12)); }
            sky = Some(Sky::factor(nf, perm, &ent));
        }
        let mut b = vec![[0.0f64; 3]; nf];
        for (si, &(p, q, l0, k)) in st.iter().enumerate() {
            let w = k / l0; let d = sub(at(z, p), at(z, q)); let l = nrm(d).max(1e-12); let lo = l0 * (1.0 - slk[si]); let lt = if l > l0 { l0 } else if l < lo { lo } else { l };
            let t = [d[0] * lt / l, d[1] * lt / l, d[2] * lt / l]; let (a, bq) = (slot[p], slot[q]);
            if a != usize::MAX { for c3 in 0..3 { b[a][c3] += w * (t[c3] + if bq == usize::MAX { xs[q][c3] } else { 0.0 }); } }
            if bq != usize::MAX { for c3 in 0..3 { b[bq][c3] += w * (-t[c3] + if a == usize::MAX { xs[p][c3] } else { 0.0 }); } }
        }
        for k in 0..nf {
            if act[k] & 1 != 0 { let d = sub(z[k], fl.c); let l = nrm(d).max(1e-12); let r_ = l.max(rr[k]); for c3 in 0..3 { b[k][c3] += kfloor * (fl.c[c3] + d[c3] * r_ / l); } }
            if act[k] & 2 != 0 { if let Some((cc, cr)) = &fl.cornea { let d = sub(z[k], *cc); let l = nrm(d).max(1e-12); let r_ = l.max(cr[k]); for c3 in 0..3 { b[k][c3] += kfloor * (cc[c3] + d[c3] * r_ / l); } } }
            if act[k] & 4 != 0 { let d = sub(z[k], fl.c); let l = nrm(d).max(1e-12); let r_ = l.max(lrad(z, k)); for c3 in 0..3 { b[k][c3] += kfloor * (fl.c[c3] + d[c3] * r_ / l); } }
            for c3 in 0..3 { b[k][c3] += 1e-12 * z[k][c3]; }
        }
        if let Some(sc) = &fl.selfc { for (q, &(k, g)) in sc.front.iter().enumerate() { if act[k] & 8 == 0 { continue; } if let Some(o) = sp[q] { let (pb, nb) = splane(z, o); let d = sub(z[k], pb); let sn = d[0] * nb[0] + d[1] * nb[1] + d[2] * nb[2]; let lift = (g - sn).max(0.0); for c3 in 0..3 { b[k][c3] += kfloor * (z[k][c3] + lift * nb[c3]); } } } }      // (the front's projection onto the half-space gap above the underside's plane)
        let s = sky.as_ref().unwrap(); let mut mv = 0.0f64; let mut zn = z.clone();
        for c3 in 0..3 { let bb: Vec<f64> = b.iter().map(|v| v[c3]).collect(); let xx = s.solve(&bb); for k in 0..nf { mv = mv.max((xx[k] - z[k][c3]).abs()); zn[k][c3] = xx[k]; } }
        *z = zn; it += 1; last = mv;
        if it % 10 == 0 { fatup(z, rr); spair(z, &mut sp); let mut na = active(z, rr); sact(z, &sp, &mut na); if na != act { act = na; sky = None; } }
        if mv < tol && it > 5 { break; }
    }
    // the floors met exactly at the end: each point under one lifted radially onto it
    for k in 0..nf { let rl = lrad(z, k); if rl > 0.0 { let d = sub(z[k], fl.c); let l = nrm(d); if l < rl { for c3 in 0..3 { z[k][c3] = fl.c[c3] + d[c3] * rl / l; } } } }
    for k in 0..nf { let d = sub(z[k], fl.c); let l = nrm(d); if l < rr[k] { for c3 in 0..3 { z[k][c3] = fl.c[c3] + d[c3] * rr[k] / l; } }
        if let Some((cc, cr)) = &fl.cornea { let d = sub(z[k], *cc); let l = nrm(d); if l < cr[k] { for c3 in 0..3 { z[k][c3] = cc[c3] + d[c3] * cr[k] / l; } } } }
    (it, last)
}
