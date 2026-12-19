//! The body: a surface given as samples and outward normals (fabric.py's MeshBody with planes=1), on a uniform grid.
//! A point nearer than gap in front of the nearest sample's plane is set out to gap along its normal; its slide along
//! the surface is cut by Coulomb friction (a slide shorter than friction times the push is stopped outright).
use crate::{add, dot, norm, scale, sub, V3};

pub struct Body {
    pub p: Vec<V3>,
    pub n: Vec<V3>,
    pub gap: f64,
    pub friction: f64,
    pub reach: f64,
    cell: f64,
    lo: V3,
    dims: [usize; 3],
    start: Vec<u32>,  // cell k's samples are items[start[k]..start[k + 1]] (a flat voxel grid, counting sort)
    items: Vec<u32>,
}

impl Body {
    /// reach: the search radius, and the grid's cell (the nearest sample is looked for in the 27 cells round a point,
    /// so a sample within reach is always found).
    pub fn new(p: Vec<V3>, n: Vec<V3>, gap: f64, friction: f64, reach: f64) -> Self {
        let cell = reach.max(1e-6);
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for q in &p {
            for a in 0..3 {
                lo[a] = lo[a].min(q[a]);
                hi[a] = hi[a].max(q[a]);
            }
        }
        let dims = [0, 1, 2].map(|a| (((hi[a] - lo[a]) / cell).floor() as usize) + 1);
        let ncell = dims[0] * dims[1] * dims[2];
        let mut count = vec![0u32; ncell + 1];
        let cells: Vec<usize> = p.iter().map(|q| Self::cell_of(*q, lo, cell, dims).unwrap()).collect();
        for &c in &cells {
            count[c + 1] += 1;
        }
        for k in 0..ncell {
            count[k + 1] += count[k];
        }
        let mut fill = count.clone();
        let mut items = vec![0u32; p.len()];
        for (k, &c) in cells.iter().enumerate() {
            items[fill[c] as usize] = k as u32;
            fill[c] += 1;
        }
        let n = n.into_iter().map(|v| { let l = norm(v).max(1e-12); scale(v, 1.0 / l) }).collect();
        Body { p, n, gap, friction, reach, cell, lo, dims, start: count, items }
    }

    #[inline]
    fn cell_of(q: V3, lo: V3, cell: f64, dims: [usize; 3]) -> Option<usize> {
        let mut ix = [0usize; 3];
        for a in 0..3 {
            let f = ((q[a] - lo[a]) / cell).floor();
            if f < 0.0 || f >= dims[a] as f64 {
                return None;
            }
            ix[a] = f as usize;
        }
        Some((ix[0] * dims[1] + ix[1]) * dims[2] + ix[2])
    }

    /// The nearest sample within reach.
    pub fn nearest(&self, q: V3) -> Option<usize> {
        let f = [0, 1, 2].map(|a| ((q[a] - self.lo[a]) / self.cell).floor() as i64);
        let mut best = None;
        let mut bd = self.reach * self.reach;
        for i in f[0] - 1..=f[0] + 1 {
            if i < 0 || i >= self.dims[0] as i64 { continue; }
            for j in f[1] - 1..=f[1] + 1 {
                if j < 0 || j >= self.dims[1] as i64 { continue; }
                for k in f[2] - 1..=f[2] + 1 {
                    if k < 0 || k >= self.dims[2] as i64 { continue; }
                    let c = (i as usize * self.dims[1] + j as usize) * self.dims[2] + k as usize;
                    for &s in &self.items[self.start[c] as usize..self.start[c + 1] as usize] {
                        let d = sub(q, self.p[s as usize]);
                        let dd = dot(d, d);
                        if dd < bd {
                            bd = dd;
                            best = Some(s as usize);
                        }
                    }
                }
            }
        }
        best
    }

    pub fn collide(&self, x: &mut [V3], pv: &mut [V3], w: &[f64], neutral: bool) {
        for i in 0..x.len() {
            if w[i] == 0.0 {
                continue;
            }
            let j = match self.nearest(x[i]) { Some(j) => j, None => continue };
            let nr = self.n[j];
            let depth = dot(sub(x[i], self.p[j]), nr);
            if depth >= self.gap {
                continue;
            }
            let push = scale(nr, self.gap - depth);
            let mut q = add(x[i], push);
            if neutral {
                pv[i] = add(pv[i], push);
            }
            let nl = norm(push);
            if self.friction > 0.0 && nl > 1e-12 {
                let mut sv = sub(q, pv[i]);
                sv = sub(sv, scale(nr, dot(sv, nr)));
                let sl = norm(sv);
                let hold = self.friction * nl;
                let kk = if sl <= hold { 1.0 } else { hold / sl.max(1e-12) };
                q = sub(q, scale(sv, kk));
            }
            x[i] = q;
            if neutral {
                let vn = dot(sub(x[i], pv[i]), nr);
                if vn < 0.0 {
                    pv[i] = add(pv[i], scale(nr, vn));
                }
            }
        }
    }
}
