//! Triangles in a bounding volume hierarchy: binned surface-area heuristic (Wald 2007), iterative traversal,
//! Moller-Trumbore intersection. The nodes can be written to and read from disk (a stage cache).

use crate::vec::{v3, V3};

#[derive(Clone, Copy)]
pub struct Node {
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    /// leaf: first triangle; inner: right child (the left child is the next node)
    pub index: u32,
    /// triangles in a leaf, 0 for an inner node
    pub count: u32,
}

pub struct Bvh {
    pub nodes: Vec<Node>,
    /// triangle order after the build
    pub order: Vec<u32>,
}

#[derive(Clone, Copy)]
pub struct Hit {
    pub t: f64,
    pub tri: u32,
    pub u: f64,
    pub v: f64,
}

pub struct Tris {
    pub p0: Vec<V3>,
    pub e1: Vec<V3>,
    pub e2: Vec<V3>,
}

impl Tris {
    pub fn new(v: &[V3], f: &[[u32; 3]]) -> Tris {
        let mut t = Tris { p0: vec![], e1: vec![], e2: vec![] };
        for tri in f {
            let a = v[tri[0] as usize];
            t.p0.push(a);
            t.e1.push(v[tri[1] as usize] - a);
            t.e2.push(v[tri[2] as usize] - a);
        }
        t
    }
    #[inline]
    pub fn hit(&self, i: usize, o: V3, d: V3, tmax: f64) -> Option<(f64, f64, f64)> {
        let (e1, e2) = (self.e1[i], self.e2[i]);
        let p = d.cross(e2);
        let det = e1.dot(p);
        if det.abs() < 1e-14 {
            return None;
        }
        let inv = 1.0 / det;
        let s = o - self.p0[i];
        let u = s.dot(p) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = d.dot(q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = e2.dot(q) * inv;
        if t > 1e-7 && t < tmax {
            Some((t, u, v))
        } else {
            None
        }
    }
}

fn bound(tris: &Tris, i: usize) -> (V3, V3) {
    let a = tris.p0[i];
    let b = a + tris.e1[i];
    let c = a + tris.e2[i];
    (a.min(b).min(c), a.max(b).max(c))
}

fn area(lo: V3, hi: V3) -> f64 {
    let d = (hi - lo).max(v3(0.0, 0.0, 0.0));
    d.x * d.y + d.y * d.z + d.z * d.x
}

impl Bvh {
    pub fn build(tris: &Tris) -> Bvh {
        let n = tris.p0.len();
        let bb: Vec<(V3, V3)> = (0..n).map(|i| bound(tris, i)).collect();
        let cen: Vec<V3> = bb.iter().map(|(l, h)| (*l + *h) * 0.5).collect();
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut nodes = Vec::with_capacity(2 * n / 2 + 1);
        Self::split(&bb, &cen, &mut order, 0, n, &mut nodes);
        Bvh { nodes, order }
    }

    fn split(bb: &[(V3, V3)], cen: &[V3], order: &mut [u32], s: usize, e: usize, nodes: &mut Vec<Node>) -> usize {
        let mut lo = v3(f64::MAX, f64::MAX, f64::MAX);
        let mut hi = -lo;
        let mut clo = lo;
        let mut chi = hi;
        for &i in &order[s..e] {
            lo = lo.min(bb[i as usize].0);
            hi = hi.max(bb[i as usize].1);
            clo = clo.min(cen[i as usize]);
            chi = chi.max(cen[i as usize]);
        }
        let me = nodes.len();
        nodes.push(Node { lo: [lo.x as f32, lo.y as f32, lo.z as f32], hi: [hi.x as f32, hi.y as f32, hi.z as f32], index: s as u32, count: (e - s) as u32 });
        let n = e - s;
        if n <= 4 {
            return me;
        }
        // binned SAH over the longest centroid axis
        let ext = chi - clo;
        let ax = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
        if ext[ax] < 1e-12 {
            return me;
        }
        const NB: usize = 16;
        let mut bl = [(v3(f64::MAX, f64::MAX, f64::MAX), v3(-f64::MAX, -f64::MAX, -f64::MAX)); NB];
        let mut bc = [0usize; NB];
        let bin = |c: V3| (((c[ax] - clo[ax]) / ext[ax] * NB as f64) as usize).min(NB - 1);
        for &i in &order[s..e] {
            let b = bin(cen[i as usize]);
            bc[b] += 1;
            bl[b].0 = bl[b].0.min(bb[i as usize].0);
            bl[b].1 = bl[b].1.max(bb[i as usize].1);
        }
        let mut best = (f64::MAX, 0usize);
        for k in 1..NB {
            let (mut l0, mut h0, mut c0) = (v3(f64::MAX, f64::MAX, f64::MAX), v3(-f64::MAX, -f64::MAX, -f64::MAX), 0);
            for b in 0..k {
                if bc[b] > 0 {
                    l0 = l0.min(bl[b].0);
                    h0 = h0.max(bl[b].1);
                    c0 += bc[b];
                }
            }
            let (mut l1, mut h1, mut c1) = (v3(f64::MAX, f64::MAX, f64::MAX), v3(-f64::MAX, -f64::MAX, -f64::MAX), 0);
            for b in k..NB {
                if bc[b] > 0 {
                    l1 = l1.min(bl[b].0);
                    h1 = h1.max(bl[b].1);
                    c1 += bc[b];
                }
            }
            if c0 == 0 || c1 == 0 {
                continue;
            }
            let cost = area(l0, h0) * c0 as f64 + area(l1, h1) * c1 as f64;
            if cost < best.0 {
                best = (cost, k);
            }
        }
        if best.0 >= area(lo, hi) * n as f64 {
            if n <= 16 {
                return me;
            }
        }
        let k = if best.0 == f64::MAX { NB / 2 } else { best.1 };
        let sl = &mut order[s..e];
        let mut m = 0;
        for i in 0..sl.len() {
            if bin(cen[sl[i] as usize]) < k {
                sl.swap(i, m);
                m += 1;
            }
        }
        if m == 0 || m == n {
            m = n / 2;
            sl.sort_by(|a, b| cen[*a as usize][ax].partial_cmp(&cen[*b as usize][ax]).unwrap());
        }
        Self::split(bb, cen, order, s, s + m, nodes);
        let r = Self::split(bb, cen, order, s + m, e, nodes);
        nodes[me].index = r as u32;
        nodes[me].count = 0;
        me
    }

    /// the ray's entry into a node's box, in f32 (the boxes are f32): t = (box - origin) * inv. The direction's
    /// components are kept off zero (inv finite), so no 0 * inf turns into NaN or a false miss
    #[inline(always)]
    fn slab(nd: &Node, o: &[f32; 3], inv: &[f32; 3], tmax: f32) -> Option<f32> {
        let tx0 = (nd.lo[0] - o[0]) * inv[0];
        let tx1 = (nd.hi[0] - o[0]) * inv[0];
        let ty0 = (nd.lo[1] - o[1]) * inv[1];
        let ty1 = (nd.hi[1] - o[1]) * inv[1];
        let tz0 = (nd.lo[2] - o[2]) * inv[2];
        let tz1 = (nd.hi[2] - o[2]) * inv[2];
        let t0 = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(0.0);
        let t1 = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(tmax);
        if t0 <= t1 * 1.00001 + 1e-6 { Some(t0) } else { None }
    }

    /// the triangles laid out in the tree's order (`trace` reads them so: a leaf's triangles sit side by side)
    pub fn ordered(&self, v: &[V3], f: &[[u32; 3]]) -> Tris {
        let g: Vec<[u32; 3]> = self.order.iter().map(|&i| f[i as usize]).collect();
        Tris::new(v, &g)
    }

    /// nearest hit before tmax; `any` stops at the first one (shadow rays). `tris` in the tree's order (`ordered`);
    /// the hit's `tri` is the triangle's index in the original list
    pub fn trace(&self, tris: &Tris, o: V3, d: V3, tmax: f64, any: bool) -> Option<Hit> {
        let nz = |c: f64| if c.abs() < 1e-12 { if c < 0.0 { -1e-12 } else { 1e-12 } } else { c };
        let inv = [(1.0 / nz(d.x)) as f32, (1.0 / nz(d.y)) as f32, (1.0 / nz(d.z)) as f32];
        let oi = [o.x as f32, o.y as f32, o.z as f32];
        let mut best: Option<Hit> = None;
        let mut tm = tmax;
        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 0;
        if Self::slab(&self.nodes[0], &oi, &inv, tm.min(1e30) as f32).is_none() {
            return None;
        }
        let mut cur = 0u32;
        loop {
            let nd = &self.nodes[cur as usize];
            if nd.count > 0 {
                for k in nd.index..nd.index + nd.count {
                    if let Some((t, u, v)) = tris.hit(k as usize, o, d, tm) {
                        tm = t;
                        best = Some(Hit { t, tri: self.order[k as usize], u, v });
                        if any {
                            return best;
                        }
                    }
                }
            } else {
                let (l, r) = (cur + 1, nd.index);
                let tmf = tm.min(1e30) as f32;
                let tl = Self::slab(&self.nodes[l as usize], &oi, &inv, tmf);
                let tr = Self::slab(&self.nodes[r as usize], &oi, &inv, tmf);
                match (tl, tr) {
                    (Some(a), Some(b)) => {
                        let (near, far, tf) = if a <= b { (l, r, b) } else { (r, l, a) };
                        stack[sp] = (far, tf);
                        sp += 1;
                        cur = near;
                        continue;
                    }
                    (Some(_), None) => {
                        cur = l;
                        continue;
                    }
                    (None, Some(_)) => {
                        cur = r;
                        continue;
                    }
                    _ => {}
                }
            }
            // pop the next node still nearer than the best hit
            loop {
                if sp == 0 {
                    return best;
                }
                sp -= 1;
                if (stack[sp].1 as f64) <= tm * 1.00001 + 1e-6 {
                    cur = stack[sp].0;
                    break;
                }
            }
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(8 + self.nodes.len() * 32 + self.order.len() * 4);
        b.extend((self.nodes.len() as u32).to_le_bytes());
        b.extend((self.order.len() as u32).to_le_bytes());
        for n in &self.nodes {
            for x in n.lo.iter().chain(n.hi.iter()) {
                b.extend(x.to_le_bytes());
            }
            b.extend(n.index.to_le_bytes());
            b.extend(n.count.to_le_bytes());
        }
        for o in &self.order {
            b.extend(o.to_le_bytes());
        }
        b
    }

    pub fn from_bytes(b: &[u8]) -> Option<Bvh> {
        let rd = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let rf = |i: usize| f32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        if b.len() < 8 {
            return None;
        }
        let (nn, no) = (rd(0) as usize, rd(4) as usize);
        if b.len() != 8 + nn * 32 + no * 4 {
            return None;
        }
        let mut nodes = Vec::with_capacity(nn);
        for k in 0..nn {
            let i = 8 + k * 32;
            nodes.push(Node { lo: [rf(i), rf(i + 4), rf(i + 8)], hi: [rf(i + 12), rf(i + 16), rf(i + 20)], index: rd(i + 24), count: rd(i + 28) });
        }
        let order = (0..no).map(|k| rd(8 + nn * 32 + k * 4)).collect();
        Some(Bvh { nodes, order })
    }
}
