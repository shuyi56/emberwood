//! A bounding volume hierarchy over boxes (binned surface-area heuristic, Wald 2007, "On fast construction of
//! SAH-based bounding volume hierarchies"), for both the triangles and the fibre segments.

#[derive(Clone, Copy)]
pub struct Node {
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    pub first: u32, // leaf: first primitive in `order`; inner: left child (right = left + 1)
    pub count: u32, // 0 for an inner node
}

pub struct Bvh {
    pub nodes: Vec<Node>,
    pub order: Vec<u32>,
}

const BINS: usize = 12;
const LEAF: usize = 4;

fn area(lo: &[f32; 3], hi: &[f32; 3]) -> f32 {
    let d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    if d[0] < 0.0 {
        return 0.0;
    }
    2.0 * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0])
}

fn grow(lo: &mut [f32; 3], hi: &mut [f32; 3], blo: &[f32; 3], bhi: &[f32; 3]) {
    for k in 0..3 {
        lo[k] = lo[k].min(blo[k]);
        hi[k] = hi[k].max(bhi[k]);
    }
}

const EMPTY_LO: [f32; 3] = [f32::MAX; 3];
const EMPTY_HI: [f32; 3] = [f32::MIN; 3];

impl Bvh {
    pub fn build(boxes: &[([f32; 3], [f32; 3])]) -> Bvh {
        let n = boxes.len();
        let cen: Vec<[f32; 3]> = boxes
            .iter()
            .map(|(l, h)| [0.5 * (l[0] + h[0]), 0.5 * (l[1] + h[1]), 0.5 * (l[2] + h[2])])
            .collect();
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut nodes = Vec::with_capacity(2 * n / LEAF + 2);
        nodes.push(Node { lo: EMPTY_LO, hi: EMPTY_HI, first: 0, count: 0 });
        let mut stack = vec![(0usize, 0usize, n)];
        while let Some((ni, s, e)) = stack.pop() {
            let (mut lo, mut hi) = (EMPTY_LO, EMPTY_HI);
            let (mut clo, mut chi) = (EMPTY_LO, EMPTY_HI);
            for &i in &order[s..e] {
                let b = &boxes[i as usize];
                grow(&mut lo, &mut hi, &b.0, &b.1);
                let c = &cen[i as usize];
                grow(&mut clo, &mut chi, c, c);
            }
            nodes[ni].lo = lo;
            nodes[ni].hi = hi;
            let cnt = e - s;
            if cnt <= LEAF {
                nodes[ni].first = s as u32;
                nodes[ni].count = cnt as u32;
                continue;
            }
            // binned SAH on each axis
            let mut best = (f32::MAX, 0usize, 0usize);
            for ax in 0..3 {
                let ext = chi[ax] - clo[ax];
                if ext <= 1e-12 {
                    continue;
                }
                let mut bl = [(EMPTY_LO, EMPTY_HI, 0usize); BINS];
                for &i in &order[s..e] {
                    let c = cen[i as usize][ax];
                    let k = (((c - clo[ax]) / ext) * BINS as f32).min(BINS as f32 - 1.0) as usize;
                    let b = &boxes[i as usize];
                    grow(&mut bl[k].0, &mut bl[k].1, &b.0, &b.1);
                    bl[k].2 += 1;
                }
                let mut right = [(0.0f32, 0usize); BINS];
                let (mut rlo, mut rhi, mut rc) = (EMPTY_LO, EMPTY_HI, 0);
                for k in (1..BINS).rev() {
                    grow(&mut rlo, &mut rhi, &bl[k].0, &bl[k].1);
                    rc += bl[k].2;
                    right[k] = (area(&rlo, &rhi), rc);
                }
                let (mut llo, mut lhi, mut lc) = (EMPTY_LO, EMPTY_HI, 0);
                for k in 0..BINS - 1 {
                    grow(&mut llo, &mut lhi, &bl[k].0, &bl[k].1);
                    lc += bl[k].2;
                    let (ra, rcn) = right[k + 1];
                    if lc == 0 || rcn == 0 {
                        continue;
                    }
                    let cost = area(&llo, &lhi) * lc as f32 + ra * rcn as f32;
                    if cost < best.0 {
                        best = (cost, ax, k);
                    }
                }
            }
            let mid = if best.0 < f32::MAX {
                let (ax, k) = (best.1, best.2);
                let ext = chi[ax] - clo[ax];
                let slice = &mut order[s..e];
                let mut i = 0;
                let mut j = slice.len();
                while i < j {
                    let c = cen[slice[i] as usize][ax];
                    let b = (((c - clo[ax]) / ext) * BINS as f32).min(BINS as f32 - 1.0) as usize;
                    if b <= k {
                        i += 1;
                    } else {
                        j -= 1;
                        slice.swap(i, j);
                    }
                }
                s + i
            } else {
                s + cnt / 2
            };
            let mid = if mid == s || mid == e { s + cnt / 2 } else { mid };
            let l = nodes.len();
            nodes.push(Node { lo: EMPTY_LO, hi: EMPTY_HI, first: 0, count: 0 });
            nodes.push(Node { lo: EMPTY_LO, hi: EMPTY_HI, first: 0, count: 0 });
            nodes[ni].first = l as u32;
            nodes[ni].count = 0;
            stack.push((l, s, mid));
            stack.push((l + 1, mid, e));
        }
        Bvh { nodes, order }
    }

    #[inline]
    fn slab(nd: &Node, o: &[f32; 3], inv: &[f32; 3], tmax: f32) -> Option<f32> {
        let mut t0 = 0.0f32;
        let mut t1 = tmax;
        for k in 0..3 {
            let a = (nd.lo[k] - o[k]) * inv[k];
            let b = (nd.hi[k] - o[k]) * inv[k];
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        if t0 <= t1 { Some(t0) } else { None }
    }

    /// closest hit: `hit(prim, tmax)` returns the hit distance if closer than tmax; returns (t, prim)
    pub fn trace<F: FnMut(u32, f64) -> Option<f64>>(&self, o: [f64; 3], d: [f64; 3], tmax: f64, any: bool, mut hit: F) -> Option<(f64, u32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let of = [o[0] as f32, o[1] as f32, o[2] as f32];
        let inv = [1.0 / d[0] as f32, 1.0 / d[1] as f32, 1.0 / d[2] as f32];
        let mut best: Option<(f64, u32)> = None;
        let mut tm = tmax;
        let mut stack = [0u32; 128];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;
        while sp > 0 {
            sp -= 1;
            let nd = &self.nodes[stack[sp] as usize];
            if Self::slab(nd, &of, &inv, (tm as f32) * 1.0001 + 1e-4).is_none() {
                continue;
            }
            if nd.count > 0 {
                for k in nd.first..nd.first + nd.count {
                    let p = self.order[k as usize];
                    if let Some(t) = hit(p, tm) {
                        if t < tm {
                            tm = t;
                            best = Some((t, p));
                            if any {
                                return best;
                            }
                        }
                    }
                }
            } else {
                let l = nd.first as usize;
                let tl = Self::slab(&self.nodes[l], &of, &inv, tm as f32 * 1.0001 + 1e-4);
                let tr = Self::slab(&self.nodes[l + 1], &of, &inv, tm as f32 * 1.0001 + 1e-4);
                match (tl, tr) {
                    (Some(a), Some(b)) => {
                        if a < b {
                            stack[sp] = (l + 1) as u32;
                            stack[sp + 1] = l as u32;
                        } else {
                            stack[sp] = l as u32;
                            stack[sp + 1] = (l + 1) as u32;
                        }
                        sp += 2;
                    }
                    (Some(_), None) => {
                        stack[sp] = l as u32;
                        sp += 1;
                    }
                    (None, Some(_)) => {
                        stack[sp] = (l + 1) as u32;
                        sp += 1;
                    }
                    _ => {}
                }
            }
        }
        best
    }
}
