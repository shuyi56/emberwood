//! Strain-capped quadric edge collapse for the toile form.
//!
//! Garland & Heckbert 1997 ("Surface simplification using quadric error metrics", SIGGRAPH): every vertex carries
//! Q = sum of p p^T over the planes of its faces (area weighted); collapsing (a, b) costs v^T (Qa + Qb) v at the v that
//! minimises it, and the cheapest edge goes first. Two changes for the form:
//! - the strain map is a hard cap, not a budget: a collapse is refused when any edge it leaves at the new vertex is
//!   longer than h at either end (h = sqrt(2 eps / |K|), toile_form.strain_lod), so the vertex count falls out of the strain
//!   map instead of being picked;
//! - boundary edges (the neck, skirt and arm cuts) get a stiff plane through the edge, normal to the face, so the
//!   openings keep their outline (Garland & Heckbert sec. 5, "preserving boundaries"); an interior vertex that
//!   collapses onto the opening goes to the opening's vertex, so the cut never leaves its plane.
//! Collapses that flip a face (new normal against old below 0.2) or break the link condition are refused.
//!
//! stdin, little endian: u64 nv, u64 nf, f64 v[nv*3], f64 h[nv], u32 f[nf*3]
//! stdout: u64 nv, u64 nf, f64 v[nv*3], u32 f[nf*3], f64 cost[nv] (the quadric error at each kept vertex, m^2)
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::io::{Read, Write};

type Q = [f64; 10]; // symmetric 4x4: a2 ab ac ad b2 bc bd c2 cd d2

fn q_plane(n: [f64; 3], d: f64, w: f64) -> Q {
    let (a, b, c) = (n[0], n[1], n[2]);
    [a * a * w, a * b * w, a * c * w, a * d * w, b * b * w, b * c * w, b * d * w, c * c * w, c * d * w, d * d * w]
}
fn q_add(x: &Q, y: &Q) -> Q {
    let mut r = [0.0; 10];
    for i in 0..10 { r[i] = x[i] + y[i]; }
    r
}
fn q_eval(q: &Q, p: [f64; 3]) -> f64 {
    let (x, y, z) = (p[0], p[1], p[2]);
    q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x + q[4] * y * y + 2.0 * q[5] * y * z
        + 2.0 * q[6] * y + q[7] * z * z + 2.0 * q[8] * z + q[9]
}
fn q_opt(q: &Q) -> Option<[f64; 3]> {
    let m = [[q[0], q[1], q[2]], [q[1], q[4], q[5]], [q[2], q[5], q[7]]];
    let r = [-q[3], -q[6], -q[8]];
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let scale = (q[0] + q[4] + q[7]).powi(3).max(1e-300);
    if det.abs() < 1e-9 * scale { return None; }
    let mut out = [0.0; 3];
    for k in 0..3 {
        let mut mk = m;
        for i in 0..3 { mk[i][k] = r[i]; }
        let dk = mk[0][0] * (mk[1][1] * mk[2][2] - mk[1][2] * mk[2][1]) - mk[0][1] * (mk[1][0] * mk[2][2] - mk[1][2] * mk[2][0])
            + mk[0][2] * (mk[1][0] * mk[2][1] - mk[1][1] * mk[2][0]);
        out[k] = dk / det;
    }
    Some(out)
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn norm(a: [f64; 3]) -> f64 { dot(a, a).sqrt() }

#[derive(PartialEq)]
struct Cand { cost: f64, a: usize, b: usize, stamp: u64 }
impl Eq for Cand {}
impl Ord for Cand { fn cmp(&self, o: &Self) -> Ordering { o.cost.partial_cmp(&self.cost).unwrap_or(Ordering::Equal) } }
impl PartialOrd for Cand { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }

struct M {
    v: Vec<[f64; 3]>, h: Vec<f64>, q: Vec<Q>, f: Vec<[usize; 3]>, falive: Vec<bool>,
    vf: Vec<Vec<usize>>, valive: Vec<bool>, stamp: Vec<u64>,
}

impl M {
    fn neighbours(&self, i: usize) -> Vec<usize> {
        let mut n: Vec<usize> = Vec::new();
        for &fi in &self.vf[i] {
            if !self.falive[fi] { continue; }
            for &j in &self.f[fi] { if j != i { n.push(j); } }
        }
        n.sort_unstable(); n.dedup(); n
    }
    fn edge_faces(&self, a: usize, b: usize) -> usize {
        self.vf[a].iter().filter(|&&fi| self.falive[fi] && self.f[fi].contains(&b)).count()
    }
    fn is_boundary_v(&self, i: usize) -> bool {
        self.neighbours(i).iter().any(|&j| self.edge_faces(i, j) == 1)
    }
    /// The best position and its cost, or None if the collapse is refused.
    fn evaluate(&self, a: usize, b: usize) -> Option<([f64; 3], f64)> {
        // link condition: the common neighbours of a and b are exactly the apexes of the faces on the edge
        let na = self.neighbours(a); let nb = self.neighbours(b);
        let common = na.iter().filter(|x| nb.binary_search(x).is_ok()).count();
        let ef = self.edge_faces(a, b);
        if common != ef { return None; }
        // two boundary vertices joined by an interior edge would pinch the opening
        let (ba, bb) = (self.is_boundary_v(a), self.is_boundary_v(b));
        if ef == 2 && ba && bb { return None; }
        let q = q_add(&self.q[a], &self.q[b]);
        let mid = [(self.v[a][0] + self.v[b][0]) / 2.0, (self.v[a][1] + self.v[b][1]) / 2.0, (self.v[a][2] + self.v[b][2]) / 2.0];
        // an interior vertex joining the opening goes to the opening's vertex: the cut stays where it was
        let mut cands = if ba != bb { vec![if ba { self.v[a] } else { self.v[b] }] } else { vec![self.v[a], self.v[b], mid] };
        if ba == bb { if let Some(p) = q_opt(&q) {
            // keep the optimum near the edge; far off it means an ill-conditioned (flat) quadric
            let el = norm(sub(self.v[a], self.v[b]));
            if norm(sub(p, mid)) < 2.0 * el { cands.insert(0, p); }
        } }
        let cap = self.h[a].min(self.h[b]);
        let mut best: Option<([f64; 3], f64)> = None;
        'c: for p in cands {
            // the strain cap: every edge left at p no longer than h
            for &j in na.iter().chain(nb.iter()) {
                if j == a || j == b { continue; }
                if norm(sub(self.v[j], p)) > cap.min(self.h[j]) { continue 'c; }
            }
            // no face may flip or fold
            for &x in &[a, b] {
                for &fi in &self.vf[x] {
                    if !self.falive[fi] { continue; }
                    let t = self.f[fi];
                    if t.contains(&a) && t.contains(&b) { continue; }
                    let old = cross(sub(self.v[t[1]], self.v[t[0]]), sub(self.v[t[2]], self.v[t[0]]));
                    let mut pp = [self.v[t[0]], self.v[t[1]], self.v[t[2]]];
                    for k in 0..3 { if t[k] == x { pp[k] = p; } }
                    let new = cross(sub(pp[1], pp[0]), sub(pp[2], pp[0]));
                    let (lo, ln) = (norm(old), norm(new));
                    if ln < 1e-14 || dot(old, new) < 0.2 * lo * ln { continue 'c; }
                }
            }
            let c = q_eval(&q, p).max(0.0);
            if best.map_or(true, |(_, bc)| c < bc) { best = Some((p, c)); }
        }
        best
    }
}

fn rd<T: Copy>(buf: &[u8], off: &mut usize, n: usize, f: impl Fn(&[u8]) -> T, sz: usize) -> Vec<T> {
    let out = (0..n).map(|i| f(&buf[*off + i * sz..*off + (i + 1) * sz])).collect();
    *off += n * sz; out
}

fn main() {
    let mut buf = Vec::new();
    std::io::stdin().read_to_end(&mut buf).unwrap();
    let mut off = 0;
    let hd = rd(&buf, &mut off, 2, |b| u64::from_le_bytes(b.try_into().unwrap()), 8);
    let (nv, nf) = (hd[0] as usize, hd[1] as usize);
    let vf64 = rd(&buf, &mut off, nv * 3, |b| f64::from_le_bytes(b.try_into().unwrap()), 8);
    let h = rd(&buf, &mut off, nv, |b| f64::from_le_bytes(b.try_into().unwrap()), 8);
    let fu = rd(&buf, &mut off, nf * 3, |b| u32::from_le_bytes(b.try_into().unwrap()) as usize, 4);
    let v: Vec<[f64; 3]> = (0..nv).map(|i| [vf64[3 * i], vf64[3 * i + 1], vf64[3 * i + 2]]).collect();
    let f: Vec<[usize; 3]> = (0..nf).map(|i| [fu[3 * i], fu[3 * i + 1], fu[3 * i + 2]]).collect();
    let mut m = M { q: vec![[0.0; 10]; nv], vf: vec![Vec::new(); nv], valive: vec![true; nv], falive: vec![true; nf],
                    stamp: vec![0; nv], v, h, f };
    for (fi, t) in m.f.iter().enumerate() {
        let n = cross(sub(m.v[t[1]], m.v[t[0]]), sub(m.v[t[2]], m.v[t[0]]));
        let a2 = norm(n);
        if a2 < 1e-18 { continue; }
        let nn = [n[0] / a2, n[1] / a2, n[2] / a2];
        let k = q_plane(nn, -dot(nn, m.v[t[0]]), a2 / 2.0);
        for &i in t { m.q[i] = q_add(&m.q[i], &k); m.vf[i].push(fi); }
    }
    // boundary planes: through the edge, normal to the face, weighted 1e4 x its length^2
    for (fi, t) in m.f.clone().iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if m.edge_faces(a, b) != 1 { continue; }
            let n = cross(sub(m.v[t[1]], m.v[t[0]]), sub(m.v[t[2]], m.v[t[0]]));
            let e = sub(m.v[b], m.v[a]);
            let mut p = cross(e, n);
            let pl = norm(p);
            if pl < 1e-18 { continue; }
            p = [p[0] / pl, p[1] / pl, p[2] / pl];
            let w = 1.0e4 * dot(e, e);
            let kq = q_plane(p, -dot(p, m.v[a]), w);
            m.q[a] = q_add(&m.q[a], &kq); m.q[b] = q_add(&m.q[b], &kq);
            let _ = fi;
        }
    }
    let mut heap = BinaryHeap::new();
    for t in &m.f {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if a < b { if let Some((_, c)) = m.evaluate(a, b) { heap.push(Cand { cost: c, a, b, stamp: 0 }); } }
        }
    }
    while let Some(c) = heap.pop() {
        let (a, b) = (c.a, c.b);
        if !m.valive[a] || !m.valive[b] { continue; }
        if c.stamp != m.stamp[a].max(m.stamp[b]) { continue; }
        if m.edge_faces(a, b) == 0 { continue; }
        let Some((p, _)) = m.evaluate(a, b) else { continue };
        // collapse b into a (a takes b's place on the opening when only b was on it)
        m.v[a] = p; m.q[a] = q_add(&m.q[a], &m.q[b]); m.h[a] = m.h[a].min(m.h[b]);
        let fb = std::mem::take(&mut m.vf[b]);
        for fi in fb {
            if !m.falive[fi] { continue; }
            if m.f[fi].contains(&a) { m.falive[fi] = false; continue; }
            for k in 0..3 { if m.f[fi][k] == b { m.f[fi][k] = a; } }
            m.vf[a].push(fi);
        }
        m.vf[a].retain(|&fi| m.falive[fi]);
        m.valive[b] = false;
        let ring = m.neighbours(a);
        let s = c.stamp.max(m.stamp[a]) + 1;
        m.stamp[a] = s;
        for &j in &ring { m.stamp[j] = m.stamp[j].max(s); }
        for &j in &ring {
            // every edge around the ring may have changed its link or cap
            for jj in m.neighbours(j) {
                let (x, y) = if j < jj { (j, jj) } else { (jj, j) };
                if let Some((_, cc)) = m.evaluate(x, y) {
                    heap.push(Cand { cost: cc, a: x, b: y, stamp: m.stamp[x].max(m.stamp[y]) });
                }
            }
        }
    }
    let mut remap = vec![usize::MAX; nv];
    let mut ov = Vec::new(); let mut oc = Vec::new();
    for i in 0..nv {
        if m.valive[i] && !m.vf[i].is_empty() {
            remap[i] = ov.len(); ov.push(m.v[i]); oc.push(q_eval(&m.q[i], m.v[i]).max(0.0));
        }
    }
    let of: Vec<[usize; 3]> = m.f.iter().zip(&m.falive).filter(|(_, &al)| al).map(|(t, _)| [remap[t[0]], remap[t[1]], remap[t[2]]]).collect();
    let mut out = Vec::new();
    out.extend((ov.len() as u64).to_le_bytes()); out.extend((of.len() as u64).to_le_bytes());
    for p in &ov { for k in 0..3 { out.extend(p[k].to_le_bytes()); } }
    for t in &of { for k in 0..3 { out.extend((t[k] as u32).to_le_bytes()); } }
    for c in &oc { out.extend(c.to_le_bytes()); }
    std::io::stdout().write_all(&out).unwrap();
}
