//! The Python module: `woven_rs.Sheet`, driven by tools/solvers/cloth/woven.py.
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;

use crate::{Body, Floor, Hinge, Sew, Sheet as Core, Tie, Tri, V3};

fn v3s(a: &PyReadonlyArray2<f64>) -> Vec<V3> {
    let a = a.as_array();
    (0..a.shape()[0]).map(|i| [a[[i, 0]], a[[i, 1]], a[[i, 2]]]).collect()
}

fn idx(a: &PyReadonlyArray1<i64>) -> Vec<usize> {
    a.as_array().iter().map(|&v| v as usize).collect()
}

#[pyclass(unsendable)]
struct Sheet {
    c: Core,
}

#[pymethods]
impl Sheet {
    #[new]
    fn new(x: PyReadonlyArray2<f64>, w: PyReadonlyArray1<f64>) -> Self {
        Sheet { c: Core::new(v3s(&x), w.as_array().to_vec()) }
    }

    /// T [m, 3], dinv [m, 4] (row-major 2x2 inverse of the rest triangle in the grain frame), alpha [m, 4]
    /// (compliance of warp, weft, shear, lock), lock [m] (rad)
    fn add_tris(&mut self, t: PyReadonlyArray2<i64>, dinv: PyReadonlyArray2<f64>, alpha: PyReadonlyArray2<f64>,
                lock: PyReadonlyArray1<f64>) {
        let (t, d, a, l) = (t.as_array(), dinv.as_array(), alpha.as_array(), lock.as_array());
        for k in 0..t.shape()[0] {
            self.c.tris.push(Tri {
                v: [t[[k, 0]] as usize, t[[k, 1]] as usize, t[[k, 2]] as usize],
                dinv: [d[[k, 0]], d[[k, 1]], d[[k, 2]], d[[k, 3]]],
                alpha: [a[[k, 0]], a[[k, 1]], a[[k, 2]], a[[k, 3]]],
                lock: l[k],
            });
        }
    }

    /// H [k, 4]: edge a, b, wings c (triangle a b c), d (triangle b a d); rest signed angle (rad); compliance
    fn add_hinges(&mut self, h: PyReadonlyArray2<i64>, rest: PyReadonlyArray1<f64>, alpha: PyReadonlyArray1<f64>) {
        let (h, r, a) = (h.as_array(), rest.as_array(), alpha.as_array());
        for k in 0..h.shape()[0] {
            self.c.hinges.push(Hinge {
                v: [h[[k, 0]] as usize, h[[k, 1]] as usize, h[[k, 2]] as usize, h[[k, 3]] as usize],
                rest: r[k],
                alpha: a[k],
            });
        }
    }

    fn add_ties(&mut self, i: PyReadonlyArray1<i64>, j: PyReadonlyArray1<i64>, rest: PyReadonlyArray1<f64>,
                alpha: PyReadonlyArray1<f64>, kind: PyReadonlyArray1<i64>) {
        let (i, j, r, a, k) = (idx(&i), idx(&j), rest.as_array(), alpha.as_array(), kind.as_array());
        for m in 0..i.len() {
            self.c.ties.push(Tie { i: i[m], j: j[m], rest: r[m], alpha: a[m], kind: k[m] as u8 });
        }
    }

    fn add_sews(&mut self, a: PyReadonlyArray1<i64>, b0: PyReadonlyArray1<i64>, b1: PyReadonlyArray1<i64>,
                t: PyReadonlyArray1<f64>) {
        let (a, b0, b1, t) = (idx(&a), idx(&b0), idx(&b1), t.as_array());
        for m in 0..a.len() {
            self.c.sews.push(Sew { a: a[m], b0: b0[m], b1: b1[m], t: t[m] });
        }
    }

    /// outer points i kept gap outside inner points j along the inner layer's normals (from tris)
    fn add_floors(&mut self, i: PyReadonlyArray1<i64>, j: PyReadonlyArray1<i64>, gap: PyReadonlyArray1<f64>,
                  tris: PyReadonlyArray2<i64>) {
        let (i, j, g) = (idx(&i), idx(&j), gap.as_array());
        for m in 0..i.len() {
            self.c.floors.push(Floor { i: i[m], j: j[m], gap: g[m] });
        }
        let t = tris.as_array();
        for k in 0..t.shape()[0] {
            self.c.floor_tris.push([t[[k, 0]] as usize, t[[k, 1]] as usize, t[[k, 2]] as usize]);
        }
    }

    fn set_mirror(&mut self, i: PyReadonlyArray1<i64>) {
        self.c.mirror = idx(&i);
    }

    fn set_body(&mut self, p: PyReadonlyArray2<f64>, n: PyReadonlyArray2<f64>, gap: f64, friction: f64, reach: f64) {
        self.c.body = Some(Body::new(v3s(&p), v3s(&n), gap, friction, reach));
    }

    #[pyo3(signature = (gravity, damping, iterations, sew_lo, sew_hi, sew_secs, floor_alpha))]
    #[allow(clippy::too_many_arguments)]
    fn set(&mut self, gravity: [f64; 3], damping: f64, iterations: usize, sew_lo: f64, sew_hi: f64, sew_secs: f64,
           floor_alpha: f64) {
        let s = &mut self.c.s;
        s.gravity = gravity;
        s.damping = damping;
        s.iterations = iterations;
        s.sew_lo = sew_lo;
        s.sew_hi = sew_hi;
        s.sew_secs = sew_secs;
        s.floor_alpha = floor_alpha;
    }

    fn step(&mut self, h: f64, neutral: bool) -> f64 {
        self.c.step(h, neutral)
    }

    #[pyo3(signature = (h, most, tol, damping=None))]
    fn settle(&mut self, h: f64, most: usize, tol: f64, damping: Option<f64>) -> (usize, Vec<f64>) {
        self.c.settle(h, most, tol, damping)
    }

    #[getter]
    fn pos<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.c.x.len();
        let flat: Vec<f64> = self.c.x.iter().flat_map(|v| v.iter().copied()).collect();
        numpy::ndarray::Array2::from_shape_vec((n, 3), flat).unwrap().to_pyarray(py)
    }

    #[setter]
    fn set_pos(&mut self, x: PyReadonlyArray2<f64>) {
        self.c.x = v3s(&x);
        self.c.p = self.c.x.clone();
    }

    /// Move points (held ones: a kinematic boundary) without giving them speed
    fn set_points(&mut self, i: PyReadonlyArray1<i64>, x: PyReadonlyArray2<f64>) {
        let (i, x) = (idx(&i), v3s(&x));
        for (k, &v) in i.iter().enumerate() {
            self.c.x[v] = x[k];
            self.c.p[v] = x[k];
        }
    }

    /// Per triangle: warp stretch, weft stretch, shear angle (rad)
    fn tri_measures<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let m = self.c.tris.len();
        let mut out = Vec::with_capacity(3 * m);
        for t in &self.c.tris {
            let (f1, f2) = self.c.tri_f(t);
            let (l1, l2) = (crate::norm(f1), crate::norm(f2));
            let c = (crate::dot(f1, f2) / (l1 * l2).max(1e-24)).clamp(-1.0, 1.0);
            out.extend_from_slice(&[l1 - 1.0, l2 - 1.0, c.asin()]);
        }
        numpy::ndarray::Array2::from_shape_vec((m, 3), out).unwrap().to_pyarray(py)
    }

    /// Per hinge: the signed dihedral angle (rad), NaN where degenerate; and its gradient [k, 4, 3]
    fn hinge_angles<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let v: Vec<f64> = self.c.hinges.iter().map(|h| self.c.hinge_angle(h.v).map(|r| r.0).unwrap_or(f64::NAN))
            .collect();
        v.to_pyarray(py)
    }

    /// The gradient of one hinge's angle, [4, 3] (for the finite-difference check)
    fn hinge_grad<'py>(&self, py: Python<'py>, k: usize) -> Bound<'py, PyArray2<f64>> {
        let g = self.c.hinge_angle(self.c.hinges[k].v).map(|r| r.1).unwrap_or([[0.0; 3]; 4]);
        let flat: Vec<f64> = g.iter().flat_map(|v| v.iter().copied()).collect();
        numpy::ndarray::Array2::from_shape_vec((4, 3), flat).unwrap().to_pyarray(py)
    }
}

#[pymodule]
fn woven_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Sheet>()?;
    Ok(())
}
