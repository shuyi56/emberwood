//! The Python module: `face_rs.Spd(n, indptr, indices)`, `.factor(data)`, `.solve(b)`, and
//! `face_rs.rays_parallel(V, F, origins, direction, first)`.
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(name = "Spd", unsendable)]
struct PySpd {
    inner: crate::Spd,
}

#[pymethods]
impl PySpd {
    /// the pattern of an n x n symmetric matrix in CSC (scipy's indptr and indices, rows sorted)
    #[new]
    fn new(n: usize, indptr: PyReadonlyArray1<'_, i64>, indices: PyReadonlyArray1<'_, i64>) -> PyResult<Self> {
        let cp: Vec<usize> = indptr.as_array().iter().map(|&x| x as usize).collect();
        let ri: Vec<usize> = indices.as_array().iter().map(|&x| x as usize).collect();
        let inner = crate::Spd::analyse(n, cp, ri).map_err(PyValueError::new_err)?;
        Ok(PySpd { inner })
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.n()
    }

    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    /// the values, in the pattern's order
    fn factor(&mut self, py: Python<'_>, data: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let v: Vec<f64> = data.as_array().iter().copied().collect();
        py.detach(|| self.inner.factor(&v)).map_err(PyValueError::new_err)
    }

    /// b: (n,) or (n, k); returns x of the same shape
    fn solve<'py>(&self, py: Python<'py>, b: PyReadonlyArrayDyn<'py, f64>) -> PyResult<Bound<'py, PyAny>> {
        let sh = b.shape().to_vec();
        let a = b.as_array();
        let n = self.inner.n();
        if sh.is_empty() || sh[0] != n || sh.len() > 2 {
            return Err(PyValueError::new_err("b must be (n,) or (n, k)"));
        }
        let k = if sh.len() == 2 { sh[1] } else { 1 };
        let mut cm = vec![0.0; n * k];      // column-major
        if sh.len() == 1 {
            for i in 0..n { cm[i] = a[[i]]; }
        } else {
            for i in 0..n { for j in 0..k { cm[j * n + i] = a[[i, j]]; } }
        }
        py.detach(|| self.inner.solve(&mut cm, k)).map_err(PyValueError::new_err)?;
        if sh.len() == 1 {
            Ok(cm.into_pyarray(py).into_any())
        } else {
            let mut rm = vec![0.0; n * k];
            for i in 0..n { for j in 0..k { rm[i * k + j] = cm[j * n + i]; } }
            Ok(numpy::ndarray::Array2::from_shape_vec((n, k), rm).unwrap().into_pyarray(py).into_any())
        }
    }
}

/// a mesh binned for rays along one direction, kept for many casts: Caster(V, F, direction).cast(origins, first)
#[pyclass(name = "Caster")]
struct PyCaster {
    g: crate::RayGrid,
}

#[pymethods]
impl PyCaster {
    #[new]
    fn new(py: Python<'_>, v: PyReadonlyArray2<'_, f64>, f: PyReadonlyArray2<'_, i64>, direction: PyReadonlyArray1<'_, f64>) -> PyResult<Self> {
        let (va, fa, da) = (v.as_array(), f.as_array(), direction.as_array());
        if va.shape()[1] != 3 || fa.shape()[1] != 3 || da.len() != 3 {
            return Err(PyValueError::new_err("V (n,3), F (m,3), direction (3,)"));
        }
        let nv = va.shape()[0];
        let vv: Vec<[f64; 3]> = va.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
        let mut ff: Vec<[usize; 3]> = Vec::with_capacity(fa.shape()[0]);
        for r in fa.rows() {
            if r.iter().any(|&i| i < 0 || i as usize >= nv) { return Err(PyValueError::new_err("a face index is out of range")); }
            ff.push([r[0] as usize, r[1] as usize, r[2] as usize]);
        }
        let d = [da[0], da[1], da[2]];
        Ok(PyCaster { g: py.detach(|| crate::RayGrid::new(vv, ff, d)) })
    }

    /// (locations (h, 3), ray index (h,), triangle index (h,))
    #[pyo3(signature = (origins, first=false))]
    fn cast<'py>(&self, py: Python<'py>, origins: PyReadonlyArray2<'py, f64>, first: bool)
        -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
        let oa = origins.as_array();
        if oa.shape()[1] != 3 { return Err(PyValueError::new_err("origins (k,3)")); }
        let oo: Vec<[f64; 3]> = oa.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
        let hits = py.detach(|| self.g.cast(&oo, first));
        Ok(hits_out(py, hits))
    }
}

fn hits_out<'py>(py: Python<'py>, hits: Vec<(usize, usize, [f64; 3])>) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>) {
    let h = hits.len();
    let mut loc = Vec::with_capacity(h * 3);
    let (mut ri, mut ti) = (Vec::with_capacity(h), Vec::with_capacity(h));
    for (r, t, x) in hits { loc.extend_from_slice(&x); ri.push(r as i64); ti.push(t as i64); }
    (numpy::ndarray::Array2::from_shape_vec((h, 3), loc).unwrap().into_pyarray(py), ri.into_pyarray(py), ti.into_pyarray(py))
}

/// every hit of parallel rays: returns (locations (h, 3), ray index (h,), triangle index (h,)), like trimesh's
/// ray.intersects_location with all rays along one direction
#[pyfunction]
#[pyo3(signature = (v, f, origins, direction, first=false))]
fn rays_parallel<'py>(
    py: Python<'py>, v: PyReadonlyArray2<'py, f64>, f: PyReadonlyArray2<'py, i64>, origins: PyReadonlyArray2<'py, f64>,
    direction: PyReadonlyArray1<'py, f64>, first: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let (va, fa, oa, da) = (v.as_array(), f.as_array(), origins.as_array(), direction.as_array());
    if va.shape()[1] != 3 || fa.shape()[1] != 3 || oa.shape()[1] != 3 || da.len() != 3 {
        return Err(PyValueError::new_err("V (n,3), F (m,3), origins (k,3), direction (3,)"));
    }
    let nv = va.shape()[0];
    let vv: Vec<[f64; 3]> = va.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
    let mut ff: Vec<[usize; 3]> = Vec::with_capacity(fa.shape()[0]);
    for r in fa.rows() {
        let t = [r[0], r[1], r[2]];
        if t.iter().any(|&i| i < 0 || i as usize >= nv) {
            return Err(PyValueError::new_err("a face index is out of range"));
        }
        ff.push([t[0] as usize, t[1] as usize, t[2] as usize]);
    }
    let oo: Vec<[f64; 3]> = oa.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
    let d = [da[0], da[1], da[2]];
    let hits = py.detach(|| crate::rays_parallel(&vv, &ff, &oo, d, first));
    let h = hits.len();
    let mut loc = Vec::with_capacity(h * 3);
    let (mut ri, mut ti) = (Vec::with_capacity(h), Vec::with_capacity(h));
    for (r, t, x) in hits {
        loc.extend_from_slice(&x);
        ri.push(r as i64);
        ti.push(t as i64);
    }
    Ok((numpy::ndarray::Array2::from_shape_vec((h, 3), loc).unwrap().into_pyarray(py), ri.into_pyarray(py), ti.into_pyarray(py)))
}

fn v3(a: &numpy::ndarray::ArrayView2<'_, f64>) -> Vec<[f64; 3]> {
    a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect()
}

/// face_planes.form's quadratic fits: c0 per point of `pts`, NaN where the fit is rank-deficient (fit those in numpy)
#[pyfunction]
fn mls_quadric<'py>(py: Python<'py>, v: PyReadonlyArray2<'py, f64>, n: PyReadonlyArray2<'py, f64>, pts: PyReadonlyArray1<'py, i64>,
                    ptr: PyReadonlyArray1<'py, i64>, idx: PyReadonlyArray1<'py, i64>, reach: f64, facing: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (vv, nn) = (v3(&v.as_array()), v3(&n.as_array()));
    let us = |a: PyReadonlyArray1<'py, i64>| a.as_array().iter().map(|&x| x as usize).collect::<Vec<_>>();
    let (pp, pt, ix) = (us(pts), us(ptr), us(idx));
    if pt.len() != pp.len() + 1 || ix.iter().any(|&j| j >= vv.len()) || pp.iter().any(|&j| j >= vv.len()) { return Err(PyValueError::new_err("bad neighbour lists")); }
    Ok(py.detach(|| crate::mls_quadric(&vv, &nn, &pp, &pt, &ix, reach, facing)).into_pyarray(py))
}

/// face_planes.ride's spread: the Gaussian-weighted mean of val over each point's neighbours
#[pyfunction]
fn gauss_mean<'py>(py: Python<'py>, v: PyReadonlyArray2<'py, f64>, val: PyReadonlyArray1<'py, f64>, pts: PyReadonlyArray1<'py, i64>,
                   ptr: PyReadonlyArray1<'py, i64>, idx: PyReadonlyArray1<'py, i64>, reach: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let vv = v3(&v.as_array());
    let va: Vec<f64> = val.as_array().iter().copied().collect();
    let us = |a: PyReadonlyArray1<'py, i64>| a.as_array().iter().map(|&x| x as usize).collect::<Vec<_>>();
    let (pp, pt, ix) = (us(pts), us(ptr), us(idx));
    if pt.len() != pp.len() + 1 || ix.iter().any(|&j| j >= vv.len() || j >= va.len()) || pp.iter().any(|&j| j >= vv.len()) { return Err(PyValueError::new_err("bad neighbour lists")); }
    Ok(py.detach(|| crate::gauss_mean(&vv, &va, &pp, &pt, &ix, reach)).into_pyarray(py))
}

#[pymodule]
fn face_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySpd>()?;
    m.add_class::<PyCaster>()?;
    m.add_function(wrap_pyfunction!(rays_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(mls_quadric, m)?)?;
    m.add_function(wrap_pyfunction!(gauss_mean, m)?)?;
    Ok(())
}
