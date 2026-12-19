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

fn pr_of(d: &Bound<'_, pyo3::types::PyDict>) -> PyResult<crate::eye::Pr> {
    let mut pr = crate::eye::Pr::new();
    for (k, v) in d.iter() {
        let k: String = k.extract()?;
        if let Ok(x) = v.extract::<f64>() { pr.insert(k, x); }      // (strings and the like key nothing, as in Python)
    }
    Ok(pr)
}
fn arr2<'py>(py: Python<'py>, v: Vec<f64>, cols: usize) -> Bound<'py, PyAny> {
    let n = v.len() / cols;
    numpy::ndarray::Array2::from_shape_vec((n, cols), v).unwrap().into_pyarray(py).into_any()
}
fn tris(fa: &numpy::ndarray::ArrayView2<'_, i64>, nv: usize) -> PyResult<Vec<[usize; 3]>> {
    let mut ff = Vec::with_capacity(fa.shape()[0]);
    for r in fa.rows() {
        if r.iter().any(|&i| i < 0 || i as usize >= nv) { return Err(PyValueError::new_err("a face index is out of range")); }
        ff.push([r[0] as usize, r[1] as usize, r[2] as usize]);
    }
    Ok(ff)
}

/// eye_region.build's mould path in Rust (src/eye.rs): the head V (n,3) and faces F, the eyeball E (moved and turned),
/// its centre c and radius r, the side, the parameters, and the cache folder (or None). Returns a dict.
#[pyfunction]
#[pyo3(signature = (v, f, e, c, r, side, pr, cache=None))]
fn eye_build<'py>(py: Python<'py>, v: PyReadonlyArray2<'py, f64>, f: PyReadonlyArray2<'py, i64>, e: PyReadonlyArray2<'py, f64>,
                  c: PyReadonlyArray1<'py, f64>, r: f64, side: f64, pr: &Bound<'py, pyo3::types::PyDict>, cache: Option<String>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use pyo3::types::PyDict;
    let (vv, ee) = (v3(&v.as_array()), v3(&e.as_array()));
    let ff = tris(&f.as_array(), vv.len())?;
    let ca = c.as_array();
    let cc = [ca[0], ca[1], ca[2]];
    let prm = pr_of(pr)?;
    let cdir = cache.map(std::path::PathBuf::from);
    let b = py.detach(|| {
        let inp = crate::eye::Input { v: &vv, f: &ff, e: &ee, c: cc, r, side, pr: &prm };
        crate::eye::build(&inp, cdir.as_deref())
    });
    let d = PyDict::new(py);
    let fl = |x: &[[f64; 3]]| x.iter().flat_map(|q| q.iter().copied()).collect::<Vec<f64>>();
    d.set_item("V", arr2(py, fl(&b.arm.v), 3))?;
    d.set_item("G", numpy::ndarray::Array3::from_shape_vec((b.nr, crate::eye::k::NTH, 3), fl(&b.g)).unwrap().into_pyarray(py))?;
    d.set_item("nR", b.nr)?;
    d.set_item("Kr", b.arm.kr)?;
    let a = &b.arm;
    let cd = PyDict::new(py);
    for (n, x) in [("th", &a.cols.th), ("rho0", &a.cols.rho0), ("wu", &a.cols.wu), ("tip", &a.cols.tip), ("nasal", &a.cols.nasal), ("show", &a.cols.show), ("rf", &a.cols.rf), ("hol", &a.cols.hol), ("rim", &a.cols.rim), ("zc", &a.cols.zc)] {
        cd.set_item(n, x.clone().into_pyarray(py))?;
    }
    cd.set_item("a_en", a.cols.a_en)?; cd.set_item("a_ex", a.cols.a_ex)?;
    d.set_item("C", cd)?;
    for (n, x) in [("rhoE", &a.rho_e), ("Wb", &a.wb), ("zR", &a.zr), ("Trim", &a.trim), ("zlacus", &a.zlacus), ("zfloor", &a.zfloor)] { d.set_item(n, x.clone().into_pyarray(py))?; }
    d.set_item("Mrim", arr2(py, fl(&a.mrim), 3))?;
    d.set_item("G0", arr2(py, fl(&a.g0), 3))?;
    d.set_item("cornea", a.cornea)?;
    d.set_item("bump_cb", a.bump_cb.clone().into_pyarray(py))?;
    if let Some(cr) = &a.car {
        let k = PyDict::new(py);
        k.set_item("c", cr.c.to_vec())?; k.set_item("e", cr.e.to_vec())?; k.set_item("v", cr.v.to_vec())?; k.set_item("ax", cr.ax.to_vec())?;
        k.set_item("span", cr.span)?; k.set_item("gap", cr.gap)?;
        d.set_item("car", k)?;
    } else { d.set_item("car", py.None())?; }
    let info = PyDict::new(py);
    for (k, x) in a.info.iter().chain(b.info.iter()) { info.set_item(k, *x)?; }
    d.set_item("info", info)?;
    let secs = pyo3::types::PyList::empty(py);
    for s in &b.sections { let q = PyDict::new(py); for (k, x) in s { q.set_item(k, *x)?; } secs.append(q)?; }
    d.set_item("sections", secs)?;
    d.set_item("sheet_rows", b.sheet_rows)?;
    match &b.arm.pocket {
        Some((r0, cr)) => { let k = PyDict::new(py); k.set_item("r0", *r0)?; k.set_item("n", crate::eye::k::POCKET_ROWS)?; k.set_item("crease", cr.clone())?; d.set_item("pocket", k)?; }
        None => { d.set_item("pocket", py.None())?; }
    }
    let t = PyDict::new(py);
    for (k, x) in &b.timings { t.set_item(k, *x)?; }
    d.set_item("seconds", t)?;
    let ca_ = PyDict::new(py);
    for (k, x) in &b.cached { ca_.set_item(k, *x)?; }
    d.set_item("cached", ca_)?;
    Ok(d)
}

/// eye_region's pure curves, for the checks: outline(pr) -> (angles, rho); columns(pr, r, cornea) -> dict;
/// surf(a, rho0, zc, r) per element -> (rho, z, nr, nz)
#[pyfunction]
fn eye_outline<'py>(py: Python<'py>, pr: &Bound<'py, pyo3::types::PyDict>) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (a, r) = crate::eye::outline(&pr_of(pr)?);
    Ok((a.into_pyarray(py), r.into_pyarray(py)))
}
#[pyfunction]
fn eye_columns<'py>(py: Python<'py>, pr: &Bound<'py, pyo3::types::PyDict>, r: f64, cornea: f64) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let c = crate::eye::columns(&pr_of(pr)?, r, cornea);
    let d = pyo3::types::PyDict::new(py);
    for (n, x) in [("th", c.th), ("rho0", c.rho0), ("wu", c.wu), ("tip", c.tip), ("nasal", c.nasal), ("show", c.show), ("rf", c.rf), ("hol", c.hol), ("rim", c.rim), ("zc", c.zc)] { d.set_item(n, x.into_pyarray(py))?; }
    d.set_item("a_en", c.a_en)?; d.set_item("a_ex", c.a_ex)?;
    Ok(d)
}
#[pyfunction]
fn eye_surf<'py>(py: Python<'py>, a: PyReadonlyArray1<'py, f64>, rho0: PyReadonlyArray1<'py, f64>, zc: PyReadonlyArray1<'py, f64>, r: f64) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (a, b, z) = (a.as_array(), rho0.as_array(), zc.as_array());
    let mut out = vec![];
    for i in 0..a.len() { let q = crate::eye::surf(a[i], b[i], z[i], r); out.extend_from_slice(&[q.0, q.1, q.2, q.3]); }
    Ok(numpy::ndarray::Array2::from_shape_vec((a.len(), 4), out).unwrap().into_pyarray(py))
}
/// the parameter names the Rust eye build reads (every `pr, "name"` in eye.rs and lining.rs), so the caller can warn
/// about a key the Rust path would silently ignore
#[pyfunction]
fn eye_keys() -> Vec<String> {
    let mut out = std::collections::BTreeSet::new();
    for src in [crate::eye::SOURCE, crate::lining::SOURCE] {
        for part in src.split("pr, \"").skip(1) { if let Some(e) = part.find('"') { let k = &part[..e]; if !k.is_empty() && k.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '_') { out.insert(k.to_string()); } } }
    }
    out.into_iter().collect()
}
/// the constants the Rust port uses, by their Python names (the test compares them with the Python modules)
#[pyfunction]
fn eye_constants<'py>(py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use crate::eye::k::*;
    let d = pyo3::types::PyDict::new(py);
    for (n, x) in [("NTH", NTH as f64), ("MARGIN", MARGIN), ("FILM", FILM), ("KEEP_IN_RANGE", KEEP_IN_RANGE), ("RIM_UP_FOLLOW", RIM_UP_FOLLOW), ("FACE_BLEND", FACE_BLEND),
                   ("BLEND_SIDE", BLEND_SIDE), ("NOSE_KEEP", NOSE_KEEP), ("BLEND", BLEND), ("LACUS_ROUND", LACUS_ROUND), ("LACUS_BEHIND_CREST", LACUS_BEHIND_CREST), ("LIG_K", LIG_K),
                   ("LIG_MID", LIG_MID), ("BEND_LEN", BEND_LEN), ("BROW_AHEAD", BROW_AHEAD), ("CORNER_ROUND", CORNER_ROUND), ("MENISCUS", MENISCUS), ("SLEEVE_LAP", SLEEVE_LAP),
                   ("SLEEVE_TUCK", SLEEVE_TUCK), ("SLEEVE_ROWS", SLEEVE_ROWS as f64), ("CAR_STAND", CAR_STAND), ("CAR_SHARE", CAR_SHARE), ("CAR_HALF", CAR_HALF), ("PLICA_FOLD", PLICA_FOLD),
                   ("PLICA_W", PLICA_W), ("PLICA_HALF", PLICA_HALF), ("PLICA_STAND", PLICA_STAND), ("PLICA_POCKET", PLICA_POCKET), ("LAC_LEN", LAC_LEN), ("PAPILLA_H", PAPILLA_H), ("PAPILLA_R", PAPILLA_R), ("RIDGE_FLOOR", RIDGE_FLOOR),
                   ("CARVE_DEPTH", CARVE_DEPTH), ("CARVE_ROWS", CARVE_ROWS), ("TENDON_DEG", TENDON_DEG), ("IRIS_R", IRIS_R), ("LIG_NOSE", LIG_NOSE), ("LIG_ROWS", LIG_ROWS),
                   ("PLATE_K", PLATE_K), ("PLATE_K0", PLATE_K0), ("SHEET_K", SHEET_K), ("ROW_STEP", ROW_STEP)] {
        d.set_item(n, x)?;
    }
    let eh = pyo3::types::PyDict::new(py);
    for (n, a, lo, hi) in crate::eye::EH_PARAMS.iter() { eh.set_item(*n, (*a, *lo, *hi))?; }
    d.set_item("EH_PARAMS", eh)?;
    Ok(d)
}

/// face_solve.cotan: (indptr, indices, data) of L in CSR, and the mass M
#[pyfunction]
fn cotan<'py>(py: Python<'py>, v: PyReadonlyArray2<'py, f64>, f: PyReadonlyArray2<'py, i64>)
    -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let vv = v3(&v.as_array());
    let ff = tris(&f.as_array(), vv.len())?;
    let (l, m) = py.detach(|| crate::solve::cotan(&vv, &ff));
    let mut ip = vec![0i64]; let mut ix = vec![]; let mut dv = vec![];
    for row in &l { for &(j, x) in row { ix.push(j as i64); dv.push(x); } ip.push(ix.len() as i64); }
    Ok((ip.into_pyarray(py), ix.into_pyarray(py), dv.into_pyarray(py), m.into_pyarray(py)))
}

/// face_solve.main's solve: L given in CSR (indptr, indices, data; symmetric). Returns (d (n,3), mu, changes, ties_active)
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn face_solve<'py>(py: Python<'py>, indptr: PyReadonlyArray1<'py, i64>, indices: PyReadonlyArray1<'py, i64>, data: PyReadonlyArray1<'py, f64>,
                   m: PyReadonlyArray1<'py, f64>, used: PyReadonlyArray1<'py, bool>, lid: PyReadonlyArray1<'py, f64>, w: PyReadonlyArray1<'py, f64>,
                   t: PyReadonlyArray2<'py, f64>, r: PyReadonlyArray2<'py, f64>, su: PyReadonlyArray1<'py, f64>, pads: PyReadonlyArray2<'py, f64>,
                   kt: PyReadonlyArray1<'py, f64>, zt: PyReadonlyArray1<'py, f64>, gv: PyReadonlyArray1<'py, f64>, lam: f64, goal_cut: f64)
    -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray1<f64>>, Vec<usize>, usize)> {
    let v1 = |a: PyReadonlyArray1<'py, f64>| a.as_array().to_vec();
    let (ip, ix, dv) = (indptr.as_array().to_vec(), indices.as_array().to_vec(), data.as_array().to_vec());
    let n = ip.len() - 1;
    let l: Vec<Vec<(usize, f64)>> = (0..n).map(|i| (ip[i] as usize..ip[i + 1] as usize).map(|k| (ix[k] as usize, dv[k])).collect()).collect();
    let (mm, uu, ld, ww, ss, kk, zz, gg) = (v1(m), used.as_array().to_vec(), v1(lid), v1(w), v1(su), v1(kt), v1(zt), v1(gv));
    let (tt, rr) = (v3(&t.as_array()), v3(&r.as_array()));
    let pa = pads.as_array();
    let pp: Vec<Vec<f64>> = pa.rows().into_iter().map(|q| q.to_vec()).collect();
    if [mm.len(), uu.len(), ld.len(), ww.len(), ss.len(), kk.len(), zz.len(), tt.len(), rr.len()].iter().any(|&x| x != n) || pp.iter().any(|q| q.len() != n) || gg.len() != pp.len() {
        return Err(PyValueError::new_err("face_solve: arrays of different lengths"));
    }
    let o = py.detach(|| crate::solve::face_solve(&l, &mm, &uu, &ld, &ww, &tt, &rr, &ss, &pp, &kk, &zz, &gg, lam, goal_cut));
    let fl: Vec<f64> = o.d.iter().flat_map(|q| q.iter().copied()).collect();
    Ok((arr2(py, fl, 3), o.mu.into_pyarray(py), o.changes, o.ties_active))
}

#[pymodule]
fn face_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySpd>()?;
    m.add_class::<PyCaster>()?;
    m.add_function(wrap_pyfunction!(rays_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(eye_keys, m)?)?;
    m.add_function(wrap_pyfunction!(mls_quadric, m)?)?;
    m.add_function(wrap_pyfunction!(gauss_mean, m)?)?;
    for f in [wrap_pyfunction!(eye_build, m)?, wrap_pyfunction!(eye_outline, m)?, wrap_pyfunction!(eye_columns, m)?, wrap_pyfunction!(eye_surf, m)?,
              wrap_pyfunction!(eye_constants, m)?, wrap_pyfunction!(cotan, m)?, wrap_pyfunction!(face_solve, m)?] { m.add_function(f)?; }
    Ok(())
}
