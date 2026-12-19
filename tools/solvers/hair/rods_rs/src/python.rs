//! The Python module: `hair_rods.solve(...)`, called by clamped_rods.solve(backend='rust').
use numpy::{PyArrayMethods, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, ToPyArray};
use pyo3::prelude::*;

use crate::{solve as core_solve, Field32, Params, Problem};

/// solve(x0, n, sdf_d, sdf_lo, sdf_voxel, hairs, under_p, under_w, kr, styled_t, styled_w, seg, passes, gravity,
/// kappa, clear, friction, damp, fill_rest, fill_voxel, fill_push, fill_every, mm, tol_mm, stick)
///   -> (X [S, N, 3], passes, moved_mm, fill_max or None, seconds_fill, seconds_strands)
#[pyfunction]
#[pyo3(signature = (x0, n, sdf_d, sdf_lo, sdf_voxel, hairs, under_p, under_w, kr, styled_t, styled_w, seg, passes,
                    gravity, kappa, clear, friction, damp, fill_rest, fill_voxel, fill_push, fill_every, mm, tol_mm, stick))]
#[allow(clippy::too_many_arguments)]
fn solve<'py>(
    py: Python<'py>,
    x0: PyReadonlyArray3<'py, f64>,
    n: PyReadonlyArray1<'py, i64>,
    sdf_d: PyReadonlyArray3<'py, f32>,
    sdf_lo: [f64; 3],
    sdf_voxel: f64,
    hairs: PyReadonlyArray1<'py, f64>,
    under_p: PyReadonlyArray2<'py, f64>,
    under_w: PyReadonlyArray1<'py, f64>,
    kr: Option<PyReadonlyArray3<'py, f64>>,
    styled_t: Option<PyReadonlyArray3<'py, f64>>,
    styled_w: Option<PyReadonlyArray2<'py, f64>>,
    seg: f64,
    passes: usize,
    gravity: f64,
    kappa: f64,
    clear: f64,
    friction: f64,
    damp: f64,
    fill_rest: f64,
    fill_voxel: f64,
    fill_push: f64,
    fill_every: usize,
    mm: f64,
    tol_mm: f64,
    stick: f64,
) -> PyResult<(Bound<'py, PyArray3<f64>>, usize, f64, Option<f64>, f64, f64)> {
    let sh = x0.as_array().shape().to_vec();
    let (s, nmax) = (sh[0], sh[1]);
    let x0v = x0.as_array().as_standard_layout().into_owned().into_raw_vec_and_offset().0;
    let nv: Vec<usize> = n.as_array().iter().map(|&v| v as usize).collect();
    let ds = sdf_d.as_array().shape().to_vec();
    let field = Field32::new(
        sdf_d.as_array().as_standard_layout().into_owned().into_raw_vec_and_offset().0,
        [ds[0], ds[1], ds[2]],
        sdf_lo,
        sdf_voxel,
    );
    let hv = hairs.as_array().to_vec();
    let up = under_p.as_array().as_standard_layout().into_owned().into_raw_vec_and_offset().0;
    let uw = under_w.as_array().to_vec();
    let krv = kr.map(|a| a.as_array().as_standard_layout().into_owned().into_raw_vec_and_offset().0);
    let stv = styled_t.map(|a| a.as_array().as_standard_layout().into_owned().into_raw_vec_and_offset().0);
    let swv = styled_w.map(|a| a.as_array().as_standard_layout().into_owned().into_raw_vec_and_offset().0);
    let p = Params {
        seg, passes, gravity, kappa, clear, friction, damp, fill_rest, fill_voxel, fill_push, fill_every, mm, tol_mm, stick,
    };
    let (x, rep) = py.detach(|| {
        let pb = Problem {
            x0: &x0v,
            s,
            nmax,
            n: &nv,
            hairs: &hv,
            under_p: &up,
            under_w: &uw,
            kr: krv.as_deref(),
            styled: match (&stv, &swv) {
                (Some(t), Some(w)) => Some((t.as_slice(), w.as_slice())),
                _ => None,
            },
            field: &field,
            chain: None,
        };
        core_solve(&pb, &p)
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((s, nmax, 3), x).unwrap();
    Ok((arr.to_pyarray(py), rep.passes, rep.moved_mm, rep.fill_max, rep.seconds_fill, rep.seconds_strands))
}

fn owned<D: numpy::ndarray::Dimension>(a: &numpy::ndarray::ArrayView<f64, D>) -> Vec<f64> {
    a.as_standard_layout().into_owned().into_raw_vec_and_offset().0
}

/// solve_chain: hang_rods.solve's loop. The arguments of `solve` (kr unused: pass None, kappa 0), then
/// kb [S, N]; r2h [S, N-2, 3] or None; comb: (dir [S, 3], pull, passes, share, plane_normal [3] or None, plane_offset)
/// or None; hold: (node [S], point [S, 3], passes) or None; floor: (height [S, N], weight) or None;
/// cohere: (group [S], weight [S, N], rest [S, N, 3]) or None.
#[pyfunction]
#[pyo3(signature = (x0, n, sdf_d, sdf_lo, sdf_voxel, hairs, under_p, under_w, styled_t, styled_w, seg, passes,
                    gravity, clear, friction, damp, fill_rest, fill_voxel, fill_push, fill_every, mm, tol_mm, stick,
                    kb, r2h, comb, hold, floor, cohere))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn solve_chain<'py>(
    py: Python<'py>,
    x0: PyReadonlyArray3<'py, f64>,
    n: PyReadonlyArray1<'py, i64>,
    sdf_d: PyReadonlyArray3<'py, f32>,
    sdf_lo: [f64; 3],
    sdf_voxel: f64,
    hairs: PyReadonlyArray1<'py, f64>,
    under_p: PyReadonlyArray2<'py, f64>,
    under_w: PyReadonlyArray1<'py, f64>,
    styled_t: Option<PyReadonlyArray3<'py, f64>>,
    styled_w: Option<PyReadonlyArray2<'py, f64>>,
    seg: f64,
    passes: usize,
    gravity: f64,
    clear: f64,
    friction: f64,
    damp: f64,
    fill_rest: f64,
    fill_voxel: f64,
    fill_push: f64,
    fill_every: usize,
    mm: f64,
    tol_mm: f64,
    stick: f64,
    kb: PyReadonlyArray2<'py, f64>,
    r2h: Option<PyReadonlyArray3<'py, f64>>,
    comb: Option<(PyReadonlyArray2<'py, f64>, f64, usize, f64, Option<[f64; 3]>, f64)>,
    hold: Option<(PyReadonlyArray1<'py, i64>, PyReadonlyArray2<'py, f64>, usize)>,
    floor: Option<(PyReadonlyArray2<'py, f64>, f64)>,
    cohere: Option<(PyReadonlyArray1<'py, i64>, PyReadonlyArray2<'py, f64>, PyReadonlyArray3<'py, f64>)>,
) -> PyResult<(Bound<'py, PyArray3<f64>>, usize, f64, Option<f64>, f64, f64)> {
    let sh = x0.as_array().shape().to_vec();
    let (s, nmax) = (sh[0], sh[1]);
    let x0v = owned(&x0.as_array());
    let nv: Vec<usize> = n.as_array().iter().map(|&v| v as usize).collect();
    let ds = sdf_d.as_array().shape().to_vec();
    let field = Field32::new(
        sdf_d.as_array().as_standard_layout().into_owned().into_raw_vec_and_offset().0,
        [ds[0], ds[1], ds[2]],
        sdf_lo,
        sdf_voxel,
    );
    let hv = hairs.as_array().to_vec();
    let up = owned(&under_p.as_array());
    let uw = under_w.as_array().to_vec();
    let stv = styled_t.map(|a| owned(&a.as_array()));
    let swv = styled_w.map(|a| owned(&a.as_array()));
    let kbv = owned(&kb.as_array());
    let r2v = r2h.map(|a| owned(&a.as_array()));
    let combv = comb.map(|(d, pull, ps, share, nrm, off)| (owned(&d.as_array()), pull, ps, share, nrm, off));
    let holdv = hold.map(|(k, pt, ps)| (k.as_array().iter().map(|&v| v as usize).collect::<Vec<usize>>(), owned(&pt.as_array()), ps));
    let floorv = floor.map(|(h, w)| (owned(&h.as_array()), w));
    let coherev = cohere.map(|(g, w, r)| {
        (g.as_array().iter().map(|&v| v as usize).collect::<Vec<usize>>(), owned(&w.as_array()), owned(&r.as_array()))
    });
    let p = Params {
        seg, passes, gravity, kappa: 0.0, clear, friction, damp, fill_rest, fill_voxel, fill_push, fill_every, mm, tol_mm,
        stick,
    };
    let (x, rep) = py.detach(|| {
        let chain = crate::Chain {
            kb: &kbv,
            r2h: r2v.as_deref(),
            comb: combv.as_ref().map(|(d, pull, ps, share, nrm, off)| crate::Comb {
                dir: d,
                pull: *pull,
                passes: *ps,
                share: *share,
                plane: nrm.map(|v| (v, *off)),
            }),
            hold: holdv.as_ref().map(|(k, pt, ps)| (k.as_slice(), pt.as_slice(), *ps)),
            floor: floorv.as_ref().map(|(h, w)| (h.as_slice(), *w)),
            cohere: coherev.as_ref().map(|(g, w, r)| (g.as_slice(), w.as_slice(), r.as_slice())),
        };
        let pb = Problem {
            x0: &x0v,
            s,
            nmax,
            n: &nv,
            hairs: &hv,
            under_p: &up,
            under_w: &uw,
            kr: None,
            styled: match (&stv, &swv) {
                (Some(t), Some(w)) => Some((t.as_slice(), w.as_slice())),
                _ => None,
            },
            field: &field,
            chain: Some(chain),
        };
        core_solve(&pb, &p)
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((s, nmax, 3), x).unwrap();
    Ok((arr.to_pyarray(py), rep.passes, rep.moved_mm, rep.fill_max, rep.seconds_fill, rep.seconds_strands))
}

/// relength(X [k, 3] (changed in place), P [k, 3], n [S], moved [k] bool, count) -> worst distance from P
#[pyfunction]
fn relength(x: &Bound<'_, numpy::PyArray2<f64>>, p: PyReadonlyArray2<'_, f64>, n: PyReadonlyArray1<'_, i64>,
            moved: PyReadonlyArray1<'_, bool>, count: usize) -> PyResult<f64> {
    let mut xw = x.try_readwrite()?;
    let xs = xw.as_slice_mut().map_err(|_| pyo3::exceptions::PyValueError::new_err("X must be C-contiguous"))?;
    let pv = owned(&p.as_array());
    let nv: Vec<usize> = n.as_array().iter().map(|&v| v as usize).collect();
    let mv = moved.as_array().to_vec();
    Ok(crate::relength(xs, &pv, &nv, &mv, count))
}

/// lock_solve(roots [n,3], frames [n,3,3], l [n], ei [n], w [n], k0 [n,m,3], rad [n,m+1], alpha [n,m], iters, ramp,
/// step_max, contact_k, gj_over_ei, g_dir [3], extra=None) -> (X [n,m+1,3], R [n,m,3,3], W [n,m,3], residual, imbalance)
/// extra(X [n,m+1,3], it) -> forces [n,m+1,3] or None, called once per iteration (the head's push, a fill field).
#[pyfunction]
#[pyo3(signature = (roots, frames, l, ei, w, k0, rad, alpha, iters, ramp, step_max, contact_k, gj_over_ei, g_dir, extra=None, head=None, w0=None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn lock_solve<'py>(
    py: Python<'py>,
    roots: PyReadonlyArray2<'py, f64>,
    frames: PyReadonlyArray3<'py, f64>,
    l: PyReadonlyArray1<'py, f64>,
    ei: PyReadonlyArray1<'py, f64>,
    w: PyReadonlyArray1<'py, f64>,
    k0: PyReadonlyArray3<'py, f64>,
    rad: PyReadonlyArray2<'py, f64>,
    alpha: PyReadonlyArray2<'py, f64>,
    iters: usize,
    ramp: usize,
    step_max: f64,
    contact_k: f64,
    gj_over_ei: f64,
    g_dir: [f64; 3],
    extra: Option<Bound<'py, PyAny>>,
    head: Option<(PyReadonlyArray3<'py, f32>, [f64; 3], f64, f64, f64, f64)>,
    w0: Option<PyReadonlyArray3<'py, f64>>,
) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, numpy::PyArray4<f64>>, Bound<'py, PyArray3<f64>>, f64, f64)> {
    let n = roots.as_array().shape()[0];
    let m = k0.as_array().shape()[1];
    let (rv, fv, lv, ev, wv, kv, radv, av) = (
        owned(&roots.as_array()), owned(&frames.as_array()), l.as_array().to_vec(), ei.as_array().to_vec(),
        w.as_array().to_vec(), owned(&k0.as_array()), owned(&rad.as_array()), owned(&alpha.as_array()),
    );
    let hfield = head.as_ref().map(|(d, lo, vox, _, _, _)| {
        let ds = d.as_array().shape().to_vec();
        Field32::new(d.as_array().as_standard_layout().into_owned().into_raw_vec_and_offset().0, [ds[0], ds[1], ds[2]], *lo, *vox)
    });
    let w0v = w0.as_ref().map(|a| owned(&a.as_array()));
    let pb = crate::locks::LockProblem {
        n, m, roots: &rv, frames: &fv, l: &lv, ei: &ev, w: &wv, k0: &kv, rad: &radv, alpha: &av,
        w0: w0v.as_deref(),
        head: match (&hfield, &head) {
            (Some(f), Some((_, _, _, mpu, clear, hk))) => Some((f, *mpu, *clear, *hk)),
            _ => None,
        },
    };
    let pr = crate::locks::LockParams { iters, ramp, step_max, contact_k, gj_over_ei, g_dir };
    let mut err: Option<PyErr> = None;
    let out = match extra {
        None => py.detach(|| crate::locks::lock_solve(&pb, &pr, &mut |_x: &[f64], _it: usize| None)),
        Some(cb) => {
            let mut call = |x: &[f64], it: usize| -> Option<Vec<f64>> {
                if err.is_some() {
                    return None;
                }
                let arr = numpy::ndarray::Array3::from_shape_vec((n, m + 1, 3), x.to_vec()).unwrap().to_pyarray(py);
                match cb.call1((arr, it)) {
                    Ok(r) if r.is_none() => None,
                    Ok(r) => match r.extract::<PyReadonlyArray3<f64>>() {
                        Ok(a) => Some(owned(&a.as_array())),
                        Err(e) => {
                            err = Some(e);
                            None
                        }
                    },
                    Err(e) => {
                        err = Some(e);
                        None
                    }
                }
            };
            crate::locks::lock_solve(&pb, &pr, &mut call)
        }
    };
    if let Some(e) = err {
        return Err(e);
    }
    Ok((
        numpy::ndarray::Array3::from_shape_vec((n, m + 1, 3), out.x).unwrap().to_pyarray(py),
        numpy::ndarray::Array4::from_shape_vec((n, m, 3, 3), out.r).unwrap().to_pyarray(py),
        numpy::ndarray::Array3::from_shape_vec((n, m, 3), out.w).unwrap().to_pyarray(py),
        out.residual,
        out.imbalance,
    ))
}

/// Test hook: scipy.ndimage.gaussian_filter(a, sigma) (mode reflect, truncate 4) as the solver computes it.
#[pyfunction]
fn _gaussian_filter<'py>(py: Python<'py>, a: PyReadonlyArray3<'py, f64>, sigma: f64) -> Bound<'py, PyArray3<f64>> {
    let sh = a.as_array().shape().to_vec();
    let mut v = a.as_array().as_standard_layout().into_owned().into_raw_vec_and_offset().0;
    let shape = [sh[0], sh[1], sh[2]];
    crate::gaussian_filter(&mut v, &shape, &crate::gauss_kernel(sigma), [(0, sh[0]), (0, sh[1]), (0, sh[2])]);
    numpy::ndarray::Array3::from_shape_vec((sh[0], sh[1], sh[2]), v).unwrap().to_pyarray(py)
}

/// Test hook: hang_rods._sample(field, P) on a float32 grid: (value, gradient [k, 3]), float32.
#[pyfunction]
fn _sample<'py>(
    py: Python<'py>,
    d: PyReadonlyArray3<'py, f32>,
    lo: [f64; 3],
    voxel: f64,
    p: PyReadonlyArray2<'py, f64>,
) -> (Bound<'py, numpy::PyArray1<f32>>, Bound<'py, numpy::PyArray2<f32>>) {
    let ds = d.as_array().shape().to_vec();
    let f = Field32::new(d.as_array().as_standard_layout().into_owned().into_raw_vec_and_offset().0, [ds[0], ds[1], ds[2]], lo, voxel);
    let pv = p.as_array().as_standard_layout().into_owned().into_raw_vec_and_offset().0;
    let k = pv.len() / 3;
    let mut v = vec![0f32; k];
    let mut g = vec![0f32; 3 * k];
    for i in 0..k {
        let (a, b) = crate::sample32(&f, &pv[3 * i..3 * i + 3]);
        v[i] = a;
        g[3 * i..3 * i + 3].copy_from_slice(&b);
    }
    (
        numpy::ndarray::Array1::from_vec(v).to_pyarray(py),
        numpy::ndarray::Array2::from_shape_vec((k, 3), g).unwrap().to_pyarray(py),
    )
}

#[pymodule]
fn hair_rods(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(solve_chain, m)?)?;
    m.add_function(wrap_pyfunction!(relength, m)?)?;
    m.add_function(wrap_pyfunction!(lock_solve, m)?)?;
    m.add_function(wrap_pyfunction!(_gaussian_filter, m)?)?;
    m.add_function(wrap_pyfunction!(_sample, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
