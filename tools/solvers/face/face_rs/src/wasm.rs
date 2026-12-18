//! The WASM build: plain C-ABI exports over the module's own memory (no bindings generator needed).
//! js/face_rs.mjs wraps them.
use crate::{rays_parallel, Spd};

#[no_mangle]
pub extern "C" fn fr_alloc(n: usize) -> *mut f64 {
    let mut v = vec![0f64; n.max(1)];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

#[no_mangle]
pub extern "C" fn fr_free(p: *mut f64, n: usize) {
    unsafe { drop(Vec::from_raw_parts(p, n.max(1), n.max(1))) }
}

unsafe fn sl<'a>(p: *const f64, n: usize) -> &'a [f64] {
    std::slice::from_raw_parts(p, n)
}

/// A new solver for an n x n pattern: indptr [n + 1] and indices [nnz], as f64. Returns a handle (0 on failure).
#[no_mangle]
pub unsafe extern "C" fn fr_spd_new(n: usize, indptr: *const f64, nnz: usize, indices: *const f64) -> *mut Spd {
    let cp = sl(indptr, n + 1).iter().map(|v| *v as usize).collect();
    let ri = sl(indices, nnz).iter().map(|v| *v as usize).collect();
    match Spd::analyse(n, cp, ri) {
        Ok(s) => Box::into_raw(Box::new(s)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn fr_spd_drop(s: *mut Spd) {
    if !s.is_null() {
        drop(Box::from_raw(s));
    }
}

/// 0 on success
#[no_mangle]
pub unsafe extern "C" fn fr_spd_factor(s: *mut Spd, data: *const f64, nnz: usize) -> i32 {
    match (*s).factor(sl(data, nnz)) { Ok(()) => 0, Err(_) => 1 }
}

/// b [k columns of n], solved in place; 0 on success
#[no_mangle]
pub unsafe extern "C" fn fr_spd_solve(s: *mut Spd, b: *mut f64, k: usize) -> i32 {
    let n = (*s).n();
    match (*s).solve(std::slice::from_raw_parts_mut(b, n * k), k) { Ok(()) => 0, Err(_) => 1 }
}

static mut HITS: Vec<f64> = Vec::new();

/// v [nv, 3], f [nf, 3] (as f64), o [no, 3], d [3]. Returns the hit count h; fr_hits() then points at h rows of
/// (ray, triangle, x, y, z), valid until the next call.
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn fr_rays(v: *const f64, nv: usize, f: *const f64, nf: usize, o: *const f64, no: usize, d: *const f64, first: i32) -> usize {
    let vv: Vec<[f64; 3]> = sl(v, nv * 3).chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    let ff: Vec<[usize; 3]> = sl(f, nf * 3).chunks(3).map(|c| [c[0] as usize, c[1] as usize, c[2] as usize]).collect();
    let oo: Vec<[f64; 3]> = sl(o, no * 3).chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    let dd = sl(d, 3);
    let h = rays_parallel(&vv, &ff, &oo, [dd[0], dd[1], dd[2]], first != 0);
    HITS = Vec::with_capacity(h.len() * 5);
    for (r, t, x) in &h {
        HITS.extend_from_slice(&[*r as f64, *t as f64, x[0], x[1], x[2]]);
    }
    h.len()
}

#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn fr_hits() -> *const f64 {
    HITS.as_ptr()
}
