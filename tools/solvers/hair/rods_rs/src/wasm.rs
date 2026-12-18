//! The WASM build: plain C-ABI exports over the module's own memory (no bindings generator needed).
//! js/hair_rods.mjs wraps them: it copies the arrays in, calls hr_solve and copies X out.
use crate::{solve, Field32, Params, Problem};

/// Allocate `n` f64s (8-byte aligned) in the module's memory; JS writes inputs there.
#[no_mangle]
pub extern "C" fn hr_alloc(n: usize) -> *mut f64 {
    let mut v = vec![0f64; n.max(1)];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

#[no_mangle]
pub extern "C" fn hr_free(p: *mut f64, n: usize) {
    unsafe { drop(Vec::from_raw_parts(p, n.max(1), n.max(1))) }
}

unsafe fn sl<'a>(p: *const f64, n: usize) -> &'a [f64] {
    std::slice::from_raw_parts(p, n)
}

/// hr_solve: every array is f64 except where said. Shapes: x0 [s, nmax, 3]; n [s] (as f64); sdf [d0, d1, d2] (f64,
/// rounded to f32 here, as the Python side stores it); lo [3]; hairs [s]; under_p [nu, 3]; under_w [nu]; kr and
/// styled_t [s, nmax, 3] and styled_w [s, nmax] or null (0); params [14]: seg, passes, gravity, kappa, clear,
/// friction, damp, fill_rest, fill_voxel, fill_push, fill_every, mm, tol_mm, stick. Writes out [s, nmax, 3] and
/// rep [3]: passes, moved_mm, fill_max (NaN if none).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn hr_solve(
    x0: *const f64, s: usize, nmax: usize, n: *const f64,
    sdf: *const f64, d0: usize, d1: usize, d2: usize, lo: *const f64, voxel: f64,
    hairs: *const f64, under_p: *const f64, nu: usize, under_w: *const f64,
    kr: *const f64, styled_t: *const f64, styled_w: *const f64,
    params: *const f64, out: *mut f64, rep: *mut f64,
) -> i32 {
    let nv: Vec<usize> = sl(n, s).iter().map(|v| *v as usize).collect();
    let field = Field32::new(sl(sdf, d0 * d1 * d2).iter().map(|v| *v as f32).collect(), [d0, d1, d2],
                             [*lo, *lo.add(1), *lo.add(2)], voxel);
    let pr = sl(params, 14);
    let p = Params {
        seg: pr[0], passes: pr[1] as usize, gravity: pr[2], kappa: pr[3], clear: pr[4], friction: pr[5], damp: pr[6],
        fill_rest: pr[7], fill_voxel: pr[8], fill_push: pr[9], fill_every: pr[10] as usize, mm: pr[11], tol_mm: pr[12],
        stick: pr[13],
    };
    let sz = s * nmax * 3;
    let pb = Problem {
        x0: sl(x0, sz), s, nmax, n: &nv, hairs: sl(hairs, s),
        under_p: if nu > 0 { sl(under_p, 3 * nu) } else { &[] },
        under_w: if nu > 0 { sl(under_w, nu) } else { &[] },
        kr: if kr.is_null() { None } else { Some(sl(kr, sz)) },
        styled: if styled_t.is_null() { None } else { Some((sl(styled_t, sz), sl(styled_w, s * nmax))) },
        field: &field,
        chain: None,
    };
    let (x, r) = solve(&pb, &p);
    std::ptr::copy_nonoverlapping(x.as_ptr(), out, sz);
    *rep = r.passes as f64;
    *rep.add(1) = r.moved_mm;
    *rep.add(2) = r.fill_max.unwrap_or(f64::NAN);
    0
}
