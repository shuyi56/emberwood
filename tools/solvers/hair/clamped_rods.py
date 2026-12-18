"""Clamped rods: hair hung from a CLAMP (a tie, a band, a clip), with a rod's bending. hang_rods.py's rest state with
the one thing it lacks at a clamp.

Why: hang_rods bends a strand by drawing each node toward the middle of its neighbours. That is a second-order term
(a chain under tension), so a pinned root direction is not carried into the hair: one hair clamped level hangs 89 deg
down at its first free segment (2.5 mm). Fine for hair hung from the scalp among other hair; wrong at a tie, where the
direction the band gives the hair is the whole joint between the hair brushed into the band and the tail leaving it
(the low ponytail, 2026-12-13: the tail left the band with a 33 deg kink whatever was pinned).

A rod's bending is fourth order: the force on a node is -A X'''' (A the bending modulus). Goldstein, Warren & Ball
2012 ("Shape of a ponytail and the statistical physics of hair fiber bundles", PRL 108, 078101; arXiv 1204.0371):
A = E pi d^4 / 64, about 8e-9 N m2; linear density lambda about 65 ug/cm; the bending length
l = (A / (lambda g))^(1/3), about 5 cm; the ponytail shape equation's elastic term is l^3 R_ssss. A strand standing
for k hairs has k times the stiffness and k times the weight, so l is the same.

The solve is hang_rods' damped relaxation with the bending step replaced:
  - gravity moves a node down by gravity x step each pass (hang_rods' convention);
  - bending is an IMPLICIT step of the rod energy with the same mobility: (I + kappa K) X' = X, K the discrete
    fourth difference with the first two nodes clamped and the tip free, kappa = gravity (l / step)^3. At rest the two
    cancel exactly where A X'''' = lambda g: the elastica's balance, whatever `gravity` is (it is only the step
    size). kappa is about 400 for l = 50 mm at 2.5 mm steps, far past an explicit step's limit of 1/16: hence implicit
    (one dense inverse per strand length, made once);
  - hair on hair (the fill), the body (signed distance, friction), the lengths (tension solve): hang_rods' own, called
    from it unchanged.

    X, rep = solve(X0, n, sdf, seg, hairs=, under=, bend_len=50 mm, ...)     # the arguments as hang_rods.solve's
    python3 tools/solvers/hair/clamped_rods.py            # the cantilever gauge: one hair clamped level

Report: hang_rods' numbers, and `cantilever` from the CLI (the angle below level along the hair).
Trouble looks like: a kink at the first free node (bend_len 0 or the clamp's two nodes not on the launch line);
moved_mm not falling (raise passes; the implicit step is stable at any kappa).
DRAFT: fill, friction and stick as in hang_rods. bend_len is cited.
"""
import os
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hang_rods as HR  # noqa: E402

BEND_LEN_MM = 50.0          # l = (A / lambda g)^(1/3), Goldstein et al. 2012


def _bend_inverses(n, N, kappa):
    """(I + kappa K)^-1 for each strand length in n, K = D2' D2 over the strand's own nodes (the tip free: no bending
    moment, no shear), rows 0 and 1 the clamp. Returns {length: inverse [length, length]}."""
    out = {}
    for m in np.unique(n):
        m = int(m)
        D2 = np.zeros((m - 2, m))
        for i in range(m - 2):
            D2[i, i:i + 3] = (1.0, -2.0, 1.0)
        A = np.eye(m) + kappa * D2.T @ D2
        A[:2] = 0.0; A[0, 0] = 1.0; A[1, 1] = 1.0
        out[m] = np.linalg.inv(A)
    return out


def solve(X0, n, sdf, seg, hairs=None, under=None, rest=None, passes=3000, gravity=0.05, bend_len=BEND_LEN_MM / 219.0, clear=0.012,
          friction=0.6, damp=0.5, fill_rest=0.03, fill_voxel=0.03, fill_push=0.5, fill_every=4, mm=1.0 / 219.0,
          tol_mm=0.05, stick=0.05, log=None, styled=None, backend=None):
    # backend: 'python' (this loop, the reference) or 'rust' (rods_rs/, the same passes compiled; see BACKEND).
    # styled: (T [S, N, 3], W [S, N]) a soft hold toward a styled shape each pass, X += W (T - X), as hang_rods' own
    # `styled` (a hand-set place the hair is held to: a sweep, a tuck). None: no hold, as before.
    X = np.array(X0, float); S, N, _ = X.shape
    n = np.asarray(n, int)
    live = np.arange(N)[None] < n[:, None]
    hairs = np.ones(S) if hairs is None else np.asarray(hairs, float)
    kappa = gravity * (bend_len / seg) ** 3
    inv = _bend_inverses(n, N, kappa) if bend_len > 0 else {}
    # a REST SHAPE (curl, wave): the bending energy is kappa/2 |D2 X - D2 R|^2, so the implicit step becomes
    # (I + kappa K) X_new = X + kappa K R: the rod relaxes toward R's curvature, not toward straight. R is
    # [S, N, 3] in the world frame (the curl's axis is where it is placed); None: straight, as before.
    KR = None
    if rest is not None and bend_len > 0:
        KR = np.zeros_like(X)
        for m in inv:
            D2 = np.zeros((m - 2, m))
            for i in range(m - 2):
                D2[i, i:i + 3] = (1.0, -2.0, 1.0)
            idx_ = np.where(n == m)[0]
            KR[idx_, :m] = kappa * np.einsum('ij,sjc->sic', D2.T @ D2, np.asarray(rest, float)[idx_, :m])
    groups = [(m, np.where(n == m)[0]) for m in inv]
    if _backend(backend) == 'rust':
        return _solve_rust(X, X0, n, sdf, seg, hairs, under, KR, styled, passes, gravity, kappa if bend_len > 0 else 0.0,
                           clear, friction, damp, fill_rest, fill_voxel, fill_push, fill_every, mm, tol_mm, stick, bend_len,
                           log)
    V = np.zeros_like(X); rep = {}
    lo = sdf['lo']; shape_ = np.array(sdf['d'].shape); hi = lo + (shape_ - 1) * sdf['voxel']
    gs = np.maximum(((hi - lo) / fill_voxel).astype(int) + 1, 2)
    vol_node = hairs[:, None] * HR.HAIR_AREA_MM2 * (seg / mm) * np.ones((1, N))
    vox_mm3 = (fill_voxel / mm) ** 3

    def fill_of(P, w):
        ix = np.clip(((P - lo) / fill_voxel + 0.5).astype(int), 0, gs - 1)
        g = np.zeros(gs); np.add.at(g, (ix[:, 0], ix[:, 1], ix[:, 2]), w)
        return g / vox_mm3
    base = 0.0 if under is None else fill_of(np.asarray(under[0], float), np.asarray(under[1], float))
    ff = dict(lo=lo, voxel=fill_voxel); push = np.zeros_like(X); moved = 0.0; it = -1
    for it in range(int(passes)):
        Xo = X.copy()
        X = X + damp * V
        X[..., 2] -= gravity * seg * live
        if fill_rest and it % int(fill_every) == 0:                      # (hair on hair: hang_rods' fill)
            Fs = ndi.gaussian_filter(fill_of(X[live], vol_node[live]) + base, 1.0)
            ex = np.maximum(Fs - fill_rest, 0.0)
            _, gr = HR._sample(ff, X.reshape(-1, 3), ex)
            push = -(gr / max(fill_rest, 1e-9)).reshape(S, N, 3) * fill_push * fill_voxel
            pn = np.linalg.norm(push, axis=2, keepdims=True)
            push = push * np.minimum(1.0, 0.5 * seg / np.maximum(pn, 1e-12))
            rep['fill_max'] = float(Fs.max())
        X += push * live[..., None]
        if styled is not None:
            X += np.asarray(styled[1])[..., None] * (np.asarray(styled[0]) - X) * live[..., None]
        X[:, :2] = X0[:, :2]
        for m, idx in groups:                                           # (the rod: an implicit bending step, clamp held)
            rhs = X[idx, :m] if KR is None else X[idx, :m] + KR[idx, :m]
            rhs[:, :2] = X[idx, :2]
            X[idx, :m] = np.einsum('ij,sjc->sic', inv[m], rhs)
        X = HR._lengths(X, n, seg, final=False)
        d, g = HR._sample(sdf, X.reshape(-1, 3))
        d = d.reshape(S, N); g = g.reshape(S, N, 3)
        g = g / np.maximum(np.linalg.norm(g, axis=2, keepdims=True), 1e-9)
        hit = (d < clear) & live; hit[:, :2] = False
        pen = np.maximum(clear - d, 0) * hit
        X += g * pen[..., None]
        sl = X - Xo; sl_t = sl - g * (sl * g).sum(2, keepdims=True)
        sn = np.maximum(np.linalg.norm(sl_t, axis=2), 1e-12)
        X -= sl_t * (np.minimum(1.0, friction * pen / sn) * hit)[..., None]
        wn = 1.0 - (1.0 - stick) * hit * np.clip(g[..., 2], 0.0, 1.0)
        X = HR._lengths(X, n, seg, newton=3, final=False, w=wn)
        V = (X - Xo) * live[..., None]
        moved = float(np.linalg.norm(V, axis=2).max()) / mm
        if it > 50 and moved < tol_mm:
            break
    return _report(X, n, live, sdf, rep, it, moved, fill_rest, kappa, bend_len, clear, mm, seg, log)


def _report(X, n, live, sdf, rep, it, moved, fill_rest, kappa, bend_len, clear, mm, seg, log, name='clamped_rods'):
    S = X.shape[0]
    d, _ = HR._sample(sdf, X.reshape(-1, 3)); d = d.reshape(S, -1)
    sl = np.linalg.norm(np.diff(X, axis=1), axis=2)
    d1 = np.diff(X, axis=1); d2 = np.diff(X, 2, axis=1)
    k = np.linalg.norm(np.cross(d1[:, :-1], d2), axis=2) / np.maximum(np.linalg.norm(d1[:, :-1], axis=2) ** 3, 1e-12)
    Rm = (1.0 / np.maximum(k, 1e-9))[live[:, 2:]] / mm
    rep.update(strands=S, passes=it + 1, moved_mm=round(moved, 3), inside=int(((d < 0) & live).sum()),
               on_body=int(((d < clear * 1.2) & live).sum()), fill_rest=fill_rest, kappa=round(float(kappa), 1),
               bend_len_mm=round(bend_len / mm, 1), stretch_worst=float(np.abs(sl[live[:, 1:]] / seg - 1).max()),
               bend_radius_mm_min=float(Rm.min()), bend_radius_mm_p1=float(np.percentile(Rm, 1)))
    if log:
        log('%s %s' % (name, rep))
    return X, rep


# The backend: hang_rods' switch (HAIR_RODS_BACKEND, hang_rods.BACKEND), one for both solvers.
def _backend(b):
    return HR._backend(b)


def _solve_rust(X, X0, n, sdf, seg, hairs, under, KR, styled, passes, gravity, kappa, clear, friction, damp, fill_rest,
                fill_voxel, fill_push, fill_every, mm, tol_mm, stick, bend_len, log):
    import hair_rods
    S, N, _ = X.shape
    live = np.arange(N)[None] < n[:, None]
    up = np.zeros((0, 3)) if under is None else np.ascontiguousarray(under[0], float)
    uw = np.zeros(0) if under is None else np.ascontiguousarray(under[1], float)
    st_t = st_w = None
    if styled is not None:
        st_t = np.ascontiguousarray(np.broadcast_to(np.asarray(styled[0], float), X.shape))
        st_w = np.ascontiguousarray(np.broadcast_to(np.asarray(styled[1], float), X.shape[:2]))
    out, it1, moved, fmax, t_fill, t_str = hair_rods.solve(
        np.ascontiguousarray(X0, float), n.astype(np.int64), np.ascontiguousarray(sdf['d'], np.float32),
        [float(v) for v in sdf['lo']], float(sdf['voxel']), np.ascontiguousarray(hairs, float), up, uw,
        None if KR is None else np.ascontiguousarray(KR), st_t, st_w, float(seg), int(passes), float(gravity), float(kappa),
        float(clear), float(friction), float(damp), float(fill_rest or 0.0), float(fill_voxel), float(fill_push),
        int(fill_every), float(mm), float(tol_mm), float(stick))
    rep = {'backend': 'rust', 'seconds_fill': round(t_fill, 2), 'seconds_strands': round(t_str, 2)}
    if fmax is not None:
        rep['fill_max'] = fmax
    return _report(out, n, live, sdf, rep, it1 - 1, moved, fill_rest, kappa, bend_len, clear, mm, seg, log)


def cantilever(length_mm=200.0, seg_mm=2.5, bend_len_mm=BEND_LEN_MM, passes=6000):
    """One hair clamped level, nothing round it: the angle below level along the hair (deg) and the tip's drop."""
    MM = 1.0 / 219.0; sg = seg_mm * MM; N = int(length_mm / seg_mm) + 1
    X0 = np.zeros((1, N, 3)); X0[0, :, 1] = np.arange(N) * sg; X0[0, :, 2] = 0.5
    sdf = dict(d=np.full((8, 8, 8), 10.0, np.float32), lo=np.array([-1.0, -1.0, -1.0]), voxel=0.5)
    X, rep = solve(X0, np.array([N]), sdf, sg, passes=passes, bend_len=bend_len_mm * MM, fill_rest=0, mm=MM)
    d = np.diff(X[0], axis=0); d /= np.linalg.norm(d, axis=1)[:, None]
    ang = np.degrees(np.arcsin(np.clip(-d[:, 2], -1, 1)))
    at = {s: round(float(ang[int(s / seg_mm)]), 1) for s in (2.5, 5, 10, 20, 30, 50, 100) if s / seg_mm < N - 1}
    return dict(angle_below_level_deg=at, moved_mm=rep['moved_mm'], passes=rep['passes'], stretch=round(rep['stretch_worst'], 4),
                kappa=rep['kappa'])


if __name__ == '__main__':
    import json
    for L in (50.0, 200.0):
        print(L, 'mm hair:', json.dumps(cantilever(L)))
