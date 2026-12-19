#!/usr/bin/env python3
"""A thin sheet of skin solved as one surface: least bending, pinned along curves, kept outside obstacles.

Used by eye_region.py for the lid skin between the tarsal plate and the orbit's rim. It is a library, not a script:

    import lid_shell
    G2, info = lid_shell.relax(G, fixed, project, hinge=K)

G is a ring grid of points (rows, columns, 3), closed round the columns. `fixed` marks the pinned points (rows, columns)
bool: the curves the skin is attached along. `project(P, rows, cols)` returns the points pushed out of whatever they
may not enter (the eyeball and its cornea plus the lid's thickness, the tissue over the bone), and is the only thing
this file knows about anatomy. `hinge` is a row of pinned points the sheet may fold along (the lid crease): no bending
is counted across it.

Why a solve and not a curve per column: columns drawn one by one know nothing of their neighbours, and creased
wherever their settings changed quickly (the corners), or where a thick lid was offset over an inside corner. Here
every free point is placed by one linear system that couples it to its neighbours along and across the lid.

Method: the sheet minimises the squared Laplacian of its positions (the thin-plate, least-bending surface of Botsch
and Kobbelt 2004, "An intuitive framework for real-time freeform modeling"; the same bending measure as Grinspun et
al. 2003, "Discrete shells", for small bends). Two pinned rows at an edge give the sheet its position and its slope
there. Contact is an active set: solve, push every point found inside an obstacle to its surface and pin it there,
solve again, until none is inside. A point pinned on an obstacle is released again when the sheet pulls away from it
(its neighbours' mean lies outside the obstacle), so the skin does not stick.

Trouble looks like: a dent line where the sheet sticks (release not reached: raise `iters`); a kink at a pinned edge
(only one row pinned there, so no slope was given).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast  # noqa: E402      (Cholesky in Rust when face_rs is installed)
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def laplacian(nR, nT, centres):
    """the grid's umbrella operator at the given (row, column) centres; columns wrap"""
    r, c = centres[:, 0], centres[:, 1]; n = len(r); k = np.arange(n); idx = lambda i, j: i * nT + (j % nT)
    I = np.r_[k, k, k, k, k]; J = np.r_[idx(r, c), idx(r - 1, c), idx(r + 1, c), idx(r, c - 1), idx(r, c + 1)]
    return sp.csr_matrix((np.r_[-4.0 * np.ones(n), np.ones(4 * n)], (I, J)), shape=(n, nR * nT))


def relax(G, fixed, project, hinge=None, iters=30, tol=0.01):
    nR, nT = G.shape[:2]; X = G.reshape(-1, 3).copy(); fix0 = fixed.reshape(-1).copy()
    rows, cols = np.meshgrid(np.arange(nR), np.arange(nT), indexing='ij'); rows, cols = rows.ravel(), cols.ravel()
    cen = np.c_[rows, cols][(rows > 0) & (rows < nR - 1) & (rows != (hinge if hinge is not None else -1))]
    cen = cen[~(fixed[cen[:, 0] - 1, cen[:, 1]] & fixed[cen[:, 0] + 1, cen[:, 1]] & fixed[cen[:, 0], cen[:, 1]] & fixed[cen[:, 0], (cen[:, 1] + 1) % nT] & fixed[cen[:, 0], (cen[:, 1] - 1) % nT])]
    L = laplacian(nR, nT, cen); A_nb = laplacian(nR, nT, np.c_[rows, cols][(rows > 0) & (rows < nR - 1)]); nbrow = np.nonzero((rows > 0) & (rows < nR - 1))[0]
    active = np.zeros(len(X), bool); hist = []
    for it in range(iters):
        fx = fix0 | active; free = np.nonzero(~fx)[0]; Lf, Lp = L[:, free], L[:, np.nonzero(fx)[0]]
        X[free] = fast.spd(Lf.T @ Lf).solve(-(Lf.T @ (Lp @ X[fx])))
        # contact: points inside an obstacle go to its surface and are held there
        Pp = project(X[free], rows[free], cols[free]); mv = np.linalg.norm(Pp - X[free], axis=1); hit = mv > tol
        X[free[hit]] = Pp[hit]; active[free[hit]] = True
        # release: a held point whose neighbours' mean is outside the obstacle is being pulled off it
        mean = np.zeros_like(X); mean[nbrow] = (A_nb @ X) / 4.0 + X[nbrow]; a = np.nonzero(active)[0]; rel = 0
        if len(a):
            Pm = project(mean[a], rows[a], cols[a]); out = np.linalg.norm(Pm - mean[a], axis=1) < 1e-9
            justhit = np.zeros(len(X), bool); justhit[free[hit]] = True; out &= ~justhit[a] & (it < iters * 2 // 3); active[a[out]] = False; rel = int(out.sum())
        hist.append((int(hit.sum()), float(mv.max()) if len(mv) else 0.0, rel))
        if not hit.any() and rel == 0: break
    bend = float(np.sqrt(((L @ X) ** 2).sum(1)).max())
    return X.reshape(nR, nT, 3), dict(iterations=len(hist), contact_points=int(active.sum()), history=hist[-4:], worst_bend=bend, free_points=int((~fix0).sum()))


def relax_soft(G, fixed, springs, hinge=None, iters=60, tol=0.004, damp=0.7, tension=0.0, rest=None):
    """the same sheet with soft constraints, for staged builds: minimise bending plus sum k |x - t|^2.

    springs(P, rows, cols) -> (K, KT): for each free point its summed stiffness and summed stiffness times target, built
    from where the points are now (a contact gives a target only while the point is in or at the obstacle; an
    attachment always does). A contact's force grows with its depth, so it does not flicker between neighbours the way
    pin-and-release does (that ribbed the fold).

    tension > 0 adds the membrane term, tension * sum over grid edges of |x_a - x_b|^2: the sheet is skin pulled taut
    over what lies under it, so it bridges a concave gap in a straight run and only rounds over about
    sqrt(1 / tension) cells where it meets a mass. With tension 0 the sheet is a bending plate and follows every hollow
    it is pinned into. Skin is a membrane first (Li, Sueda, Neog and Pai 2013, "Thin skin elastodynamics", model it
    with no bending at all; Bergou et al. 2006, "A quadratic bending model for inextensible surfaces", put membrane
    stiffness four or more orders above bending). The tension runs across the hinge; only bending is dropped there.

    rest (nR - 1, nT), EXPERIMENTAL: a rest length in mm for the edge from row i to row i + 1 in each column (0: none,
    the edge stays pure tension). A zero-length tension pulls a sheet to the shortest path, so a lining laid with slack
    lost it (0.57 mm left of about 2 at the inner corner). With a rest length the edge resists shortening as well, the
    sheet keeps the length it was cut to, and the slack folds where the contacts leave it room: the term is
    tension * |x_a - x_b - L0 d|^2 with d the edge's present direction, re-taken each pass (a local-global step, so the
    matrix does not change)."""
    nR, nT = G.shape[:2]; X = G.reshape(-1, 3).copy(); fx = fixed.reshape(-1).copy()
    rows, cols = np.meshgrid(np.arange(nR), np.arange(nT), indexing='ij'); rows, cols = rows.ravel(), cols.ravel()
    cen = np.c_[rows, cols][(rows > 0) & (rows < nR - 1) & (rows != (hinge if hinge is not None else -1))]
    cen = cen[~(fixed[cen[:, 0] - 1, cen[:, 1]] & fixed[cen[:, 0] + 1, cen[:, 1]] & fixed[cen[:, 0], cen[:, 1]] & fixed[cen[:, 0], (cen[:, 1] + 1) % nT] & fixed[cen[:, 0], (cen[:, 1] - 1) % nT])]
    L = laplacian(nR, nT, cen); free = np.nonzero(~fx)[0]; Lf, Lp = L[:, free], L[:, np.nonzero(fx)[0]]; A0 = (Lf.T @ Lf).tocsc(); b0 = -(Lf.T @ (Lp @ X[fx])); hist = []
    if tension > 0:
        idx = lambda i, j: i * nT + (j % nT); a = np.r_[idx(rows[rows < nR - 1], cols[rows < nR - 1]), idx(rows, cols)]; b = np.r_[idx(rows[rows < nR - 1] + 1, cols[rows < nR - 1]), idx(rows, cols + 1)]
        ke = ~(fx[a] & fx[b]); a, b = a[ke], b[ke]; n = len(a); D = sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[np.arange(n), np.arange(n)], np.r_[a, b])), shape=(n, nR * nT))
        Df, Dp = D[:, free], D[:, np.nonzero(fx)[0]]; A0 = (A0 + tension * (Df.T @ Df)).tocsc(); b0 = b0 - tension * (Df.T @ (Dp @ X[fx]))
        L0 = np.r_[np.asarray(rest, float).ravel(), np.zeros(nR * nT)][ke] if rest is not None else None; ea, eb = a, b
    for it in range(iters):
        br = 0.0
        if tension > 0 and rest is not None:
            dv = X[ea] - X[eb]; ln = np.maximum(np.linalg.norm(dv, axis=1), 1e-9); br = tension * (Df.T @ (dv * (L0 / ln)[:, None]))
        K, KT = springs(X[free], rows[free], cols[free]); x = fast.spd(A0 + sp.diags(K)).solve(b0 + KT + br)      # (the pattern analysed once: fast.py)
        mv = float(np.linalg.norm(x - X[free], axis=1).max()); X[free] += damp * (x - X[free]); hist.append(mv)
        if mv < tol: break
    return X.reshape(nR, nT, 3), dict(iterations=len(hist), last_moves=[round(h, 4) for h in hist[-3:]], worst_bend=float(np.sqrt(((L @ X) ** 2).sum(1)).max()), free_points=int(len(free)))
