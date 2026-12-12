"""v03: every long guide traced as a streamline of ONE smooth 3D direction field, so neighbouring guides agree.

    python3 blender/hair/curtain/volume/flow_field.py GUIDES.npz HEADMESH BODY.npz OUT_DIR --cache DIR

Why (research, README "Curves that agree"): in the hair-modelling literature a coherent groom is not a set of curves
drawn one by one. The flow is a single vector field over the volume round the head and every strand is its
streamline (Yu 2001, "Modeling realistic virtual hairstyles"; Fu, Wei, Tai and Quan 2007, "Sketching hairstyles";
the orientation fields of Luo, Li and Rusinkiewicz 2013 and the image-based methods after them). A field has one
direction at each point, so streamlines from neighbouring roots stay neighbours and do not cross: they "form
nonintersecting layers" (Yu 2001) and "nearby strands follow similar flow lines" because the field's smoothness term
pulls neighbouring directions together (Fu 2007). Our guides were drawn by a dozen rules (lay, ropes, front families,
fan, bridge, edge lines, behind/under bangs, the v02 lift); where two rules meet, neighbours disagree, and the hair
Blender grows between them is a ridge or a stripe (agree.py: v02's on-head neighbours differ by over 20 deg in 16% of
pairs, ridges 6.3 mm RMS).

How (Fu 2007's construction, with its numbers where it gives them):
1. A grid of CELL_MM over the hair's volume. The v02 guides are the stream curves: each guide point splats its unit
   tangent onto the 8 nodes round it (trilinear weights), so a node's constraint is the weighted mean direction of
   the guides through it.
2. One field per side of the part (Fu's dividing curve: the part is where the flow splits, so the two sides are
   separate fields; Blender's group IDs do the same for the children). Each solves
       min  sum |grad t|^2 + OMEGA * sum_i w_i |t_i - c_i|^2
   per component (the screened Poisson form of Fu's least squares; Fu uses the Laplacian squared, w = 100). Its
   smoothing length is CELL_MM / sqrt(OMEGA): SMOOTH_MM, set to the reference's measured clump ribbons (7 to 11 mm,
   docs/hair/blender-hair-tools.md, "Clump Hair Curves"): the field keeps the flow of a clump and averages away
   anything finer, which the clump nodes put back. EXPERIMENTAL choice inside a MEASURED size.
3. Near the scalp, a node whose direction points into the head is turned into the scalp's tangent plane (Fu 2007's
   scalp fix, magnitude kept).
4. Every long guide is traced from its own root (Fu: steps of half a cell; here STEP_MM = 1, Yu 2001's 1 mm segments)
   through its side's field, to its old length (the layered cut is unchanged), each step pushed out of the head and
   body by CLEAR_MM (Yu 2001's depth-map push). The first ROOT_MM follow the v02 line itself (the follicle exit and
   the brush lift, which a 5 mm grid cannot hold) and hand over to the field smoothly.
The bangs (part 0) are left as they are.

v04 (v03's renders: the face-frame and front pieces lost their flicks and inward ends, tips moved 60 mm or more on
268 guides, because a smooth field averages away any shape finer than SMOOTH_MM where neighbours differ, and a styled
piece is a deliberate difference). Groomers keep styled pieces as their own groups: Hair Meshes generates each
strand group from its own mesh, Houdini grooms regions as separate guide groups and merges them, Blender parts the
interpolation by group IDs. So the field is solved per (side, group): FRONT is every long guide whose tip ends in
front of the head's centre plane (y < FRONT_Y_MM: the hair falling over the shoulders and chest), BACK the rest.
The flow agrees inside each group and the split between them is the style's own split over the shoulder.

Stages, cached on their own inputs: head, collider, field-<side> (grid, constraints, solve), trace.
"""
import json, os, sys, time, inspect
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import diags, coo_matrix
from scipy.sparse.linalg import cg

HERE = os.path.dirname(os.path.abspath(__file__)); CUR = os.path.dirname(HERE)
sys.path.insert(0, CUR)
import guides as GD          # noqa: E402
SC = GD.SC
MM = GD.MM

CELL_MM = 5.0
SMOOTH_MM = 9.0                                  # clump ribbon width, 7 to 11 mm MEASURED; choice EXPERIMENTAL
OMEGA = (CELL_MM / SMOOTH_MM) ** 2
STEP_MM, CLEAR_MM = 1.0, 1.5                     # Yu 2001's 1 mm segments; clearance EXPERIMENTAL
FRONT_Y_MM = 0.0
ROOT_MM = 15.0                                   # the root's own lift kept from v02 before the field takes over. EXPERIMENTAL
MARGIN_MM = 20.0


def grid_for(P):
    lo = P.min(0) - MARGIN_MM * MM; hi = P.max(0) + MARGIN_MM * MM
    h = CELL_MM * MM
    n = np.ceil((hi - lo) / h).astype(int) + 1
    return lo, h, n


def trilinear(lo, h, n, X):
    f = (X - lo) / h; i0 = np.clip(np.floor(f).astype(int), 0, n - 2); t = np.clip(f - i0, 0, 1)
    idx, w = [], []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ii = (i0[:, 0] + dx) * n[1] * n[2] + (i0[:, 1] + dy) * n[2] + (i0[:, 2] + dz)
                ww = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                idx.append(ii); w.append(ww)
    return np.stack(idx, 1), np.stack(w, 1)


def grid_laplacian(n):
    N = int(np.prod(n)); I = np.arange(N).reshape(n)
    r, c = [], []
    for ax in range(3):
        a = np.take(I, np.arange(n[ax] - 1), axis=ax).ravel(); b = np.take(I, np.arange(1, n[ax]), axis=ax).ravel()
        r += [a, b]; c += [b, a]
    r = np.concatenate(r); c = np.concatenate(c)
    A = coo_matrix((np.ones(len(r)), (r, c)), shape=(N, N)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    return diags(deg) - A


def solve_field(curves, grid, col):
    """curves: list of (k, 3) polylines (root first). Returns the field (N, 3) on the grid."""
    lo, h, n = grid
    P, T = [], []
    for g in curves:
        g = GD.resample(g, 0.5 * CELL_MM * MM)
        if len(g) < 3:
            continue
        t = np.gradient(g, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
        P.append(g); T.append(t)
    P = np.concatenate(P); T = np.concatenate(T)
    idx, w = trilinear(lo, h, n, P)
    N = int(np.prod(n))
    W = np.bincount(idx.ravel(), w.ravel(), N)
    C = np.stack([np.bincount(idx.ravel(), (w * T[:, k][:, None]).ravel(), N) for k in range(3)], 1)
    C = C / np.maximum(W, 1e-9)[:, None]
    Wn = np.minimum(W, 1.0)                     # a node's weight saturates: many guides through it do not stiffen it
    L = grid_laplacian(n)
    A = (L + diags(OMEGA * Wn)).tocsr()
    M = diags(1.0 / A.diagonal())
    F = np.zeros((N, 3))
    for k in range(3):
        b = OMEGA * Wn * C[:, k]
        F[:, k], info = cg(A, b, rtol=1e-6, maxiter=4000, M=M)
    # Fu 2007's scalp fix: near the head, a direction pointing into it is turned into the tangent plane
    X = lo + np.stack(np.unravel_index(np.arange(N), n), 1) * h
    D = X - GD.HC; Rh, r = col.head_r(D); near = (r - Rh) < 2 * CELL_MM * MM
    nr = D / (r[:, None] + 1e-12); inw = np.einsum('ij,ij->i', F, nr)
    fix = near & (inw < 0)
    F[fix] -= inw[fix, None] * nr[fix]
    return F.astype(np.float32), dict(nodes=N, constrained=int((W > 0).sum()))


def sample(F, grid, X):
    lo, h, n = grid
    idx, w = trilinear(lo, h, n, X[None])
    return (F[idx[0]] * w[0][:, None]).sum(0)


def trace(g, F, grid, col):
    """The guide g (root first) re-traced: its first ROOT_MM kept, then the field's streamline to its old length."""
    L0 = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
    gs = GD.resample(g, STEP_MM * MM)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gs, axis=0), axis=1))]
    k0 = int(np.searchsorted(s, ROOT_MM * MM))
    out = list(gs[:max(k0, 2)])
    prev = out[-1] - out[-2]; prev /= np.linalg.norm(prev) + 1e-12
    st = STEP_MM * MM; length = s[min(k0, len(s) - 1)] if k0 < len(s) else s[-1]
    blend_n = int(ROOT_MM / STEP_MM)
    j = 0
    while length < L0 - 1e-9 and j < 5000:
        v = sample(F, grid, out[-1]); m = np.linalg.norm(v)
        d = v / m if m > 0.05 else prev
        u = min(1.0, (j + 1) / blend_n); u = u * u * (3 - 2 * u)       # ease from the v02 direction into the field
        d = (1 - u) * prev + u * d; d /= np.linalg.norm(d) + 1e-12
        p = out[-1] + d * st
        p = col.push(p[None], CLEAR_MM * MM)[0]
        seg = np.linalg.norm(p - out[-1])
        if seg < 1e-9:
            break
        prev = (p - out[-1]) / seg
        out.append(p); length += seg; j += 1
    return np.array(out)


def main():
    import argparse
    ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ('guides', 'headmesh', 'body', 'out')]
    ap.add_argument('--cache', required=True)
    a = ap.parse_args(); t0 = time.time(); times = {}
    parts = SC.cached(a.cache, 'head', ['v1', os.path.getsize(a.headmesh), os.path.getmtime(a.headmesh)], lambda: GD.load_head(a.headmesh))
    B = np.load(a.body); bv = B['body_v'] / GD.M_PER_HH
    col = SC.cached(a.cache, 'collider', [SC.fn_key(GD.head_map), SC.fn_key(GD.body_map), SC.arr_key(parts[0][0], bv)],
                    lambda: GD.Collider(GD.head_map(parts), GD.body_map(bv)))
    d = dict(np.load(a.guides))
    G = d['guides'] / GD.M_PER_HH; part = d['part']; side = d['side']
    curves = {i: G[i][~np.isnan(G[i][:, 0])] for i in range(len(G)) if part[i] == 1}
    allP = np.concatenate(list(curves.values()))
    grid = grid_for(allP)
    src = SC.src_key(inspect.getsource(sys.modules[__name__]))
    grp = {i: int(c[-1, 1] < FRONT_Y_MM * MM) for i, c in curves.items()}         # 1 front, 0 back
    fields, finfo = {}, {}
    for sd in (-1, 1):
        for gp in (0, 1):
            cs = [c for i, c in curves.items() if side[i] == sd and grp[i] == gp]
            t = time.time(); nm = 'field%+d%s' % (sd, 'FB'[1 - gp])
            fields[sd, gp], finfo[nm] = SC.cached(a.cache, nm, [src, SC.arr_key(*cs), SC.arr_key(*grid[:2], grid[2])],
                                                  lambda: solve_field(cs, grid, col))
            finfo[nm]['guides'] = len(cs); times[nm] = round(time.time() - t, 1)
    t = time.time()

    def trace_all():
        out = {}
        for i, c in curves.items():
            out[i] = trace(c, fields[side[i], grp[i]], grid, col)
        return out
    TR = SC.cached(a.cache, 'trace', [src, SC.arr_key(*curves.values()), SC.arr_key(*fields.values())], trace_all)
    times['trace'] = round(time.time() - t, 1)
    m = max(G.shape[1], max(len(c) for c in TR.values())); A = np.full((len(G), m, 3), np.nan)
    for i in range(len(G)):
        c = G[i][~np.isnan(G[i][:, 0])]
        if i in TR:                      # back to the guide's own point count (Blender grows every child at it)
            L = np.linalg.norm(np.diff(TR[i], axis=0), axis=1).sum()
            c = GD.resample(TR[i], L / max(len(c) - 1, 1))[:len(c)]
        A[i, :len(c)] = c
    d['guides'] = A * GD.M_PER_HH
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), **d)
    info = dict(grid=[int(v) for v in grid[2]], cell_mm=CELL_MM, smooth_mm=SMOOTH_MM, omega=round(OMEGA, 3),
                fields={str(k): v for k, v in finfo.items()}, traced=len(TR), times=times, seconds=round(time.time() - t0, 1))
    json.dump(info, open(os.path.join(a.out, 'flow.json'), 'w'), indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
