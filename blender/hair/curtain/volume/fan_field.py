"""The fall as a solved fan (v17). John: "read how you get roots that fan out properly and not fall straight".

Source: Fu, Wei, Tai & Quan 2007, "Sketching Hairstyles" (SBIM). The hair's direction is a 3D vector field on a grid,
solved from a few constraints by least squares on the discrete Laplacian:
    E = sum_i |Lap(t_i)|^2 + (w/2) sum_{i in C} |t_i - c_i|^2,   w = 100,  solved per component.
Strands are then traced from the roots through the field. The constraints carry each root's own direction down the
strand, so neighbouring roots that point apart keep pointing apart (a fan) instead of all taking one lean per height.
Cutting texts agree: sections are laid out as spokes from the apex and each lock is combed at right angles to its
parting and projected from the head's curve (Pivot Point distribution; open-exam-prep 7.1). Yu 2001 (hair modelling
with vector fields) points hair away from a centre for the same radial spread.

Constraints (Fu's "stream curves" and boundary constraints):
  1. ROOTS: the approved root curves (v16 guides while they lie within ON_MM of the scalp): their tangents.
  2. OUTLINE: the photo's measured lean (smooth_sketch.FALL_DEG, curtain.jpg) on the outermost hair only, below the
     temple. Fu's strokes are drawn on the silhouette; the inside is filled by the solve, not set by height.
  3. Scalp penetration (Fu sec. 4): near the scalp an inward vector is projected onto the tangent plane.
Domain: grid voxels outside the head and body and within DOMAIN_MM of the v16 hair (Fu used a bounding volume of 50K
variables; the band keeps it near that).

Stages, each cached on its own inputs: sdf (shared with blowout_hang), constraints, field solve, trace.
"""
import argparse, inspect, json, os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import blowout_hang as BH  # noqa: E402  (make_sdf, units, stage_cache, hang_rods)
SC, HR = BH.SC, BH.HR
M_PER_HH, MM = BH.M_PER_HH, BH.MM
MMS = 219.0
import smooth_sketch as SK  # noqa: E402  (FALL_Z_MM, FALL_DEG, CHIN_Z_MM)

W = 100.0               # Fu 2007 soft-constraint weight
VOX_MM = 8.0            # grid step (Fu: 50K variables over the hair's bounding volume)
DOMAIN_MM = 40.0        # grid band around the v16 hair
ON_MM = 22.0            # a guide point within this of the scalp is a root constraint (root lift <= ~20 mm, v08g)
OUTLINE_MM = 15.0       # the outline shell: within this of the outermost hair at its height and azimuth
OUTLINE_TOP_MM = 150.0  # outline constraints only below this height above the chin (below the temple, photo field)
STEP_MM = 2.0
CLEAR_MM = 3.0


def grid_domain(G, sdf):
    P = np.concatenate([g[np.isfinite(g).all(1)] for g in G])
    v = VOX_MM * MM; pad = DOMAIN_MM * MM + v
    lo = P.min(0) - pad; hi = P.max(0) + pad
    ax = [np.arange(lo[c], hi[c] + v, v) for c in range(3)]
    X = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    dh, _ = cKDTree(P[::3]).query(X, distance_upper_bound=DOMAIN_MM * MM)
    d, _ = HR._sample(sdf, X)
    keep = np.isfinite(dh) & (d > -VOX_MM * MM)
    return dict(lo=lo, v=v, shape=tuple(len(a) for a in ax), keep=keep.reshape([len(a) for a in ax]))


def constraints(G, sdf):
    """Root tangents and outline leans, as (points, vectors, kind)."""
    Pc, Vc, K = [], [], []
    allP = []
    for g in G:
        g = g[np.isfinite(g).all(1)]
        if len(g) < 4:
            continue
        d, _ = HR._sample(sdf, g)
        off = np.where(d > ON_MM * MM)[0]
        k = off[0] if len(off) else len(g)
        t = np.gradient(g, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
        if k > 2:
            Pc.append(g[:k]); Vc.append(t[:k]); K.append(np.zeros(k, int))
        allP.append(g)
    P = np.concatenate(allP)
    # outline: outermost hair per (height, azimuth) bin, below the temple
    zmm = P[:, 2] * MMS - SK.CHIN_Z_MM
    r = np.hypot(P[:, 0], P[:, 1]); az = np.arctan2(P[:, 0], -P[:, 1])
    zb = np.floor(zmm / 10).astype(int); ab = np.floor(np.degrees(az) / 10).astype(int)
    key = zb * 1000 + ab
    rmax = {}
    for kk, rr in zip(key, r):
        if rr > rmax.get(kk, 0):
            rmax[kk] = rr
    sel = (np.array([rmax[kk] for kk in key]) - r < OUTLINE_MM * MM) & (zmm < OUTLINE_TOP_MM)
    Q = P[sel]
    F = np.array([SK.fall_dir(q) for q in Q])
    Pc.append(Q); Vc.append(F); K.append(np.ones(len(Q), int))
    return np.concatenate(Pc), np.concatenate(Vc), np.concatenate(K)


def solve(dom, Pc, Vc):
    keep = dom['keep']; shape = dom['shape']; n = int(keep.sum())
    idx = -np.ones(shape, int); idx[keep] = np.arange(n)
    # graph Laplacian (6-neighbour, uniform mean over the neighbours inside the domain): Lap(t_i) = mean(t_j) - t_i
    rows, cols, vals = [], [], []
    ii = np.argwhere(keep)
    nb = np.zeros(n)
    pairs = []
    for ax in range(3):
        for s in (-1, 1):
            j = ii.copy(); j[:, ax] += s
            ok = (j[:, ax] >= 0) & (j[:, ax] < shape[ax])
            jj = -np.ones(len(ii), int); jj[ok] = idx[tuple(j[ok].T)]
            m = jj >= 0
            pairs.append((np.where(m)[0], jj[m])); nb[np.where(m)[0]] += 1
    for a, b in pairs:
        rows.append(a); cols.append(b); vals.append(1.0 / nb[a])
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(-np.ones(n))
    D = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    # constraints: the mean constraint vector per voxel
    q = np.round((Pc - dom['lo']) / dom['v']).astype(int)
    ok = np.all((q >= 0) & (q < np.array(shape)), 1)
    ci = -np.ones(len(q), int); ci[ok] = idx[tuple(q[ok].T)]
    m = ci >= 0
    C = np.zeros((n, 3)); cnt = np.zeros(n)
    np.add.at(C, ci[m], Vc[m]); np.add.at(cnt, ci[m], 1)
    has = cnt > 0
    C[has] /= cnt[has, None]; C[has] /= np.linalg.norm(C[has], axis=1)[:, None] + 1e-12
    S = sp.diags(has.astype(float) * W / 2)
    A = (D.T @ D + S).tocsc()
    lu = spla.splu(A)
    T = np.stack([lu.solve(S @ C[:, c]) for c in range(3)], 1)
    full = np.zeros(shape + (3,), np.float32); full[keep] = T
    return dict(t=full, lo=dom['lo'], v=dom['v'], n=n, n_con=int(has.sum()))


def sample(F, X):
    q = ((X - F['lo']) / F['v']).T
    return np.stack([ndi.map_coordinates(F['t'][..., c], q, order=1, mode='nearest') for c in range(3)], 1)


def trace(G, F, sdf):
    out = np.full_like(G, np.nan); st = STEP_MM * MM
    for gi, g0 in enumerate(G):
        g = g0[np.isfinite(g0).all(1)]
        if len(g) < 4:
            out[gi, :len(g)] = g; continue
        L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        d, _ = HR._sample(sdf, g)
        off = np.where(d > ON_MM * MM)[0]
        k = off[0] if len(off) else len(g)
        path = list(g[:k]); s = np.linalg.norm(np.diff(g[:k], axis=0), axis=1).sum() if k > 1 else 0.0
        p = g[k - 1].copy() if k else g[0].copy()
        prev = (g[k - 1] - g[k - 2]) if k > 1 else np.array([0, 0, -1.0]); prev /= np.linalg.norm(prev) + 1e-12
        while s < L:
            v1 = sample(F, p[None])[0]; v1 /= np.linalg.norm(v1) + 1e-12
            if v1 @ prev < 0:
                v1 = prev                      # never fold back (Fu stops a stream where the field dies)
            v2 = sample(F, (p + 0.5 * st * v1)[None])[0]; v2 /= np.linalg.norm(v2) + 1e-12
            if v2 @ prev < 0:
                v2 = v1
            dd, gr = HR._sample(sdf, p[None]); gr = gr[0] / (np.linalg.norm(gr[0]) + 1e-12)
            if dd[0] < CLEAR_MM * MM and v2 @ gr < 0:
                v2 = v2 - (v2 @ gr) * gr; v2 /= np.linalg.norm(v2) + 1e-12      # Fu: project onto the tangent plane
            p = p + st * v2
            dd, gr = HR._sample(sdf, p[None])
            if dd[0] < CLEAR_MM * MM:
                p = p + (CLEAR_MM * MM - dd[0]) * gr[0] / (np.linalg.norm(gr[0]) + 1e-12)
            path.append(p.copy()); s += st; prev = v2
        P = np.array(path)
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        t = np.linspace(0, l[-1], len(g))
        out[gi, :len(g)] = np.stack([np.interp(t, l, P[:, c]) for c in range(3)], 1)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('guides'); ap.add_argument('out')
    ap.add_argument('--cache', default=None)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); tm = {}
    d = dict(np.load(a.guides, allow_pickle=True))
    G = d['guides'] / M_PER_HH; hv = d['head_v'] / M_PER_HH; bv = d['body_v'] / M_PER_HH
    bv = bv[bv[:, 2] < -0.12]
    sdf = SC.cached(a.cache, 'bh_sdf', [SC.arr_key(hv, bv), SC.fn_key(BH.make_sdf), BH.HANG['voxel_mm']],
                    lambda: BH.make_sdf(hv, bv))
    src = SC.src_key(inspect.getsource(sys.modules[__name__])); gk = SC.arr_key(np.nan_to_num(G))
    t = time.time()
    Pc, Vc, K = SC.cached(a.cache, 'fan_con', [src, gk, SC.arr_key(sdf['d']), SK.FALL_DEG], lambda: constraints(G, sdf))
    tm['constraints'] = time.time() - t; t = time.time()
    dom = SC.cached(a.cache, 'fan_dom', [src, gk, SC.arr_key(sdf['d'])], lambda: grid_domain(G, sdf))
    F = SC.cached(a.cache, 'fan_field', [src, SC.arr_key(Pc, Vc, dom['keep'])], lambda: solve(dom, Pc, Vc))
    tm['solve'] = time.time() - t; t = time.time()
    T = SC.cached(a.cache, 'fan_trace', [src, gk, SC.arr_key(F['t'])], lambda: trace(G, F, sdf))
    tm['trace'] = time.time() - t
    d['guides'] = T * M_PER_HH
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), **d)
    rep = dict(variables=F['n'], constrained_voxels=F['n_con'], root_constraints=int((K == 0).sum()),
               outline_constraints=int((K == 1).sum()), seconds={k: round(v, 1) for k, v in tm.items()},
               total=round(time.time() - t0, 1))
    json.dump(rep, open(os.path.join(a.out, 'fan_report.json'), 'w'), indent=1); print(json.dumps(rep))


if __name__ == '__main__':
    main()
