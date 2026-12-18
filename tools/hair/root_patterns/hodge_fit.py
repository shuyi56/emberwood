"""The root field as a flow on the scalp: Hodge split and a two-Poisson model of the whorl (John 2026-12-18, "how do real
vortex solvers use it").

    python3 tools/hair/root_patterns/hodge_fit.py HEAD.json.gz OUT [--cache DIR]

Two tests on the scalp_field growth field (the field every groom starts from; it is built from rules, so this measures
how well point charges reproduce that construction, not a photo of real hair):

  1. Hodge split (Helmholtz on a surface): v = grad(phi) + N x grad(psi), solved by least squares on the scalp's point
     cloud with a moving least squares gradient. The sources rho = Lap(phi) and vortices omega = Lap(psi) show where
     the field's information sits. A vortex method keeps omega only and gets the flow back by a Poisson solve
     (Biot-Savart); Chorin's projection removes grad(phi) by one Poisson solve.
  2. The vortex-method model: one source and one vortex at the whorl (a Gaussian core each), two Poisson solves with
     phi = psi = 0 on the hairline (Dirichlet), v = -grad(phi) - gamma N x grad(psi). Fit gamma and the vortex core,
     and measure the angle error against the field, by region.
  3. A part as a line of sources: Poisson with a source line on the part curve, v = -grad(phi_part), against the
     study's rule-built comb ("away from the part"), for the straight and S-curve parts.

Writes OUT/hodge.png and OUT/hodge.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import scalp_field as SF  # noqa: E402
import stage_cache as SC  # noqa: E402
import study as ST  # noqa: E402

MM = SF.MM
N_SAMPLES = 16000          # TOOL: scalp samples (sphere-wide; ~7,000 land on the scalp)
K_NEIGH = 12               # TOOL: neighbours for the gradient and the graph
CORE_SRC_MM = 6.0          # TOOL: the source's core (a point charge smoothed over a few samples)


def setup(head):
    surf = SF.Surface(SF.load_head(head))
    F = SF.build(surf, n=N_SAMPLES)
    m = F['mask']
    P, N, v = F['P'][m], F['N'][m], F['dir'][m]
    tree_all = cKDTree(F['P'])
    _, ja = tree_all.query(P, K_NEIGH + 1)
    boundary = ~m[ja].all(1)                                   # a neighbour off the scalp: the hairline
    return dict(P=P, N=N, v=v, boundary=boundary, whorl=F['whorl'], theta=F['theta'][m], inside=F['inside'][m])


def operators(P, N):
    """Moving least squares gradient G (3n x n) in each point's tangent plane, its rotation J G (N x grad), and a
    Gaussian kNN graph Laplacian L (n x n)."""
    n = len(P)
    d, j = cKDTree(P).query(P, K_NEIGH + 1)
    j = j[:, 1:]; d = d[:, 1:]
    rows, cols, vals = [], [], []
    for i in range(n):
        A = P[j[i]] - P[i]
        A = A - np.outer(A @ N[i], N[i])
        M = np.linalg.pinv(A, rcond=1e-6)                     # 3 x k: grad = M (f_j - f_i)
        for c in range(3):
            rows += [3 * i + c] * (K_NEIGH + 1)
            cols += list(j[i]) + [i]
            vals += list(M[c]) + [-M[c].sum()]
    G = sp.csr_matrix((vals, (rows, cols)), shape=(3 * n, n))
    # J: v -> N x v, block diagonal
    r, c_, x = [], [], []
    for i in range(n):
        a, b, cc = N[i]
        C = np.array([[0, -cc, b], [cc, 0, -a], [-b, a, 0]])
        for p in range(3):
            for q in range(3):
                if C[p, q]:
                    r.append(3 * i + p); c_.append(3 * i + q); x.append(C[p, q])
    J = sp.csr_matrix((x, (r, c_)), shape=(3 * n, 3 * n))
    sig = np.median(d)
    w = np.exp(-(d / sig) ** 2)
    W = sp.coo_matrix((w.ravel(), (np.repeat(np.arange(n), K_NEIGH), j.ravel())), shape=(n, n)).tocsr()
    W = W.maximum(W.T)
    L = sp.diags(np.asarray(W.sum(1)).ravel()) - W
    return dict(G=G, JG=J @ G, L=L.tocsr())


def angle_deg(a, b):
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def poisson(L, rhs, fixed):
    """L x = rhs with x = 0 on the fixed nodes (the hairline)."""
    free = ~fixed
    x = np.zeros(L.shape[0])
    x[free] = sla.spsolve(L[free][:, free].tocsc(), rhs[free])
    return x


def gauss(P, c, r_mm):
    g = np.exp(-(np.linalg.norm(P - c, axis=1) / (r_mm * MM)) ** 2)
    return g / g.sum()


def run(head):
    D = setup(head)
    P, N, v, bd = D['P'], D['N'], D['v'], D['boundary']
    O = operators(P, N)
    G, JG, L = O['G'], O['JG'], O['L']
    n = len(P)
    vt = v.ravel()
    rep = dict(samples=n, hairline_nodes=int(bd.sum()))
    # 1. Hodge split with boundary conditions (so the parts are orthogonal and unique): the curl-free part is the
    # projection onto gradients (phi free at the hairline: Chorin's projection, G^T G phi = G^T v), the
    # divergence-free part the projection of the rest onto rotated gradients with psi = 0 on the hairline, the
    # harmonic part what is left (the flow the boundary carries, with no source or vortex inside)
    GtG = (G.T @ G).tocsc() + 1e-8 * sp.identity(n, format='csc')
    phi = sla.spsolve(GtG, G.T @ vt)
    vg = (G @ phi).reshape(n, 3)
    r1 = vt - vg.ravel()
    CtC = (JG.T @ JG).tocsr()
    free = ~bd
    psi = np.zeros(n)
    psi[free] = sla.spsolve(CtC[free][:, free].tocsc(), (JG.T @ r1)[free])
    vc = (JG @ psi).reshape(n, 3)
    res = v - vg - vc
    rho, omg = GtG @ phi, CtC @ psi                    # the sources and vortices (weak div and curl of the field)
    en = lambda x: float((x ** 2).sum())
    tot = en(v)
    rep['hodge_energy_share'] = dict(curl_free=round(en(vg) / tot, 3), div_free=round(en(vc) / tot, 3),
                                     harmonic=round(en(res) / tot, 3))
    # where the charges sit: share of |rho| and |omega| within 30 mm of the whorl, against that disc's share of area
    interior = ~bd
    near = np.linalg.norm(P - D['whorl'], axis=1) < 30 * MM
    rep['charge_near_whorl_share'] = dict(source=round(float(np.abs(rho[near & interior]).sum() / np.abs(rho[interior]).sum()), 3),
                                          vortex=round(float(np.abs(omg[near & interior]).sum() / np.abs(omg[interior]).sum()), 3),
                                          area_share=round(float(near.mean()), 3))
    # compression in the vortex method's terms (the hairline's outflow kept as boundary data): keep the m largest sources and vortices, solve both Poisson problems
    # again (psi = 0 on the hairline), add the harmonic part back, and measure the angle against the field
    sparse = []
    for keep in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        def top(q):
            k = max(1, int(keep * interior.sum()))
            t = np.sort(np.abs(q[interior]))[-k]
            # (the hairline's own charges are kept: they are the outflow through the boundary, the sink every
            # source on the scalp drains to, i.e. the boundary condition, not content)
            return np.where((interior & (np.abs(q) >= t)) | bd, q, 0.0)
        ph2 = sla.spsolve(GtG, top(rho))
        ps2 = np.zeros(n); ps2[free] = sla.spsolve(CtC[free][:, free].tocsc(), top(omg)[free])
        w2 = (G @ ph2).reshape(n, 3) + (JG @ ps2).reshape(n, 3) + res
        sparse.append(dict(charges_kept=keep, nodes=int(max(1, int(keep * interior.sum()))),
                           angle_mean_deg=round(float(angle_deg(w2, v).mean()), 2),
                           angle_p95_deg=round(float(np.percentile(angle_deg(w2, v), 95)), 2)))
    rep['sparse_charges'] = sparse
    # 2. two point charges and two Poisson solves (the vortex method), fitted
    sgrad = lambda f: (G @ f).reshape(n, 3)
    rgrad = lambda f: (JG @ f).reshape(n, 3)
    phi_s = poisson(L, gauss(P, D['whorl'], CORE_SRC_MM), bd)
    gs = -sgrad(phi_s)
    gs /= np.maximum(np.linalg.norm(gs, axis=1, keepdims=True), 1e-12)
    src_only = angle_deg(gs, v)
    best = None
    for core in (8.0, 12.0, 16.0, 20.0, 26.0, 34.0):
        psi_c = poisson(L, gauss(P, D['whorl'], core), bd)
        gc = -rgrad(psi_c)
        gcn = np.linalg.norm(gc, axis=1).max()
        gsn = np.linalg.norm(sgrad(phi_s), axis=1)
        for gam in np.linspace(-3, 3, 61):
            w = -sgrad(phi_s) / np.maximum(gsn, 1e-12)[:, None] * 1.0 + gam * gc / gcn
            e = angle_deg(w, v)
            if best is None or e.mean() < best[0]:
                best = (e.mean(), core, gam, e)
    e = best[3]
    # 2b. the same two charges plus the hairline as boundary data: the field's own direction on the hairline nodes,
    # less what the charges already give there, carried inward harmonically (componentwise Laplace with those
    # values fixed). The temples and the frontal lean are hairline directions, so they become boundary data
    free_ = ~bd
    Lff = L[free_][:, free_].tocsc(); Lfb = L[free_][:, bd]

    def harm(bvals):                                   # harmonic extension of boundary vectors
        out = np.zeros((n, 3)); out[bd] = bvals
        for c in range(3):
            out[free_, c] = sla.spsolve(Lff, -(Lfb @ bvals[:, c]))
        return out
    gsn = np.linalg.norm(sgrad(phi_s), axis=1)
    ws = -sgrad(phi_s) / np.maximum(gsn, 1e-12)[:, None]
    Hv, Hs = harm(v[bd]), harm(ws[bd])
    bestb = None
    for core in (8.0, 12.0, 16.0, 20.0, 26.0, 34.0):           # refit the vortex with the boundary in place
        gc = -rgrad(poisson(L, gauss(P, D['whorl'], core), bd)); gc /= np.linalg.norm(gc, axis=1).max()
        Hc = harm(gc[bd])
        for gam in np.linspace(-3, 3, 61):               # (the correction is linear in gamma)
            wb = ws + gam * gc + Hv - Hs - gam * Hc
            wb = wb - (wb * N).sum(1, keepdims=True) * N
            eb_ = angle_deg(wb, v)
            if bestb is None or eb_.mean() < bestb[0]:
                bestb = (eb_.mean(), core, gam, eb_)
    eb = bestb[3]
    front = (np.abs(D['theta']) < 0.9) & (P[:, 2] > 0.65)
    temple = (np.abs(D['theta']) > 0.7) & (np.abs(D['theta']) < 2.0) & (P[:, 2] < 0.85)
    crown = np.linalg.norm(P - D['whorl'], axis=1) < 40 * MM
    reg_ = lambda x: dict(all=round(float(x.mean()), 1), crown_40mm=round(float(x[crown].mean()), 1),
                          front=round(float(x[front].mean()), 1), temples=round(float(x[temple].mean()), 1),
                          p95=round(float(np.percentile(x, 95)), 1))
    rep['two_poisson'] = dict(source_only=reg_(src_only), source_plus_vortex=reg_(e),
                              plus_hairline_boundary=reg_(eb), boundary_fit_core_mm=bestb[1], boundary_fit_gamma=round(float(bestb[2]), 2), vortex_core_mm=best[1],
                              gamma=round(float(best[2]), 2),
                              note='gamma < 0 is clockwise seen from outside; the frontal lean and the temples are '
                                   'the harmonic and boundary part that two point charges cannot carry')
    # 3. a part as a line of sources (straight and S), against the study's rule-built comb (in the part's zone)
    parts = {}
    for nm in ('straight', 's_curve', 'zigzag'):
        pat = ST.PATTERNS[nm]
        kind, x0, amp, lam = pat['part']
        x, y = ST.chart(P)
        yy = np.linspace(ST.PART_FRONT_Y, ST.PART_END_Y, 200)
        xp = ST.part_x(kind, x0, amp, lam, yy)
        # the part curve's nodes: nearest samples to the curve in the chart
        tr = cKDTree(np.c_[x, y])
        _, idx = tr.query(np.c_[xp, yy])
        rhs = np.zeros(n); np.add.at(rhs, idx, 1.0)
        rhs = rhs / rhs.sum()
        ph = poisson(L, rhs, bd)
        g = -sgrad(ph)
        gv = growth = ST.growth(P, N, pat)
        cmb, side = ST.comb(P, N, pat, gv)
        xpp = ST.part_x(kind, x0, amp, lam, np.clip(y, ST.PART_FRONT_Y, ST.PART_END_Y))
        zone = (np.abs(x - xpp) < 30) & (y > ST.PART_FRONT_Y + 10) & (y < ST.PART_END_Y - 10)
        ea = angle_deg(g, cmb)
        parts[nm] = dict(nodes=int(zone.sum()), mean_deg=round(float(ea[zone].mean()), 1),
                         p95_deg=round(float(np.percentile(ea[zone], 95)), 1))
        if nm == 's_curve':
            keep_s = (g, zone)
    rep['part_as_source_line'] = parts
    return rep, dict(P=P, rho=rho, omg=omg, v=v, err=e, errb=eb, src=src_only, res=res, bd=bd, part=keep_s)


def draw(rep, A, out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P = A['P']
    x, y = ST.chart(P)
    fig, axs = plt.subplots(1, 5, figsize=(25, 5.6))
    lim = lambda a: np.percentile(np.abs(a[~A['bd']]), 99)
    for ax, f, ttl, cm in ((axs[0], A['rho'], 'sources rho = Lap(phi)', 'RdBu_r'),
                           (axs[1], A['omg'], 'vortices omega = Lap(psi)', 'PuOr')):
        f = np.where(A['bd'], 0, f)
        ax.scatter(x, -y, c=f, s=5, cmap=cm, vmin=-lim(f), vmax=lim(f))
        ax.set_title(ttl)
    sc = axs[2].scatter(x, -y, c=A['src'], s=5, cmap='magma', vmin=0, vmax=60)
    axs[2].set_title('source only: angle error (deg), mean %.1f' % rep['two_poisson']['source_only']['all'])
    axs[3].scatter(x, -y, c=A['err'], s=5, cmap='magma', vmin=0, vmax=60)
    axs[3].set_title('source + vortex (core %g mm): mean %.1f' % (rep['two_poisson']['vortex_core_mm'],
                                                                   rep['two_poisson']['source_plus_vortex']['all']))
    axs[4].scatter(x, -y, c=A['errb'], s=5, cmap='magma', vmin=0, vmax=60)
    axs[4].set_title('+ hairline as boundary data: mean %.1f' % rep['two_poisson']['plus_hairline_boundary']['all'])
    fig.colorbar(sc, ax=axs[2:].tolist(), shrink=0.7, label='angle error against scalp_field (deg)')
    for ax in axs:
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-150, 150); ax.set_ylim(-170, 150)
    fig.suptitle('The growth field as a flow (top view, front at the top). Hodge split %s; two Poisson solves at the whorl'
                 % json.dumps(rep['hodge_energy_share']))
    fig.savefig(out, dpi=85); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('out'); ap.add_argument('--cache', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, 'cache')
    key = (SC.arr_key(SF.load_head(a.head)), SC.file_key(SF.__file__), SC.file_key(__file__), SC.file_key(ST.__file__))
    rep, A = SC.cached(cache, 'hodge', key, lambda: run(a.head))
    draw(rep, A, os.path.join(a.out, 'hodge.png'))
    json.dump(rep, open(os.path.join(a.out, 'hodge.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
