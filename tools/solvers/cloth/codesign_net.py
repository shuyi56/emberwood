"""Woven (Chebyshev-net) flattening of the bodice pieces, grain sweep, and dart-tip terms for the spectral fit
(EXPERIMENTAL).

Why. codesign_spectral.py found that the isotropic (ARAP) flattening puts 99 % of the strain into thread stretch,
where real wool puts it into shear (FAST: shear rigidity 18.5 N/m against a warp secant of 15,000 N/m, Kocic et al.
2008). Woven cloth drapes as a Chebyshev net (Chebyshev 1878): the warp and weft threads keep their length and only
the angle between them changes. This is the kinematic drape model of composite preforming (Allaoui et al. 2011,
arXiv 1110.5178), where a woven sheet wrinkles once its shear passes a locking angle.

1. Net flattening. A local/global solve like ARAP (Liu et al. 2008), with a different local step: each triangle's
   map from the flat cut to the body, J, is fitted, its two columns (the warp along flat x, the weft along flat y)
   are scaled to unit length, and the angle between them is left free. A small share BETA of the nearest rotation is
   blended in for the cloth's own shear stiffness (GUESSED at 0.02 for stability; the measured ratio is about 0.001).
2. Grain sweep. The flattening starts from the ARAP cut turned so that the grain lies at phi from the repattern's
   grain, for phi in -90..90. For each start: the shear angle field (p50, p95, max), the threads' stretch, and the
   grain the net settles to (it may turn, since a rotation of the whole cut is no longer free).
3. Dart-tip terms. In the plate equations curvature is a source of stress, and a dart is a wedge disclination whose
   tip is a stress singularity (Seung and Nelson 1988, Phys. Rev. A 38, 1005). So the strain field is a smooth part
   plus a few singular parts at known places. The fit puts, at each cut end found on the flat outline (a corner
   turning by more than 40 degrees: dart tips, armhole and neck ends), the terms log r, cos 2t and sin 2t (the
   angular shape of a wedge disclination's strain, INFERRED) next to the first k modes, and the gauge test of
   codesign_spectral is run again, with and without them, on the ARAP strain and on the net's shear field.

First results (2026-12-19, /mnt/project-files/habit-repattern/codesign/net.json, net-grain.png):
- Without the lock the front's net collapsed (shear near 90 deg) from 14 of 18 starts; the lock holds every start.
- The shear the net needs hardly depends on the grain: front p95 14-16 deg, side body 5.6-6.7, back 5.9-6.7 over all
  starts. Thread stretch falls from ARAP's p95 5.1 / 2.6 / 1.9 % to 1.1-1.8 / 0.4-0.9 / 0.5-0.8 %.
- The gauge fit stays poor on the net's shear (front, 32 modes + tips: 50 % off). The shear field has sharp lines that
  run along the threads: the net equation (theta_uv = -K sin theta) is hyperbolic, its characteristics are the
  threads, so Laplacian modes (an elliptic basis) are the wrong basis. Next: seed the net from two thread curves.

Run: python3 tools/solvers/cloth/codesign_net.py REPATTERN_OUT OUT
Stages cached in OUT/cache: the net flattening per piece and start angle, keyed on the mesh, the start and the code.
Small (seconds per piece), so numpy, not Rust.
"""
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repattern as RP  # noqa: E402
import codesign_spectral as CS  # noqa: E402
tension = RP.tension

BETA = 0.02
LOCK_DEG = 40.0          # shear locking angle: GUESSED (no measured value for wool found; woven reinforcements lock
                         # near 40-60 deg in picture-frame tests). Past it the net stops shearing and the threads strain.
ITERS = 60
PHIS = tuple(range(0, 90, 10))         # the net has no preferred thread, so phi and phi + 90 give the same cut
CORNER_DEG = 40.0


# ------------------------------------------------------------------ 1. the net flattening
def net_flatten(X, T, U0, iters=ITERS, beta=BETA):
    n = len(X)
    P, _, _, _ = tension.local_frames(X, T)
    C = tension.cot_weights(P)
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j = T[:, k], T[:, (k + 1) % 3]; w = C[:, k]
        rows += [i, j, i, j]; cols += [i, j, j, i]; vals += [w, w, -w, -w]
    L = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsc()
    pin = int(np.argmin(X[:, 2]))
    L = L.tolil(); L[pin, :] = 0; L[pin, pin] = 1.0; L = L.tocsc()
    solve = spla.factorized(L)
    # the 3D frame's own second moment, for the fitted map
    Mxx = np.zeros((len(T), 2, 2))
    for k in range(3):
        dx = P[:, k] - P[:, (k + 1) % 3]
        Mxx += C[:, k, None, None] * dx[:, :, None] * dx[:, None, :]
    U = U0.copy()
    hist = []
    for it in range(iters):
        Q = U[T]
        S = np.zeros((len(T), 2, 2))
        for k in range(3):
            du = Q[:, k] - Q[:, (k + 1) % 3]; dx = P[:, k] - P[:, (k + 1) % 3]
            S += C[:, k, None, None] * du[:, :, None] * dx[:, None, :]
        Us, _, Vts = np.linalg.svd(S)
        R = Us @ Vts
        bad = np.linalg.det(R) < 0
        if bad.any():
            Us[bad, :, 1] *= -1; R[bad] = Us[bad] @ Vts[bad]
        A = S @ np.linalg.pinv(Mxx)                       # 3D frame -> flat, fitted
        det = np.linalg.det(A)
        ok = np.abs(det) > 1e-9
        J = np.where(ok[:, None, None], np.linalg.inv(np.where(ok[:, None, None], A, np.eye(2))), R.transpose(0, 2, 1))
        J = J / np.maximum(np.linalg.norm(J, axis=1, keepdims=True), 1e-12)   # warp and weft threads at unit length
        J = lock(J, LOCK_DEG)
        detJ = np.linalg.det(J)
        okJ = np.abs(detJ) > 0.05                          # a net cell sheared flat cannot be inverted: use the rotation
        An = np.where(okJ[:, None, None], np.linalg.inv(np.where(okJ[:, None, None], J, np.eye(2))), R)
        Tgt = (1 - beta) * An + beta * R
        b = np.zeros((n, 2))
        for k in range(3):
            i, j = T[:, k], T[:, (k + 1) % 3]
            d = np.einsum('mab,mb->ma', Tgt, P[:, k] - P[:, (k + 1) % 3]) * C[:, k, None]
            np.add.at(b, i, d); np.add.at(b, j, -d)
        b[pin] = U[pin]
        U = np.column_stack([solve(b[:, 0]), solve(b[:, 1])])
        if it % 10 == 0 or it == iters - 1:
            hist.append(float(np.abs(net_measures(X, T, U)['thread']).mean()))
    return dict(U=U, hist=np.array(hist))


def lock(J, lock_deg):
    """Hold the angle between the two unit thread columns within 90 +- lock_deg, turning both about their bisector."""
    j1, j2 = J[:, :, 0], J[:, :, 1]
    a = np.arccos(np.clip((j1 * j2).sum(1), -1, 1))
    lo, hi = math.radians(90 - lock_deg), math.radians(90 + lock_deg)
    ac = np.clip(a, lo, hi)
    b = j1 + j2
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    be = np.arctan2(b[:, 1], b[:, 0])
    sg = np.sign(j1[:, 0] * j2[:, 1] - j1[:, 1] * j2[:, 0]); sg[sg == 0] = 1
    k1, k2 = be - sg * ac / 2, be + sg * ac / 2
    Jn = J.copy()
    ch = ac != a
    Jn[ch, 0, 0], Jn[ch, 1, 0] = np.cos(k1[ch]), np.sin(k1[ch])
    Jn[ch, 0, 1], Jn[ch, 1, 1] = np.cos(k2[ch]), np.sin(k2[ch])
    return Jn


def net_measures(X, T, U):
    """Per triangle: the shear angle (deg, 0 = square net) and the threads' stretch (warp = flat x, weft = flat y)."""
    J, _, _ = RP._frames(X, T, U)
    lw, lf = np.linalg.norm(J[:, :, 0], axis=1), np.linalg.norm(J[:, :, 1], axis=1)
    c = np.einsum('mi,mi->m', J[:, :, 0], J[:, :, 1]) / np.maximum(lw * lf, 1e-12)
    shear = np.degrees(np.arcsin(np.clip(c, -1, 1)))
    return dict(shear=shear, thread=np.concatenate([lw - 1, lf - 1]), lw=lw, lf=lf, J=J)


def turn(U, g, phi_deg):
    """Turn the flat cut so the grain g, then phi more, lies along flat x."""
    a = math.atan2(g[1], g[0]) + math.radians(phi_deg)
    c, s = math.cos(-a), math.sin(-a)
    return (U - U.mean(0)) @ np.array([[c, -s], [s, c]]).T


def grain_on_body(X, T, U):
    """The warp's direction on the body, as an angle from the plumb line (deg), area-weighted."""
    J, ex, ey = RP._frames(X, T, U)
    w3 = J[:, 0, 0, None] * ex + J[:, 1, 0, None] * ey
    A = tension.areas(X, T)
    v = w3[:, 2] / np.maximum(np.linalg.norm(w3, axis=1), 1e-12)
    v = np.where(v < 0, -v, v)                           # the warp has no sense
    return float(np.degrees(np.arccos(np.clip((A * v).sum() / A.sum(), -1, 1))))


# ------------------------------------------------------------------ 3. dart-tip terms
def outline_corners(U, T, deg=CORNER_DEG):
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(E, axis=0, return_counts=True)
    be = u[cnt == 1]
    nb = {}
    for a, b in be:
        nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
    out = []
    for v, ns in nb.items():
        if len(ns) != 2:
            out.append(v); continue
        d1, d2 = U[ns[0]] - U[v], U[ns[1]] - U[v]
        # use neighbours a few steps out, so grid steps do not count as corners
        p1, p2 = _walk(nb, v, ns[0], 4), _walk(nb, v, ns[1], 4)
        d1, d2 = U[p1] - U[v], U[p2] - U[v]
        c = np.dot(d1, d2) / max(np.linalg.norm(d1) * np.linalg.norm(d2), 1e-12)
        ang = math.degrees(math.acos(np.clip(c, -1, 1)))
        if 180 - ang > deg:
            out.append(v)
    # one per cluster (2 cm)
    keep = []
    for v in out:
        if all(np.linalg.norm(U[v] - U[k]) > 0.02 for k in keep):
            keep.append(v)
    return np.array(keep, int)


def _walk(nb, start, nxt, steps):
    prev, cur = start, nxt
    for _ in range(steps - 1):
        ns = [x for x in nb.get(cur, []) if x != prev]
        if len(nb.get(cur, [])) != 2 or not ns:
            break
        prev, cur = cur, ns[0]
    return cur


def singular_basis(U, corners, eps=0.004):
    cols = []
    for c in corners:
        d = U - U[c]
        r = np.sqrt((d ** 2).sum(1) + eps ** 2); t = np.arctan2(d[:, 1], d[:, 0])
        cols += [np.log(r), np.cos(2 * t) * np.exp(-r / 0.05), np.sin(2 * t) * np.exp(-r / 0.05)]
    return np.array(cols).T if cols else np.zeros((len(U), 0))


def m_orth(B, m):
    """Orthonormalise the columns of B in the mass inner product."""
    Wh = np.sqrt(m)[:, None]
    Q, R = np.linalg.qr(Wh * B)
    keep = np.abs(np.diag(R)) > 1e-8 * np.abs(np.diag(R)).max()
    return Q[:, keep] / Wh


def fit_test(Fld, Md, Up, Xp, corners, k):
    m = Md['m']
    base = Md['V'][:, :k]
    out = {}
    for tag, B in (('modes', base), ('modes+tips', np.hstack([base, singular_basis(Up, corners)]))):
        Q = m_orth(B, m)
        P = Q @ (Q.T @ (m[:, None] * Fld))
        nb = Q.shape[1]
        _, _, piv = sl.qr(Q.T, pivoting=True, mode='economic')
        idx = piv[:min(2 * nb, len(piv))] if 2 * nb <= Q.shape[0] else piv
        if len(idx) < 2 * nb:
            extra = np.setdiff1d(np.argsort(-np.abs(Q).sum(1)), idx)[:2 * nb - len(idx)]
            idx = np.concatenate([idx, extra])
        y = CS.gauge(Fld, Xp, m, idx)
        c, *_ = np.linalg.lstsq(Q[idx], y, rcond=1e-3)
        out[tag] = dict(basis=int(nb), gauges=int(len(idx)), trunc=CS.wrms(P, Fld, m), gauge=CS.wrms(Q @ c, Fld, m))
    return out


# ------------------------------------------------------------------ main
def main():
    rp_out, out = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.join(out, 'cache'), exist_ok=True)
    d = np.load(RP.MESH)
    V, F = d['body_v'].astype(float), d['body_f'].astype(int)
    kmesh = RP._key(V, F)
    m, _, _ = RP.cached(rp_out, 'measure', RP._key(kmesh, RP._code(RP.measure_trunk)), lambda: RP.measure_trunk(V, F))
    ease, fabrics = RP.spec_ease()
    S, _, _ = RP.cached(rp_out, 'shell', RP._key(kmesh, m['R'], ease, RP.CUT, RP._code(RP.build_shell, RP.landmarks, RP.corset)),
                        lambda: RP.build_shell(V, F, m, ease, fabrics))
    C, _, _ = RP.cached(rp_out, 'cut', RP._key(S['X'], S['T'], RP.CUT, 80,
                                               RP._code(RP.labels, RP.split_vertices, RP.fair_cuts, RP.cut_and_flatten)),
                        lambda: RP.cut_and_flatten(S, 80))
    rep, grain = RP.read_pattern(S, C)
    res = {'BETA': BETA, 'pieces': {}}
    times = {}
    figs = {}
    for p, name in enumerate(RP.PIECES):
        vs, Tp = CS.piece_mesh(C, p)
        Xp, Up = C['X'][vs], C['U'][vs]
        Md, _, _ = RP.cached(out, 'modes-%s' % name, RP._key(Xp, Tp, CS.K_MODES, RP._code(CS.cotan_laplacian, CS.modes)),
                             lambda: CS.modes(Xp, Tp, CS.K_MODES))
        A = tension.areas(Xp, Tp)
        sweep = []
        t_net = 0.0
        best = None
        for phi in PHIS:
            U0 = turn(Up, grain[name], phi)
            r, t, hit = RP.cached(out, 'net-%s-%d' % (name.replace(' ', '_'), phi),
                                  RP._key(Xp, Tp, U0, ITERS, BETA, LOCK_DEG, RP._code(net_flatten, lock)),
                                  lambda: net_flatten(Xp, Tp, U0))
            t_net += t
            nm = net_measures(Xp, Tp, r['U'])
            row = dict(phi=phi, locked_share=float(A[np.abs(nm['shear']) > LOCK_DEG - 0.5].sum() / A.sum()), shear_p50=RP._pct(np.abs(nm['shear']), A, 0.5), shear_p95=RP._pct(np.abs(nm['shear']), A, 0.95),
                       shear_max=float(np.abs(nm['shear']).max()),
                       thread_p95=float(np.percentile(np.abs(nm['thread']), 95)),
                       warp_from_plumb_deg=grain_on_body(Xp, Tp, r['U']))
            sweep.append(row)
            if best is None or row['shear_p95'] < best[0]['shear_p95']:
                best = (row, r['U'], nm)
        times['net %s (%d starts)' % (name, len(PHIS))] = round(t_net, 1)
        U_ar = turn(Up, grain[name], 0)
        nm0 = net_measures(Xp, Tp, U_ar)
        # 3. the gauge test with dart-tip terms, on the ARAP strain and on the best net's shear
        corners = outline_corners(best[1], Tp)
        Ev, _, _ = CS.strain_vertex(Xp, Tp, Up)
        sh = np.zeros(len(vs)); w = np.zeros(len(vs))
        for k in range(3):
            np.add.at(sh, Tp[:, k], best[2]['shear'] * A); np.add.at(w, Tp[:, k], A)
        sh = (sh / w)[:, None]
        tests = {}
        for k in (16, 32):
            tests['arap strain k%d' % k] = fit_test(Ev, Md, Up, Xp, outline_corners(Up, Tp), k)
            tests['net shear k%d' % k] = fit_test(sh, Md, best[1], Xp, corners, k)
        res['pieces'][name] = dict(sweep=sweep, best_phi=best[0]['phi'], best=best[0],
                                   arap_as_net=dict(shear_p95=RP._pct(np.abs(nm0['shear']), A, 0.95),
                                                    thread_p95=float(np.percentile(np.abs(nm0['thread']), 95))),
                                   corners=int(len(corners)), fit=tests)
        figs[name] = dict(U=best[1], T=Tp, shear=best[2]['shear'], sweep=sweep, corners=corners, sh=sh)
    t0 = time.time()
    draw(figs, res, out)
    times['draw'] = round(time.time() - t0, 1)
    res['times_s'] = times
    json.dump(res, open(os.path.join(out, 'net.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


def draw(figs, res, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(figs)
    fig, ax = plt.subplots(2, len(names), figsize=(5.5 * len(names), 9.5))
    for j, n in enumerate(names):
        f = figs[n]
        U, T = f['U'] * 100, f['T']
        a = ax[0, j]
        im = a.tripcolor(U[:, 0], U[:, 1], T, facecolors=f['shear'], cmap='RdBu_r', vmin=-30, vmax=30)
        # the threads: lines of constant flat x (warp runs along x, so weft lines are x = const) every 2 cm
        for x0 in np.arange(np.floor(U[:, 0].min() / 2) * 2, U[:, 0].max(), 2):
            a.axvline(x0, color='k', lw=0.2, alpha=0.5)
        for y0 in np.arange(np.floor(U[:, 1].min() / 2) * 2, U[:, 1].max(), 2):
            a.axhline(y0, color='k', lw=0.2, alpha=0.5)
        a.plot(U[f['corners'], 0], U[f['corners'], 1], 'k^', ms=7)
        b = res['pieces'][n]['best']
        a.set_title('%s, net cut, grain %+d deg: shear p95 %.0f, max %.0f deg\n(warp along x; triangles: cut ends)'
                    % (n, b['phi'], b['shear_p95'], b['shear_max']), fontsize=9)
        a.set_aspect('equal'); plt.colorbar(im, ax=a, shrink=0.6, label='shear angle (deg)')
        a = ax[1, j]
        sw = f['sweep']
        ph = [r['phi'] for r in sw]
        a.plot(ph, [r['shear_p50'] for r in sw], 'o-', label='shear p50')
        a.plot(ph, [r['shear_p95'] for r in sw], 'o-', label='shear p95')
        a.plot(ph, [r['thread_p95'] * 100 for r in sw], 's--', label='thread stretch p95 (%)')
        a.set_xlabel('grain start, turned from the repattern\'s grain (deg)'); a.set_ylabel('deg / %')
        a.set_title('%s: what the net needs against the grain angle' % n, fontsize=9); a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'net-grain.png'), dpi=90)
    plt.close(fig)


if __name__ == '__main__':
    main()
