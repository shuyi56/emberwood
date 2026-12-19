"""Spectral codesign of the riding habit bodice: grain orientation and thickness per piece (EXPERIMENTAL).

John (2026-12-19): "Not wool but the correct orientation and thickness. Use spectral methods like we did for hair.
Read the material science of wool, confirm and do some fast experiments with interpolation."

Reads the repattern's cached stages (tools/solvers/cloth/repattern.py) and, per piece:

1. Builds the piece's cotangent Laplacian on the body and takes its first K modes (as tools/hair/tail_spectral.py
   does on the roots' graph).
2. Strain field. The body asks the flat cut for a strain tensor E = (J^T J - I)/2 at every point. It is projected on
   the modes: how many modes carry it, and how well a few guide points picked by pivoted QR on the modes (Chen et al.
   2015; Manohar et al. 2018, as the hair study) reconstruct it by least squares, against the full field.
3. Orientation. Woven wool is orthotropic: stiff along warp, softer along weft, nearly free in shear. The strain
   energy W(phi) = 1/2 sum A (Kw ew^2 + Kf ef^2 + G g^2) is swept over the grain angle phi, from the full field and
   from the guide reconstruction, and the best angle is compared with the grain the repattern uses.
4. Thickness. A sheet under tension T with bending rigidity B follows the body's shape at wavelengths longer than
   l* = 2 pi sqrt(B / T) and bridges the shorter ones (the bending/tension length of Cerda and Mahadevan 2003). The
   piece's shape is put in the modes, and for each thickness t (B scaled as t^3 from a measured wool) the share of
   shape the cloth follows and the share it bridges are read off.

Constants (MEASURED unless flagged), from Kocic et al. 2008 (AUTEX Res. J. 8(3), FAST on a 138 g/m2 untreated wool):
  bending rigidity warp 6.15, weft 4.23 uN.m; thickness 0.473 mm (T2); extension at 5 gf/cm warp 0.325 %, weft 1.0 %;
  bias extension EB5 6.65 % -> shear rigidity G = 123 / EB5 = 18.5 N/m (FAST formula).
  Kw = 49 N/m / 0.00325, Kf = 49 N/m / 0.010 (secant at the FAST low load: INFERRED as a linear modulus).
  B ~ t^3 within one weave (INFERRED: plate bending, the cloth's own fibres bend more freely, so B grows slower).
  Wear tension T = 49 N/m, the FAST low load 5 gf/cm (GUESSED as the order of a bodice's tension over a corset).

5. The woven's own variable: Chebyshev 1878 nets keep thread lengths and change only the warp/weft angle, so the shear a
   piece needs comes from its Gaussian curvature integrated twice. A potential psi (L psi = M K) stands in for it here
   (EXPERIMENTAL proxy) and is reconstructed from the same gauges.

First results (2026-12-19, outputs in /mnt/project-files/habit-repattern/codesign/): the isotropic (ARAP) strain field
has no spectral gap (32 modes leave 58-60 % error on front and back; 5 % of vertices hold 66-75 % of the residual, at
the dart tip, the shoulder point and the side waist), so gauges cannot rebuild it. The curvature potential is smooth:
16 modes from 32 gauges rebuild it to 10 % (front), 11 % (side body), 3 % (back).

Run: python3 tools/solvers/cloth/codesign_spectral.py REPATTERN_OUT OUT [--quick]
Stages cached in OUT/cache: the modes per piece (keyed on the piece mesh and K).
"""
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import scipy.linalg as sl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repattern as RP  # noqa: E402

GF_CM = 9.80665e-3 / 1e-2          # 1 gf/cm in N/m (0.98 N/m)
WOOL = dict(B_warp=6.15e-6, B_weft=4.23e-6, t=0.473e-3, Kw=5 * GF_CM / 0.00325, Kf=5 * GF_CM / 0.010, G=123 / 6.65)
T_WEAR = 5 * GF_CM                 # GUESSED
K_MODES = 96
THICK_MM = (0.25, 0.47, 1.0, 1.5, 2.3, 3.0)


def piece_mesh(C, p):
    f = C['piece'] == p
    T = C['T'][f]
    vs, inv = np.unique(T, return_inverse=True)
    return vs, inv.reshape(-1, 3)


def cotan_laplacian(X, T):
    n = len(X)
    I, J, W = [], [], []
    for k in range(3):
        a, b, c = T[:, k], T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        u, v = X[a] - X[c], X[b] - X[c]
        cot = np.einsum('ij,ij->i', u, v) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-16)
        I += [a, b]; J += [b, a]; W += [0.5 * cot, 0.5 * cot]
    I, J, W = np.concatenate(I), np.concatenate(J), np.concatenate(W)
    Wm = sp.coo_matrix((W, (I, J)), shape=(n, n)).tocsr()
    L = sp.diags(np.asarray(Wm.sum(1)).ravel()) - Wm
    A = 0.5 * np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1)
    m = np.zeros(n)
    for k in range(3):
        np.add.at(m, T[:, k], A / 3)
    return L.tocsc(), m


def modes(X, T, k):
    L, m = cotan_laplacian(X, T)
    M = sp.diags(m).tocsc()
    lam, V = sla.eigsh(L, k=k, M=M, sigma=-1e-6, which='LM')
    o = np.argsort(lam)
    return dict(lam=np.maximum(lam[o], 0), V=V[:, o], m=m)


def strain_vertex(Xp, Tp, Up):
    """E per triangle in the flat cut's own (u, v) axes, averaged to the vertices by area: (n, 3) = Exx, Eyy, Exy."""
    J, _, _ = RP._frames(Xp, Tp, Up)
    E = 0.5 * (np.transpose(J, (0, 2, 1)) @ J - np.eye(2))
    d1, d2 = Up[Tp[:, 1]] - Up[Tp[:, 0]], Up[Tp[:, 2]] - Up[Tp[:, 0]]
    A = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    f = np.stack([E[:, 0, 0], E[:, 1, 1], E[:, 0, 1]], 1)
    n = len(Up); acc = np.zeros((n, 3)); w = np.zeros(n)
    for k in range(3):
        np.add.at(acc, Tp[:, k], f * A[:, None]); np.add.at(w, Tp[:, k], A)
    return acc / w[:, None], f, A


def wrms(a, b, m):
    return float(np.sqrt((m[:, None] * (a - b) ** 2).sum() / max((m[:, None] * b ** 2).sum(), 1e-30)))


def project(F, Md, k):
    V, m = Md['V'][:, :k], Md['m']
    return V @ (V.T @ (m[:, None] * F))


def qr_guides(Md, k, n):
    _, _, piv = sl.qr(Md['V'][:, :k].T, pivoting=True, mode='economic')
    if n <= k:
        return piv[:n]
    extra = [i for i in np.argsort(-np.abs(Md['V'][:, k - 1])) if i not in set(piv[:k])]
    return np.concatenate([piv[:k], extra[:n - k]])


GAUGE_R = 0.015                    # a guide reads the strain over a 1.5 cm disc, as a real gauge has a footprint


def gauge(F, X, m, idx, r=GAUGE_R):
    out = []
    for i in idx:
        w = m * (np.linalg.norm(X - X[i], axis=1) < r)
        out.append((w[:, None] * F).sum(0) / w.sum())
    return np.array(out)


def fit_from_guides(F, Md, idx, k, X=None):
    V = Md['V'][:, :k]
    y = F[idx] if X is None else gauge(F, X, Md['m'], idx)
    c, *_ = np.linalg.lstsq(V[idx], y, rcond=1e-3)
    return V @ c


def energy_sweep(Ev, m, g0, phis):
    """Orthotropic strain energy (J/m2 x m2 = J/m... per piece, N.m) against grain angle phi from the current grain."""
    out = []
    for ph in phis:
        a = math.atan2(g0[1], g0[0]) + ph
        g = np.array([math.cos(a), math.sin(a)]); gp = np.array([-g[1], g[0]])
        E = np.stack([np.stack([Ev[:, 0], Ev[:, 2]], 1), np.stack([Ev[:, 2], Ev[:, 1]], 1)], 1)
        ew = np.einsum('a,mab,b->m', g, E, g); ef = np.einsum('a,mab,b->m', gp, E, gp)
        gm = 2 * np.einsum('a,mab,b->m', g, E, gp)
        w = 0.5 * (WOOL['Kw'] * ew ** 2 + WOOL['Kf'] * ef ** 2 + WOOL['G'] * gm ** 2)
        out.append([float((m * w).sum()), float((m * 0.5 * WOOL['Kw'] * ew ** 2).sum()),
                    float((m * 0.5 * WOOL['Kf'] * ef ** 2).sum()), float((m * 0.5 * WOOL['G'] * gm ** 2).sum())])
    return np.array(out)


def shape_signal(Xp, Md):
    """The piece's shape as the normal offset from its own best plane... in practice its 3D coordinates in the modes:
    the energy per mode a_k^2 lam_k (membrane) and a_k^2 lam_k^2 (bending) after the rigid and flat modes."""
    a = Md['V'].T @ (Md['m'][:, None] * (Xp - Xp.mean(0)))
    return (a ** 2).sum(1)


def angle_defect(X, T):
    """2 pi minus the corner angles at each vertex (0 on the boundary): the Gaussian curvature it carries."""
    n = len(X)
    ang = np.zeros(n)
    for k in range(3):
        a, b, c = T[:, k], T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        u, v = X[b] - X[a], X[c] - X[a]
        cs = np.einsum('ij,ij->i', u, v) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        np.add.at(ang, a, np.arccos(np.clip(cs, -1, 1)))
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(E, axis=0, return_counts=True)
    bd = np.zeros(n, bool); bd[u[cnt == 1].ravel()] = True
    K = 2 * math.pi - ang
    K[bd] = 0
    return K


def _spread(order, X, n, r=0.03):
    """The n worst vertices at least r apart."""
    out = []
    for i in order:
        if all(np.linalg.norm(X[i] - X[j]) > r for j in out):
            out.append(i)
        if len(out) == n:
            break
    return out


def bend_B(t_m, B0):
    return B0 * (t_m / WOOL['t']) ** 3


def main():
    rp_out, out = sys.argv[1], sys.argv[2]
    quick = '--quick' in sys.argv
    os.makedirs(os.path.join(out, 'cache'), exist_ok=True)
    times = {}
    # the repattern's stages, all cached there
    d = np.load(RP.MESH)
    V, F = d['body_v'].astype(float), d['body_f'].astype(int)
    kmesh = RP._key(V, F)
    m, _, _ = RP.cached(rp_out, 'measure', RP._key(kmesh, RP._code(RP.measure_trunk)), lambda: RP.measure_trunk(V, F))
    ease, fabrics = RP.spec_ease()
    S, _, _ = RP.cached(rp_out, 'shell', RP._key(kmesh, m['R'], ease, RP.CUT, RP._code(RP.build_shell, RP.landmarks, RP.corset)),
                        lambda: RP.build_shell(V, F, m, ease, fabrics))
    iters = 25 if quick else 80
    C, t, hit = RP.cached(rp_out, 'cut', RP._key(S['X'], S['T'], RP.CUT, iters,
                                                 RP._code(RP.labels, RP.split_vertices, RP.fair_cuts, RP.cut_and_flatten)),
                          lambda: RP.cut_and_flatten(S, iters))
    times['repattern stages'] = (round(t, 1), 'cached' if hit else 'built')
    rep, grain = RP.read_pattern(S, C)
    X, U = C['X'], C['U']
    res = {'constants': {k: float(v) for k, v in WOOL.items()}, 'T_wear_N_per_m': T_WEAR, 'pieces': {}}
    figs = {}
    for p, name in enumerate(RP.PIECES):
        vs, Tp = piece_mesh(C, p)
        Xp, Up = X[vs], U[vs]
        Md, t, hit = RP.cached(out, 'modes-%s' % name, RP._key(Xp, Tp, K_MODES, RP._code(cotan_laplacian, modes)),
                               lambda: modes(Xp, Tp, K_MODES))
        times['modes %s' % name] = (round(t, 1), 'cached' if hit else 'built')
        mm = Md['m']
        t0 = time.time()
        Ev, Ef, Af = strain_vertex(Xp, Tp, Up)
        t_full = time.time() - t0
        # 2. the strain field in the modes: truncation, and guides picked by QR
        trunc = {k: wrms(project(Ev, Md, k), Ev, mm) for k in (4, 8, 16, 32, 64, K_MODES)}
        # the smooth part (32 modes) and the defects it leaves: strain concentrated where cut ends meet
        Esm = project(Ev, Md, 32)
        res_e = mm * np.linalg.norm(Ev - Esm, axis=1) ** 2
        o = np.argsort(-res_e)
        defects = dict(share_top5pct_vertices=float(np.cumsum(res_e[o])[len(o) // 20 - 1] / res_e.sum()),
                       share_of_energy_outside_32_modes=float(res_e.sum() / (mm * np.linalg.norm(Ev, axis=1) ** 2).sum()),
                       hotspots_3d_m=[np.round(Xp[i], 3).tolist() for i in _spread(o, Xp, 5)])
        guides = {}
        rng = np.random.default_rng(0)
        for k in (8, 16, 32):
            for n in (k, 2 * k):
                t0 = time.time()
                idx = qr_guides(Md, k, n)
                R = fit_from_guides(Ev, Md, idx, k, Xp)
                tg = time.time() - t0
                ridx = rng.choice(len(Ev), n, replace=False)
                Rr = fit_from_guides(Ev, Md, ridx, k, Xp)
                Pk = project(Ev, Md, k)
                guides['k%d n%d' % (k, n)] = dict(err_qr=wrms(R, Ev, mm), err_random=wrms(Rr, Ev, mm),
                                                   err_trunc=trunc.get(k, None),
                                                   err_qr_vs_smooth=wrms(R, Esm, mm), err_random_vs_smooth=wrms(Rr, Esm, mm),
                                                   err_trunc_vs_smooth=wrms(Pk, Esm, mm), t_s=tg)
        # 3. the grain angle, from the full field and from 2k guides on 16 modes
        phis = np.radians(np.arange(-90, 90.1, 2.0))
        Wf = energy_sweep(Ev, mm, grain[name], phis)
        R16 = fit_from_guides(Ev, Md, qr_guides(Md, 16, 32), 16, Xp)
        Wg = energy_sweep(R16, mm, grain[name], phis)
        Ws = energy_sweep(Esm, mm, grain[name], phis)
        ibs = int(np.argmin(Ws[:, 0]))
        i0 = int(np.argmin(np.abs(phis)))
        ib, ibg = int(np.argmin(Wf[:, 0])), int(np.argmin(Wg[:, 0]))
        # principal strain direction of the smooth field (area-weighted mean tensor of the 16-mode reconstruction)
        Em = (mm[:, None] * project(Ev, Md, 16)).sum(0) / mm.sum()
        ev, evec = np.linalg.eigh(np.array([[Em[0], Em[2]], [Em[2], Em[1]]]))
        a_g = math.degrees(math.atan2(grain[name][1], grain[name][0]))
        a_p = math.degrees(math.atan2(evec[1, 1], evec[0, 1]))
        # 5. the woven's own variable. Woven cloth drapes as a Chebyshev net (Chebyshev 1878, "Sur la coupe des
        # vetements"): the threads keep their length and only the angle between warp and weft changes, and the total
        # Gaussian curvature a net cell covers equals its angle change (Gauss-Bonnet). So the shear the piece needs is
        # set by the integral of K, and the shear field is K integrated twice: a smooth field. EXPERIMENTAL proxy: the
        # potential psi with L psi = M K (K from angle defects at interior vertices), tested with the same gauges.
        Kd = angle_defect(Xp, Tp)
        Ltmp, _ = cotan_laplacian(Xp, Tp)
        Kv = Kd - (Kd * 0 + Kd.sum() / len(Kd))                # zero mean source (Neumann)
        psi = sla.spsolve((Ltmp + 1e-9 * sp.eye(len(Kd))).tocsc(), Kv)
        psi = (psi - (mm * psi).sum() / mm.sum())[:, None]
        Kf_ = (Kd / mm)[:, None]
        net = dict(total_K_deg=float(np.degrees(Kd.sum())), K_abs_deg=float(np.degrees(np.abs(Kd).sum())))
        for k in (8, 16, 32):
            net['k%d n%d' % (k, 2 * k)] = dict(
                psi_trunc=wrms(project(psi, Md, k), psi, mm),
                psi_qr=wrms(fit_from_guides(psi, Md, qr_guides(Md, k, 2 * k), k, Xp), psi, mm),
                K_trunc=wrms(project(Kf_, Md, k), Kf_, mm))
        # 4. thickness: the shape's energy per mode, against the bending/tension wavelength
        sig = shape_signal(Xp, Md)
        lam = Md['lam']
        wl = np.where(lam > 1e-9, 2 * math.pi / np.sqrt(np.maximum(lam, 1e-12)), np.inf)
        e = sig * lam                                 # membrane (tension) energy of each mode's share of the shape
        e[lam < 1e-6] = 0
        cum = np.cumsum(e) / e.sum()
        follow = {}
        for tmm in THICK_MM:
            B = bend_B(tmm * 1e-3, 0.5 * (WOOL['B_warp'] + WOOL['B_weft']))
            ls = 2 * math.pi * math.sqrt(B / T_WEAR)
            # a mode is followed in proportion T lam / (T lam + B lam^2): the cloth's own transfer
            h = T_WEAR / (T_WEAR + B * np.maximum(lam, 0))
            follow['%.2f mm' % tmm] = dict(B_uNm=B * 1e6, l_star_mm=ls * 1e3,
                                          shape_followed=float((e * h).sum() / e.sum()))
        res['pieces'][name] = dict(
            n_vertices=int(len(vs)), K=K_MODES, strain_full_s=t_full,
            truncation_err=trunc, guides=guides, defects=defects, net=net,
            grain=dict(current_deg=a_g, smooth_principal_tension_deg=a_p, principal_strains=ev.tolist(),
                       best_offset_full_deg=math.degrees(phis[ib]), best_offset_guides_deg=math.degrees(phis[ibg]),
                       best_offset_smooth_deg=math.degrees(phis[ibs]),
                       W_smooth_current_over_best=float(Ws[i0, 0] / Ws[ibs, 0]),
                       W_current_mJ=Wf[i0, 0] * 1e3, W_best_mJ=Wf[ib, 0] * 1e3,
                       W_current_split_warp_weft_shear=(Wf[i0, 1:] / Wf[i0, 0]).tolist(),
                       W_bias45_mJ=Wf[int(np.argmin(np.abs(phis - math.radians(45)))), 0] * 1e3),
            shape=dict(wavelength_90pct_cm=float(wl[np.searchsorted(cum, 0.90)] * 100),
                       wavelength_99pct_cm=float(wl[np.searchsorted(cum, 0.99)] * 100),
                       shortest_mode_cm=float(wl[-1] * 100)),
            thickness=follow)
        figs[name] = dict(phis=phis, Wf=Wf, Wg=Wg, Ws=Ws, Esm=Esm, trunc=trunc, guides=guides, Up=Up, Tp=Tp, Ev=Ev, R16=R16,
                          idx=qr_guides(Md, 16, 32), wl=wl, cum=cum)
    t0 = time.time()
    draw(figs, res, out)
    times['draw'] = (round(time.time() - t0, 1), 'built')
    res['times_s'] = times
    json.dump(res, open(os.path.join(out, 'codesign.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


def draw(figs, res, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(figs)
    fig, ax = plt.subplots(3, len(names), figsize=(5 * len(names), 13))
    for j, n in enumerate(names):
        f = figs[n]
        Up, Tp, Ev, R = f['Up'], f['Tp'], f['Ev'], f['R16']
        tr = Ev[:, 0] + Ev[:, 1]
        lim = np.percentile(np.abs(tr), 98)
        a = ax[0, j]
        a.tripcolor(Up[:, 0] * 100, Up[:, 1] * 100, Tp, tr, cmap='RdBu_r', vmin=-lim, vmax=lim, shading='gouraud')
        sm = f['Esm'][:, 0] + f['Esm'][:, 1]
        a.tricontour(Up[:, 0] * 100, Up[:, 1] * 100, Tp, sm, levels=8, colors='k', linewidths=0.4)
        a.set_title('%s: area strain (colour), 32-mode part (lines)' % n); a.set_aspect('equal')
        a = ax[1, j]
        a.tripcolor(Up[:, 0] * 100, Up[:, 1] * 100, Tp, R[:, 0] + R[:, 1], cmap='RdBu_r', vmin=-lim, vmax=lim,
                    shading='gouraud')
        a.plot(Up[f['idx'], 0] * 100, Up[f['idx'], 1] * 100, 'k.', ms=6)
        e = res['pieces'][n]['guides']['k16 n32']['err_qr_vs_smooth']
        a.set_title('16 modes from 32 QR gauges (dots): %.0f%% off the smooth field' % (100 * e)); a.set_aspect('equal')
        a = ax[2, j]
        ph = np.degrees(f['phis'])
        a.plot(ph, f['Wf'][:, 0] * 1e3, 'k-', label='full field')
        a.plot(ph, f['Ws'][:, 0] * 1e3, 'g-', label='32-mode smooth part')
        a.plot(ph, f['Wg'][:, 0] * 1e3, 'r--', label='32 gauges, 16 modes')
        a.plot(ph, f['Wf'][:, 3] * 1e3, 'b:', label='shear share')
        a.axvline(0, color='grey', lw=0.5)
        a.set_xlabel('grain turned from the repattern\'s grain (deg)'); a.set_ylabel('strain energy (mJ)')
        a.set_title('%s: energy against grain angle' % n); a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'codesign-grain.png'), dpi=90)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for n in names:
        f = figs[n]
        ks = sorted(f['trunc']); ax[0].semilogy(ks, [f['trunc'][k] for k in ks], 'o-', label=n)
        th = [float(k.split()[0]) for k in res['pieces'][n]['thickness']]
        ax[1].plot(th, [v['shape_followed'] * 100 for v in res['pieces'][n]['thickness'].values()], 'o-', label=n)
    ax[0].set_xlabel('modes'); ax[0].set_ylabel('relative error of the strain field'); ax[0].legend()
    ax[0].set_title('strain field: truncation error against modes')
    ax[1].set_xlabel('wool thickness (mm), B ~ t^3'); ax[1].set_ylabel('share of the body\'s shape followed (%)')
    ax[1].set_title('thickness: follow or bridge (T = 49 N/m, guessed)'); ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'codesign-spectra.png'), dpi=90)
    plt.close(fig)


if __name__ == '__main__':
    main()
