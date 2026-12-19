"""Strand-space denoising for hair_rt (John 2026-12-19: "How do you utilize our spectral representation for fast
denoising" ... "Yes").

    python3 tools/hair/hair_rt_denoise.py SCENE_DIR OUT [--view back] [--size 200] [--spp 64] [--ref-spp 1024] [--modes 12]

The spectral rule for hair (PR 137, the hair study): solve a few guides or low modes, rebuild the rest by
interpolation, and check the rebuild against the full solve. Here the solve is the light bounced inside the hair:
1. hair_rt renders with records: each camera sample that lands on a fibre splits into its direct sun term (kept per
   pixel: it carries the shine and glints, and the sun is sampled directly so it is low-noise) and the bounced
   remainder, stored by (strand, position along it).
2. The bounced light of every strand of one guide's lock is fitted as gain_c * G_g(s): G_g the guide's MODES cosine
   modes along the length (the low modes), gain_c one scalar per strand (inner strands of a lock sit in its shade).
   Multiple scattering in hair is smooth along and across strands (Zinke et al. 2008, "Dual scattering approximation
   for fast multiple scattering in hair"; Moon and Marschner 2006), which is what makes the low-mode fit hold.
3. Each sample's bounced light is replaced by the fit at its (strand, s), and the pixels are put back together.
The check: the same view at REF_SPP brute force. Reported: RMSE in linear light and the mean CIE76 colour difference,
for the noisy render and the denoised one, by region (roots, mid-lengths, ends), and the time of each step.
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RT = os.path.normpath(os.path.join(HERE, '../solvers/hair/hair_rt'))
SHRINK = 50.0       # DRAFT: a strand's gain is pulled toward 1 as if from 50 extra samples at the lock's mean


def render(sdir, out, js, view_js):
    j = dict(js); j.update(view_js)
    tmp = os.path.join(out, 'scene_%s.json' % view_js['tag'])
    json.dump(j, open(os.path.join(sdir, 'scene.json'), 'w'), indent=1)
    t = time.time()
    subprocess.run([os.path.join(RT, 'target/release/hair_rt'), sdir, os.path.join(out, view_js['tag'])], check=True)
    json.dump(j, open(tmp, 'w'), indent=1)
    return time.time() - t


def lab(rgb):
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    XYZ = rgb @ M.T
    f = lambda t: np.where(t > 216 / 24389, np.cbrt(np.maximum(t, 0)), (24389 / 27 * t + 16) / 116)  # noqa: E731
    fx, fy, fz = f(XYZ[..., 0] / 0.9505), f(XYZ[..., 1]), f(XYZ[..., 2] / 1.089)
    return np.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], -1)


def denoise(out, tag, w, h, spp, guide, modes, grad=None, want_fit=False):
    rec = np.fromfile(os.path.join(out, tag + '.rec'), dtype=np.dtype([('px', '<u4'), ('st', '<u4'), ('s', '<f4'), ('c', '<f4', 3)]))
    direct = np.fromfile(os.path.join(out, tag + '.direct.f32'), np.float32).reshape(-1, 3).astype(float)
    t = time.time()
    st = rec['st'].astype(np.int64); s = rec['s'].astype(float); I = rec['c'].astype(float)
    I = np.where(np.isfinite(I), I, 0)
    g = guide[st].astype(np.int64); G = int(guide.max()) + 1; nS = len(guide)
    Phi = np.cos(np.pi * np.outer(s, np.arange(modes)))                    # (N, K) cosine modes along the strand
    gain = np.ones(nS)
    for _ in range(3):
        a = gain[st]
        # normal equations per guide: sum a^2 phi phi^T and sum a phi I
        A = np.zeros((G, modes, modes)); B = np.zeros((G, modes, 3))
        for k in range(modes):
            for l in range(k, modes):
                v = np.bincount(g, weights=a * a * Phi[:, k] * Phi[:, l], minlength=G)
                A[:, k, l] = v; A[:, l, k] = v
            for c in range(3):
                B[:, k, c] = np.bincount(g, weights=a * Phi[:, k] * I[:, c], minlength=G)
        if grad is not None:                    # reconnection-shift differences as extra rows (EXPERIMENTAL)
            gst, gPhi, gI, gw = grad
            ga = gain[gst] * gw
            gg = guide[gst].astype(np.int64)
            for k in range(modes):
                for l in range(k, modes):
                    v = np.bincount(gg, weights=ga * gain[gst] * gPhi[:, k] * gPhi[:, l], minlength=G)
                    A[:, k, l] += v
                    if l != k:
                        A[:, l, k] += v
                for c in range(3):
                    B[:, k, c] += np.bincount(gg, weights=ga * gPhi[:, k] * gI[:, c], minlength=G)
        A += 1e-6 * np.eye(modes)[None] * np.maximum(A.trace(axis1=1, axis2=2), 1e-9)[:, None, None]
        coef = np.linalg.solve(A, B)                                           # (G, K, 3)
        Gs = np.einsum('nk,nkc->nc', Phi, coef[g])                            # the guide's curve at each sample
        y = Gs.sum(1); x = I.sum(1)
        num = np.bincount(st, weights=x * y, minlength=nS) + SHRINK * np.bincount(st, weights=y * y, minlength=nS) / np.maximum(np.bincount(st, minlength=nS), 1)
        den = np.bincount(st, weights=y * y, minlength=nS) + SHRINK * np.bincount(st, weights=y * y, minlength=nS) / np.maximum(np.bincount(st, minlength=nS), 1)
        gain = np.where(den > 0, num / np.maximum(den, 1e-12), 1.0)
    fit = gain[st][:, None] * np.einsum('nk,nkc->nc', Phi, coef[g])
    ind = np.stack([np.bincount(rec['px'], weights=fit[:, c], minlength=w * h) for c in range(3)], 1) / spp
    secs = time.time() - t
    if want_fit:
        return (direct + ind).reshape(h, w, 3), secs, fit
    return (direct + ind).reshape(h, w, 3), secs, len(rec)


ALPHA = 0.2         # SOURCED: the primal's weight in the L2 screened Poisson reconstruction (Kettunen et al. 2015,
                    # "Gradient-domain path tracing", alpha 0.2): energy alpha^2 |u - primal|^2 + |grad u - g|^2


def poisson_strands(out, tag, w, h, spp, nstrand, nbr, M=64):
    """Gradient-domain reconstruction in strand space: unknowns at each (strand, node), the base samples as the screened
    primal, the paired differences along the strand and to the neighbour strand as the gradients (Hodge projection: the
    curl of the sampled gradient field, which true radiance does not have, is what the solve throws away)."""
    dt = np.dtype([('px', '<u4'), ('st', '<u4'), ('s', '<f4'), ('ok', '<u4'), ('b', '<f4', 3), ('ds', '<f4', 3), ('dc', '<f4', 3)])
    rec = np.fromfile(os.path.join(out, tag + '.rec'), dtype=dt)
    direct = np.fromfile(os.path.join(out, tag + '.direct.f32'), np.float32).reshape(-1, 3).astype(float)
    t = time.time()
    st = rec['st'].astype(np.int64); jn = np.clip(np.round(rec['s'] * (M - 1)).astype(np.int64), 0, M - 1)
    b = st * M + jn; U = nstrand * M
    fin = lambda x: np.where(np.isfinite(x), x, 0.0)  # noqa: E731
    base, ds, dc = fin(rec['b'].astype(float)), fin(rec['ds'].astype(float)), fin(rec['dc'].astype(float))
    nb_ = np.bincount(b, minlength=U).astype(float)
    mean = np.stack([np.bincount(b, weights=base[:, c], minlength=U) for c in range(3)], 1) / np.maximum(nb_, 1)[:, None]
    rows, cols, wts, gs = [], [], [], []
    oka = (rec['ok'] & 1) > 0
    a_from, a_to = b[oka], (b + 1)[oka]
    okc = ((rec['ok'] & 2) > 0) & (nbr[st] != 0xFFFFFFFF)
    c_from, c_to = b[okc], nbr[st[okc]].astype(np.int64) * M + jn[okc]
    edges_from = np.concatenate([a_from, c_from]); edges_to = np.concatenate([a_to, c_to])
    g = np.concatenate([ds[oka], dc[okc]])
    # aggregate duplicate edges: weight = count, target = mean
    key = edges_from * U + edges_to
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    ef, et = uk // U, uk % U
    gm = np.stack([np.bincount(inv, weights=g[:, c]) for c in range(3)], 1) / cnt[:, None]
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    ne = len(uk)
    B = sp.csr_matrix((np.concatenate([-np.ones(ne), np.ones(ne)]), (np.concatenate([np.arange(ne)] * 2), np.concatenate([ef, et]))), shape=(ne, U))
    Wd = sp.diags(cnt.astype(float))
    A = (B.T @ Wd @ B + sp.diags(ALPHA ** 2 * nb_ + 1e-6)).tocsr()
    pre = sp.diags(1.0 / A.diagonal())
    u = np.zeros((U, 3))
    for c in range(3):
        rhs = B.T @ (cnt * gm[:, c]) + ALPHA ** 2 * nb_ * mean[:, c]
        u[:, c], _ = sla.cg(A, rhs, x0=mean[:, c], M=pre, rtol=1e-6, maxiter=2000)
    ind = np.stack([np.bincount(rec['px'], weights=u[b, c], minlength=w * h) for c in range(3)], 1) / spp
    secs = time.time() - t
    return (direct + ind).reshape(h, w, 3), secs, dict(records=len(rec), edges=int(ne), along=int(oka.sum()), across=int(okc.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sdir'); ap.add_argument('out')
    ap.add_argument('--view', default='back'); ap.add_argument('--size', type=int, default=200)
    ap.add_argument('--spp', type=int, default=64); ap.add_argument('--ref-spp', type=int, default=1024)
    ap.add_argument('--modes', type=int, default=12); ap.add_argument('--exposure', type=float, default=0.9)
    ap.add_argument('--box', default=None)
    ap.add_argument('--charts', action='store_true', help='group by hair_rt_charts.py groups, not by guide')
    ap.add_argument('--shift-mm', type=float, default=0.0,
                    help='EXPERIMENTAL small-shift step in mm (0: shift a whole edge); the difference is scaled to the edge')
    ap.add_argument('--hybrid', action='store_true', help='EXPERIMENTAL hybrid shift: copy random numbers, reconnect at the first long edge')
    ap.add_argument('--reconnect-k', type=float, default=1.0, help='reconnect at the first base edge longer than k times the shift')
    ap.add_argument('--hair-trans', action='store_true', help='the body takes the sun through the hair as forward transmittance')
    ap.add_argument('--hair-shadow', type=int, default=0, help='with --hair-trans: 0 binary, 1 camera fibre via grid and the rest none, 2 all via grid, 3 camera fibre via grid and the rest binary')
    ap.add_argument('--gradient-spp', type=int, default=0, help='also the gradient-domain (Hodge-cut) denoiser at this spp')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    subprocess.run(['cargo', 'build', '--release', '-q'], cwd=RT, check=True)
    import importlib.util as iu
    sp = iu.spec_from_file_location('hrs', os.path.join(HERE, 'hair_rt_scene.py')); S = iu.module_from_spec(sp); sp.loader.exec_module(S)
    js = S.write(None, a.sdir, S.VIEWS[a.view], a.size, a.spp, 32)
    if a.box:                                       # a close-up, in head heights (x0, x1, z0, z1)
        bx = [float(v) for v in a.box.split(',')]
        js['camera']['box'] = [v * 219.0 for v in bx]
        js['camera']['h'] = int(a.size * (bx[3] - bx[2]) / (bx[1] - bx[0]))
    if a.hair_trans:                                # EXPERIMENTAL: sun through the hair onto the body as transmittance
        js['hair_tau'] = json.load(open(os.path.join(a.sdir, 'hair_tau.json')))
        js['hair_shadow'] = a.hair_shadow
    w, h = js['camera']['w'], js['camera']['h']
    guide = np.fromfile(os.path.join(a.sdir, 'crv_guide.u32'), np.uint32)
    gpath = os.path.join(a.sdir, 'crv_group.u32')
    if a.charts and os.path.exists(gpath):          # Hodge charts: locks split at the part, whorl-core strands alone
        guide = np.fromfile(gpath, np.uint32)
    rep = {}
    ref = os.path.join(a.out, 'ref.rgb.f32')
    if a.ref_spp == 0:                  # no check: render, denoise, write the image
        rep['noisy_seconds'] = round(render(a.sdir, a.out, js, dict(tag='noisy', spp=a.spp, seed=5, records=True)), 1)
        D, rep['denoise_seconds'], rep['records'] = denoise(a.out, 'noisy', w, h, a.spp, guide, a.modes)
        sp2 = iu.spec_from_file_location('hbr', os.path.join(HERE, 'blonde_render.py')); m2 = iu.module_from_spec(sp2); sp2.loader.exec_module(m2)
        import render as RD
        from PIL import Image
        Image.fromarray((RD.to_srgb(m2.shoulder(a.exposure * D, 70.0, 82.0)) * 255).clip(0, 255).astype(np.uint8)).save(os.path.join(a.out, 'denoised-%s.png' % a.view))
        print(json.dumps(rep)); return
    if not os.path.exists(ref):
        rep['ref_seconds'] = round(render(a.sdir, a.out, js, dict(tag='ref', spp=a.ref_spp, seed=11)), 1)
    rep['noisy_seconds'] = round(render(a.sdir, a.out, js, dict(tag='noisy', spp=a.spp, seed=5, records=True)), 1)
    R = np.fromfile(ref, np.float32).reshape(h, w, 3).astype(float)
    N = np.fromfile(os.path.join(a.out, 'noisy.rgb.f32'), np.float32).reshape(h, w, 3).astype(float)
    D, rep['denoise_seconds'], rep['records'] = denoise(a.out, 'noisy', w, h, a.spp, guide, a.modes)
    rep['denoise_seconds'] = round(rep['denoise_seconds'], 1)
    imgs = [('noisy', N), ('denoised', D)]
    if a.gradient_spp:
        nbr = np.fromfile(os.path.join(a.sdir, 'crv_nbr.u32'), np.uint32)
        jg = dict(js); jg['files'] = dict(js['files'], crv_nbr='crv_nbr.u32')
        rep['gradient_seconds'] = round(render(a.sdir, a.out, jg, dict(tag='grad', spp=a.gradient_spp, seed=7, gradient=True, shift_mm=a.shift_mm, hybrid=a.hybrid, reconnect_k=a.reconnect_k)), 1)
        Gd, rep['poisson_seconds'], rep['gradient_records'] = poisson_strands(a.out, 'grad', w, h, a.gradient_spp, len(guide), nbr)
        rep['poisson_seconds'] = round(rep['poisson_seconds'], 1)
        imgs.append(('gradient', Gd))
        # the same differences as along-strand rows in the low-mode fit, weighted by their measured variance
        dt = np.dtype([('px', '<u4'), ('st', '<u4'), ('s', '<f4'), ('ok', '<u4'), ('b', '<f4', 3), ('ds', '<f4', 3), ('dc', '<f4', 3)])
        gr = np.fromfile(os.path.join(a.out, 'grad.rec'), dtype=dt)
        m = ((gr['ok'] & 1) > 0) & np.isfinite(gr['ds']).all(1)
        gst = gr['st'][m].astype(np.int64); s1 = gr['s'][m].astype(float)
        cs0 = np.fromfile(os.path.join(a.sdir, js['files']['crv_start']), np.uint32).astype(float)
        s2 = np.minimum(s1 + 1.0 / (cs0[gst + 1] - cs0[gst] - 1.0), 1.0)
        K = np.arange(a.modes)
        gPhi = np.cos(np.pi * np.outer(s2, K)) - np.cos(np.pi * np.outer(s1, K))
        gI = gr['ds'][m].astype(float)
        wv = float(gr['b'][m].astype(float).var() / max(gI.var(), 1e-12)) * a.gradient_spp / a.spp
        rep['gradient_row_weight'] = round(wv, 3)
        t = time.time()
        DG, _, _ = denoise(a.out, 'noisy', w, h, a.spp, guide, a.modes, grad=(gst, gPhi, gI, np.full(len(gst), wv)))
        rep['lowmode_plus_gradient_seconds'] = round(time.time() - t, 1)
        imgs.append(('lowmode+gradient', DG))
    # regions: hair pixels (where the reference differs from the background) split by height thirds of the hair
    bg = np.median(R[:5, :5].reshape(-1, 3), 0)
    hair = np.abs(R - bg).sum(2) > 0.02
    rows = np.where(hair.any(1))[0]
    z0, z1 = rows.min(), rows.max()
    regions = dict(roots=(z0, z0 + (z1 - z0) // 5), mid=((z1 - z0) * 2 // 5 + z0, (z1 - z0) * 3 // 5 + z0), ends=(z0 + (z1 - z0) * 4 // 5, z1))
    e = lambda X: X * a.exposure  # noqa: E731
    for name, img in imgs:
        r = {}
        for rn, (r0, r1) in list(regions.items()) + [('all', (z0, z1))]:
            m = hair.copy(); m[:r0] = False; m[r1:] = False
            d = (e(img) - e(R))[m]
            r[rn] = dict(rmse=round(float(np.sqrt((d ** 2).mean())), 4),
                         dE76=round(float(np.linalg.norm(lab(np.clip(e(img)[m], 0, None)) - lab(np.clip(e(R)[m], 0, None)), axis=1).mean()), 2))
        rep[name] = r
    sp2 = iu.spec_from_file_location('hbr', os.path.join(HERE, 'blonde_render.py')); m2 = iu.module_from_spec(sp2); sp2.loader.exec_module(m2)
    import render as RD
    from PIL import Image
    ims = [(RD.to_srgb(m2.shoulder(a.exposure * x, 70.0, 82.0)) * 255).clip(0, 255).astype(np.uint8) for x in [i for _, i in imgs] + [R]]
    Image.fromarray(np.concatenate(ims, 1)).save(os.path.join(a.out, 'noisy-denoised-ref.png'))
    json.dump(rep, open(os.path.join(a.out, 'report.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
