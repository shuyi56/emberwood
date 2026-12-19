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


def denoise(out, tag, w, h, spp, guide, modes):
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
    return (direct + ind).reshape(h, w, 3), secs, len(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sdir'); ap.add_argument('out')
    ap.add_argument('--view', default='back'); ap.add_argument('--size', type=int, default=200)
    ap.add_argument('--spp', type=int, default=64); ap.add_argument('--ref-spp', type=int, default=1024)
    ap.add_argument('--modes', type=int, default=12); ap.add_argument('--exposure', type=float, default=0.9)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    subprocess.run(['cargo', 'build', '--release', '-q'], cwd=RT, check=True)
    import importlib.util as iu
    sp = iu.spec_from_file_location('hrs', os.path.join(HERE, 'hair_rt_scene.py')); S = iu.module_from_spec(sp); sp.loader.exec_module(S)
    js = S.write(None, a.sdir, S.VIEWS[a.view], a.size, a.spp, 32)
    w, h = js['camera']['w'], js['camera']['h']
    guide = np.fromfile(os.path.join(a.sdir, 'crv_guide.u32'), np.uint32)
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
    # regions: hair pixels (where the reference differs from the background) split by height thirds of the hair
    bg = np.median(R[:5, :5].reshape(-1, 3), 0)
    hair = np.abs(R - bg).sum(2) > 0.02
    rows = np.where(hair.any(1))[0]
    z0, z1 = rows.min(), rows.max()
    regions = dict(roots=(z0, z0 + (z1 - z0) // 5), mid=((z1 - z0) * 2 // 5 + z0, (z1 - z0) * 3 // 5 + z0), ends=(z0 + (z1 - z0) * 4 // 5, z1))
    e = lambda X: X * a.exposure  # noqa: E731
    for name, img in (('noisy', N), ('denoised', D)):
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
    ims = [(RD.to_srgb(m2.shoulder(a.exposure * x, 70.0, 82.0)) * 255).clip(0, 255).astype(np.uint8) for x in (N, D, R)]
    Image.fromarray(np.concatenate(ims, 1)).save(os.path.join(a.out, 'noisy-denoised-ref.png'))
    json.dump(rep, open(os.path.join(a.out, 'report.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
