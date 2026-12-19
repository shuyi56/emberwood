"""Which strands should share their bounced light? Groom locks against light features (John 2026-12-19: "Rethink the
sampling how should we pick guides").

    python3 tools/hair/hair_rt_light_groups.py SCENE_DIR DN_DIR [--k 64,128,256] [--pos-mm 20]

DN_DIR is a hair_rt_denoise.py check folder (noisy.rec, noisy.direct.f32, ref.rgb.f32, scene_noisy.json). Each
model replaces every record's bounced light with a prediction, and the image is checked against the reference:
- locks: the low-mode fit per groom guide (hair_rt_denoise.denoise), the current denoiser;
- features: each record's bounced light is the mean of its K nearest neighbours in light-feature space (the light
  guides are then not fixed strands but the samples whose light state matches). This is the feature-regression
  family of Monte Carlo denoisers (Sen and Darabi 2012, "On filtering the noise from the random parameters in Monte
  Carlo rendering"; Moon, Carr and Yoon 2014, "Adaptive rendering based on weighted local regression"), with hair's
  own features: the optical depth to the sun and to the sky (hair_rt_light_features.py), the hair's density, its
  colour (sigma_a: multiple scattering grows steeply with albedo, Moon and Marschner 2006), and position at POS_MM.
- features + locks: the low-mode fit first, then the feature regression on its residual.
"""
import argparse
import importlib.util as iu
import json
import os
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    s = iu.spec_from_file_location(name, path); m = iu.module_from_spec(s); s.loader.exec_module(m); return m


def features(F, st, jn, pos_mm):
    """per-record feature vectors, each scaled so one unit is a just-noticeable change in the light state"""
    ts = np.log1p(F['tau_sun'][st, jn])           # a unit: e-fold of the sun's optical depth
    tk = np.log1p(F['tau_sky'][st, jn])
    to = np.log1p(F['tau_out'][st, jn])
    de = np.log(F['density'][st, jn] + 0.05)
    sg = np.log(F['sig'][st, jn].mean(1) + 1e-3)   # colour: log absorption
    p = F['pos'][st, jn] / pos_mm
    return np.column_stack([ts * 2, tk * 2, to * 2, de, sg * 2, p]).astype(np.float32)


def knn_mean(X, Y, k, chunk=200000):
    tree = cKDTree(X)
    out = np.zeros_like(Y)
    for a in range(0, len(X), chunk):
        _, idx = tree.query(X[a:a + chunk], k=k, workers=-1)
        out[a:a + chunk] = Y[idx].mean(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sdir'); ap.add_argument('dn')
    ap.add_argument('--k', default='64,128,256'); ap.add_argument('--pos-mm', default='10,20,40')
    ap.add_argument('--modes', type=int, default=12); ap.add_argument('--exposure', type=float, default=0.9)
    a = ap.parse_args()
    D = load('dn', os.path.join(HERE, 'hair_rt_denoise.py'))
    js = json.load(open(os.path.join(a.dn, 'scene_noisy.json')))
    w, h, spp = js['camera']['w'], js['camera']['h'], js['spp']
    F = np.load(os.path.join(a.sdir, 'light_feat.npz'))
    M = F['tau_sun'].shape[1]
    rec = np.fromfile(os.path.join(a.dn, 'noisy.rec'), dtype=np.dtype([('px', '<u4'), ('st', '<u4'), ('s', '<f4'), ('c', '<f4', 3)]))
    direct = np.fromfile(os.path.join(a.dn, 'noisy.direct.f32'), np.float32).reshape(-1, 3).astype(float)
    R = np.fromfile(os.path.join(a.dn, 'ref.rgb.f32'), np.float32).reshape(h, w, 3).astype(float)
    st = rec['st'].astype(np.int64); jn = np.clip(np.round(rec['s'] * (M - 1)).astype(np.int64), 0, M - 1)
    I = np.where(np.isfinite(rec['c']), rec['c'], 0).astype(float)
    guide = np.fromfile(os.path.join(a.sdir, 'crv_guide.u32'), np.uint32)

    bg = np.median(R[:5, :5].reshape(-1, 3), 0)
    hair = np.abs(R - bg).sum(2) > 0.02
    rows = np.where(hair.any(1))[0]; z0, z1 = rows.min(), rows.max()
    regions = dict(roots=(z0, z0 + (z1 - z0) // 5), mid=((z1 - z0) * 2 // 5 + z0, (z1 - z0) * 3 // 5 + z0), ends=(z0 + (z1 - z0) * 4 // 5, z1), all=(z0, z1))

    def score(pred):
        ind = np.stack([np.bincount(rec['px'], weights=pred[:, c], minlength=w * h) for c in range(3)], 1) / spp
        img = (direct + ind).reshape(h, w, 3)
        return score_img(img), img

    def score_img(img):
        r = {}
        for rn, (r0, r1) in regions.items():
            m = hair.copy(); m[:r0] = False; m[r1:] = False
            e = lambda X: a.exposure * X  # noqa: E731
            r[rn] = round(float(np.linalg.norm(D.lab(np.clip(e(img)[m], 0, None)) - D.lab(np.clip(e(R)[m], 0, None)), axis=1).mean()), 2)
        return r

    rep = {}
    rep['noisy'], _ = score(I)
    # the current denoiser: low modes per groom lock, recomputed per record
    t = time.time()
    Dimg, _, lfit = D.denoise(a.dn, 'noisy', w, h, spp, guide, a.modes, want_fit=True)
    rep['locks'] = score_img(Dimg)
    rep['locks_seconds'] = round(time.time() - t, 1)
    best = None
    for pm in [float(x) for x in a.pos_mm.split(',')]:
        X = features(F, st, jn, pm)
        for k in [int(x) for x in a.k.split(',')]:
            t = time.time()
            pred = knn_mean(X, I, k)
            sc, img = score(pred)
            tag = 'features_k%d_pos%g' % (k, pm)
            rep[tag] = dict(dE=sc, seconds=round(time.time() - t, 1))
            print(tag, sc, flush=True)
            if best is None or sc['all'] < best[0]:
                best = (sc['all'], tag, img)
    # features + locks: the low-mode fit, then the feature regression on what it leaves
    for pm in [float(x) for x in a.pos_mm.split(',')]:
        X = features(F, st, jn, pm)
        for k in [int(x) for x in a.k.split(',')]:
            sc, img = score(lfit + knn_mean(X, I - lfit, k))
            tag = 'locks+features_k%d_pos%g' % (k, pm)
            rep[tag] = dict(dE=sc)
            print(tag, sc, flush=True)
            if sc['all'] < best[0]:
                best = (sc['all'], tag, img)
    # position only (the same kNN with the light features zeroed): is it the light state or just a spatial blur?
    pm = float(a.pos_mm.split(',')[1 if ',' in a.pos_mm else 0])
    Xp = features(F, st, jn, pm); Xp[:, :5] = 0
    sc, _ = score(knn_mean(Xp, I, int(a.k.split(',')[1 if ',' in a.k else 0])))
    rep['position_only'] = sc
    print('position only', sc)
    rep['best'] = best[1]
    json.dump(rep, open(os.path.join(a.dn, 'light-groups.json'), 'w'), indent=1)
    sp2 = load('hbr', os.path.join(HERE, 'blonde_render.py'))
    import render as RD
    from PIL import Image
    ims = [(RD.to_srgb(sp2.shoulder(a.exposure * x, 70.0, 82.0)) * 255).clip(0, 255).astype(np.uint8)
           for x in (np.fromfile(os.path.join(a.dn, 'noisy.rgb.f32'), np.float32).reshape(h, w, 3), Dimg, best[2], R)]
    Image.fromarray(np.concatenate(ims, 1)).save(os.path.join(a.dn, 'noisy-locks-features-ref.png'))
    print(json.dumps({k: v for k, v in rep.items() if k in ('noisy', 'locks', 'position_only', 'best')}))


if __name__ == '__main__':
    main()
