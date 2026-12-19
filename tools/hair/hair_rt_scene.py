"""Write a hair_rt scene (tools/solvers/hair/hair_rt) for a groom with its blonde colour, render it, tone it.

    python3 tools/hair/hair_rt_scene.py HEAD.json.gz GROOM_DIR COLOUR.npz OUT [--views front,side,back,three]
            [--size 375] [--spp 64] [--children 0] [--nodes 64] [--depth 32] [--cache DIR]
            [--denoise modes|light|none] [--no-trans] [--reference]

The renderer's rule (the lessons of the hair_rt study, tools/solvers/hair/hair_rt/README.md): compute exactly every
part of the light whose structure is known and sample only the rest (the Rao-Blackwell theorem: replacing a sampled
quantity by its expectation never adds variance). So by default:
- the sun reaches the head and body through the hair as forward transmittance from a deep opacity grid (a cached
  stage, hair_rt_light_features.py --trans), not through rare bright chains of fibre bounces (they made the specks);
  between fibres it stays a traced blocked-or-clear test (the grid there lost the backscatter or counted it twice);
- the bounced light on the hair is fitted along each strand (hair_rt_denoise.denoise: 12 cosine modes per guide lock,
  one gain per strand), and the direct sun stays per pixel. --denoise light groups by light state instead (optical
  depth to the sun and sky, density, colour, position: hair_rt_light_groups.py), better (back view dE 2.91 against
  3.16) but about 90 s a view;
- 64 samples plus the fit beats 256 brute force at a quarter of the time (back view: 99 s + 44 s against 470 s);
- --reference renders the check image: --spp samples, the same transmittance, no fit. A brute-force image without
  the transmittance is not a reference any more: it still holds the specks the transmittance removes.

The hair: every hair as its own fibre by default (--children 0 means the groom's hair count, render.grow_children's
children, one hair each), radius HAIR_R_MM. A child stands for its share of the hairs (`hairs`, the front boosted
finer); its radius is scaled so the drawn cross-section matches the hair it carries (coverage = count x diameter).
Each child takes sigma_a node by node from its nearest guide in COLOUR.npz (blonde.py's eumelanin and pheomelanin
absorption, per fibre diameter: the same units Chiang et al. 2016 and pbrt-v3's SigmaAFromConcentration use).

The head (the creator head mesh, mannequin.head_mesh()) and the body (mannequin.ring_body()) are clay triangles.
Light: the blonde key of blonde_render.py (LIGHT0 (-0.12, -0.65, 0.75), turned with the camera as render.Canvas
does), a sun of SUN_HALF_DEG, and a sky. Tone: exposure and the L* 70-82 shoulder of blonde_render.py, then sRGB.

Stages cached on disk (tools/solvers/README.md): the children (the same key as blonde_render.py, so its cache is
shared), the scene arrays (children, colour, nodes, radius), and each view's render (scene, view, spp, depth, code).
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '../mannequin')); sys.path.insert(0, os.path.join(HERE, 'thick_waves'))
import scalp_field as SF  # noqa: E402
import render as RD  # noqa: E402
import stage_cache as SC  # noqa: E402
import mannequin as MQ  # noqa: E402

RT = os.path.normpath(os.path.join(HERE, '../solvers/hair/hair_rt'))
HAIR_R_MM = 0.035            # SOURCED: a 70 um fibre (Robbins, Chemical and Physical Behavior of Human Hair: 50-100 um)
ETA = 1.55                   # SOURCED: the cortex's index (Marschner et al. 2003; Chiang et al. 2016)
BETA_M = 0.3                 # DRAFT: longitudinal roughness (Chiang 2016's default range 0.2-0.4 for human hair)
BETA_N = 0.3                 # DRAFT: azimuthal roughness (same)
ALPHA_DEG = 2.0              # SOURCED: scale tilt 2-4 deg (Marschner et al. 2003); Chiang's default 2
SUN_HALF_DEG = 8.0           # the key as a soft sun (eye_rt's key cone, PR 152)
SUN_E = 3.0                  # DRAFT: the key's irradiance (a white Lambert surface facing it reads 3/pi)
SKY_TOP = (0.40, 0.45, 0.55)
SKY_HOR = (0.65, 0.66, 0.68)
GROUND = (0.25, 0.24, 0.22)
CLAY = (0.42, 0.42, 0.42)
LIGHT0 = (-0.12, -0.65, 0.75)
FULL = (-1.0, 1.0, -1.85, 1.2)
VIEWS = dict(front=0, side=90, back=180, three=135)
# Colour for path tracing (John 2026-12-19, after the first path-traced draft: "Yes" to fixing the orange roots with the
# measured brown). blonde.py's sigma_a was fitted through render.py's single-scatter albedo, so under path tracing the
# lengths came out near white (swatch L* 90) and the root band (0.039, 0.085, 0.135) a light orange (L* 57, a* 12).
# --colour-map chiang maps blonde.py's intended colour (fill) to sigma_a with Chiang et al. 2016's eq. 9, the mapping made
# for multiple scattering (the colour parametrisation of Cycles). --natural measured puts the measured dark brown
# (blonde.NATURAL_TONE, L* 15.15: Braz J Pharm Sci 2018) where the recipe has the natural: each node's share of
# natural is read from the recipe's own fill, (L*_len - L*_node) / (L*_len - L*_natural), and blended in log colour.
NATURAL_HEX = '#28261e'
COLOUR, NATURAL = 'recipe', 'creator'


def srgb_lin(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def colour_sigma(fill):
    """sigma_a per strand node from the recipe's fill colour (Chiang 2016 eq. 9), the natural made the measured one."""
    def lstar(c):
        Y = c @ np.array([0.2126, 0.7152, 0.0722])
        return np.where(Y > 216 / 24389, 116 * np.cbrt(Y) - 16, 24389 / 27 * Y)
    f = np.clip(fill, 1e-4, 1)
    if NATURAL == 'measured':
        nat = srgb_lin(NATURAL_HEX)
        L = lstar(f)
        Llen = np.nanmedian(L[:, 20:], 1, keepdims=True)
        w = np.clip((Llen - L) / np.maximum(Llen - L[:, :1], 1e-3), 0, 1)[..., None]
        flen = np.exp(np.nanmedian(np.log(f[:, 20:]), 1, keepdims=True))
        g = np.exp((1 - w) * np.log(flen) + w * np.log(nat))
        f = np.where(w > 0.02, g, f)
    bn = BETA_N
    d = 5.969 - 0.215 * bn + 2.532 * bn ** 2 - 10.73 * bn ** 3 + 5.574 * bn ** 4 + 0.245 * bn ** 5
    return (np.log(f) / d) ** 2


def resample(P, n):
    ok = ~np.isnan(P[:, 0])
    P = P[ok]
    if len(P) < 2:
        return None
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if s[-1] <= 0:
        return None
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1), np.interp(t, s, np.where(ok)[0][:len(P)])


def build_scene(head, gdir, colour, cache, children, nodes):
    from scipy.spatial import cKDTree
    Gm = dict(np.load(os.path.join(gdir, 'groom.npz'))); C = np.load(colour)
    RD.HEAD_CLOUD = SF.load_head(head); surf = SF.Surface(RD.HEAD_CLOUD); F = SF.build(surf); RD.SCALP_F = F
    n = children or int(round(float(Gm['total'])))
    gk = SC.arr_key(Gm['roots'], Gm['X'][:, ::8])
    pj = os.path.join(gdir, 'part.json')             # the part line (part_stroke.py): children split by its side
    RD.PART = json.load(open(pj)) if os.path.exists(pj) else None
    if RD.PART is not None:
        gk = (gk, RD.PART['coef_mm'], RD.PART['y_end_mm'], SC.src_key(open(os.path.join(HERE, 'part_stroke.py')).read()))
    paths, share = SC.cached(cache, 'children', (gk, n, SC.src_key(open(RD.__file__).read())),
                             lambda: RD.grow_children(F, Gm, n), keep=3)
    if RD.PART is not None:          # colour and the denoise group: the nearest guide on the strand's own side
        import part_stroke as PLN
        near = PLN.nearest_sided(RD.PART, Gm['roots'] * SF.HH_MM, PLN.guide_sides(RD.PART, Gm), paths[:, 0] * SF.HH_MM)
    else:
        near = cKDTree(Gm['roots']).query(paths[:, 0])[1]
    SIG = C['sigma'].astype(float); nN = SIG.shape[1]
    if COLOUR == 'chiang':
        SIG = colour_sigma(C['fill'].astype(float))
    total = float(Gm['total'])
    pts, sig, start, rad, guide = [], [], [0], [], []
    for i in range(len(paths)):
        r = resample(paths[i], nodes)
        if r is None:
            continue
        P, along = r
        k = np.clip(np.round(along * (nN - 1) / max(paths.shape[1] - 1, 1)).astype(int), 0, nN - 1)
        pts.append(P * SF.HH_MM); sig.append(SIG[near[i], k])
        start.append(start[-1] + nodes); guide.append(near[i])
        rad.append(HAIR_R_MM * float(share[i]) * total if np.ndim(share) else HAIR_R_MM * share * total / len(paths))
    pts = np.concatenate(pts).astype(np.float32); sig = np.concatenate(sig).astype(np.float32)
    # head and body triangles, mm
    hm = json.load(gzip.open(MQ.head_mesh()))
    V, Fs, off = [], [], 0
    for o in hm['parts']:
        p = np.array(o['p'], float).reshape(-1, 3); f = np.array(o['f'], int).reshape(-1, 3)
        V.append(p); Fs.append(f + off); off += len(p)
    bv, bf = MQ.ring_body()
    bf = np.asarray(bf)
    tri = np.concatenate([bf[:, [0, 1, 2]], bf[:, [0, 2, 3]]]) + off
    V.append(np.asarray(bv, float)); Fs.append(tri)
    V = (np.concatenate(V) * SF.HH_MM).astype(np.float32); Fs = np.concatenate(Fs).astype(np.uint32)
    return dict(pts=pts, sig=sig, start=np.array(start, np.uint32), rad=np.array(rad, np.float32), tv=V, tf=Fs,
                guide=np.array(guide, np.uint32))


def write(d, sdir, az, size, spp, depth, seed=1, trans=True, records=False):
    os.makedirs(sdir, exist_ok=True)
    names = dict(tri_v='tri_v.f32', tri_f='tri_f.u32', tri_c='tri_c.f32', crv_p='crv_p.f32', crv_sig='crv_sig.f32',
                 crv_start='crv_start.u32', crv_r='crv_r.f32')
    if not os.path.exists(os.path.join(sdir, 'crv_p.f32')):
        d['tv'].tofile(os.path.join(sdir, names['tri_v'])); d['tf'].tofile(os.path.join(sdir, names['tri_f']))
        np.tile(np.array(CLAY, np.float32), (len(d['tv']), 1)).tofile(os.path.join(sdir, names['tri_c']))
        d['pts'].tofile(os.path.join(sdir, names['crv_p'])); d['sig'].tofile(os.path.join(sdir, names['crv_sig']))
        d['start'].tofile(os.path.join(sdir, names['crv_start'])); d['rad'].tofile(os.path.join(sdir, names['crv_r']))
        d['guide'].tofile(os.path.join(sdir, 'crv_guide.u32'))   # each strand's nearest guide (the strand-space denoiser)
    a = math.radians(az)
    L = np.array([LIGHT0[0] * math.cos(a) - LIGHT0[1] * math.sin(a), LIGHT0[0] * math.sin(a) + LIGHT0[1] * math.cos(a), LIGHT0[2]])
    om = 2 * math.pi * (1 - math.cos(math.radians(SUN_HALF_DEG)))
    box = [b * SF.HH_MM for b in FULL]
    js = dict(files=names, spp=spp, max_depth=depth, seed=seed,
              camera=dict(forward=[-math.sin(a), math.cos(a), 0.0], up=[0, 0, 1.0], box=box, w=size,
                          h=int(size * (FULL[3] - FULL[2]) / (FULL[1] - FULL[0]))),
              light=dict(sun_dir=list(L / np.linalg.norm(L)), sun_radiance=[SUN_E / om] * 3, sun_half_deg=SUN_HALF_DEG,
                         sky_top=list(SKY_TOP), sky_horizon=list(SKY_HOR), ground=list(GROUND)),
              hair=dict(eta=ETA, beta_m=BETA_M, beta_n=BETA_N, alpha_deg=ALPHA_DEG), records=records)
    tj = os.path.join(sdir, 'hair_tau.json')
    if trans and os.path.exists(tj):
        js['hair_tau'] = json.load(open(tj))
    json.dump(js, open(os.path.join(sdir, 'scene.json'), 'w'), indent=1)
    return js


def light_denoise(sdir, out, tag, w, h, spp, k=512, pos_mm=40.0):
    """each record's bounced light: the mean of its k nearest records in light state (hair_rt_light_groups.py; back
    view dE 2.91 at k 512 and 40 mm, against 3.16 for the lock fit)"""
    import importlib.util as iu
    sp = iu.spec_from_file_location('hlg', os.path.join(HERE, 'hair_rt_light_groups.py')); LG = iu.module_from_spec(sp); sp.loader.exec_module(LG)
    F = np.load(os.path.join(sdir, 'light_feat.npz'))
    M = F['tau_sun'].shape[1]
    rec = np.fromfile(os.path.join(out, tag + '.rec'), dtype=np.dtype([('px', '<u4'), ('st', '<u4'), ('s', '<f4'), ('c', '<f4', 3)]))
    direct = np.fromfile(os.path.join(out, tag + '.direct.f32'), np.float32).reshape(-1, 3).astype(float)
    st = rec['st'].astype(np.int64); jn = np.clip(np.round(rec['s'] * (M - 1)).astype(np.int64), 0, M - 1)
    I = np.where(np.isfinite(rec['c']), rec['c'], 0).astype(float)
    X = LG.features(F, st, jn, pos_mm)
    pj = os.path.join(sdir, 'part.json')
    if os.path.exists(pj):           # never average light across the part: its side as a far-apart feature
        import part_stroke as PLN
        sd = PLN.side(json.load(open(pj)), F['pos'][st, 0])
        X = np.column_stack([X, 1e3 * sd]).astype(np.float32)
    pred = LG.knn_mean(X, I, k)
    ind = np.stack([np.bincount(rec['px'], weights=pred[:, c], minlength=w * h) for c in range(3)], 1) / spp
    return (direct + ind).reshape(h, w, 3)


def code_key():
    h = hashlib.sha1()
    for f in sorted(os.listdir(os.path.join(RT, 'src'))):
        h.update(open(os.path.join(RT, 'src', f), 'rb').read())
    return h.hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('gdir'); ap.add_argument('colour'); ap.add_argument('out')
    ap.add_argument('--views', default='front,side,back,three'); ap.add_argument('--size', type=int, default=375)
    ap.add_argument('--spp', type=int, default=64); ap.add_argument('--children', type=int, default=0)
    ap.add_argument('--nodes', type=int, default=64); ap.add_argument('--depth', type=int, default=32)
    ap.add_argument('--exposure', type=float, default=1.7); ap.add_argument('--cache', default=None)
    ap.add_argument('--colour-map', default='recipe', choices=['recipe', 'chiang'])
    ap.add_argument('--natural', default='creator', choices=['creator', 'measured'])
    ap.add_argument('--denoise', default='modes', choices=['modes', 'light', 'none'])
    ap.add_argument('--no-trans', action='store_true', help='the sun through the hair onto the body as traced chains (old)')
    ap.add_argument('--reference', action='store_true', help='a check image: --spp samples, transmittance, no fit')
    a = ap.parse_args()
    if a.reference:
        a.denoise = 'none'
    global COLOUR, NATURAL
    COLOUR, NATURAL = a.colour_map, a.natural
    os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'stages')
    import importlib.util as iu
    sp = iu.spec_from_file_location('hbr', os.path.join(HERE, 'blonde_render.py')); m = iu.module_from_spec(sp); sp.loader.exec_module(m)
    from PIL import Image
    subprocess.run(['cargo', 'build', '--release', '-q'], cwd=RT, check=True)
    exe = os.path.join(RT, 'target/release/hair_rt')
    t = time.time()
    Gm = np.load(os.path.join(a.gdir, 'groom.npz')); C = np.load(a.colour)
    pj = os.path.join(a.gdir, 'part.json')
    skey = (SC.arr_key(Gm['roots'], Gm['X'][:, ::8]), open(pj).read() if os.path.exists(pj) else None,
            SC.src_key(open(RD.__file__).read()), SC.src_key(open(os.path.join(HERE, 'part_stroke.py')).read()), SC.arr_key(C['sigma'][:, ::4]), SC.arr_key(C['fill'][:, ::4]), a.colour_map, a.natural, a.children, a.nodes, HAIR_R_MM,
            SC.src_key(open(__file__).read().split('def write')[0]))
    sid = hashlib.sha1(json.dumps(skey, default=str).encode()).hexdigest()[:12]
    sdir = os.path.join(cache, 'hair_rt_scene_' + sid)
    if not os.path.exists(os.path.join(sdir, 'crv_p.f32')):
        d = build_scene(a.head, a.gdir, a.colour, cache, a.children, a.nodes)
        write(d, sdir, 0, a.size, a.spp, a.depth)
        if os.path.exists(pj):
            import shutil
            shutil.copy(pj, os.path.join(sdir, 'part.json'))
        print('scene built %.0f s: %d strands' % (time.time() - t, len(d['rad'])), flush=True)
    else:
        print('scene from cache', flush=True)
    rows, rep = [], {}
    feat = os.path.join(HERE, 'hair_rt_light_features.py')
    if not a.no_trans and not os.path.exists(os.path.join(sdir, 'hair_tau.json')):
        t = time.time()
        write(None, sdir, 0, a.size, a.spp, a.depth)
        subprocess.run([sys.executable, feat, sdir, '--trans'], check=True)
        rep['transmittance_grid_s'] = round(time.time() - t, 1)
    if a.denoise == 'light':
        t = time.time()
        write(None, sdir, 0, a.size, a.spp, a.depth)
        subprocess.run([sys.executable, feat, sdir], check=True)            # cached on its own key
        rep['light_features_s'] = round(time.time() - t, 1)
    dn = iu.spec_from_file_location('hrd', os.path.join(HERE, 'hair_rt_denoise.py')); DN = iu.module_from_spec(dn); dn.loader.exec_module(DN)
    guide = np.fromfile(os.path.join(sdir, 'crv_guide.u32'), np.uint32)
    for v in a.views.split(','):
        az = VIEWS[v]
        js = write(None if os.path.exists(os.path.join(sdir, 'crv_p.f32')) else {}, sdir, az, a.size, a.spp, a.depth,
                   trans=not a.no_trans, records=a.denoise != 'none')
        vk = hashlib.sha1(json.dumps([sid, js, code_key()]).encode()).hexdigest()[:12]
        raw = os.path.join(cache, 'hair_rt_view_%s' % vk)
        t = time.time()
        if not os.path.exists(raw + '.rgb.f32'):
            subprocess.run([exe, sdir, raw], check=True)
        meta = json.load(open(raw + '.json'))
        img = np.fromfile(raw + '.rgb.f32', np.float32).reshape(meta['h'], meta['w'], 3).astype(float)
        t2 = time.time()
        dnf = raw + '.dn_%s.f32' % a.denoise                          # the fit is a stage too, keyed on the view
        if a.denoise != 'none' and os.path.exists(dnf):
            img = np.fromfile(dnf, np.float32).reshape(meta['h'], meta['w'], 3).astype(float)
        elif a.denoise != 'none':
            if a.denoise == 'modes':
                img, _, _ = DN.denoise(cache, os.path.basename(raw), meta['w'], meta['h'], meta['spp'], guide, 12)
            else:
                img = light_denoise(sdir, cache, os.path.basename(raw), meta['w'], meta['h'], meta['spp'])
            img.astype(np.float32).tofile(dnf)
        fit_s = round(time.time() - t2, 1)
        out = (RD.to_srgb(m.shoulder(a.exposure * img, 70.0, 82.0)) * 255).clip(0, 255).astype(np.uint8)
        Image.fromarray(out).save(os.path.join(a.out, 'pt-%s.png' % v))
        rows.append(out); rep[v] = dict(seconds=meta['seconds'], wall=round(time.time() - t, 1), spp=meta['spp'],
                                        denoise=a.denoise, fit_s=fit_s, transmittance='hair_tau' in js)
        print(v, rep[v], flush=True)
    h = min(r.shape[0] for r in rows)
    Image.fromarray(np.concatenate([r[:h] for r in rows], 1)).save(os.path.join(a.out, 'pt-row.png'))
    json.dump(rep, open(os.path.join(a.out, 'pt.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
