"""The thick-waves groom rendered in the lived-in blonde of blonde.py, on the mannequin (render.py's renderer).

    python3 tools/hair/thick_waves/blonde_render.py HEAD.json.gz GROOM_DIR COLOUR.npz OUT [--size 750] [--children 24000]
            [--views front,side,back,close] [--mode clay,full]

COLOUR.npz is blonde.py's output: per guide node the dyed fill colour and sigma_a. Each child takes its nearest guide's
colour node by node (children are blended from guides of their own 1 in section, render.grow_children, so a child sits
on the same side of the section's bend as its nearest guide and the crest paint carries to it).

The light and the calibration are hair/blonde_render.py's, set for the blonde against John's photo (docs/hair/blonde-dye.md):
key LIGHT0 (-0.12, -0.65, 0.75), SPEC_GAIN 1.0, DIFF_FLOOR 0.6, colour-tinted shadow (Zinke dual scattering), exposure
1.7, highlight shoulder at L* 70 to 82.

Stages cached on disk: the children (head, groom, count), each view (children, colour, renderer source, light, view).
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '../../mannequin'))
import scalp_field as SF, stage_cache as SC   # noqa: E402
import mannequin as MQ                         # noqa: E402
import render as RD                            # noqa: E402
import importlib.util as _iu                   # noqa: E402  (hair/blonde_render.py's highlight roll-off; the same file name here)
_sp = _iu.spec_from_file_location('hair_blonde_render', os.path.join(HERE, '..', 'blonde_render.py'))
_m = _iu.module_from_spec(_sp); _sp.loader.exec_module(_m); shoulder = _m.shoulder

FULL = (-1.0, 1.0, -1.85, 1.2)        # (the cut ends hang to z -1.73 HH, below render.Canvas's default box)
VIEWS = dict(front=(0, FULL), side=(90, FULL), back=(180, FULL), three=(135, FULL),
             close=(180, (-0.42, 0.42, -1.8, -0.55)),   # the back's wave zone
             part=(0, (-0.35, 0.35, 0.55, 1.08)))       # the parting and the shadow root from the front


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('gdir'); ap.add_argument('colour'); ap.add_argument('out')
    ap.add_argument('--size', type=int, default=750); ap.add_argument('--children', type=int, default=24000)
    ap.add_argument('--views', default='front,side,back,close'); ap.add_argument('--mode', default='clay,full')
    ap.add_argument('--exposure', type=float, default=1.7); ap.add_argument('--cache', default=None)
    ap.add_argument('--trt', type=float, default=None)   # render.TRT_GAIN (default: render's)
    ap.add_argument('--tint-k', type=float, default=0.1)   # render.COLOUR_SHADOW_K, fitted to the Cycles mat (fit_tint.py)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'stages')
    from PIL import Image
    from scipy.spatial import cKDTree
    Gm = dict(np.load(os.path.join(a.gdir, 'groom.npz'))); C = np.load(a.colour)
    RD.HEAD_CLOUD = SF.load_head(a.head); surf = SF.Surface(RD.HEAD_CLOUD); F = SF.build(surf); RD.SCALP_F = F
    body = MQ.body_table()
    gk = SC.arr_key(Gm['roots'], Gm['X'][:, ::8])
    t = time.time()
    paths, share = SC.cached(cache, 'children', (gk, a.children, SC.src_key(open(RD.__file__).read())),
                             lambda: RD.grow_children(F, Gm, a.children), keep=3)
    print('children %.0f s' % (time.time() - t), flush=True)
    hpc = float(Gm['total']) * share
    near = cKDTree(Gm['roots']).query(paths[:, 0])[1]          # (the child's nearest guide: the one it clumps to)
    FILL, SIG = C['fill'].astype(float), C['sigma'].astype(float)
    nN = FILL.shape[1]

    def dye_at(child, along):
        n = np.clip(np.round(along).astype(int), 0, nN - 1); k = near[child]
        return SIG[k, n], FILL[k, n]
    RD.DYE = dye_at
    RD.LIGHT0 = np.array([-0.12, -0.65, 0.75]); RD.DIFF_FLOOR = 0.6; RD.COLOUR_SHADOW = True; RD.SPEC_GAIN = 1.0
    RD.COLOUR_SHADOW_K = a.tint_k
    if a.trt is not None:
        RD.TRT_GAIN = a.trt
    ck = SC.arr_key(C['fill'][:, ::4], C['sigma'][:, ::4])
    rk = (SC.src_key(open(RD.__file__).read()), list(RD.LIGHT0), RD.DIFF_FLOOR, RD.COLOUR_SHADOW, RD.SPEC_GAIN, RD.COLOUR_SHADOW_K, RD.TRT_GAIN, a.exposure)
    rows = {}
    for mode in a.mode.split(','):
        for v in a.views.split(','):
            az, box = VIEWS[v]
            def make():
                cv = RD.Canvas(a.size, az, box)
                bg, zb = RD.clay_backdrop(cv, surf, body, mode)
                img = RD.render_hair(cv, paths, mode, bg, zb, hpc)
                if mode == 'full':
                    img = shoulder(a.exposure * img, 70.0, 82.0)
                return (RD.to_srgb(img) * 255).astype(np.uint8)
            t = time.time()
            im = SC.cached(cache, 'view', (gk, a.children, ck if mode == 'full' else None, rk, mode, az, box, a.size), make, keep=24)
            print('%s %s %.0f s' % (mode, v, time.time() - t), flush=True)
            Image.fromarray(im).save(os.path.join(a.out, '%s-%s.png' % (mode, v)))
            rows.setdefault(mode, []).append(im)
    for mode, ims in rows.items():
        h = min(i.shape[0] for i in ims)
        Image.fromarray(np.concatenate([i[:h] for i in ims], 1)).save(os.path.join(a.out, 'row-%s.png' % mode))
    json.dump(SC.report(), open(os.path.join(a.out, 'stages.json'), 'w'), indent=1)
    print(json.dumps(SC.report()))


if __name__ == '__main__':
    main()
