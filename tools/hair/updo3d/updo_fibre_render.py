"""The messy low bun groom (blender/hair/updo/guides.py's guides.npz) drawn on the mannequin by the wavy hair's fibre
renderer (render.py, as groom_full_render.py drives it for the wavy groom): the same light, clay mannequin and scalp.

    python3 tools/hair/updo3d/updo_fibre_render.py GUIDES.npz OUT_DIR --lift-dir DIR [--quick] [--close] [--eight] [--snap] [--eval BLR/cache] [--size 750]

Every Blender curve is one fibre. Its hairs are build.py's REF: a cap curve is one 80 um hair, a bun or free curve
is drawn at 0.09 mm, (0.09/0.04)^2 = 5 hairs, an under curve is duplicated 5 times, 6 hairs. So the render's
coverage is the groom's own. The free wisps are the top layer (render.TOP_LAYER), as the wavy groom's bangs.
Draws front, 3/4 left, side left, 3/4 back and back on head and shoulders (--close: groom_full_render's close box);
--quick keeps front, side left and back; --eight adds the 8 facings.
--eval BLR/cache draws Blender's own evaluated hairs (build.py's eval-PART-*.npz) at each part's curve width, so\nthe render gets the clump and noise Cycles gets.\nStages cached on disk (stage_cache): the fibres (keyed on the guides), then each view (keyed on the fibres, the view
and render.py's code).
"""
import argparse, gzip, hashlib, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import part_lift as PL, ponytail_flow as PF, scalp_field as SF, stage_cache as SC
M_PER_HH = SF.HH_MM / 1000.0
HAIRS_PER_CURVE = dict(cap=1.0, under=6.0, bun=(0.09 / 0.04) ** 2, free=(0.09 / 0.04) ** 2)   # build.py REF (by area)
# With --eval (Blender's own evaluated hairs: the under layer's 5 copies are already there) a curve's coverage is its
# width: build.py REF draws cap and under at radius 0.04 mm (one 80 um hair), bun and free at 0.09 mm, a 0.18 mm curve,
# 2.25 hairs wide. Counted by area (5) the loose wisps drew as rods twice too opaque (John 2026-12-07, d01).
WIDTH_HAIRS = dict(cap=1.0, under=1.0, bun=0.18 / 0.08, free=0.18 / 0.08)
NODES = 160                                                                                    # groom_full_render's


def fibres(G):
    out, H, top = [], [], []
    for name in ('under', 'cap', 'bun', 'free'):
        for p in G[name] / M_PER_HH:
            p = p[np.isfinite(p).all(1)]
            if len(p) < 2:
                continue
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            if s[-1] <= 0:
                continue
            t = np.linspace(0, s[-1], NODES)
            out.append(np.c_[[np.interp(t, s, p[:, j]) for j in range(3)]].T)
            H.append(HAIRS_PER_CURVE[name]); top.append(name == 'free')
    return np.array(out), np.array(H), np.array(top)


def eval_fibres(eval_dir):
    """Blender's evaluated hair (build.py's eval-PART-*.npz: P in metres, off the first point of each curve), every
    curve resampled to NODES points: the hairs Cycles draws, clumped and noised by build.py's geometry nodes."""
    import glob
    out, H, top = [], [], []
    for name in ('under', 'cap', 'bun', 'free'):
        f = sorted(glob.glob(os.path.join(eval_dir, 'eval-%s-*.npz' % name)), key=os.path.getmtime)[-1]
        z = np.load(f); P = z['P'] / M_PER_HH; off = np.r_[z['off'], len(P)] if z['off'][-1] != len(P) else z['off']
        for a, b in zip(off[:-1], off[1:]):
            p = P[a:b]
            if len(p) < 2:
                continue
            s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            if s_[-1] <= 0:
                continue
            t = np.linspace(0, s_[-1], NODES)
            out.append(np.c_[[np.interp(t, s_, p[:, j]) for j in range(3)]].T.astype(np.float32))
            H.append(WIDTH_HAIRS[name]); top.append(name == 'free')
        print(name, len(off) - 1, 'curves from', os.path.basename(f))
    return np.array(out), np.array(H), np.array(top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('guides'); ap.add_argument('out'); ap.add_argument('--lift-dir', required=True)
    ap.add_argument('--key', default='-0.12,-0.65,0.75'); ap.add_argument('--fill', type=float, default=0.28)   # groom_full_render's
    ap.add_argument('--size', type=int, default=750); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--close', action='store_true'); ap.add_argument('--snap', action='store_true'); ap.add_argument('--eval', default=None); ap.add_argument('--eight', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache = os.path.join(a.out, 'stages')
    head = os.path.join(a.lift_dir, 'warden-head.json.gz'); PF.HEAD = head; PF.CACHE = os.path.join(a.lift_dir, 'field')
    import front_locks as FL; FL.install(); PL.install()
    t0 = time.time(); B = PF.build(head); body = json.load(gzip.open(head))['bodies']['mannequin']
    print('head and scalp field %.0f s' % (time.time() - t0))
    import render as RD
    from PIL import Image, ImageDraw
    RD.HEAD_CLOUD = SF.load_head(head); RD.SCALP_F = B['F']
    RD.LIGHT0 = np.array([float(v) for v in a.key.split(',')]); RD.DIFF_FLOOR = a.fill
    G = np.load(a.guides)
    gk = hashlib.sha1(open(a.guides, 'rb').read()).hexdigest()[:16]
    t0 = time.time()
    if a.eval:
        import glob
        ek = [hashlib.sha1(open(f, 'rb').read()).hexdigest()[:16] for f in sorted(glob.glob(os.path.join(a.eval, 'eval-*.npz')))]
        allp, H, top = SC.cached(cache, 'fibres-eval', (ek, WIDTH_HAIRS, NODES, SC.fn_key(eval_fibres)), lambda: eval_fibres(a.eval))
    else:
        allp, H, top = SC.cached(cache, 'fibres', (gk, HAIRS_PER_CURVE, NODES, SC.fn_key(fibres)), lambda: fibres(G))
    print('fibres %d, %.0f hairs, %.0f s' % (len(allp), H.sum(), time.time() - t0))
    RD.TOP_LAYER = top
    if a.snap:                                     # render.py's old drawing: each sample snapped to one pixel, ranked shadow
        RD.SPLAT = RD.SPLAT_PHASE = RD.DOM = False
    fk = SC.arr_key(allp[:, ::20], H); rk = (SC.src_key(open(RD.__file__).read()), a.key, a.fill, RD.SPLAT, RD.SPLAT_PHASE, RD.DOM)

    def view(az, box):
        def make():
            cv = RD.Canvas(a.size, az, box); bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
            return (RD.to_srgb(RD.render_hair(cv, allp, 'full', bg, zb, H)) * 255).astype(np.uint8)
        t = time.time(); im = SC.cached(cache, 'view', (fk, rk, az, box, a.size), make)
        print('view az %d %.0f s' % (az, time.time() - t)); return im
    close = (-0.6, 0.6, 0.0, 1.15); full = (-1.0, 1.0, -0.9, 1.2)
    names = [('front', 0), ('front34L', -45), ('sideL', -90), ('back34L', -135), ('back', 180)]
    if a.quick:
        names = [n for n in names if n[0] in ('front', 'sideL', 'back')]
    box = close if a.close else full
    ims = [view(az, box) for _, az in names]
    row = Image.fromarray(np.concatenate(ims, 1)); d = ImageDraw.Draw(row)
    for i, (n, az) in enumerate(names):
        d.text((8 + i * a.size, 6), '%s (az %d)' % (n, az), fill=(160, 30, 30))
    row.save(os.path.join(a.out, 'closeups.png' if a.close else 'views.png'))
    if a.eight:
        eight = [view(az, full) for az in (0, 45, 90, 135, 180, 225, 270, 315)]
        Image.fromarray(np.concatenate([np.concatenate(eight[:4], 1), np.concatenate(eight[4:], 1)], 0)).save(
            os.path.join(a.out, 'eight-facings.png'))
    SC.report(); print('wrote', a.out)


if __name__ == '__main__':
    main()
