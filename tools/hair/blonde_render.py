"""The dyed groom on the mannequin head (render.py, as groom_full_render.py draws the groom), before and after.

    python3 tools/hair/blonde_render.py ASSET.json OUT_DIR --lift-dir DIR [--views front,side,back] [--size 600]
            [--copies 3] [--natural] [--mode full|clay|layers]

ASSET is the undyed creator asset (asset-wavyFull-groom157.json): its strands are the groom (wave lines in two copies
and the bangs), drawn here as --copies fibres each (groom_full_render.fibres), the strand's hairs shared among them.
The colour of every fibre point is hair_blonde.py's recipe at that point: the fill (the multiple-scattering colour) is
the dyed colour, and the absorption that sets the TT and TRT lobes is the dyed sigma_a (melanin left after the
lightener plus the deposited dyes). --natural draws the same groom with no dye (the natural level 3), for the before.
The light is groom_full_render.py's (key near the camera and high, raised fill: John 2026-12-02).

Stages cached (stage_cache): hair_blonde's own (pigment, tables, recipe), the fibres, each view.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import argparse, base64, gzip, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF, stage_cache as SC, part_lift as PL, ponytail_flow as PF
import hair_blonde as HB, groom_full_render as GF

VIEWS = dict(front=0, three=45, side=90, back3q=135, back=180)


def shoulder(img, L_knee, L_top):
    """Roll the luminance off above L_knee toward L_top (L*), scaling RGB alike so hue and chroma ratios hold."""
    Yl = lambda L: ((L + 16) / 116) ** 3
    k, top = Yl(L_knee), Yl(L_top)
    Y = img @ np.array([0.2126, 0.7152, 0.0722])
    over = np.maximum(Y - k, 0)
    Yn = np.where(Y > k, k + over / (1 + over / (top - k)), Y)
    return img * (Yn / np.maximum(Y, 1e-9))[..., None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('asset'); ap.add_argument('out'); ap.add_argument('--lift-dir', required=True)
    ap.add_argument('--views', default='front,side,back'); ap.add_argument('--size', type=int, default=600)
    ap.add_argument('--copies', type=int, default=3); ap.add_argument('--natural', action='store_true')
    ap.add_argument('--close', action='store_true')
    ap.add_argument('--exposure', type=float, default=1.7)   # linear scale on the image before sRGB (the light's strength):
    # 1.5 brings the median to L* 53-55 against the photo's 64 with no clipping; 2.0 clipped 6% of the front's hair to white
    ap.add_argument('--floor', type=float, default=0.6)   # render.DIFF_FLOOR: the light that does not turn with the hair (fill).
    # With --exposure 1.7, set to the reference photo's soft light: hair lightness p10/50/90 49/61/75 on the back
    # (photo 41/64/75), 52-61% of the hair above L* 60 (photo 61%). Yellow reads as yellow only when light: at 0.28 / 1.5
    # only 29% was above L* 60 and the same hue and chroma read khaki (John 2026-12-03 "why does it still not look yellow")
    ap.add_argument('--shoulder', default='70,82')   # L* knee and ceiling of a highlight roll-off (luminance only, hue and
    # chroma kept): at exposure 1.7 9-20% of the hair rendered above L* 78 against 1.7% in the photo, cream-white streaks
    # (John 2026-12-03 "the render is not picking up yellows"). The mannequin renders' AgX also rolls highlights off;
    # 'none' turns it off
    ap.add_argument('--spec', type=float, default=1.0)    # render.SPEC_GAIN for a dyed groom. render's 1.7 was set for the brunette's
    # crest contrast (2026-11-30); on blonde its white R lobe bleached the lit yellows (John 2026-12-03, "lit too much like white"):
    # highlight chroma 11-12 against the photo's 15-16. At 1.0 the highlights keep 0.8-0.9 of the body's chroma, as the photo's do
    ap.add_argument('--grey-shadow', action='store_true')    # render.COLOUR_SHADOW off (for a before/after of it)
    ap.add_argument('--mode', default='full', choices=['full', 'clay', 'layers'])   # layers: clay, colour-coded by layer
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache = os.path.join(a.out, 'stages')
    code = SC.file_key(HB.__file__)
    import inspect
    pkey = [SC.src_key(inspect.getsource(f)) for f in (HB.fit_pigment, HB.Pigment, HB.albedo, HB.D, HB.lab, HB.hexlin)]
    par, _ = SC.cached(cache, 'pigment', (pkey, HB.BLEACH_LAB, HB.TONE, HB.L10_STAR, HB.BETA_N, list(HB.EU), list(HB.PH), sorted(HB.UP_HUE.items())), HB.fit_pigment, keep=4)
    P = HB.Pigment(par)
    T = SC.cached(cache, 'tables', (code, list(np.round(par, 6))), lambda: HB.Tables(P), keep=4); T.P = P
    asset = json.load(open(a.asset)); akey = SC.arr_key(np.frombuffer(open(a.asset, 'rb').read(), np.uint8))
    cnt, pos, dye, ao = HB.decode(asset)
    info = SC.cached(cache, 'groom', (akey, code), lambda: HB.strand_info(cnt, pos, dye, ao, HB.tier_of(asset)), keep=4)
    if a.natural:
        sig = P.sigma(np.zeros(len(pos))); col = P.show(sig)
    else:
        col, por, rep, sig = SC.cached(cache, 'recipe', (akey, code, list(np.round(par, 6))), lambda: HB.recipe(info, T), keep=4)
    # the strands as fibres: each strand --copies times, its hairs shared, its colour carried by the share of its length
    st = np.r_[0, np.cumsum(cnt)[:-1]]
    lines = [pos[s:s + c] for s, c in zip(st, cnt)]
    fk = (akey, a.copies, GF.COPY_MM, GF.CUT_JIT, GF.NODES)
    allp = SC.cached(cache, 'fibres', fk, lambda: GF.fibres(lines, a.copies, GF.CUT_JIT[0], 1), keep=4)
    sid = np.repeat(np.arange(len(lines)), a.copies)
    bang = np.zeros(len(lines), bool)       # (the bangs are the asset's strands with no lock: nocover marks them)
    if 'nocover' in asset['strands']:
        bang = np.frombuffer(base64.b64decode(asset['strands']['nocover']), np.uint8).astype(bool)
    H = np.full(len(allp), asset['strands']['hairs_per_strand'] / a.copies)
    # per fibre node: the strand's colour and absorption at the same share of its length (fibres are cut within 6%)
    tt = np.linspace(0, 1, GF.NODES)
    FILL = np.zeros((len(lines), GF.NODES, 3), np.float32); SIG = np.zeros_like(FILL)
    for k, (s, c) in enumerate(zip(st, cnt)):
        u = np.linspace(0, 1, c)
        for ch in range(3):
            FILL[k, :, ch] = np.interp(tt, u, col[s:s + c, ch]); SIG[k, :, ch] = np.interp(tt, u, sig[s:s + c, ch])
    head = os.path.join(a.lift_dir, 'warden-head.json.gz'); PF.HEAD = head; PF.CACHE = os.path.join(a.lift_dir, 'field')
    import front_locks as FL; FL.install(); PL.install()
    B = PF.build(head); body = MQ.body_table()
    import render as RD
    from PIL import Image
    RD.HEAD_CLOUD = SF.load_head(head); RD.SCALP_F = B['F']
    RD.LIGHT0 = np.array([-0.12, -0.65, 0.75]); RD.DIFF_FLOOR = a.floor; RD.COLOUR_SHADOW = not a.grey_shadow
    if a.spec is not None:
        RD.SPEC_GAIN = a.spec
    RD.TOP_LAYER = bang[sid]
    tier = np.zeros(len(lines), int)                 # (inner_layer.py's tier: 1 the inner layer)
    if 'tier' in asset['strands']:
        tier = np.frombuffer(base64.b64decode(asset['strands']['tier']), np.uint8).astype(int)
    if a.mode == 'layers':                           # top warm grey, inner blue, bangs orange
        tint = np.where(bang[:, None], [1.25, 0.8, 0.45], np.where(tier[:, None] == 1, [0.5, 0.75, 1.3], [1.0, 1.0, 1.0]))
        RD.LAYER_TINT = tint[sid]

    def dye_at(child, along):
        k = sid[child]; n = np.clip(np.round(along).astype(int), 0, GF.NODES - 1)
        return SIG[k, n].astype(float), FILL[k, n].astype(float)
    RD.DYE = dye_at
    dk = SC.arr_key(FILL[:, ::8], SIG[:, ::8]); rk = (SC.src_key(open(RD.__file__).read()), list(RD.LIGHT0), RD.DIFF_FLOOR, RD.COLOUR_SHADOW, RD.SPEC_GAIN)
    box = (-0.55, 0.55, 0.2, 1.12) if a.close else (-1.0, 1.0, -0.9, 1.2)
    out = []
    for v in a.views.split(','):
        az = VIEWS[v]
        def make():
            cv = RD.Canvas(a.size, az, box); bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
            img = a.exposure * RD.render_hair(cv, allp, 'clay' if a.mode != 'full' else 'full', bg, zb, H)
            if a.shoulder != 'none':
                img = shoulder(img, *[float(v) for v in a.shoulder.split(',')])
            return (RD.to_srgb(img) * 255).astype(np.uint8)
        t = time.time(); im = SC.cached(cache, 'view', (akey, dk, rk, az, box, a.size, a.copies, a.mode, a.exposure, a.shoulder), make, keep=16)
        print('view %s %.0f s' % (v, time.time() - t), flush=True)
        Image.fromarray(im).save(os.path.join(a.out, '%s.png' % v)); out.append(im)
    Image.fromarray(np.concatenate(out, 1)).save(os.path.join(a.out, 'row.png'))
    print(json.dumps(SC.report()))


if __name__ == '__main__':
    main()
