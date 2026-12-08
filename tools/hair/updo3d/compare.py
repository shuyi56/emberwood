"""Our blockout against the 3D reference, from the same cameras: the reference's hair outline over our render, the gap
map (magenta: the reference has hair and we do not; cyan: we add hair), and the same ratios measured on our render.

    python3 tools/hair/updo3d/compare.py RUN_DIR REF_VIEWS_DIR REF_JSON OUT_DIR

Registration: per view, the reference is scaled and moved so that its hair top and chin land on ours (front, side); the
back view has no chin, so its scale comes from the hair's width and its place from the hair top. The reference's hair
is its dark pixels (luminance < 70: the hair is near black, the skin and the backdrop are lighter).
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

HAIR_L = 70


def ref_mask(path):
    im = np.asarray(Image.open(path).convert('RGB'), float)
    L = im @ [0.299, 0.587, 0.114]
    m = L < HAIR_L
    m[:60, :] = False; m[-60:, -60:] = False                # the viewer's title and buttons
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.flatnonzero(sizes > 400))
    return m


def our_landmarks(pid, names):
    hair = np.isin(pid, [i for i, n in enumerate(names) if n not in ('skin',)])
    skin = np.isin(pid, [i for i, n in enumerate(names) if n == 'skin'])
    rows = np.flatnonzero(hair.any(1)); cols = np.flatnonzero(hair.any(0))
    return hair, skin, rows.min(), cols.min(), cols.max()


def warp(m, s, tx, ty, shape):
    """Reference mask into our pixels: ours = s * ref + t."""
    H, W = shape
    jj, ii = np.mgrid[0:H, 0:W]
    ri = np.round((ii - tx) / s).astype(int); rj = np.round((jj - ty) / s).astype(int)
    ok = (ri >= 0) & (ri < m.shape[1]) & (rj >= 0) & (rj < m.shape[0])
    out = np.zeros(shape, bool); out[ok] = m[rj[ok], ri[ok]]
    return out


def main():
    run, refdir, refjson, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    R = json.load(open(refjson)); B = json.load(open(os.path.join(run, 'build.json')))
    names = B['names']; chin_px = B.get('chin_px', {})
    res = {}
    for v in ('front', 'sideL', 'back', 'sideR', 'front34L', 'front34R', 'back34L', 'back34R'):
        pf = os.path.join(run, 'pid-%s.npy' % v)
        if not os.path.exists(pf) or not os.path.exists(os.path.join(refdir, v + '.png')):
            continue
        pid = np.load(pf)
        hair, skin, top, l, r = our_landmarks(pid, names)
        rm = ref_mask(os.path.join(refdir, v + '.png'))
        rr = np.flatnonzero(rm.any(1)); rc = np.flatnonzero(rm.any(0))
        key = {'front': 'front', 'sideL': 'side', 'sideR': 'side', 'back': 'back'}.get(v)
        px = R['px'].get(key, {}) if key else {}
        if v in ('front', 'sideL', 'sideR') and v in chin_px:
            s = (chin_px[v] - top) / (px['chin'] - px['hair_top'])
            ty = top - s * px['hair_top']
            tx = 0.5 * (l + r) - s * 0.5 * (rc.min() + rc.max()) if v == 'front' else None
            if tx is None:   # side: line up the hair's back edge at the hair-top row band
                tx = (l if v == 'sideL' else r) - s * (rc.min() if v == 'sideL' else rc.max())
                # use the front of the face instead? the bun sits at the back, so align the face: skin's far edge
                sk_cols = np.flatnonzero(skin[: int(chin_px[v])].any(0))
                face_ours = sk_cols.max() if v == 'sideL' else sk_cols.min()
                face_ref = px['nose_x']
                tx = face_ours - s * face_ref
        else:            # the viewer keeps one camera distance, so the reference's scale is the side view's; place by
            # the hair top and the hair's middle
            s = res.get('sideL', res.get('front', {})).get('scale') or (r - l + 1) / (rc.max() - rc.min() + 1)
            ty = top - s * rr.min()
            tx = 0.5 * (l + r) - s * 0.5 * (rc.min() + rc.max())
        wm = warp(rm, s, tx, ty, pid.shape)
        inter = (wm & hair).sum(); union = (wm | hair).sum()
        miss = wm & ~hair; extra = hair & ~wm
        img = np.asarray(Image.open(os.path.join(run, 'clay-%s.png' % v)).convert('RGB')).copy()
        img[miss] = (img[miss] * 0.3 + np.array([255, 0, 255]) * 0.7).astype(np.uint8)
        img[extra] = (img[extra] * 0.3 + np.array([0, 230, 230]) * 0.7).astype(np.uint8)
        edge = wm ^ ndimage.binary_erosion(wm, iterations=1)
        img[edge] = (230, 30, 30)
        im = Image.fromarray(img); d = ImageDraw.Draw(im)
        d.text((6, 6), '%s  IoU %.3f  missing %.1f%%  extra %.1f%%' % (v, inter / union, 100 * miss.sum() / max(wm.sum(), 1),
                                                                    100 * extra.sum() / max(wm.sum(), 1)), fill=(0, 0, 0))
        im.save(os.path.join(out, 'gap-%s.png' % v))
        # the bun's box on our render against the reference's (measured box, mapped by the same registration)
        bun = np.isin(pid, [i for i, n in enumerate(names) if n.startswith('bun')])
        br = np.flatnonzero(bun.any(1)); bc = np.flatnonzero(bun.any(0))
        ours_box = [int(bc.min()), int(br.min()), int(bc.max()), int(br.max())] if br.size else None
        ref_box = None
        if v == 'back':
            ref_box = [px['bun_l'], px['bun_top'], px['bun_r'], px['bun_bottom']]
        elif v == 'sideL':
            ref_box = [px['bun_back_x'], px['bun_top'], px['bun_attach_x'], px['bun_bottom']]
        if ref_box:
            ref_box = [ref_box[0] * s + tx, ref_box[1] * s + ty, ref_box[2] * s + tx, ref_box[3] * s + ty]
        res[v] = dict(tx=float(tx), ty=float(ty), iou=round(inter / union, 4), missing=round(miss.sum() / max(wm.sum(), 1), 4),
                      extra=round(extra.sum() / max(wm.sum(), 1), 4), scale=round(s, 4),
                      bun_ours=ours_box, bun_ref=[round(x, 1) for x in ref_box] if ref_box else None)
        if ref_box and ours_box:
            hpx = s * (px['chin'] - px['hair_top']) if 'chin' in px else s * R['px']['front']['chin'] * 0 + (r - l) / 0.714
            res[v]['bun_gap_H'] = {k: round((o - q) / hpx, 3) for k, o, q in
                                   zip(('left', 'top', 'right', 'bottom'), ours_box, ref_box)}
    json.dump(res, open(os.path.join(out, 'compare.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
