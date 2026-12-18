#!/usr/bin/env python3
"""Value and tone field gauge: what the skin, the light and the makeup each do to a face's value (L*) and tone (a*, b*).

Inputs are the three layers that tone_field_shots.cjs takes of one Face Creator face from one camera:
  flat - uniform skin albedo, no makeup: its L* is the FORM field (the light on the shape alone);
  bare - the face's own skin, no makeup: bare - flat is the SKIN field (flush, under-eye shade, blotch, texture);
  made - the preset's makeup on: made - bare is the MAKEUP field.
All three are on the same pixels, so the fields subtract exactly (CIELAB, D65, as blush_ramp.lab).

Bands (Gaussian splits; a Gaussian's response is down to a half at a period of about 5.3 sigma):
  high  periods under 2 mm      (sigma 0.38 mm): pores, fine mottle, the paint's grain: the skin's TEXTURE.
  mid   2 to 14 mm              (sigma 2.6 mm):  blotches, the flush's edges, spots, a makeup edge: EVENNESS.
  low   periods over 14 mm:                      the form's shading and the broad tone of a region: FORM.
  The 14 mm split is Jones, Porcheron and Russell 2018 (Psychol. Aesthet. Creat. Arts 12:359), who filtered faces at
  10 cycles per face width (about 140 mm) to separate the form-scale effect of makeup from its detail.
The unit: pupil distance = 63 mm (the same unit as face_flow.py and plane_breaks.py), from the eyes' projected centres.

What it reports, per view and per region (front view: infraorbital, cheek, nose, forehead, perioral, chin):
  evenness   RMS of the mid band of L*, a*, b* inside the skin (Matts, Fink, Grammer, Burquest 2007, J Am Acad
             Dermatol: colour homogeneity of the cheek predicts perceived age, r = -0.45; haemoglobin and melanin
             homogeneity, r = 0.92 and 0.68 with the whole image's). Lower is more even.
  texture    RMS of the high band (keep it: foundation that removes it reads as a mask; Arce-Lopera et al. 2014 J Vis
             14(10):461, skin quality follows the luminance distribution at the pore scale).
  infraorbital minus cheek, dL* and da* (Lim et al. 2021 Ann Dermatol 33:393, chromameter, bare skin: constitutional
             dark circles dL* 3.75, vascular da* 4.89, shadow-type da* 3.30). That is the concealer's and corrector's job.
  makeup vs form, the field-awareness numbers for the makeup layer's value change dLm (low and mid bands):
    agree    correlation of dLm with the form's local residual (L_form minus its 10 mm blur) where makeup acts: above 0
             the makeup darkens where the light already falls off and lightens where it already peaks (it deepens the
             form's own field); below 0 it fights it.
    iso      the makeup's edges against the form's isophotes: the |grad dLm|-weighted mean of cos^2 of the angle
             between grad dLm and grad L_form. 1.0 runs with the shading's own ramp, 0.5 is unrelated, 0.0 cuts across
             it (a stripe on the form).
    step     the makeup's steepest value edge, L* per mm (p99 of |grad dLm|), against the form's own p95 gradient. Above
             1 the makeup makes an edge harder than any turn of the form.
  tone of the makeup: p99 of |grad da*| per mm (the blush's or the lip's steepest colour edge).

usage: value_tone_field.py SHOTS_DIR/FACE OUT_DIR [--views front,q34,side] [--made LAYER]   (LAYER: made, or an extra layer)
Writes OUT_DIR/fields-<view>.png (a sheet: form, skin dL*, skin da*, makeup dL*, makeup da*, iso map) and
OUT_DIR/fields.json. Stage cache: a view whose outputs are newer than its three shots is skipped.
"""
import sys, os, json, time
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, binary_erosion, label

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blush_ramp import lab

IPD_MM = 63.0
MADE = 'made'
SIG_HI, SIG_MID, SIG_RES = 0.38, 2.6, 10.0   # mm


def load(d, k, v):
    return lab(np.asarray(Image.open(os.path.join(d, f'{k}-{v}.png')).convert('RGB')).astype(float))


def skin_mask(flat_rgb, flat_lab, ppm):
    """Skin in the flat layer: its albedo is one colour, so its chromaticity is one point under a near-white light;
    eyes, lips, brows, the hair cap and the backdrop are not."""
    c = flat_rgb / np.maximum(flat_rgb.sum(-1, keepdims=True), 1)
    H, W = c.shape[:2]
    core = c[H // 3:2 * H // 3, W // 3:2 * W // 3].reshape(-1, 3)
    ref = np.median(core, 0)
    # a sheen moves the colour toward the light's own (about white), so measure only across that line
    u = ref - 1 / 3; u = u / np.linalg.norm(u); dv = c - ref
    dv = dv - (dv @ u)[..., None] * u * ((dv @ u) < 0)[..., None]
    d = np.sqrt((dv ** 2).sum(-1))
    m = (d < 0.02) & (flat_lab[..., 0] > 25)
    m &= ~((np.abs(flat_rgb[..., 0] - flat_rgb[..., 1]) < 6) & (np.abs(flat_rgb[..., 1] - flat_rgb[..., 2]) < 6))   # grey backdrop
    m[int(0.93 * H):, :int(0.12 * W)] = False   # the frame-time label
    m = binary_erosion(m, iterations=max(1, int(round(1.5 * ppm))))
    lb, n = label(m)
    if n > 1:
        sizes = np.bincount(lb.ravel()); sizes[0] = 0; m = lb == sizes.argmax()
    return m


def mblur(x, m, s):
    num = gaussian_filter(np.where(m, x, 0.0), s); den = gaussian_filter(m.astype(float), s)
    return num / np.maximum(den, 1e-6)


def bands(x, m, ppm):
    lo = mblur(x, m, SIG_MID * ppm); hi_lp = mblur(x, m, SIG_HI * ppm)
    return x - hi_lp, hi_lp - lo, lo          # high, mid, low


def rms(x, m):
    return float(np.sqrt(np.mean(x[m] ** 2))) if m.any() else float('nan')


def regions(shape, eyes):
    (x0, y0), (x1, y1) = sorted(eyes)
    e = x1 - x0; cx = (x0 + x1) / 2; ey = (y0 + y1) / 2
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    def box(xa, xb, ya, yb): return (xx >= xa) & (xx < xb) & (yy >= ya) & (yy < yb)
    def pair(f): return f(x0, -1) | f(x1, 1)
    R = {
        'infraorbital': pair(lambda ex, s: box(ex - 0.28 * e, ex + 0.28 * e, ey + 0.13 * e, ey + 0.36 * e)),
        'cheek': pair(lambda ex, s: box(ex + s * 0.05 * e - 0.25 * e, ex + s * 0.05 * e + 0.25 * e, ey + 0.45 * e, ey + 0.85 * e)),
        'nose': box(cx - 0.16 * e, cx + 0.16 * e, ey + 0.1 * e, ey + 0.75 * e),
        'forehead': box(cx - 0.55 * e, cx + 0.55 * e, ey - 0.85 * e, ey - 0.4 * e),
        'perioral': box(cx - 0.45 * e, cx + 0.45 * e, ey + 0.85 * e, ey + 1.35 * e),
        'chin': box(cx - 0.4 * e, cx + 0.4 * e, ey + 1.45 * e, ey + 1.9 * e),
    }
    return R


def grad(x, ppm):
    gy, gx = np.gradient(x); return gx * ppm, gy * ppm   # per mm


def analyse(d, v, ppm, eyes, out):
    t0 = time.time()
    rgb_flat = np.asarray(Image.open(os.path.join(d, f'flat-{v}.png')).convert('RGB')).astype(float)
    F, B, M = load(d, 'flat', v), load(d, 'bare', v), load(d, MADE, v)
    m = skin_mask(rgb_flat, F, ppm)
    S = B - F; K = M - B                         # skin field, makeup field
    res = {'view': v, 'px_per_mm': ppm, 'skin_px': int(m.sum())}
    R = regions(m.shape, eyes) if eyes is not None else {}
    R['all'] = np.ones_like(m)
    # evenness and texture per layer and region
    for name, X in (('flat', F), ('bare', B), ('made', M)):
        bl = [bands(X[..., c], m, ppm) for c in range(3)]
        for rn, rm in R.items():
            mm = m & rm
            res.setdefault('regions', {}).setdefault(rn, {})[name] = {
                'evenness_mid': {ch: rms(bl[c][1], mm) for c, ch in enumerate('Lab')},
                'texture_high': {ch: rms(bl[c][0], mm) for c, ch in enumerate('Lab')},
                'mean': {ch: float(X[..., c][mm].mean()) if mm.any() else float('nan') for c, ch in enumerate('Lab')}}
    if 'infraorbital' in R:
        rr = res['regions']
        res['infraorbital_minus_cheek'] = {n: {ch: rr['infraorbital'][n]['mean'][ch] - rr['cheek'][n]['mean'][ch] for ch in 'Lab'} for n in ('flat', 'bare', 'made')}
    # makeup against form
    Lf = mblur(F[..., 0], m, SIG_HI * ppm)
    form_res = Lf - mblur(F[..., 0], m, SIG_RES * ppm)
    dLm = mblur(K[..., 0], m, SIG_HI * ppm); dam = mblur(K[..., 1], m, SIG_HI * ppm)
    gfx, gfy = grad(mblur(F[..., 0], m, SIG_MID * ppm), ppm)
    gmx, gmy = grad(dLm, ppm)
    gm = np.hypot(gmx, gmy); gf = np.hypot(gfx, gfy)
    cos2 = ((gmx * gfx + gmy * gfy) / np.maximum(gm * gf, 1e-9)) ** 2
    act = m & (np.abs(dLm) > 1.0)                     # where makeup moves L* by more than 1 (about a JND)
    edge = m & (gm > np.percentile(gm[m], 75)) & (gf > 0.05) & act
    res['makeup'] = {
        'active_share': float(act.sum() / m.sum()),
        'agree': float(np.corrcoef(dLm[act], form_res[act])[0, 1]) if act.sum() > 50 else float('nan'),
        'iso': float((cos2[edge] * gm[edge]).sum() / gm[edge].sum()) if edge.any() else float('nan'),
        'step_p99_L_per_mm': float(np.percentile(gm[m], 99)),
        'form_p95_L_per_mm': float(np.percentile(gf[m], 95)),
        'tone_step_p99_a_per_mm': float(np.percentile(np.hypot(*grad(dam, ppm))[m], 99)),
        'dL_range': [float(np.percentile(dLm[m], 1)), float(np.percentile(dLm[m], 99))],
        'da_range': [float(np.percentile(dam[m], 1)), float(np.percentile(dam[m], 99))]}
    res['makeup']['step_ratio'] = res['makeup']['step_p99_L_per_mm'] / max(res['makeup']['form_p95_L_per_mm'], 1e-6)
    # the skin field against form, the same numbers (does the face's own paint follow its shape?)
    gsx, gsy = grad(mblur(S[..., 0], m, SIG_HI * ppm), ppm); gs = np.hypot(gsx, gsy)
    cs = ((gsx * gfx + gsy * gfy) / np.maximum(gs * gf, 1e-9)) ** 2
    es = m & (gs > np.percentile(gs[m], 75)) & (gf > 0.05)
    res['skin'] = {'iso': float((cs[es] * gs[es]).sum() / gs[es].sum()),
                   'dL_range': [float(np.percentile(S[..., 0][m], 1)), float(np.percentile(S[..., 0][m], 99))],
                   'da_range': [float(np.percentile(S[..., 1][m], 1)), float(np.percentile(S[..., 1][m], 99))]}
    # the sheet
    def show(x, lo, hi, cmap):
        t = np.clip((x - lo) / (hi - lo), 0, 1)
        if cmap == 'grey': c = np.stack([t, t, t], -1)
        else:      # diverging: blue below zero, white at zero, red above
            u = 2 * t - 1; c = np.stack([1 - np.clip(-u, 0, 1) * 0.8, 1 - np.abs(u) * 0.75, 1 - np.clip(u, 0, 1) * 0.8], -1)
        c = np.where(m[..., None], c, 0.18); return (c * 255).astype(np.uint8)
    iso_img = np.zeros(m.shape + (3,)); w = np.clip(gm / max(np.percentile(gm[m], 99), 1e-6), 0, 1)
    iso_img[..., 0] = (1 - cos2) * w; iso_img[..., 1] = cos2 * w; iso_img = np.where(m[..., None], iso_img, 0.18)
    panels = [(show(F[..., 0], 30, 95, 'grey'), 'form: flat L*'), (show(S[..., 0], -8, 8, 'div'), 'skin dL* (+-8)'),
              (show(S[..., 1], -8, 8, 'div'), 'skin da* (+-8)'), (show(dLm, -8, 8, 'div'), 'makeup dL* (+-8)'),
              (show(dam, -8, 8, 'div'), 'makeup da* (+-8)'), ((iso_img * 255).astype(np.uint8), 'makeup edge vs isophote (green along, red across)')]
    H, W = m.shape; sc = 0.5; w2, h2 = int(W * sc), int(H * sc)
    sheet = Image.new('RGB', (w2 * 3, (h2 + 18) * 2), (24, 24, 24)); dr = ImageDraw.Draw(sheet)
    for i, (im, tt) in enumerate(panels):
        x, y = (i % 3) * w2, (i // 3) * (h2 + 18)
        sheet.paste(Image.fromarray(im).resize((w2, h2)), (x, y + 18)); dr.text((x + 4, y + 3), tt, fill=(230, 230, 230))
    if eyes is not None and v == 'front':
        ov = Image.fromarray(np.asarray(Image.open(os.path.join(d, f'bare-{v}.png')).convert('RGB'))); do = ImageDraw.Draw(ov)
        for rn, rm in R.items():
            if rn == 'all': continue
            ys, xs = np.nonzero(rm & m)
            if len(xs):
                do.text((int(xs.mean()) - 20, int(ys.mean())), rn, fill=(0, 0, 0))
            edge_r = rm & ~binary_erosion(rm, iterations=2); ov_a = np.asarray(ov).copy(); ov_a[edge_r] = (0, 120, 255); ov = Image.fromarray(ov_a); do = ImageDraw.Draw(ov)
        ov.save(os.path.join(out, f'regions-{v}.png'))
    sheet.save(os.path.join(out, f'fields-{v}.png'))
    res['seconds'] = round(time.time() - t0, 1)
    return res


def main():
    a = sys.argv[1:]
    global MADE
    if '--made' in a: MADE = a[a.index('--made') + 1]
    d, out = a[0], a[1]; views = a[a.index('--views') + 1].split(',') if '--views' in a else ['front', 'q34', 'side']
    os.makedirs(out, exist_ok=True)
    jf = os.path.join(out, 'fields.json'); allr = json.load(open(jf)) if os.path.exists(jf) else {}
    mf = json.load(open(os.path.join(d, 'meta-front.json'))); (ax, ay), (bx, by) = mf['eyes'][:2]
    ppm = np.hypot(bx - ax, by - ay) / IPD_MM      # same distance for every view, so one scale
    for v in views:
        src = max(os.path.getmtime(os.path.join(d, f'{k}-{v}.png')) for k in ('flat', 'bare', MADE))
        outp = os.path.join(out, f'fields-{v}.png')
        if v in allr and os.path.exists(outp) and os.path.getmtime(outp) > src:
            print(v, 'cached'); continue
        allr[v] = analyse(d, v, ppm, mf['eyes'][:2] if v == 'front' else None, out)
        print(v, 'done in', allr[v]['seconds'], 's')
    json.dump(allr, open(jf, 'w'), indent=1)
    for v in views:
        r = allr[v]; k = r['makeup']; s = r['skin']
        print(f"\n[{v}] {r['px_per_mm']:.2f} px/mm, skin {r['skin_px']} px")
        print(f"  makeup: active {k['active_share']:.2f}, agree {k['agree']:+.2f}, iso {k['iso']:.2f}, step {k['step_p99_L_per_mm']:.2f} L*/mm vs form {k['form_p95_L_per_mm']:.2f} (x{k['step_ratio']:.2f}), tone step {k['tone_step_p99_a_per_mm']:.2f} a*/mm, dL {k['dL_range'][0]:+.1f}..{k['dL_range'][1]:+.1f}, da {k['da_range'][0]:+.1f}..{k['da_range'][1]:+.1f}")
        print(f"  skin:   iso {s['iso']:.2f}, dL {s['dL_range'][0]:+.1f}..{s['dL_range'][1]:+.1f}, da {s['da_range'][0]:+.1f}..{s['da_range'][1]:+.1f}")
        for rn, rr in r['regions'].items():
            print(f"  {rn:13s}" + ' | '.join(f"{n}: even L {rr[n]['evenness_mid']['L']:.2f} a {rr[n]['evenness_mid']['a']:.2f} b {rr[n]['evenness_mid']['b']:.2f}, tex L {rr[n]['texture_high']['L']:.2f}" for n in ('flat', 'bare', 'made')))
        if 'infraorbital_minus_cheek' in r:
            print('  infraorbital - cheek: ' + ' | '.join(f"{n}: dL {x['L']:+.2f} da {x['a']:+.2f} db {x['b']:+.2f}" for n, x in r['infraorbital_minus_cheek'].items()))


if __name__ == '__main__':
    main()
