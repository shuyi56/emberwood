#!/usr/bin/env python3
"""EXPERIMENTAL prototype, image space only: field-aware base and sculpt on a Face Creator shot. Nothing in the model is
changed; this shows what the study's proposal (docs/faces/makeup-value-tone-fields.md) would do, so it can be judged
before any of it goes into paintFace.

From the three layers of tone_field_shots.cjs (flat = form, bare = form + skin, made = + the preset's makeup), front view:
  1. Foundation, coverage C: the skin field S = bare - flat is split in bands (value_tone_field.bands). Its mean stays
     (the foundation is matched to the skin), its low and mid bands are scaled by 1 - C (the blotches, the flush's
     edges, the under-eye's colour), its high band by 1 - 0.25 C (texture stays: a foundation that erases pores reads
     as a mask; Arce-Lopera et al. 2014). Medium coverage C = 0.6 (experimental; Blaksley et al. 2024 measure coverage
     as the rise in spectral homogeneity, which this is in L*a*b*).
  2. Concealer and corrector under the eyes: in a soft infraorbital zone, the skin field that is left is pulled to its
     12 mm neighbourhood (the cheek's level) by K = 0.8. That fills Lim et al. 2021's under-eye offsets (dL* 3.75,
     da* 3.3-4.9) toward the cheek. The corrector is the a*, b* part of the same pull: it adds the complement of the
     zone's own cast, so it is chosen by the field, not by a fixed peach.
  3. Contour and highlight as a gain on the form's own value field: R = L_form(4 mm) - L_form(16 mm) is where the light
     already turns away (R < 0) or peaks (R > 0). In the contour zones (under the cheekbone from the ear toward the mouth
     corner, temples, jaw, sides of the nose; Kevyn Aucoin's placement) dL = G * min(R, 0); in the highlight zones (top
     of the cheekbone, bridge, centre forehead, chin) dL = G * max(R, 0). G = 1 doubles the form's local contrast there.
     The contour's colour moves along the form's own shade direction (da*/dL*, db*/dL* regressed on the flat layer),
     so it reads as shadow, not as a brown stain (the "cool or neutral, a few shades darker" rule, measured instead of
     guessed). By construction its edges run along the isophotes.
The preset's own makeup (eyes, lips, blush, its contour) is kept on top.

usage: makeup_field_proto.py SHOTS_DIR/FACE [--cover 0.6] [--conceal 0.8] [--gain 1.0]
Writes SHOTS_DIR/FACE/proto-front.png, then run value_tone_field.py ... --made proto --views front.
"""
import sys, os, json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, binary_fill_holes, binary_dilation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blush_ramp import lab
import value_tone_field as V


def lab2rgb(L):
    fy = (L[..., 0] + 16) / 116; fx = fy + L[..., 1] / 500; fz = fy - L[..., 2] / 200
    def inv(f): return np.where(f ** 3 > 216 / 24389, f ** 3, (116 * f - 16) / (24389 / 27))
    X = np.stack([inv(fx), inv(fy), inv(fz)], -1) * np.array([0.95047, 1.0, 1.08883])
    M = np.linalg.inv(np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]))
    c = np.clip(X @ M.T, 0, 1); c = np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c)
    return (np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8)


def capsule(shape, p0, p1, s):
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(float)
    p0, p1 = np.array(p0, float), np.array(p1, float); d = p1 - p0
    t = np.clip(((xx - p0[0]) * d[0] + (yy - p0[1]) * d[1]) / (d @ d), 0, 1)
    dx, dy = xx - (p0[0] + t * d[0]), yy - (p0[1] + t * d[1])
    return np.exp(-(dx * dx + dy * dy) / (2 * s * s))


def main():
    a = sys.argv[1:]; d = a[0]
    def arg(k, dflt): return float(a[a.index(k) + 1]) if k in a else dflt
    C, KC, G = arg('--cover', 0.6), arg('--conceal', 0.8), arg('--gain', 1.0)
    HG = arg('--hl-gain', 0.6)      # (a highlight is a smaller lift than a contour's drop: the lit planes are near the top of the value range)
    RS = (arg('--form-lo', 4.0), arg('--form-hi', 16.0))      # mm: the form's band (a crease is narrower than 4 mm, a cheekbone's turn is wider)
    mf = json.load(open(os.path.join(d, 'meta-front.json'))); (x0, y0), (x1, y1) = sorted(mf['eyes'][:2])
    e = x1 - x0; cx = (x0 + x1) / 2; ey = (y0 + y1) / 2; ppm = e / V.IPD_MM
    rgbF = np.asarray(Image.open(os.path.join(d, 'flat-front.png')).convert('RGB')).astype(float)
    F, B, M = V.load(d, 'flat', 'front'), V.load(d, 'bare', 'front'), V.load(d, 'made', 'front')
    m = V.skin_mask(rgbF, F, ppm); sh = m.shape
    # 1. foundation
    S = B - F; S2 = np.zeros_like(S)
    for c in range(3):
        hi, mid, lo = V.bands(S[..., c], m, ppm); mu = S[..., c][m].mean()
        S2[..., c] = mu + (1 - C) * (lo + mid - mu) + (1 - 0.25 * C) * hi
    # 2. concealer and corrector
    Zu = sum(capsule(sh, (ex - 0.22 * e, ey + 0.24 * e), (ex + 0.22 * e, ey + 0.24 * e), 0.08 * e) for ex in (x0, x1))
    for c in range(3):
        lo = V.mblur(S2[..., c], m, 2.6 * ppm); nb = V.mblur(S2[..., c], m & (Zu < 0.2), 12 * ppm)
        dv = lo - nb
        if c == 0: dv = np.minimum(dv, 0)      # (value: a concealer lifts a shade to its surroundings, never above them)
        S2[..., c] -= KC * Zu * dv
    # 3. contour and highlight from the form
    Lf = F[..., 0]; R = V.mblur(Lf, m, RS[0] * ppm) - V.mblur(Lf, m, RS[1] * ppm)
    side = lambda f: f(-1, x0) + f(1, x1)
    Zc = (side(lambda s, ex: capsule(sh, (cx + s * 1.05 * e, ey + 0.4 * e), (cx + s * 0.62 * e, ey + 0.8 * e), 0.1 * e))
          + side(lambda s, ex: capsule(sh, (cx + s * 0.95 * e, ey - 0.7 * e), (cx + s * 1.0 * e, ey - 0.2 * e), 0.14 * e))
          + side(lambda s, ex: capsule(sh, (cx + s * 0.95 * e, ey + 1.2 * e), (cx + s * 0.6 * e, ey + 1.75 * e), 0.13 * e))
          + side(lambda s, ex: capsule(sh, (cx + s * 0.13 * e, ey + 0.0 * e), (cx + s * 0.15 * e, ey + 0.55 * e), 0.05 * e)))
    Zh = (side(lambda s, ex: capsule(sh, (ex + s * 0.0 * e, ey + 0.42 * e), (ex + s * 0.35 * e, ey + 0.3 * e), 0.09 * e))
          + capsule(sh, (cx, ey - 0.05 * e), (cx, ey + 0.5 * e), 0.04 * e)
          + capsule(sh, (cx, ey - 0.9 * e), (cx, ey - 0.45 * e), 0.15 * e)
          + capsule(sh, (cx, ey + 1.65 * e), (cx, ey + 1.8 * e), 0.1 * e))
    Zc, Zh = np.clip(Zc, 0, 1), np.clip(Zh, 0, 1)
    dL = G * (Zc * np.minimum(R, 0) + HG * Zh * np.maximum(R, 0))
    A = np.stack([F[..., 0][m], np.ones(m.sum())], 1)
    ka = np.linalg.lstsq(A, F[..., 1][m], rcond=None)[0][0]; kb = np.linalg.lstsq(A, F[..., 2][m], rcond=None)[0][0]
    CH = np.stack([dL, ka * dL, kb * dL], -1)
    # where to apply: the whole head except the features (the skin mask's interior holes: eyes, lips, nostrils, brows)
    # and the hair cap. The edits are smooth fields (normalised blurs on the skin mask), so they carry past the mask's
    # outer edge onto the turned-away side of the face without a seam.
    grey = (np.abs(rgbF[..., 0] - rgbF[..., 1]) < 6) & (np.abs(rgbF[..., 1] - rgbF[..., 2]) < 6)
    holes = binary_fill_holes(m) & ~m
    cF = rgbF / np.maximum(rgbF.sum(-1, keepdims=True), 1); ref = np.median(cF[m], 0)
    hair = ((F[..., 0] < 42) | (np.sqrt(((cF - ref) ** 2).sum(-1)) > 0.05)) & ~m      # (the hair cap and loose strands)
    yy = np.mgrid[:sh[0], :sh[1]][0]
    ap = ~grey & ~binary_dilation(holes, iterations=2) & ~binary_dilation(hair, iterations=3) & (yy < ey + 1.95 * e)      # (not the neck: its cast shadow is not form)
    dS = S2 - S
    for c in range(3): dS[..., c] = V.mblur(dS[..., c], m, 1.0 * ppm)
    P = M + dS + CH
    blend = gaussian_filter(ap.astype(float), 1.5 * ppm)[..., None] * ap[..., None]
    P = blend * P + (1 - blend) * M
    Image.fromarray(lab2rgb(P)).save(os.path.join(d, 'proto-front.png'))
    info = {'cover': C, 'conceal': KC, 'gain': G, 'shade_dir_a_per_L': float(ka), 'shade_dir_b_per_L': float(kb),
            'contour_dL_p1': float(np.percentile(dL[m], 1)), 'highlight_dL_p99': float(np.percentile(dL[m], 99))}
    json.dump(info, open(os.path.join(d, 'proto-front.json'), 'w'), indent=1); print(info)
    # zone map for the write-up
    zm = np.asarray(Image.open(os.path.join(d, 'bare-front.png')).convert('RGB')).astype(float)
    zm = zm * (1 - 0.6 * Zc[..., None]) + 0.6 * Zc[..., None] * np.array([60, 90, 200])
    zm = zm * (1 - 0.6 * Zh[..., None]) + 0.6 * Zh[..., None] * np.array([255, 230, 120])
    zm = zm * (1 - 0.6 * np.clip(Zu, 0, 1)[..., None]) + 0.6 * np.clip(Zu, 0, 1)[..., None] * np.array([90, 200, 120])
    Image.fromarray(zm.clip(0, 255).astype(np.uint8)).save(os.path.join(d, 'proto-zones-front.png'))


if __name__ == '__main__':
    main()
