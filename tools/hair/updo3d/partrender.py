"""Render one part of a strand run on its own, beside the reference, close up (John 2026-12-07: "Don't do full renders,
do partial renders for each component and show me").

    python3 tools/hair/updo3d/partrender.py HEAD RUN BUILD_JSON PART OUT.png [views]

PART: bun (hair inside the bun's ball), cap (the scalp hair up to the tie), free (fringe, locks, wisps). Each part's
strands are cut from RUN/strands.npz (the rest set to NaN, which render.py skips), drawn over the clay head, and
cropped to the part's box; the reference is cropped to the same box in mm (0.3986 mm per reference px).
Views default to sideL,back34L,back.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import scalp_field as SF  # noqa: E402
import render as RD  # noqa: E402
import updo3d as U  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

SHADOW_BIAS = (1.0, 1.5, 6.0)  # texels of depth a hair's own layer is let off, plus this much of the first surface's
                               # depth step across a texel, capped (texels). Slope-scaled depth bias, the standard cure
                               # for shadow acne on a surface seen by the light at a slant (Williams 1978 shadow maps;
                               # every rasteriser's "slope-scaled depth bias"). render.py ranks the samples of one light
                               # texel by depth with no bias: on a smooth combed cap each texel holds one tilted
                               # layer, the deeper half of it was shadowed by the nearer half, and the cap showed
                               # rings a texel apart (John 2026-12-07, "strands are still wrong"; diag-s07)


def biased_shadow(P, texel, hairs_per_child, light=None):
    """render.deep_shadow with a slope-scaled depth bias."""
    L = RD.unit(RD.LIGHT if light is None else light)
    up = np.array([0, 0, 1.0]) if abs(L[2]) < 0.95 else np.array([0, 1.0, 0]); r = RD.unit(np.cross(up, L)); u2 = np.cross(L, r)
    i = np.floor((P @ r) / texel).astype(np.int64); j = np.floor((P @ u2) / texel).astype(np.int64)
    ii = i - i.min(); jj = j - j.min()
    z = -(P @ L); zz = z - z.min(); span = zz.max() + 1.0
    key = ii * (jj.max() + 1) + jj
    comp = key * span + zz
    o = np.argsort(comp); cs_ = comp[o]
    cover = np.asarray(hairs_per_child, float) * np.ones(len(P)) * 80e-6 / (texel * SF.HH_MM / 1000)
    cs = np.r_[0, np.cumsum(cover[o])]
    shp = (ii.max() + 3, jj.max() + 3)
    m = np.full(shp[0] * shp[1], np.inf); np.minimum.at(m, (ii + 1) * shp[1] + (jj + 1), zz); m[np.isinf(m)] = np.nan
    z0 = m.reshape(shp); c = z0[1:-1, 1:-1]; g = np.zeros_like(c)
    for sl in (z0[2:, 1:-1], z0[:-2, 1:-1], z0[1:-1, 2:], z0[1:-1, :-2]):
        dd = np.abs(sl - c); dd[np.isnan(dd)] = 0; g = np.maximum(g, dd)
    bias = SHADOW_BIAS[0] * texel + SHADOW_BIAS[1] * np.minimum(g, SHADOW_BIAS[2] * texel)[ii, jj]
    lo = np.searchsorted(cs_, key * span, 'left')
    hi = np.searchsorted(cs_, np.maximum(comp - bias, key * span), 'left')
    return np.exp(-(cs[hi] - cs[lo]) * 0.6)



REF = '/mnt/project-files/hair-rebuild/updo-3dref/refA/views/'
REF_MM = 0.3986
# our canvas: 1.5 HH over 600 px. The reference is cut through compare.py's registration of the same run's blockout
# (RUN_BLOCKOUT/cmp/compare.json beside BUILD_JSON, or PART_REG)
OUR_MM = 1.5 * SF.HH_MM / 600


def part_mask(P, hpc, B, part):
    pl = B['places']; Bi = B['bun']
    Cb = np.array(pl['G']) + np.array(pl['axis']) * Bi['zc'] * U.MM
    inb = np.linalg.norm(P - Cb, axis=2) * SF.HH_MM < Bi['Rs'] + 4
    body = (hpc > 1.5)[:, None] | (hpc == 1.0)[:, None]
    nfree = int(B.get('n_free', 0))
    if part == 'bun':
        return inb & body
    if part == 'cap':
        return (~inb) & body
    return ~body


def main():
    head, run, build, part, out = sys.argv[1:6]
    views = sys.argv[6].split(',') if len(sys.argv) > 6 else ['sideL', 'back34L', 'back']
    d = np.load(os.path.join(run, 'strands.npz')); P = d['paths'].astype(float); hpc = d['hpc']
    rep = json.load(open(os.path.join(run, 'strands.json')))
    B = json.load(open(build))
    free = np.zeros(len(P), bool); free[rep['body']:] = True
    pl = B['places']; Bi = B['bun']
    Cb = np.array(pl['G']) + np.array(pl['axis']) * Bi['zc'] * U.MM
    inb = np.linalg.norm(P - Cb, axis=2) * SF.HH_MM < Bi['Rs'] + 4
    m = {'bun': inb & ~free[:, None], 'cap': ~inb & ~free[:, None], 'free': np.broadcast_to(free[:, None], inb.shape)}[part]
    Q = P.copy(); Q[~m] = np.nan
    cloud = SF.load_head(head); surf = SF.Surface(cloud); body = MQ.body_table()
    RD.deep_shadow = biased_shadow
    RD.HEAD_CLOUD = cloud; RD.FILL_SRGB = (0x24, 0x22, 0x22); RD.CE, RD.CP = 8.0, 0.0      # black hair, as the reference
    cols = []
    for v in views:
        cv = RD.Canvas(600, U.VIEWS[v], box=(-0.75, 0.75, -0.55, 1.2))
        bg, zb = RD.clay_backdrop(cv, surf, body, 'full')
        mode = os.environ.get('PART_MODE', 'clay')        # clay: light grey fibres, to read the form (John: 'too dark')
        if mode == 'clay':
            bg, zb = RD.clay_backdrop(cv, surf, body, 'clay')
        img = RD.render_hair(cv, Q, mode, bg, zb, hpc)
        o = Image.fromarray((RD.to_srgb(img) * 255).astype(np.uint8))
        # the part's box on our canvas, padded 12 mm
        pts = P[m]; pts = pts[np.isfinite(pts[:, 0])]
        i, j, z, ok = cv.project(pts)
        pad = int(12 / OUR_MM)
        x0, x1 = max(i[ok].min() - pad, 0), min(i[ok].max() + pad, 599)
        y0, y1 = max(j[ok].min() - pad, 0), min(j[ok].max() + pad, cv.H - 1)
        oc = o.crop((x0, y0, x1, y1))
        # register the reference on our own full render of this view: the scale is fixed by the cameras (mm per px),
        # the shift lines up the hair's top row and the middle of the hair across its top 40 mm
        s = OUR_MM / REF_MM
        def anchor(path, mmpx):
            a = np.asarray(Image.open(path).convert('L')).astype(float)
            hair = a < 70
            hair[:60] = False                     # (the reference viewer's title bar is dark)
            rows = np.flatnonzero(hair.sum(1) > 12); top = rows.min()
            band = hair[top:top + int(40 / mmpx)]
            cs = band.sum(0); cols = np.flatnonzero(cs > 0.3 * cs.max())
            return top, 0.5 * (cols.min() + cols.max())
        ty_o, tx_o = anchor(os.path.join(os.environ.get('ANCHOR_RUN', run), 'strands-full-%s.png' % v), OUR_MM)
        ty_r, tx_r = anchor(REF + v + '.png', REF_MM)
        rx0, ry0 = tx_r + (x0 - tx_o) * s, ty_r + (y0 - ty_o) * s
        rc = Image.open(REF + v + '.png').convert('RGB').crop((int(rx0), int(ry0), int(rx0 + (x1 - x0) * s), int(ry0 + (y1 - y0) * s)))
        h = 380
        w = int(h * (x1 - x0) / (y1 - y0))
        cols.append((v, rc.resize((w, h), Image.LANCZOS), oc.resize((w, h), Image.LANCZOS)))
    W = sum(c[1].size[0] + 8 for c in cols) + 8
    S = Image.new('RGB', (W, 2 * 380 + 44), 'white'); dr = ImageDraw.Draw(S)
    x = 8
    for v, a, b in cols:
        S.paste(a, (x, 18)); S.paste(b, (x, 380 + 36))
        dr.text((x, 4), 'reference ' + v, fill=(160, 30, 30)); dr.text((x, 380 + 22), 'ours, %s only' % part, fill=(160, 30, 30))
        x += a.size[0] + 8
    S.save(out)


if __name__ == '__main__':
    main()
