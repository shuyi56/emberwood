"""Render one part of a strand run on its own, beside the reference, close up (John 2026-12-07: "Don't do full renders,
do partial renders for each component and show me").

    python3 tools/hair/updo3d/partrender.py HEAD RUN BUILD_JSON PART OUT.png [views]

PART: bun (hair inside the bun's ball), cap (the scalp hair up to the tie), free (fringe, locks, wisps). Each part's
strands are cut from RUN/strands.npz (the rest set to NaN, which render.py skips), drawn over the clay head, and
cropped to the part's box; the reference is cropped to the same box in mm (0.3986 mm per reference px).
Views default to sideL,back34L,back.
"""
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
    cloud = SF.load_head(head); surf = SF.Surface(cloud); body = json.load(gzip.open(head))['bodies']['mannequin']
    RD.HEAD_CLOUD = cloud; RD.FILL_SRGB = (0x24, 0x22, 0x22); RD.CE, RD.CP = 8.0, 0.0      # black hair, as the reference
    cols = []
    for v in views:
        cv = RD.Canvas(600, U.VIEWS[v], box=(-0.75, 0.75, -0.55, 1.2))
        bg, zb = RD.clay_backdrop(cv, surf, body, 'full')
        img = RD.render_hair(cv, Q, 'full', bg, zb, hpc)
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
        ty_o, tx_o = anchor(os.path.join(run, 'strands-full-%s.png' % v), OUR_MM)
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
