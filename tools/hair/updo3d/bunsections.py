"""Two section cuts through the bun's back pole: the hairs (dark) over the rope's own surface, tinted along the rope
(blue at the tie, red at the free end), inside the measured ball (red circle).

    python3 tools/hair/updo3d/bunsections.py BUILD.json RATIOS.json RUN_DIR OUT.png
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import updo3d as U
import ropepreview as RP


def main():
    build, ratios, run, out = sys.argv[1:5]
    B = json.load(open(build)); R = json.load(open(ratios))
    pl = {k: (np.array(v) if isinstance(v, list) else v) for k, v in B['places'].items()}
    bun = U.bun_form(pl, R); Cb, ax, e1, e2 = bun['Cb'], bun['axis'], bun['e1'], bun['e2']
    P = np.load(os.path.join(run, 'strands.npz'))['paths'].astype(float).reshape(-1, 3); P = P[np.isfinite(P[:, 0])]
    d = (P - Cb) * U.HH_MM; d = d[np.linalg.norm(d, axis=1) < 75]
    SP, SN, sf, _ = RP.surface(bun, nps=400); sd = (SP - Cb) * U.HH_MM
    S, sc = 460, 4.0
    sheet = Image.new('RGB', (S * 2 + 18, S + 30), 'white')
    cuts = [("level cut: picture right = character's right", e1, e2), ('upright cut: picture right = down', e2, e1)]
    for k, (nm, n, u) in enumerate(cuts):
        im = np.full((S, S, 3), 255, np.uint8)
        def put(q, col):
            i = (S / 2 + (q @ u) * sc).astype(int); j = (S / 2 - (q @ ax) * sc).astype(int)
            ok = (i >= 0) & (i < S) & (j >= 0) & (j < S)
            im[j[ok], i[ok]] = col[ok] if np.ndim(col) > 1 else col
        m = np.abs(sd @ n) < 0.6
        ff = sf[m][:, None]
        put(sd[m], (np.c_[90 + 160 * ff, 150 - 60 * np.abs(ff - 0.5), 240 - 160 * ff]).astype(np.uint8))
        put(d[np.abs(d @ n) < 1.5], (40, 40, 60))
        I = Image.fromarray(im); D = ImageDraw.Draw(I)
        r = bun['info']['Rs'] * sc
        D.ellipse((S / 2 - r, S / 2 - r, S / 2 + r, S / 2 + r), outline=(200, 60, 60))
        D.text((6, 4), nm + ' | back is up | red: the measured ball', fill=(120, 20, 20))
        sheet.paste(I, (6 + k * (S + 6), 24))
    sheet.save(out)


if __name__ == '__main__':
    main()
