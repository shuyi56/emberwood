"""Section cuts of the bun (bun_gather.py or bun_build.py paths), each group in its design colour.

    python3 tools/hair/bun_section.py OUT/bun-*-paths.npz HEAD OUT/section.png

Three cuts: the midline (x = 0, seen from her left), 30 mm to her left of it (through a lobe), and level through the
bun's base (seen from above). Grey: the skin. +: the bun's base. The bar is 20 mm.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402

MM = 1 / 219.
COL = {'inner': (0x3b, 0x6f, 0xd1), 'middle': (0xe0, 0xa3, 0x2c), 'core_r': (0xe0, 0xa3, 0x2c), 'core_l': (0xe8, 0x6a, 0x1f),
       'side_r': (0x2c, 0xa0, 0x6e), 'side_l': (0x9b, 0x4f, 0xd0), 'side_r_rear': (0x2c, 0xa0, 0x6e), 'side_r_front': (0x8f, 0xd1, 0x3a),
       'side_l_rear': (0x9b, 0x4f, 0xd0), 'side_l_front': (0x2f, 0xc4, 0xd6), 'kept': (0xd8, 0x3a, 0x6a)}


def dense(P, n=4):
    """Each path with n points a segment, so a thin slab still catches every hair that crosses it."""
    t = np.linspace(0, 1, n, endpoint=False)[None, None, :, None]
    return (P[:, :-1, None] * (1 - t) + P[:, 1:, None] * t).reshape(len(P), -1, 3)


def main():
    D = np.load(sys.argv[1], allow_pickle=True); P = D['paths'].astype(float); g = D['groups']; C = D['base']
    H = SF.load_head(sys.argv[2])
    W = 800
    cuts = [(0, 0.0, (1, 2), (0.05, 0.62, 0.22, 1.05), 'midline cut (x = 0), from her left'),
            (0, 30 * MM, (1, 2), (0.05, 0.62, 0.22, 1.05), '30 mm to her left of the midline'),
            (2, float(C[2]), (0, 1), (-0.42, 0.42, 0.0, 0.72), 'level cut through the base, from above (her left is right)')]
    Q = {k: dense(P[g == k]).reshape(-1, 3) for k in COL if (g == k).any()}
    panels = []
    for ax, at, (u, v), box, name in cuts:
        s = W / (box[1] - box[0]); hh = int((box[3] - box[2]) * s)
        im = Image.new('RGB', (W, hh), (245, 245, 245)); dr = ImageDraw.Draw(im)
        px = lambda a, b: ((a - box[0]) * s, (box[3] - b) * s)
        for a, b in H[np.abs(H[:, ax] - at) < 1.2 * MM][:, [u, v]]:
            dr.point(px(a, b), fill=(150, 150, 150))
        for k, q in Q.items():
            q = q[np.abs(q[:, ax] - at) < 0.8 * MM]
            for a, b in q[:, [u, v]]:
                x0, y0 = px(a, b); dr.rectangle([x0, y0, x0 + 1, y0 + 1], fill=COL[k])
        cx, cy = px(C[u], C[v]); dr.line([cx - 8, cy, cx + 8, cy], fill=0); dr.line([cx, cy - 8, cx, cy + 8], fill=0)
        dr.line([20, hh - 20, 20 + 20 * MM * s, hh - 20], fill=0, width=3); dr.text((20, hh - 16), '20 mm', fill=0)
        dr.text((10, 8), name, fill=0)
        panels.append(im)
    hmax = max(p.height for p in panels)
    out = Image.new('RGB', (W * len(panels), hmax), 'white')
    for i, p in enumerate(panels):
        out.paste(p, (W * i, 0))
    out.save(sys.argv[3])


if __name__ == '__main__':
    main()
