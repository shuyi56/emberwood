"""Clay drafts of thick-waves settles: back, 3/4 back and side, down to the lower back (curly_roots/draft.py's render
with a taller frame, since this hair is 550 mm long). Each lock is drawn as the hairs it stands for.

    python3 tools/hair/thick_waves/draft.py HEAD.json.gz OUT.png SETTLE.npz [SETTLE.npz ...] [--size 300]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '../../mannequin'))
import scalp_field as SF  # noqa: E402
import render as RD  # noqa: E402
import mannequin as MQ  # noqa: E402

TOTAL_HAIRS = 76462
BOX = (-0.95, 0.95, -1.95, 1.15)
VIEWS = (180, 135, 90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('out'); ap.add_argument('settles', nargs='+')
    ap.add_argument('--size', type=int, default=300)
    ap.add_argument('--views', default='180,135,90', help='azimuths, 0 = front')
    ap.add_argument('--box', default=None, help='frame x0,x1,z0,z1 in HH (a close-up)')
    a = ap.parse_args()
    from PIL import Image, ImageDraw
    RD.HEAD_CLOUD = SF.load_head(a.head)
    surf = SF.Surface(RD.HEAD_CLOUD)
    RD.SCALP_F = SF.build(surf)
    body = MQ.body_table()
    bgs, rows = {}, []
    for f in a.settles:
        X = np.load(f)['X']
        hpc = TOTAL_HAIRS / len(X)
        row = []
        box = tuple(float(v) for v in a.box.split(',')) if a.box else BOX
        for az in [int(v) for v in a.views.split(',')]:
            cv = RD.Canvas(a.size, az, box)
            if az not in bgs:
                bgs[az] = RD.clay_backdrop(cv, surf, body, 'clay')
            bg, zb = bgs[az]
            img = RD.render_hair(cv, X, 'clay', bg, zb, hpc)
            row.append(np.asarray(Image.fromarray((RD.to_srgb(img) * 255).astype(np.uint8))))
        h = max(r.shape[0] for r in row)
        row = [np.pad(r, ((0, h - r.shape[0]), (0, 0), (0, 0)), constant_values=255) for r in row]
        im = Image.fromarray(np.concatenate(row, 1))
        ImageDraw.Draw(im).text((8, 8), os.path.basename(f).replace('settle_', '').replace('.npz', ''), fill=(0, 0, 0))
        rows.append(np.asarray(im))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    Image.fromarray(np.concatenate(rows, 0)).save(a.out)


if __name__ == '__main__':
    main()
