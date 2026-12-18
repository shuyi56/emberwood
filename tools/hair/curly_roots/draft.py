"""Clay drafts of a curly-roots settle: the rods drawn as hair over the clay head and body with render.py's clay pass
(front, 3/4, side, back), and a top close-up of the part. Each rod is drawn as the lock it stands for (its hairs set
the coverage), so this is the solve itself, not a groom with children.

    python3 tools/hair/curly_roots/draft.py HEAD.json.gz OUT.png SETTLE.pkl [SETTLE.pkl ...] [--labels 'a;b'] [--size 360]

SETTLE.pkl: a cached hang stage of study.py (X [S, M+1, 3] in HH, report). Rows: one per settle.
"""
import argparse
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import scalp_field as SF  # noqa: E402
import render as RD  # noqa: E402
import mannequin as MQ  # noqa: E402

TOTAL_HAIRS = 76462       # scalp_field total for this head (ranger-foundations)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('out'); ap.add_argument('settles', nargs='+')
    ap.add_argument('--labels', default=None)
    ap.add_argument('--size', type=int, default=360)
    ap.add_argument('--grid', type=int, default=0, help='one 3/4 view per settle, this many per row (a sweep sheet)')
    a = ap.parse_args()
    from PIL import Image, ImageDraw
    RD.HEAD_CLOUD = SF.load_head(a.head)
    surf = SF.Surface(RD.HEAD_CLOUD)
    RD.SCALP_F = SF.build(surf)
    body = MQ.body_table()
    labels = a.labels.split(';') if a.labels else [os.path.basename(s) for s in a.settles]
    views = [(0, None), (45, None), (90, None), (180, None), (0, (-0.42, 0.42, 0.5, 1.12))]
    if a.grid:
        views = [(60, None)]
    bgs = {}
    rows = []
    for f, lab in zip(a.settles, labels):
        X = pickle.load(open(f, 'rb'))[0]
        hpc = TOTAL_HAIRS / len(X)
        row = []
        for az, box in views:
            k = (az, box)
            cv = RD.Canvas(a.size, az, box) if box else RD.Canvas(a.size, az, (-0.85, 0.85, -0.55, 1.2))
            if k not in bgs:
                bgs[k] = RD.clay_backdrop(cv, surf, body, 'clay')
            bg, zb = bgs[k]
            img = RD.render_hair(cv, X, 'clay', bg, zb, hpc)
            im = Image.fromarray((RD.to_srgb(img) * 255).astype(np.uint8))
            if box:
                im = im.resize((a.size, int(a.size * im.height / im.width)))
            row.append(np.asarray(im))
        h = max(r.shape[0] for r in row)
        row = [np.pad(r, ((0, h - r.shape[0]), (0, 0), (0, 0)), constant_values=255) for r in row]
        im = Image.fromarray(np.concatenate(row, 1))
        ImageDraw.Draw(im).text((8, 8), lab, fill=(0, 0, 0))
        rows.append(np.asarray(im))
    if a.grid:
        rows = [np.concatenate(rows[i:i + a.grid], 1) for i in range(0, len(rows), a.grid)]
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    Image.fromarray(np.concatenate(rows, 0)).save(a.out)


if __name__ == '__main__':
    main()
