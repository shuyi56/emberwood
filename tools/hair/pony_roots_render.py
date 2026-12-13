"""Cheap clay drafts of the ponytail's head hair before and after the root solve, from the same cameras.

    python3 tools/hair/pony_roots_render.py HEAD.json.gz ROOTS.pkl OUT_DIR [--size 600] [--every 2]

ROOTS.pkl is bangs_creator_asset.py's --root-debug output (the paths after --volume, before and after --root-solve;
the funnel, layers and tail come later, so this judges the roots and the stack on the head alone). Writes
roots-clay-turn.png (front, 3/4, side, back 3/4, back: before row over after row) and roots-clay-closeups.png (the
hairline from the front, the temple from the side, the crown from behind: before beside after). Clay, no textures,
render.py's renderer (the recipe's step 3 look).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import gzip
import json
import os
import pickle
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render as RD          # noqa: E402
import scalp_field as SF     # noqa: E402

a = sys.argv[1:]
head, pk, out = a[:3]
size = int(a[a.index('--size') + 1]) if '--size' in a else 600
every = int(a[a.index('--every') + 1]) if '--every' in a else 1
os.makedirs(out, exist_ok=True)
D = pickle.load(open(pk, 'rb'))
pts = SF.load_head(head)
surf = SF.Surface(pts)
RD.HEAD_CLOUD = pts
RD.SCALP_F = SF.build(surf)
body = MQ.body_table()
hairs = np.full(len(D['before'][::every]), 3.0 * every)


def shot(paths, az, box=None):
    cv = RD.Canvas(size, az, box) if box else RD.Canvas(size, az)
    bg, zb = RD.clay_backdrop(cv, surf, body, 'clay')
    return (RD.to_srgb(RD.render_hair(cv, paths, 'clay', bg, zb, hairs)) * 255).astype(np.uint8)


def label(img, txt):
    im = Image.fromarray(img); ImageDraw.Draw(im).text((8, 6), txt, fill=(0, 0, 0)); return np.asarray(im)


rows = []
for lab in ('before', 'after'):
    P = D[lab][::every]
    rows.append(np.concatenate([label(shot(P, az), '%s  az %d' % (lab, az)) for az in (0, 45, 90, 135, 180)], 1))
Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(out, 'roots-clay-turn.png'))
cl = []
for name, az, box in (('hairline, front', 0, (-0.38, 0.38, 0.55, 1.1)), ('temple, side', 90, (-0.45, 0.35, 0.5, 1.1)),
                      ('crown, back 3/4', 150, (-0.4, 0.4, 0.55, 1.12))):
    cl.append(np.concatenate([label(shot(D[lab][::every], az, box), '%s: %s' % (lab, name)) for lab in ('before', 'after')], 1))
Image.fromarray(np.concatenate(cl, 0)).save(os.path.join(out, 'roots-clay-closeups.png'))
print(out)
