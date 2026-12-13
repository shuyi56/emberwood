"""Two ponytail creator assets side by side in clay, from the same cameras, with the hairline gauge on each.

    python3 tools/hair/pony_asset_compare.py HEAD.json.gz BEFORE.json AFTER.json OUT_DIR [--size 500] [--every 2]

Writes asset-clay-turn.png (front, 3/4, side, back 3/4, back; before row over after row), asset-clay-closeups.png
(hairline from the front, temple from the side, nape and tie from behind, crown from the back 3/4) and compare.json
(hairline_gap.py's report for each). Clay, render.py's renderer: the cheap draft before any creator shot.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import base64
import gzip
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render as RD          # noqa: E402
import scalp_field as SF     # noqa: E402
import hairline_gap as HG    # noqa: E402

a = sys.argv[1:]
head, fb, fa, out = a[:4]
size = int(a[a.index('--size') + 1]) if '--size' in a else 500
every = int(a[a.index('--every') + 1]) if '--every' in a else 2
os.makedirs(out, exist_ok=True)


def load(f):
    s = json.load(open(f))['strands']
    cnt = np.frombuffer(base64.b64decode(s['counts']), '<u2').astype(int)
    P = np.frombuffer(base64.b64decode(s['pos']), '<i2').astype(float) * s['q']
    ps = np.split(P.reshape(-1, 3), np.cumsum(cnt)[:-1])
    m = cnt.max()
    A = np.full((len(ps), m, 3), np.nan)
    for i, p in enumerate(ps):
        A[i, :len(p)] = p
    return A, s['hairs_per_strand']


pts = SF.load_head(head)
surf = SF.Surface(pts)
F = SF.build(surf)
RD.HEAD_CLOUD = pts
RD.SCALP_F = F
body = MQ.body_table()
G = {lab: load(f) for lab, f in (('before', fb), ('after', fa))}


def shot(lab, az, box=None):
    P, h = G[lab]
    P = P[::every]
    cv = RD.Canvas(size, az, box) if box else RD.Canvas(size, az, (-0.8, 0.8, -0.9, 1.15))
    bg, zb = RD.clay_backdrop(cv, surf, body, 'clay')
    img = (RD.to_srgb(RD.render_hair(cv, P, 'clay', bg, zb, np.full(len(P), h * every))) * 255).astype(np.uint8)
    im = Image.fromarray(img); ImageDraw.Draw(im).text((8, 6), '%s  az %d' % (lab, az), fill=(0, 0, 0))
    return np.asarray(im)


rows = [np.concatenate([shot(lab, az) for az in (0, 45, 90, 135, 180)], 1) for lab in ('before', 'after')]
Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(out, 'asset-clay-turn.png'))
cl = []
for az, box in ((0, (-0.38, 0.38, 0.55, 1.1)), (90, (-0.45, 0.45, 0.45, 1.1)), (180, (-0.4, 0.4, 0.2, 0.85)),
                (150, (-0.4, 0.4, 0.55, 1.12))):
    cl.append(np.concatenate([shot(lab, az, box) for lab in ('before', 'after')], 1))
Image.fromarray(np.concatenate(cl, 0)).save(os.path.join(out, 'asset-clay-closeups.png'))
rep = {}
for lab in ('before', 'after'):
    P, h = G[lab]
    H, W = HG.measure(F, surf, P, np.full(len(P), h))
    rep[lab] = HG.report(H, W)
json.dump(rep, open(os.path.join(out, 'compare.json'), 'w'), indent=1)
print(json.dumps(rep))
