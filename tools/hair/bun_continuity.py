"""Does the bun's hair come from the head?  A gauge, it changes nothing.

    python3 tools/hair/bun_continuity.py GATHER/bun-gather-paths.npz BUN/bun-ribbons-paths.npz HEAD OUT_DIR

A real bun is the head's own hair: each hair leaves a root, lies back over the head to a tie, and goes on into the bun.
This checks a built bun for that.  For each bun strand it finds the nearest end of a head hair (where the gather tied
it); for each tied head hair, the nearest start of a bun strand.  A hair is continuous when the jump is under JOIN_MM.
It also compares each bun strand's length with what is left of a hair after its way over the head.

Writes continuity.json and continuity.png: the midline cut, a cut 30 mm to her left, and a level cut through the base.
Head hair in its section's colour, bun hair dark grey, red: ends of head hair with no bun strand to go into,
black: starts of bun strands with no head hair behind them.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
from bun_section import COL, MM, dense  # noqa: E402

JOIN_MM = 3.0        # one lock's half width: a hair's two halves further apart than this are not one hair


def main():
    G = np.load(sys.argv[1], allow_pickle=True); B = np.load(sys.argv[2], allow_pickle=True)
    H = SF.load_head(sys.argv[3]); out = sys.argv[4]; os.makedirs(out, exist_ok=True)
    hp = G['head_paths'].astype(float); lab = G['lab']; pieces = list(G['pieces']); C = G['base']
    hh = G['hairs'][G['tied']] if len(G['hairs']) > G['tied'].max() else np.ones(len(hp))
    ends = hp[:, -1]
    bp = [np.asarray(p, float) for p in B['paths']]; bh = B['hairs']; bg = B['group']
    starts = np.array([p[0] for p in bp]); tips = np.array([p[-1] for p in bp])
    blen = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in bp]) / MM
    # either end of a bun strand may be the one that meets the head
    te = cKDTree(ends); d0, _ = te.query(starts); d1, _ = te.query(tips); dbun = np.minimum(d0, d1) / MM
    tb = cKDTree(np.vstack([starts, tips])); dhead = tb.query(ends)[0] / MM
    way = np.linalg.norm(np.diff(hp, axis=1), axis=2).sum(1) / MM
    R = {'join_mm': JOIN_MM,
         'bun_strands': len(bp), 'bun_hairs': float(bh.sum()), 'head_hairs_tied': float(hh.sum()),
         'bun_hair_joined_to_head': float(bh[dbun < JOIN_MM].sum() / bh.sum()),
         'head_hair_going_into_bun': float(hh[dhead < JOIN_MM].sum() / hh.sum()),
         'jump_bun_to_head_mm': {q: float(np.percentile(dbun, p)) for q, p in (('p10', 10), ('p50', 50), ('p90', 90))},
         'jump_head_to_bun_mm': {q: float(np.percentile(dhead, p)) for q, p in (('p10', 10), ('p50', 50), ('p90', 90))},
         'bun_strand_length_mm': {q: float(np.percentile(blen, p)) for q, p in (('p10', 10), ('p50', 50), ('p90', 90))},
         'way_over_head_mm': {q: float(np.percentile(way, p)) for q, p in (('p10', 10), ('p50', 50), ('p90', 90))},
         'by_group': {str(k): {'hairs': float(bh[bg == k].sum()), 'joined': float(bh[(bg == k) & (dbun < JOIN_MM)].sum() / bh[bg == k].sum()),
                               'length_p50_mm': float(np.median(blen[bg == k]))} for k in np.unique(bg)},
         'by_section': {pieces[i]: {'hairs': float(hh[lab == i].sum()), 'into_bun': float(hh[(lab == i) & (dhead < JOIN_MM)].sum() / max(hh[lab == i].sum(), 1e-9))}
                        for i in range(len(pieces))}}
    json.dump(R, open(os.path.join(out, 'continuity.json'), 'w'), indent=1)
    print(json.dumps(R, indent=1))

    W = 800
    cuts = [(0, 0.0, (1, 2), (0.05, 0.75, 0.15, 1.05), 'midline cut (x = 0), from her left'),
            (0, 30 * MM, (1, 2), (0.05, 0.75, 0.15, 1.05), '30 mm to her left of the midline'),
            (2, float(C[2]), (0, 1), (-0.42, 0.42, 0.0, 0.84), 'level cut through the base, from above')]
    HQ = {pieces[i]: dense(hp[lab == i]).reshape(-1, 3) for i in range(len(pieces))}
    BQ = np.vstack([p[:-1] + (p[1:] - p[:-1]) * t for p in bp for t in (0, .5)])
    panels = []
    for ax, at, (u, v), box, name in cuts:
        s = W / (box[1] - box[0]); hgt = int((box[3] - box[2]) * s)
        im = Image.new('RGB', (W, hgt), (245, 245, 245)); dr = ImageDraw.Draw(im)
        px = lambda a, b: ((a - box[0]) * s, (box[3] - b) * s)
        for a, b in H[np.abs(H[:, ax] - at) < 1.2 * MM][:, [u, v]]:
            dr.point(px(a, b), fill=(150, 150, 150))
        for a, b in BQ[np.abs(BQ[:, ax] - at) < 0.8 * MM][:, [u, v]]:
            dr.point(px(a, b), fill=(70, 70, 70))
        for k, q in HQ.items():
            for a, b in q[np.abs(q[:, ax] - at) < 0.8 * MM][:, [u, v]]:
                x0, y0 = px(a, b); dr.rectangle([x0, y0, x0 + 1, y0 + 1], fill=COL.get(k, (0, 0, 0)))
        slab = 4 * MM
        for pts, far, col in ((np.vstack([starts, tips]), np.r_[d0, d1] / MM >= JOIN_MM, (0, 0, 0)), (ends, dhead >= JOIN_MM, (220, 30, 30))):
            for a, b in pts[far & (np.abs(pts[:, ax] - at) < slab)][:, [u, v]]:
                x0, y0 = px(a, b); dr.ellipse([x0 - 2, y0 - 2, x0 + 2, y0 + 2], fill=col)
        dr.line([20, hgt - 20, 20 + 20 * MM * s, hgt - 20], fill=0, width=3); dr.text((20, hgt - 16), '20 mm', fill=0)
        dr.text((10, 8), name, fill=0)
        panels.append(im)
    hm = max(p.height for p in panels); im = Image.new('RGB', (W * len(panels), hm + 24), 'white')
    for i, p in enumerate(panels):
        im.paste(p, (W * i, 0))
    ImageDraw.Draw(im).text((10, hm + 6), 'colours: head hair by section. dark grey: bun hair. red: head hair ends with no bun strand to go into. '
                            'black: bun strand ends with no head hair behind them.', fill=0)
    im.save(os.path.join(out, 'continuity.png'))


if __name__ == '__main__':
    main()
