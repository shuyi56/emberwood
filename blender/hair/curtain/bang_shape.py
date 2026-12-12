"""The bangs' shape on the reference photo: one outline per side, for projecting on to the head.

    python3 blender/hair/curtain/bang_shape.py REF.jpg REF.measure.json OUT_DIR

John on g02: "project the shape, not the lines". Each bang is the region between two curves, measured on the photo:

  inner edge  the hair's edge against the face (the bell): the boundary of the bare-skin region that holds the face's
              centre, row by row from the part's front (REF bang_apex) down to the bang's tip on that side (REF
              bang_tip_*). The hair mask is trace_ref.hair_mask (warm hair against the pale mannequin).
  outer edge  the strand that leaves the bang section's outer corner (the brow arch, BANG_CORNER_X from the part, on
              the hairline) traced down the photo's flow (trace_ref field) to the flick height on that side
              (REF flick_*). The bang's outer side is a strand, not a colour edge: the bang and the side hair are one
              colour, so it is found by following the flow from where the section ends.
  tip         the line between the two ends.

Writes OUT/bang_shape.json ({side: {inner: [[x, y]...], outer: [[x, y]...]}} in photo px, inner and outer both from
the hairline down) and OUT/bang_shape.png (the outlines over the photo).
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trace_ref as TR       # noqa: E402

CORNER_X_HH = 0.20            # guides.BANG_CORNER_X: the section's outer corner on the hairline
HH_PER_H = 1.21               # filled in from the sheet at run time (hairline-to-chin map)


def inner_edges(mask, sheet):
    L = sheet['landmarks']
    cx, cy = int(L['chin'][0]), int((L['bang_apex'][1] + L['chin'][1]) / 2)
    skin = ~mask
    lab, _ = ndi.label(skin)
    face = lab == lab[cy, cx]
    out = {}
    for side, tip in ((-1, 'bang_tip_l'), (1, 'bang_tip_r')):
        y0, y1 = int(L['bang_apex'][1]), int(L[tip][1])
        pts = []
        for y in range(y0, y1 + 1, 2):
            row = np.where(face[y])[0]
            if not len(row):
                continue
            # the run of face pixels that holds the centre column (or the nearest run to it near the apex)
            runs = np.split(row, np.where(np.diff(row) > 1)[0] + 1)
            best = min(runs, key=lambda r: 0 if r[0] <= cx <= r[-1] else min(abs(r[0] - cx), abs(r[-1] - cx)))
            pts.append((float(best[0] if side < 0 else best[-1]), float(y)))
        P = np.array(pts)
        P[:, 0] = ndi.gaussian_filter1d(P[:, 0], 3, mode='nearest')
        out[side] = P
    return out


def outer_edges(th, coh, mask, sheet, k):
    L = sheet['landmarks']; u = sheet['unit']; H = abs(L[u['b']][1] - L[u['a']][1])
    pph = H / k
    x0, yap = L['chin'][0], L['bang_apex'][1]
    inner = ndi.binary_erosion(mask, iterations=2)
    out = {}
    for side, fl in ((-1, 'flick_l'), (1, 'flick_r')):
        x, y = x0 + side * CORNER_X_HH * pph, yap + 4
        d = np.array([side * 0.4, 1.0]); d /= np.linalg.norm(d)
        pts = [(x, y)]
        for _ in range(800):
            t = TR.sample(th, x, y); v = np.array([math.cos(t), math.sin(t)]); v = v if v @ d >= 0 else -v
            t2 = TR.sample(th, x + v[0], y + v[1]); v2 = np.array([math.cos(t2), math.sin(t2)]); v2 = v2 if v2 @ v >= 0 else -v2
            if math.acos(np.clip(v2 @ d, -1, 1)) > math.radians(30):
                break
            x, y = x + v2[0] * 2, y + v2[1] * 2
            if not TR.sample(inner, x, y):
                break
            pts.append((x, y)); d = v2
            if y >= L[fl][1]:
                break
        P = np.array(pts)
        P[:, 0] = ndi.gaussian_filter1d(P[:, 0], 5, mode='nearest'); P[:, 1] = ndi.gaussian_filter1d(P[:, 1], 5, mode='nearest')
        out[side] = P
    return out


def shape(img, sheet, k):
    th, coh = TR.field(img); mask = TR.hair_mask(img)
    ie = inner_edges(mask, sheet); oe = outer_edges(th, coh, mask, sheet, k)
    return {int(s): dict(inner=ie[s].tolist(), outer=oe[s].tolist()) for s in (-1, 1)}


def main():
    ref, sheetp, out = sys.argv[1:4]
    k = float(sys.argv[4]) if len(sys.argv) > 4 else HH_PER_H
    os.makedirs(out, exist_ok=True)
    img = Image.open(ref); sheet = json.load(open(sheetp))
    S = shape(img, sheet, k)
    json.dump(S, open(os.path.join(out, 'bang_shape.json'), 'w'))
    vis = img.convert('RGB').copy(); dr = ImageDraw.Draw(vis, 'RGBA')
    for s, d in S.items():
        I, O = np.array(d['inner']), np.array(d['outer'])
        poly = [tuple(p) for p in I] + [tuple(p) for p in O[::-1]]
        dr.polygon(poly, fill=(230, 40, 40, 70))
        dr.line([tuple(p) for p in I], fill=(230, 30, 30), width=3)
        dr.line([tuple(p) for p in O], fill=(30, 90, 230), width=3)
    vis.save(os.path.join(out, 'bang_shape.png'))


if __name__ == '__main__':
    main()
