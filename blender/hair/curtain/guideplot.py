"""Guide plots: the guides over the head and body, orthographic, coloured by design part, roots marked.

    python3 blender/hair/curtain/guideplot.py GUIDES.npz OUT.png [--views front,side,back,front34] [--ref REF.jpg]

The quick check for hairpins and crossings before anything is rendered (updo doc: "guide plots in front view find
hairpins and crossings in seconds"). With --ref the front view is drawn beside the photo at the same scale.
"""
import math
import sys

import numpy as np
from PIL import Image, ImageDraw

COL = {0: (230, 60, 60), 1: (240, 170, 30), 2: (40, 150, 230), 3: (90, 180, 90)}
NAMES = ['bangs', 'face frame', 'front long', 'back long']
YAW = {'front': 0, 'front34': 35, 'side': 90, 'back34': 145, 'back': 180}


def proj(P, yaw):
    a = math.radians(yaw)
    x = P[..., 0] * math.cos(a) + P[..., 1] * math.sin(a)
    y = -P[..., 0] * math.sin(a) + P[..., 1] * math.cos(a)
    return x, P[..., 2], y            # screen x, screen up, depth (+ away from camera)


def view(d, yaw, W=520, Hh=900, top=0.27, bottom=-0.33, sel=None):
    s = Hh / (top - bottom)
    img = Image.new('RGB', (W, Hh), (236, 236, 232)); dr = ImageDraw.Draw(img)
    def px(x, z):
        return W / 2 + x * s, (top - z) * s
    for key, c in (('body_v', (200, 192, 180)), ('head_v', (214, 200, 186)), ('ear_v', (205, 190, 176))):
        V = d[key]; x, z, dep = proj(V, yaw)
        X, Y = px(x, z)
        for xx, yy in zip(X[::2], Y[::2]):
            dr.point((xx, yy), fill=c)
    G = d['guides']; part = d['part']
    x, z, dep = proj(G, yaw)
    order = np.argsort(-np.nanmean(dep, axis=1))     # far guides first
    for i in order:
        if sel is not None and part[i] not in sel:
            continue
        m = ~np.isnan(x[i])
        X, Y = px(x[i][m], z[i][m])
        col = COL[int(part[i])]
        if np.nanmean(dep[i]) > 0.02 and yaw in (0,):
            col = tuple(int(0.55 * v + 0.45 * 236) for v in col)
        dr.line(list(zip(X, Y)), fill=col, width=2)
        dr.ellipse((X[0] - 2.5, Y[0] - 2.5, X[0] + 2.5, Y[0] + 2.5), fill=(20, 20, 20))
    return img


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('guides'); ap.add_argument('out'); ap.add_argument('--views', default='front,front34,side,back')
    ap.add_argument('--parts', default=None); ap.add_argument('--top', type=float, default=0.27); ap.add_argument('--bottom', type=float, default=-0.33)
    ap.add_argument('--width', type=int, default=520)
    a = ap.parse_args()
    d = dict(np.load(a.guides))
    sel = None if a.parts is None else [int(p) for p in a.parts.split(',')]
    ims = [view(d, YAW[v], W=a.width, top=a.top, bottom=a.bottom, sel=sel) for v in a.views.split(',')]
    W = sum(i.width for i in ims); out = Image.new('RGB', (W, ims[0].height + 40), (236, 236, 232))
    x = 0
    for v, im in zip(a.views.split(','), ims):
        out.paste(im, (x, 40)); ImageDraw.Draw(out).text((x + 10, 10), v, fill=(0, 0, 0)); x += im.width
    dr = ImageDraw.Draw(out); lx = W - 360
    for k, nm in enumerate(NAMES):
        dr.rectangle((lx + k * 90, 12, lx + k * 90 + 12, 24), fill=COL[k]); dr.text((lx + k * 90 + 16, 12), nm, fill=(0, 0, 0))
    out.save(a.out)


if __name__ == '__main__':
    main()
