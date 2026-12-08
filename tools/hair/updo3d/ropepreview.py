"""The bun's rope alone, as a shaded surface, in seconds: the check on bun_form's path before any strands are grown.

    python3 tools/hair/updo3d/ropepreview.py BUILD.json RATIOS.json OUT.png [views]

Draws the rope's surface (its elliptical sections swept along the middle line) from sideL, back34L and back, shaded
by a fixed light and tinted along its length (blue at the tie's end, red at the free end), with the middle line on
top. No head, no hairs: it answers only "where does the rope go and which turn lies over which".
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import updo3d as U
import render as RD

PX_MM = 0.4
HALF_MM = 62.0


def surface(bun, nps=260):
    X = bun['X']; T = U.unit(np.gradient(X, axis=0))
    n = U.unit(X - bun['Cb']); n = U.unit(n - T * (n * T).sum(1, keepdims=True)); m = np.cross(T, n)
    # resample the middle line every 0.4 mm
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))] * U.HH_MM
    q = np.arange(0, s[-1], 0.3)
    def at(A):
        return np.stack([np.interp(q, s, A[:, k]) for k in range(A.shape[1])], 1)
    Xq, nq, mq = at(X), U.unit(at(n)), U.unit(at(m))
    a = np.interp(q, s, bun['a']); b = np.interp(q, s, bun['b'])
    ps = np.linspace(0, 2 * math.pi, nps, endpoint=False)
    c, sn = np.cos(ps)[None, :, None], np.sin(ps)[None, :, None]
    Rmm = (np.linalg.norm(Xq - bun['Cb'], axis=1) * U.HH_MM)[:, None]
    u, v = np.cos(ps)[None, :], np.sin(ps)[None, :]
    P = U.wrap_section(Xq[:, None], nq[:, None], mq[:, None], Rmm, a[:, None], b[:, None], u, v)
    al = np.clip(v * b[:, None] / Rmm, -1.4, 1.4)[..., None]
    nw = nq[:, None] * np.cos(al) + mq[:, None] * np.sin(al); mw = -nq[:, None] * np.sin(al) + mq[:, None] * np.cos(al)
    N = U.unit(nw * c / np.maximum(a, 1e-3)[:, None, None] + mw * sn / np.maximum(b, 1e-3)[:, None, None])
    f = np.broadcast_to((q / q[-1])[:, None], P.shape[:2])
    return P.reshape(-1, 3), N.reshape(-1, 3), f.reshape(-1), Xq


def draw(bun, az, label):
    right, up, fwd = RD.view_basis(az)
    P, N, f, Xq = surface(bun)
    Cb = bun['Cb']
    S = int(2 * HALF_MM / PX_MM)
    def proj(Q):
        d = (Q - Cb) * U.HH_MM
        return ((d @ right + HALF_MM) / PX_MM).astype(int), ((HALF_MM - d @ up) / PX_MM).astype(int), d @ fwd
    i, j, z = proj(P)
    ok = (i >= 1) & (i < S - 1) & (j >= 1) & (j < S - 1) & (N @ fwd < 0.05)
    i, j, z, Nn, ff = i[ok], j[ok], z[ok], N[ok], f[ok]
    L = U.unit(-fwd * 0.75 + up * 0.55 - right * 0.35)
    sh = 0.25 + 0.75 * np.clip(Nn @ L, 0, 1)
    col = np.stack([0.35 + 0.6 * ff, 0.62 - 0.25 * np.abs(ff - 0.5), 0.95 - 0.6 * ff], 1) * sh[:, None]
    zb = np.full((S, S), 1e9); img = np.full((S, S, 3), 0.96)
    i = np.concatenate([i, i + 1, i, i + 1]); j = np.concatenate([j, j, j + 1, j + 1])
    z = np.tile(z, 4); col = np.tile(col, (4, 1))
    order = np.argsort(-z)
    img[j[order], i[order]] = col[order]
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
    # the middle line, where it is the nearest thing (solid) and where it runs under another turn (dotted)
    ci, cj, cz = proj(Xq)
    for k in range(0, len(Xq) - 1, 6):
        if 0 <= ci[k] < S and 0 <= cj[k] < S:
            dr.point((ci[k], cj[k]), fill=(20, 20, 20))
    dr.text((6, 4), label, fill=(120, 20, 20))
    return im


def main():
    build, ratios, out = sys.argv[1:4]
    views = sys.argv[4].split(',') if len(sys.argv) > 4 else ['sideL', 'back34L', 'back']
    B = json.load(open(build)); R = json.load(open(ratios))
    pl = {k: (np.array(v) if isinstance(v, list) else v) for k, v in B['places'].items()}
    bun = U.bun_form(pl, R)
    ims = [draw(bun, U.VIEWS[v], v) for v in views]
    W = sum(m.size[0] + 6 for m in ims) + 6
    sheet = Image.new('RGB', (W, ims[0].size[1] + 12), 'white'); x = 6
    for m in ims:
        sheet.paste(m, (x, 6)); x += m.size[0] + 6
    sheet.save(out)
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in bun['info'].items()}))


if __name__ == '__main__':
    main()
