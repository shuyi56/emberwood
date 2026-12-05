#!/usr/bin/env python3
"""Flow lines sheet for a chignon grown from the head hair (no hair is built here): John sees this before any groom.

    python3 tools/hair/bun_flow_sheet.py GATHER.npz OUT.png [--bun-w-mm 101 --bun-h-mm 103]

Draws, on the gathered head hair (bun_pony.py --save-gather), from the photo's side, the back and her other side:
the three sections (ghd "twisted low knot": the head in three, only the middle tied; Cut Out + Keep "twist wrap chignon":
the sides parted off down to the ear), each side section's twist path back to the bun's top, the tie, and the bun's
outline at the photo's size with the tie under its upper third (the head hair rolls in over the tie, the twists lie
across the top: no join shows). One stage, a few seconds, nothing to cache: it only reads the gather.
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

MM = 1.0 / 235.0
EAR_Y = 0.02                    # DRAFT: the ear-to-ear parting's place, head units behind the head's centre line
COL = dict(back=(120, 130, 150), side_l=(214, 120, 40), side_r=(40, 150, 110), kept=(200, 200, 205))


def main():
    a = sys.argv[1:]
    G = np.load(a[0], allow_pickle=True); out = a[1]
    bw = float(a[a.index('--bun-w-mm') + 1]) if '--bun-w-mm' in a else 101.0
    bh = float(a[a.index('--bun-h-mm') + 1]) if '--bun-h-mm' in a else 103.0
    P = G['paths'].astype(float); grp = G['groups']; w = G['hairs'].astype(float)
    tie = G['tie_c'][0].astype(float); nrm = G['normal'].astype(float); nrm /= np.linalg.norm(nrm)
    # the sides: roots forward of the ear-to-ear parting, split at the centre part (Cut Out + Keep: "section hair from the
    # part down to the ear"). Frame: z up, +y the back of the head, +x her left. EAR_Y is where that parting crosses.
    root = P[:, 0]
    side = (root[:, 1] < EAR_Y) & (grp != 'kept')
    sec = np.where(grp == 'kept', 'kept', np.where(side & (root[:, 0] > 0), 'side_l', np.where(side, 'side_r', 'back')))
    share = {k: float(w[sec == k].sum() / w[sec != 'kept'].sum()) for k in ('back', 'side_l', 'side_r')}
    # the bun: on the skin below the tie, the tie under its upper third
    up = np.array([0, 0, 1.0]); up_s = up - nrm * (up @ nrm); up_s /= np.linalg.norm(up_s); across = np.cross(up_s, nrm)
    cen = tie - up_s * (bh * MM / 6.0) + nrm * 0.02
    th = np.linspace(0, 2 * np.pi, 80)
    bun = cen[None] + np.cos(th)[:, None] * across[None] * bw * MM / 2 + np.sin(th)[:, None] * up_s[None] * bh * MM / 2
    top = cen + up_s * bh * MM / 2 * 0.8
    # each side's twist: the section's own mean line over the head, ended on the bun's top at its own side
    tw = {}
    for k, sgn in (('side_l', 1), ('side_r', -1)):
        # the twist rolls up along the section's lower edge, just above the ear: the photo's twist starts 0.451 units (70 mm)
        # above the lobe, and the bun's centre is level with the lobe, so the line is taken from the hairs rooted below that
        z_top = cen[2] + (0.451 + 0.12) * 156.0 * MM
        m = (sec == k) & (root[:, 2] < z_top)
        line = np.average(P[m], axis=0, weights=w[m])
        r0 = np.linalg.norm(line - np.array([0, 0, 0.5]), axis=1)
        j = int(np.argmax(np.linalg.norm(line - tie, axis=1) < 0.30)) or len(line) - 1
        end = top + across * np.sign((line[0] - cen) @ across) * bw * MM * 0.2
        t = np.linspace(0, 1, 12)[1:, None]
        tw[k] = np.vstack([line[:j], line[j - 1] * (1 - t) + end * t])
    size = 620; views = (('her left side, from behind (the photo)', 235.0), ('back', 180.0), ('her right side, from behind', 125.0))
    sheet = Image.new('RGB', (size * 3, size + 70), 'white'); d0 = ImageDraw.Draw(sheet)
    for vi, (name, az) in enumerate(views):
        azr = np.radians(az)
        fwd = np.array([np.sin(azr), np.cos(azr), 0.0])                           # az 180: the camera behind her, looking forward (-y)
        right = np.cross(fwd, up); right /= np.linalg.norm(right)
        im = Image.new('RGB', (size, size), (245, 245, 247)); d = ImageDraw.Draw(im)
        def px(X):
            X = np.atleast_2d(X); return np.c_[size / 2 + (X @ right) * size * 0.8, size * 0.92 - X[:, 2] * size * 0.8]
        dep = (P[:, ::6] - np.array([0, 0, 0.5])) @ (-fwd)
        order = np.argsort(dep.mean(1))
        for i in order[::2]:
            vis = dep[i] > 0.0
            if vis.sum() < 2:
                continue
            q = px(P[i, ::6][vis]); c = COL[sec[i]]
            d.line([tuple(v) for v in q], fill=c, width=1)
        for k in ('side_l', 'side_r'):
            vis = ((tw[k] - np.array([0, 0, 0.5])) @ (-fwd)) > -0.02
            if vis.sum() > 2:
                q = px(tw[k][vis]); d.line([tuple(v) for v in q], fill=(0, 0, 0), width=7); d.line([tuple(v) for v in q], fill=tuple(min(255, v + 40) for v in COL[k]), width=4)
        if True:
            q = px(bun); d.line([tuple(v) for v in q] + [tuple(q[0])], fill=(200, 30, 60), width=3)
            t_ = px(tie)[0]; d.ellipse([t_[0] - 6, t_[1] - 6, t_[0] + 6, t_[1] + 6], outline=(0, 0, 0), width=2); d.line([t_[0] - 9, t_[1], t_[0] + 9, t_[1]], fill=(0, 0, 0)); d.line([t_[0], t_[1] - 9, t_[0], t_[1] + 9], fill=(0, 0, 0))
        d.text((8, 6), name, fill=(0, 0, 0))
        sheet.paste(im, (vi * size, 0))
    d0.text((10, size + 6), 'grey-blue: back section, tied and wound into the bun (%.0f%% of the hair)   orange / green: left / right side sections, twisted back and laid over the bun (%.0f%% / %.0f%%)' % (share['back'] * 100, share['side_l'] * 100, share['side_r'] * 100), fill=(0, 0, 0))
    d0.text((10, size + 24), 'thick lines: the twists\' paths   red: the bun\'s outline at the photo\'s size (%.0f x %.0f mm)   cross: the tie, under the bun\'s upper third' % (bw, bh), fill=(0, 0, 0))
    d0.text((10, size + 42), 'No hair is built from this yet. Lines are the gathered head hair as it lies now; the side sections still run to the tie here and will leave it for the twists.', fill=(90, 90, 90))
    sheet.save(out)
    print(json.dumps(dict(share=share, tie=tie.tolist(), bun_centre=cen.tolist())))


if __name__ == '__main__':
    main()
