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
COL = dict(back=(120, 130, 150), near_l=(214, 120, 40), front_l=(150, 60, 170), near_r=(40, 150, 110), front_r=(40, 110, 210),
           kept=(200, 200, 205))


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
    # ghd "twisted low knot" step 6: "Split the whole head into three sections, and tie the middle section into a pony";
    # step 8: "Split one of the side sections into two." Partings run from the crown (stylists part radially), so a section
    # is a sector of root azimuth about the crown; the sectors are sized by hair count: a third of the hair each
    # (the source says three sections, equal thirds is the reading), each side halved again.
    live = grp != 'kept'
    yc = float(np.average(root[live, 1], weights=w[live]))
    ang = np.degrees(np.arctan2(np.abs(root[:, 0]), -(root[:, 1] - yc)))          # 0 at the front centre, 180 at the nape
    o = np.argsort(ang[live]); cw = np.cumsum(w[live][o]) / w[live].sum()
    A_SIDE = float(ang[live][o][np.searchsorted(cw, 2 / 3)]); A_HALF = float(ang[live][o][np.searchsorted(cw, 1 / 3)])
    lr = np.where(root[:, 0] > 0, 'l', 'r')
    sec = np.where(~live, 'kept', np.where(ang >= A_SIDE, 'back', np.where(ang >= A_HALF, np.char.add('near_', lr), np.char.add('front_', lr))))
    KEYS = ('back', 'near_l', 'front_l', 'near_r', 'front_r')
    share = {k: float(w[sec == k].sum() / w[live].sum()) for k in KEYS}
    # the bun: on the skin below the tie, the tie under its upper third
    up = np.array([0, 0, 1.0]); up_s = up - nrm * (up @ nrm); up_s /= np.linalg.norm(up_s); across = np.cross(up_s, nrm)
    cen = tie - up_s * (bh * MM / 6.0) + nrm * 0.02
    th = np.linspace(0, 2 * np.pi, 80)
    bun = cen[None] + np.cos(th)[:, None] * across[None] * bw * MM / 2 + np.sin(th)[:, None] * up_s[None] * bh * MM / 2
    # each piece's twist (ghd steps 9 to 11): twisted backwards along its own mean line to the bun's near rim, then looped
    # over or under the bun and gripped at the other side. Left: nearest piece over, remaining piece under. Right: first
    # piece under, final piece over.
    ROUTE = dict(near_l='over', front_l='under', near_r='under', front_r='over')
    tw = {}
    for k in KEYS[1:]:
        m = sec == k
        line = np.average(P[m], axis=0, weights=w[m])
        s_ = np.sign((line[0] - cen) @ across); v = 1.0 if ROUTE[k] == 'over' else -1.0
        j = int(np.argmax(np.linalg.norm(line - cen, axis=1) < 0.36)) or len(line) - 1
        ph = np.radians(np.linspace(35.0, 150.0, 30))                             # from the near rim round to the far side
        rr = 0.92 if ROUTE[k] == 'over' else 1.04                                 # over: on the bun's top; under: round its rim
        arc = cen[None] + s_ * np.cos(ph)[:, None] * across[None] * bw * MM / 2 * rr + v * np.sin(ph)[:, None] * up_s[None] * bh * MM / 2 * rr + nrm * (0.04 if v > 0 else 0.0)
        t = np.linspace(0, 1, 12)[1:, None]
        tw[k] = np.vstack([line[:j], line[j - 1] * (1 - t) + arc[0] * t, arc])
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
        for k in KEYS[1:]:
            vis = ((tw[k] - np.array([0, 0, 0.5])) @ (-fwd)) > -0.02
            if vis.sum() > 2:
                q = px(tw[k][vis]); d.line([tuple(v) for v in q], fill=(0, 0, 0), width=7); d.line([tuple(v) for v in q], fill=tuple(min(255, v + 40) for v in COL[k]), width=4)
        if True:
            q = px(bun); d.line([tuple(v) for v in q] + [tuple(q[0])], fill=(200, 30, 60), width=3)
            t_ = px(tie)[0]; d.ellipse([t_[0] - 6, t_[1] - 6, t_[0] + 6, t_[1] + 6], outline=(0, 0, 0), width=2); d.line([t_[0] - 9, t_[1], t_[0] + 9, t_[1]], fill=(0, 0, 0)); d.line([t_[0], t_[1] - 9, t_[0], t_[1] + 9], fill=(0, 0, 0))
        d.text((8, 6), name, fill=(0, 0, 0))
        sheet.paste(im, (vi * size, 0))
    pc = lambda k: share[k] * 100
    d0.text((10, size + 6), 'grey-blue: middle third, tied and wound into the bun (%.0f%%)   orange: left piece nearest the bun, over (%.0f%%)   purple: left front piece, under (%.0f%%)   green: right near piece, under (%.0f%%)   blue: right front piece, over (%.0f%%)' % (pc('back'), pc('near_l'), pc('front_l'), pc('near_r'), pc('front_r')), fill=(0, 0, 0))
    d0.text((10, size + 24), 'thick lines: each twist\'s path, looped over or under the bun to a grip at the other side   red: the bun\'s outline at the photo\'s size (%.0f x %.0f mm)   cross: the tie   partings at %.0f and %.0f degrees round from the front centre' % (bw, bh, A_HALF, A_SIDE), fill=(0, 0, 0))
    d0.text((10, size + 42), 'Nothing is twisted or tied here. Lines are the gathered head hair as it lies now, coloured by the section each hair is gathered into.', fill=(90, 90, 90))
    sheet.save(out)
    print(json.dumps(dict(share=share, partings_deg=[A_HALF, A_SIDE], tie=tie.tolist(), bun_centre=cen.tolist())))


if __name__ == '__main__':
    main()
