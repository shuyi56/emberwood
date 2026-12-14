#!/usr/bin/env python3
"""How far the lid edge stands off the eyeball, round the whole ring, and section cuts through the lids.

    python3 tools/gauges/face/lid_standoff.py OUT_DIR LABEL=GEO.json [LABEL=GEO.json ...] [--mesh nt|head]

GEO.json comes from `node tools/face-creator/dump-geo.cjs`. With two files (for example before=... after=...)
the sheet overlays their section cuts and the table lists both.

What it measures: from the eyeball's centre, 36 meridians 10 degrees apart are walked outward from the pupil.
The first place the skin stands more than 0.3 mm over the ball is the lid edge; the reading is the skin's height
over the ball 0.5 mm of arc further out, which is the lid margin's thickness as the eye sees it. A real margin is
about 2 mm thick and lies on the globe (Entokey, eyelid anatomy; Knop 2011, PMC3077527), so the pass line is
2.5 mm. Stations 160 to 210 degrees are the inner corner (caruncle), where there is no margin, and are left out.

Writes OUT_DIR/lid_standoff.json and OUT_DIR/lid_sections.png (three vertical and three horizontal cuts).
"""
import json
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'solvers', 'face'))
import lid_seat as LS  # noqa: E402

PASS_MM = 2.5
INNER = (160, 210)
CUTS = [('Vertical cut through the pupil (face to the right)', 0, 0.0),
        ('Vertical cut 8 mm toward the nose', 0, -8.0),
        ('Vertical cut 8 mm toward the ear', 0, 8.0),
        ('Horizontal cut through the pupil (from above)', 1, 0.0),
        ('Horizontal cut 4 mm above the pupil', 1, 4.0),
        ('Horizontal cut 4 mm below the pupil', 1, -4.0)]


def load(geo, mesh):
    d = json.load(open(geo))
    V = np.array(d[mesh]['v'], float).reshape(-1, 3) * LS.K
    F = np.array(d[mesh]['f']).reshape(-1, 3)
    eyes = [(np.array(e['v'], float).reshape(-1, 3) * LS.K, np.array(e['f']).reshape(-1, 3)) for e in d['eyes']]
    E, EF = [e for e in eyes if e[0][:, 0].mean() > 0][0]
    c, r = LS.fit_ball(E)
    near = np.isin(F, np.nonzero(np.linalg.norm(V - c, axis=1) < 45)[0]).all(1)
    return trimesh.Trimesh(V, F[near], process=False), trimesh.Trimesh(E, EF, process=False), c, r


def standoff(skin, c, r):
    out = []
    for th in range(0, 360, 10):
        a = np.radians(th)
        s = np.arange(15, 75, 0.15)
        az, el = np.radians(3 + s * np.cos(a)), np.radians(s * np.sin(a))
        D = np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], -1)
        h = LS.cast(skin, c, D) - r
        k = np.nonzero(h > 0.3)[0]
        if not len(k):
            continue
        i = min(len(h) - 1, k[0] + int(round(np.degrees(0.5 / r) / 0.15)))
        out.append((th, float(h[i])))
    return out


def sheet(sets, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols = ['#9a9a9a', '#b5533c', '#2f7d4f']
    fig, ax = plt.subplots(2, 3, figsize=(21, 13))
    for a, (title, axis, off) in zip(ax.ravel(), CUTS):
        n = np.eye(3)[axis]
        i, j = ((2, 1) if axis == 0 else (0, 2))
        for k, (lab, skin, eye, c, r) in enumerate(sets):
            o = c + n * off
            for s in trimesh.intersections.mesh_plane(skin, n, o) - c:
                a.plot(s[:, i], s[:, j], color=cols[k % 3], lw=1.6, label=lab)
            if k == len(sets) - 1:
                for s in trimesh.intersections.mesh_plane(eye, n, o) - c:
                    a.plot(s[:, i], s[:, j], color='#2a5db0', lw=1.4, label='eyeball')
        a.set_aspect('equal')
        a.set_title(title, fontsize=12)
        a.grid(alpha=.3)
        if axis == 0:
            a.set_xlim(-4, 20); a.set_ylim(-18, 22)
            a.set_xlabel('mm forward of the eyeball centre'); a.set_ylabel('mm up')
        else:
            a.set_xlim(-24, 24); a.set_ylim(-4, 20)
            a.set_xlabel('mm from the pupil (nose negative)'); a.set_ylabel('mm forward')
        h, l = a.get_legend_handles_labels()
        u = dict(zip(l, h))
        a.legend(u.values(), u.keys(), fontsize=9, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=70)


def main(argv):
    mesh = 'nt'
    if '--mesh' in argv:
        k = argv.index('--mesh'); mesh = argv[k + 1]; del argv[k:k + 2]
    out = argv[0]
    os.makedirs(out, exist_ok=True)
    res, sets = {}, []
    for item in argv[1:]:
        lab, geo = item.split('=', 1)
        skin, eye, c, r = load(geo, mesh)
        st = standoff(skin, c, r)
        a = np.array(st)
        lid = a[(a[:, 0] < INNER[0]) | (a[:, 0] > INNER[1])]
        res[lab] = {'stations': st, 'min': float(lid[:, 1].min()), 'p50': float(np.median(lid[:, 1])),
                    'max': float(lid[:, 1].max()), 'within': int((lid[:, 1] <= PASS_MM).sum()), 'of': len(lid)}
        print('%s: lid edge off the ball min %.1f p50 %.1f max %.1f mm; within %.1f mm on %d of %d stations' % (
            lab, res[lab]['min'], res[lab]['p50'], res[lab]['max'], PASS_MM, res[lab]['within'], len(lid)))
        print('   ' + ' '.join('%d:%.1f' % (t, h) for t, h in st))
        sets.append((lab, skin, eye, c, r))
    json.dump({'mesh': mesh, 'pass_mm': PASS_MM, 'inner_corner_deg': INNER, 'runs': res},
              open(os.path.join(out, 'lid_standoff.json'), 'w'), indent=1)
    sheet(sets, os.path.join(out, 'lid_sections.png'))


if __name__ == '__main__':
    main(sys.argv[1:])
