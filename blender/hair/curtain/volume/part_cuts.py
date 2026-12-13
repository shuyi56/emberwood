"""Coronal cuts across the part for guide sets, against curtain.jpg's front-outline notch at the part (7-11 mm deep, about 9 mm wide; measured column by column on the photo's head top, 0.575 mm/px), and how fast part-rooted hair rises.

    python3 blender/hair/curtain/volume/part_cuts.py HEADMESH OUT.png NAME=GUIDES.npz [NAME=GUIDES.npz ...]
"""
import sys, json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import lift_field as LF  # noqa: E402
from cutexp_helpers import envelope  # noqa: E402
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
GD = LF.GD
YS = (-45, -15, 15, 45, 75)
COL = ['#999', '#2ca02c', '#1f77b4', '#d62728']


def main():
    head, out, sets = sys.argv[1], sys.argv[2], [a.split('=', 1) for a in sys.argv[3:]]
    V = GD.load_head(head)[0][0] * GD.M_PER_HH * 1000; tree = cKDTree(V)
    xb = np.arange(-40, 41, 1.0); fig, ax = plt.subplots(2, 3, figsize=(18, 9)); ax = ax.ravel(); res = {}
    for j, y in enumerate(YS):
        a = ax[j]; sl = V[np.abs(V[:, 1] - y) < 3]
        sc = np.array([sl[np.abs(sl[:, 0] - x) < 3, 2].max() if (np.abs(sl[:, 0] - x) < 3).any() else np.nan for x in xb])
        tops = []
        for (nm, f), c in zip(sets, COL):
            d = dict(np.load(f)); G = d['guides'] * 1000
            e = envelope(G, d['part'] == 1, y, xb); ok = ~np.isnan(e); e = np.where(ok, e, np.interp(xb, xb[ok], e[ok]))
            top = np.nanmax(e[np.abs(xb) > 8]); dip = top - e[np.argmin(np.abs(xb))]; tops.append(top)
            res.setdefault(nm, {})[y] = round(float(dip), 1)
            a.plot(xb, e, c=c, lw=1.8 if c != '#999' else 1, label=f'{nm}: dip {dip:.1f} mm')
        top = max(tops); sc = np.where(sc > top - 40, sc, np.nan)
        a.plot(xb, sc, 'k:', lw=0.9, label='scalp')
        a.fill_between(xb, np.where(np.abs(xb) < 6, top - 11, np.nan), np.where(np.abs(xb) < 6, top - 7, np.nan), color='#f4a', alpha=0.4, label='photo: notch 7-11 mm')
        a.set_title(f'Coronal cut y={y} mm'); a.set_aspect('equal'); a.set_ylim(top - 28, top + 6); a.legend(fontsize=7, loc='lower center')
    a = ax[5]
    for (nm, f), c in zip(sets, COL):
        d = dict(np.load(f)); G = d['guides'] * 1000; R = d['roots'] * 1000; p = d['part']
        for k, i in enumerate(np.where((p == 1) & (np.abs(R[:, 0]) < 2) & (R[:, 1] < 60))[0][::2]):
            g = G[i][~np.isnan(G[i][:, 0])][:60]
            a.plot(np.abs(g[:, 0] - R[i, 0]), tree.query(g)[0], c=c, lw=0.6, alpha=0.6, label=nm if k == 0 else None)
    xx = np.linspace(0, 25, 50); a.plot(xx, xx, 'r--', lw=0.8, label='45° rise'); a.plot(xx, xx * np.tan(np.radians(72)), 'b--', lw=0.8, label='72° rise')
    a.axhspan(9, 13, color='#f4a', alpha=0.3, label='height the photo needs 3 mm from the part')
    a.set_xlabel('sideways distance from root, mm'); a.set_ylabel('height above scalp, mm'); a.set_xlim(0, 25); a.set_ylim(0, 25); a.legend(fontsize=7)
    a.set_title('Hairs rooted on the part: how fast they rise')
    plt.tight_layout(); plt.savefig(out, dpi=85); print(json.dumps(res))


if __name__ == '__main__':
    main()
