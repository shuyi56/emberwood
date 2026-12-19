"""Field view of a sectioned thick-waves groom: the roots by section with their comb (top view, front up), and the hair
from front, side and back coloured by section, with the count of locks that hang in the shoulder gap (between the
front and back falls, outside the arm line: the fault John pointed at, round 4).

    python3 tools/hair/thick_waves/field_view.py HEAD.json.gz OUT.png SECTIONS.npy SETTLE.npz [BEFORE.npz]
SETTLE.npz holds every root (a fill or a full solve)."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import barrel_set as BS  # noqa: E402

HH = 219.0
COL = {0: '#3b6fb6', 1: '#e07b39', 2: '#4aa36c'}
NAME = {0: 'back (combed back, split behind the ear)', 1: 'framing (part to temple, 26 mm deep)',
        2: 'top band (to the ear-to-ear line, combed flat back)'}


def gap_locks(X):
    """Locks crossing 30 mm above or 60 mm below the shoulder line within 40 mm of the body's mid-plane, past 90 mm
    out to the side."""
    z_sh = BS.SHOULDER_Z * HH
    out = {}
    for dz in (30, -60):
        zc = z_sh + dz
        n = 0
        for i in range(len(X)):
            k = np.argmin(np.abs(X[i, :, 2] - zc)); p = X[i, k]
            n += abs(p[2] - zc) < 5 and -40 < p[1] < 40 and abs(p[0]) > 90
        out[dz] = int(n)
    return out


def main():
    head, out, secf, settle = sys.argv[1:5]
    before = sys.argv[5] if len(sys.argv) > 5 else None
    g = np.load(secf)
    d = np.load(settle)
    X, P = d['X'] * HH, d['P'] * HH
    fig = plt.figure(figsize=(17, 6.4))
    # top view of the roots by section, with each root's routed comb direction (from its first 12 mm of hair)
    ax = fig.add_subplot(1, 4, 1)
    dirn = X[:, 3] - X[:, 0]
    for k in (0, 1, 2):
        m = g == k
        ax.quiver(P[m, 0], -P[m, 1], dirn[m, 0], -dirn[m, 1], color=COL[k], scale=260, width=0.004, label=NAME[k])
    ax.set_aspect('equal'); ax.set_title('roots and comb, top view (face at the top)', fontsize=9)
    ax.legend(fontsize=7, loc='lower center'); ax.set_xticks([]); ax.set_yticks([])
    for j, (title, a, b) in enumerate((('front', 0, 2), ('side (face to the left)', 1, 2), ('back', 0, 2))):
        ax = fig.add_subplot(1, 4, j + 2)
        order = np.argsort(g) if j != 2 else np.argsort(-g)
        for i in order[::2]:
            xx = X[i, :, a] if j != 2 else -X[i, :, a]
            ax.plot(xx, X[i, :, b], color=COL[g[i]], lw=0.35, alpha=0.8)
        ax.axhline(BS.SHOULDER_Z * HH, color='0.5', lw=0.6, ls=':')
        ax.set_aspect('equal'); ax.set_ylim(-420, 260); ax.set_xlim(-230, 230)
        ax.set_title(title, fontsize=9); ax.tick_params(labelsize=6)
    gl = gap_locks(X)
    txt = 'locks in the shoulder gap (30 mm above / 60 mm below the shoulder): %d / %d' % (gl[30], gl[-60])
    if before:
        gb = gap_locks(np.load(before)['X'] * HH)
        txt += '   (before: %d / %d)' % (gb[30], gb[-60])
    fig.suptitle(txt, fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=100)
    print(txt)


if __name__ == '__main__':
    main()
