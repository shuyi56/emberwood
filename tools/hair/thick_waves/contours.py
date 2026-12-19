"""Contour sheet for thick-waves settles: section cuts (top view of every lock's crossing) at four heights and the
side profile, per settle.   python3 tools/hair/thick_waves/contours.py OUT.png SETTLE.npz [...]"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HH, SH = 219.0, -0.40
CUTS = (100, 0, -100, -200)          # mm above the shoulder line


def main():
    out, files = sys.argv[1], sys.argv[2:]
    fig, axs = plt.subplots(len(files), len(CUTS) + 1, figsize=(2.6 * (len(CUTS) + 1), 2.8 * len(files)), squeeze=False)
    for r, f in enumerate(files):
        X = np.load(f)['X'] * HH
        z = X[..., 2] - SH * HH
        for c, zc in enumerate(CUTS):
            ax = axs[r, c]
            pts = []
            for i in range(len(X)):
                cr = np.where(np.diff(np.sign(z[i] - zc)) != 0)[0]
                for k in cr:
                    t = (zc - z[i, k]) / (z[i, k + 1] - z[i, k])
                    pts.append(X[i, k] + t * (X[i, k + 1] - X[i, k]))
            pts = np.array(pts) if pts else np.zeros((0, 3))
            ax.scatter(pts[:, 0], pts[:, 1], s=3)
            ax.set_aspect('equal'); ax.set_xlim(-180, 180); ax.set_ylim(-150, 200)
            ax.set_title('%s  z %+d mm: %d crossings' % (os.path.basename(f)[7:-4], zc, len(pts)), fontsize=7)
            ax.tick_params(labelsize=6)
        ax = axs[r, -1]
        for i in range(len(X)):
            ax.plot(X[i, :, 1], z[i], lw=0.5, color='C0')
        ax.set_aspect('equal'); ax.set_xlim(-150, 250); ax.set_ylim(-350, 350); ax.set_title('side profile (back right)', fontsize=7)
        ax.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(out, dpi=100)


if __name__ == '__main__':
    main()
