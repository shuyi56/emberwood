"""Section map for the curtain-bangs groom (v23): every root gets the section it is cut and dried in.

Sections and landmarks (all MEASURED on the creator head, mm, z from the creator's origin, chin at z 8):
  BANG       the curtain-bang triangle (smooth_sketch.tri_w >= 0.5): apex y -40 where the top starts sloping to the
             forehead, base to the outer eye corners |x| 43 (Curl Centric, "How to cut curtain bangs").
  TOP        above the parietal ridge, ahead of the ear-to-ear line: the top section dried roots-first for lift
             (Salon Today, long layered hair: "top section ... roots first").
  CROWN      above the parietal ridge, behind the ear-to-ear line.
  SIDE       ahead of the ear-to-ear line, below the ridge: the face frame, dried "away from the face" (Salon Today).
  BACK       behind the ear-to-ear line, below the ridge, above the occipital bone: dried down, nozzle to the floor.
  NAPE       below the occipital bone.
Ear-to-ear line: "a horizontal line from the high point of the head to the ears" (Sam Villa, long layering), through
the ear meshes' centre, y 12 (EAR_Y_MM). Parietal ridge: the widest part of the head (Pivot Point / Milady); the
creator head's half-width peaks at 78.4 mm at z 150-160, so RIDGE_Z 155. Occipital bone: the midline back is furthest
out at z 135 (y 98.9) and tucks in below; the nape starts under it, OCC_Z 120.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'volume'))
EAR_Y_MM, RIDGE_Z_MM, OCC_Z_MM = 12.0, 155.0, 120.0
NAMES = ['BANG', 'TOP', 'CROWN', 'SIDE', 'BACK', 'NAPE']


def sections(R_mm, tri_w):
    """Section index per root (R in mm). tri_w(root_mm) -> weight in the bang triangle."""
    out = np.zeros(len(R_mm), int)
    for i, (x, y, z) in enumerate(R_mm):
        front = y < EAR_Y_MM
        if front and tri_w(np.array([x, y, z])) >= 0.5:
            out[i] = 0
        elif z > RIDGE_Z_MM:
            out[i] = 1 if front else 2
        elif front:
            out[i] = 3
        else:
            out[i] = 4 if z > OCC_Z_MM else 5
    return out


if __name__ == '__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    import smooth_sketch as SK
    d = np.load(sys.argv[1]); R = d['roots'] * 1000; V = d['head_v'] * 1000
    S = sections(R, lambda r: SK.tri_w(r / 219.0))
    cols = ['#e6194b', '#ffe119', '#4363d8', '#3cb44b', '#911eb4', '#f58231']
    fig, ax = plt.subplots(1, 4, figsize=(22, 6))
    views = [('top (face up)', 0, 1, None), ('front', 0, 2, R[:, 1] < 20), ('side (face left)', 1, 2, R[:, 0] < 5), ('back', 0, 2, R[:, 1] > 0)]
    for a, (t, i, j, m) in zip(ax, views):
        a.scatter(V[::12, i], V[::12, j], s=0.2, c='0.85')
        m = np.ones(len(R), bool) if m is None else m
        for k in range(6):
            q = m & (S == k); a.scatter(R[q, i], R[q, j], s=5, c=cols[k], label=f'{NAMES[k]} ({(S == k).sum()})')
        a.set_aspect('equal'); a.set_title(t)
        if t.startswith('top'):
            a.invert_yaxis()
        if t == 'back':
            a.invert_xaxis()
    ax[0].legend(loc='lower left', fontsize=8)
    plt.tight_layout(); plt.savefig(sys.argv[2], dpi=55)
    print({NAMES[k]: int((S == k).sum()) for k in range(6)})
