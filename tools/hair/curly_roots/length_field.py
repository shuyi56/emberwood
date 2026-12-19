"""A bevel grown from the roots: each lock's length set over the scalp, so the hem bevels under at the shoulders
without a cut (John 2026-12-18: "instead of cutting how can you vary root lengths to get the same effect?", "yes").

    python3 tools/hair/curly_roots/length_field.py SETTLE.pkl SDF.pkl OUT.npy [--map OUT.png]

A bevelled or graduated hem is a length map by root position: the under layer (low roots) shorter, the top layer longer,
so the top's ends lie over the under layer's and turn in (Sassoon graduation; Brit + Co, "How to stop your lob from
flipping out": a shoulder-length cut flips because the ends land on the shoulder). Measured on the base solve: 324
locks touch the shoulder top (bevel.contacts: body within 6 mm, normal more than 0.35 up, below z -40 mm, more than
60 mm out), at z -81 mm, 32 mm past the contact (median).

The field: a touching lock's length becomes its contact length minus UNDER_CLEAR_MM at the lowest root, rising with root
height to BEVEL_MM more at the highest (the cut bevel's numbers, bevel.py). The shortening (old length minus that) is
then smoothed over the scalp with a Gaussian of SMOOTH_MM between roots, so neighbouring locks grade into each other and
locks beside the touching ones shorten a little too: no step in the hem. Written as mm to take off each root's length,
in the solve's root order; curly_study --shorten applies it to the lengths it draws (root noise kept on top).
"""
import os, sys, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bevel as BV  # noqa: E402

MM = 1 / 219.0
SMOOTH_MM = 6.0          # EXPERIMENTAL: about half the guide spacing (root triangle edges p50 10 mm), so the shortening
#                          reaches the next ring of roots at a quarter of its weight


def field(settle, sdf):
    X, rep = pickle.load(open(settle, 'rb')); X = X.astype(float)
    n = np.full(len(X), X.shape[1])
    seg = np.linalg.norm(np.diff(X, axis=1), axis=2).mean(1) / MM
    L = seg * (X.shape[1] - 1)
    first = BV.contacts(X, n, sdf); on = first >= 0
    z = X[:, 0, 2]; t = np.zeros(len(X))
    t[on] = np.argsort(np.argsort(z[on])) / max(on.sum() - 1, 1)
    cap = first * seg - BV.UNDER_CLEAR_MM + BV.BEVEL_MM * t
    s = np.where(on, np.maximum(L - cap, 0), 0.0)
    R = X[:, 0] / MM
    from scipy.spatial import cKDTree
    pairs = cKDTree(R).query_ball_point(R, 3 * SMOOTH_MM)
    sm = np.array([(np.exp(-np.sum((R[p] - R[i]) ** 2, 1) / (2 * SMOOTH_MM ** 2)) * s[p]).sum() /
                   np.exp(-np.sum((R[p] - R[i]) ** 2, 1) / (2 * SMOOTH_MM ** 2)).sum() for i, p in enumerate(pairs)])
    rep = dict(touching=int(on.sum()), shortened=int((sm > 1).sum()),
               shorten_mm_p10_50_90=np.percentile(sm[sm > 1], [10, 50, 90]).round(1).tolist(),
               length_mm_before=np.percentile(L, [10, 50, 90]).round(0).tolist(),
               length_mm_after=np.percentile(L - sm, [10, 50, 90]).round(0).tolist())
    return sm, rep, R


if __name__ == '__main__':
    a = sys.argv[1:]
    sm, rep, R = field(a[0], pickle.load(open(a[1], 'rb')))
    np.save(a[2], sm.astype(np.float32)); print(rep)
    if '--map' in a:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        for k, (nm, i, j, sg) in enumerate([('front', 0, 2, 1), ('side', 1, 2, 1), ('back', 0, 2, -1)]):
            sc = ax[k].scatter(sg * R[:, i], R[:, j], c=sm, s=10, cmap='viridis', vmin=0, vmax=max(sm.max(), 1))
            ax[k].set_title('%s: mm taken off each root\'s length' % nm, fontsize=9); ax[k].set_aspect('equal')
        fig.colorbar(sc, ax=ax, shrink=0.7); fig.savefig(a[a.index('--map') + 1], dpi=80)
