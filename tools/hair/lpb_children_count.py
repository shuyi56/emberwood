"""Children per guide, read off a low ponytail bangs render's interpolation (lpb_blender_render.py's interp folder):
each child is counted to the nearest guide root in its own interpolation group. The guide's share of the hair, for
low_pony_bangs.py --stage spread --mass (round 35). Roots do not move in the stages after the interpolation's inputs,
so the count holds until the roots or the groups change.

    python3 tools/hair/lpb_children_count.py RENDER_DIR OUT.npy
"""
import glob, os, sys
import numpy as np
from scipy.spatial import cKDTree

D, out = sys.argv[1], sys.argv[2]
A = np.load(glob.glob(os.path.join(D, 'interp-*', 'lpb.npz'))[0])
G = np.load(os.path.join(D, 'guides.npz')); g = np.load(os.path.join(D, 'groups.npy'))
R = G['X'][np.r_[0, np.cumsum(G['n'])[:-1]]]; Rc = A['P'][np.r_[0, np.cumsum(A['n'])[:-1]]]
cnt = np.zeros(len(g))
for k in np.unique(g):
    gi = np.where(g == k)[0]; ci = np.where(A['lab'] == k)[0]
    if len(gi) and len(ci):
        np.add.at(cnt, gi[cKDTree(R[gi]).query(Rc[ci])[1]], 1)
np.save(out, cnt)
print('guides %d, children %d, per fringe guide p10/p50/p90/max %s' % (len(g), int(cnt.sum()),
      np.percentile(cnt[np.isin(g, [1, 2])], [10, 50, 90, 100]).round(1).tolist()))
