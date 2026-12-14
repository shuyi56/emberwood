"""Raise the hair in chosen interpolation groups to a real scalp density, through the local density map that
pony_blender_interp.py reads (PONY_DENSITY). Round 36 (John 2026-12-14: "how thick should framing locks be", then "do
it"): a framing section is taken about 2 inches back from the hairline (Sam Villa; Terrific Tresses; Associated Hair
Professionals), which ours is (51 mm); the front scalp holds 153.9 hairs/cm2 (Leerunyakul 2020, docs/hair/
standard-profile.md), and #525's fringe held 52 to 59 per cm2 (897 and 987 children over about 17 cm2 a side).

The children per group and the group's root area are read off the last render's interpolation (interp-*/lpb.npz:
children roots and labels); each density point whose nearest guide root is in a boosted group has its weight scaled by
target / measured, eased to 1 over EASE_MM beyond the group's edge (distance to the nearest root of another group).

    python3 tools/hair/lpb_density_boost.py RENDER_DIR OUT_DENSITY.npz [--groups 1,2] [--target 153.9]
"""
import glob, os, sys, json
import numpy as np
from scipy.spatial import cKDTree, ConvexHull

MM = 1 / 219.0
EASE_MM = 5.0        # TOOL: about one guide spacing (the fringe's root spacing 4.7 mm)
a = sys.argv[1:]; D, out = a[0], a[1]
groups = [int(v) for v in (a[a.index('--groups') + 1] if '--groups' in a else '1,2').split(',')]
target = float(a[a.index('--target') + 1]) if '--target' in a else 153.9
Dz = dict(np.load(os.path.join(D, 'density.npz')))
A = np.load(glob.glob(os.path.join(D, 'interp-*', 'lpb.npz'))[0]); Rc = A['P'][np.r_[0, np.cumsum(A['n'])[:-1]]]
G = np.load(os.path.join(D, 'guides.npz')); g = np.load(os.path.join(D, 'groups.npy'))
R = G['X'][np.r_[0, np.cumsum(G['n'])[:-1]]]
lab_pt = g[cKDTree(R).query(Dz['P'])[1]]
rep = {}
w = Dz['w'].astype(float).copy()
for k in groups:
    Q = Rc[A['lab'] == k] / MM; c = Q.mean(0); vt = np.linalg.svd(Q - c)[2]
    area = ConvexHull((Q - c) @ vt[:2].T).volume / 100.0
    meas = len(Q) / area; f = target / meas
    other = cKDTree(R[g != k]); mine = lab_pt == k
    d_out = other.query(Dz['P'])[0] / MM                      # how far inside the group a density point lies
    t = np.clip(d_out / EASE_MM, 0, 1); e = t * t * (3 - 2 * t)
    w = np.where(mine, w * (1 + (f - 1) * e), w)
    rep[k] = dict(children=int(len(Q)), area_cm2=round(area, 1), per_cm2=round(meas, 1), factor=round(f, 2))
np.savez_compressed(out, P=Dz['P'], w=w.astype(np.float32))
print(json.dumps(dict(target_per_cm2=target, groups=rep), indent=1))
