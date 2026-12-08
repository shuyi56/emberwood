"""Depth order of neighbouring guides (a twist is a swap of layers): for each pair, at the same height z in the front
view, the outer guide's height off the skin minus the inner's. Negative means they swap.
python3 layer_order.py GUIDES.npz"""
import sys, json, numpy as np
from scipy.spatial import cKDTree
G = np.load(sys.argv[1]); A = G['guides'] / 0.219; sd = G['side']; T = cKDTree(G['head_v'] / 0.219)
out = []
for g in range(len(A) - 1):
    if sd[g] != sd[g + 1]: continue
    P = A[g][~np.isnan(A[g][:, 0])]; Q = A[g + 1][~np.isnan(A[g + 1][:, 0])]
    hP = T.query(P)[0] * 219; hQ = T.query(Q)[0] * 219
    # match points of the inner guide to the outer guide's nearest point in the front view (x, z)
    d, j = cKDTree(P[:, [0, 2]]).query(Q[:, [0, 2]])
    near = (d * 219 < 4.0) & (Q[:, 2] < 0.85)      # below the hairline: on the top of the head the front view overlays the crown on the forehead
    diff = hP[j[near]] - hQ[near]
    out.append(dict(side=int(sd[g]), pair=[g % 7, g % 7 + 1], overlap_pts=int(near.sum()), min_mm=round(float(diff.min()), 1) if near.any() else None,
                    swaps=int((diff < 0).sum())))
print(json.dumps(out))
