"""Strand charts for the gradient-domain hair denoiser: the groom's own root field split by Hodge, cut where it is singular.

    python3 tools/hair/hair_rt_charts.py SCENE_DIR      # writes SCENE_DIR/crv_nbr.u32 and charts.json, adds crv_nbr to scene.json

Each strand's root and exit direction (its first segment, projected into the scalp's tangent plane) sample the root
field of this groom. The Hodge split of root_patterns/hodge_fit.py (moving least squares gradient, v = grad phi +
N x grad psi) gives the sources rho = div v and vortices omega = curl v: a part is a line of sources, a whorl a point
source with a vortex (docs/hair/root-patterns-and-guide-compression.md, section 4). Those are where the hair sheet is
singular, so the sheet is cut there:
- an edge between neighbouring roots is cut where the exit directions jump by more than CUT_DEG (the part: the field
  is discontinuous across it, and that is where rho concentrates);
- no edge enters the whorl core, WHORL_CORE_MM round the root with the largest |rho| + |omega| (hodge_fit's fitted
  vortex core, 8 mm).
Each strand's across-lock neighbour is the uncut kNN neighbour whose offset is most nearly across the flow, the
direction of grad psi (the stream function labels the flow lines; neighbours across the lock differ in psi, not phi).
"""
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'root_patterns'))
import hodge_fit as HF  # noqa: E402

CUT_DEG = 60.0          # DRAFT: a jump in exit direction this large between neighbours is a part, not a curve
WHORL_CORE_MM = 8.0     # hodge_fit's fitted vortex core
K = 12


def main():
    sdir = sys.argv[1]
    js = json.load(open(os.path.join(sdir, 'scene.json')))
    P = np.fromfile(os.path.join(sdir, js['files']['crv_p']), np.float32).reshape(-1, 3).astype(float)
    st = np.fromfile(os.path.join(sdir, js['files']['crv_start']), np.uint32).astype(np.int64)
    R = P[st[:-1]]; V = P[st[:-1] + 1] - R
    n = len(R)
    d, j = cKDTree(R).query(R, K + 1); j = j[:, 1:]; d = d[:, 1:]
    # normals: plane fit to each root's neighbours, oriented away from the roots' centroid
    N = np.zeros((n, 3))
    for i in range(n):
        A = R[j[i]] - R[j[i]].mean(0)
        N[i] = np.linalg.svd(A, full_matrices=False)[2][-1]
    N *= np.sign(((R - R.mean(0)) * N).sum(1))[:, None]
    V = V - (V * N).sum(1, keepdims=True) * N
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    # the Hodge split on these roots (hodge_fit's operators, in HH units as it expects)
    Ph = R / 219.0
    O = HF.operators(Ph, N)
    G, JG = O['G'], O['JG']
    GtG = (G.T @ G).tocsc() + 1e-8 * sp.identity(n, format='csc')
    phi = sla.spsolve(GtG, G.T @ V.ravel())
    r1 = V.ravel() - G @ phi
    CtC = (JG.T @ JG).tocsc() + 1e-6 * sp.identity(n, format='csc')
    psi = sla.spsolve(CtC, JG.T @ r1)
    rho, omg = GtG @ phi, CtC @ psi
    gpsi = (G @ psi).reshape(n, 3)
    gpsi /= np.maximum(np.linalg.norm(gpsi, axis=1, keepdims=True), 1e-12)
    # cuts
    cosang = (V[:, None, :] * V[j]).sum(2)
    cut = cosang < np.cos(np.radians(CUT_DEG))
    core_c = R[np.argmax(np.abs(rho) + np.abs(omg))]
    core = np.linalg.norm(R - core_c, axis=1) < WHORL_CORE_MM
    cut |= core[:, None] | core[j]
    # across neighbour: uncut, offset most nearly along grad psi (across the flow lines)
    off = R[j] - R[:, None, :]
    offn = off / np.maximum(np.linalg.norm(off, axis=2, keepdims=True), 1e-12)
    along = np.abs((offn * V[:, None, :]).sum(2))
    score = d * (1 + 3 * along)
    score[cut] = np.inf
    k = np.argmin(score, 1)
    nb = np.where(np.isfinite(score[np.arange(n), k]), j[np.arange(n), k], 0xFFFFFFFF).astype(np.uint32)
    nb.tofile(os.path.join(sdir, 'crv_nbr.u32'))
    js['files']['crv_nbr'] = 'crv_nbr.u32'
    json.dump(js, open(os.path.join(sdir, 'scene.json'), 'w'), indent=1)
    # groups for the low-mode denoiser: each guide's strands, split where the lock straddles a cut (its strands' exit
    # directions span more than CUT_DEG: two sides of the part), and every whorl-core strand on its own
    gpath = os.path.join(sdir, 'crv_guide.u32')
    guide = np.fromfile(gpath, np.uint32).astype(np.int64) if os.path.exists(gpath) else np.zeros(n, np.int64)
    group = guide * 2
    split = 0
    for gi in np.unique(guide):
        idx = np.where(guide == gi)[0]
        if len(idx) < 2:
            continue
        c = V[idx] @ V[idx].T
        if c.min() < np.cos(np.radians(CUT_DEG)):
            a_, b_ = np.unravel_index(np.argmin(c), c.shape)
            side = (V[idx] @ V[idx[a_]]) < (V[idx] @ V[idx[b_]])
            group[idx[side]] = gi * 2 + 1
            split += 1
    mx = group.max() + 1
    group[core] = mx + np.arange(core.sum())
    _, group = np.unique(group, return_inverse=True)
    group.astype(np.uint32).tofile(os.path.join(sdir, 'crv_group.u32'))
    cut_e_ = (cut.any(1) | core).astype(np.uint8); cut_e_.tofile(os.path.join(sdir, 'crv_cut.u8'))
    W = sp.coo_matrix((np.ones((~cut).sum()), (np.repeat(np.arange(n), K)[(~cut).ravel()], j[~cut])), shape=(n, n))
    nc, lab = connected_components(W, directed=False)
    sizes = np.bincount(lab)
    cut_e = cut.any(1)
    rep = dict(guides_split_at_part=int(split), groups=int(group.max() + 1), strands=n, cut_strands=int(cut_e.sum()), whorl_core_strands=int(core.sum()), no_neighbour=int((nb == 0xFFFFFFFF).sum()),
               charts=int(nc), largest_charts=sorted(sizes.tolist())[::-1][:4],
               source_share_on_cut=round(float(np.abs(rho[cut_e]).sum() / np.abs(rho).sum()), 3),
               cut_area_share=round(float(cut_e.mean()), 3),
               neighbour_mm_median=round(float(np.median(d[np.arange(n), k][nb != 0xFFFFFFFF])), 2))
    json.dump(rep, open(os.path.join(sdir, 'charts.json'), 'w'), indent=1)
    print(json.dumps(rep))


if __name__ == '__main__':
    main()
