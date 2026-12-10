# Untangle folded triangles (John 2026-12-10, "tearing" specks by the nostril): the creator's skin has folded-over
# triangles where its solid nose meets the face along the alar groove (16 on one side, 3 on the other in the Reference),
# which render as torn specks. A face is folded when its normal points against the mean normal of the faces round it;
# its corners are moved to the mean of their neighbours (uniform Laplacian), only those points, until none is folded.
# This repairs the mesh here; the fold itself comes from the creator's nose grid and should also be fixed there.
#   python3 ref_untangle.py IN.npz OUT.npz
import numpy as np, sys, trimesh, scipy.sparse as sp
d = dict(np.load(sys.argv[1])); V = d['V'].astype(float); F = d['F']
n = len(V); E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr(); A.data[:] = 1
deg = np.asarray(A.sum(1)).ravel()
VF = sp.coo_matrix((np.ones(F.size), (F.ravel(), np.repeat(np.arange(len(F)), 3))), shape=(n, len(F))).tocsr()
def folded(V):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = VF @ fn; ring = VF.T @ vn      # (the faces round each face, by its corners)
    return np.einsum('ij,ij->i', fn, ring) < 0
bad0 = folded(V); rep = dict(folded_before=int(bad0.sum()))
for it in range(60):
    bad = folded(V)
    if not bad.any(): break
    vv = np.unique(F[bad]); vv = np.unique(np.r_[vv, (A[vv].nonzero()[1])])      # (the folded corners and their neighbours)
    V[vv] = (A[vv] @ V) / deg[vv][:, None]
rep['folded_after'] = int(folded(V).sum()); rep['iterations'] = it; rep['moved_max'] = float(np.linalg.norm(V - d['V'], axis=1).max())
d['V'] = V; np.savez_compressed(sys.argv[2], **d); print(rep)
