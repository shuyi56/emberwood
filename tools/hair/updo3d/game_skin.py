"""Her game skin in the hair's frame: the merged head, neck and shoulders of the game model (public/models/warden.glb,
'head part 0' is the Face Creator's skin as merged by tools/creator-head/merge-head.mjs; 'head part 5' is the creator's
hair), fitted onto the creator's head mesh (head_mesh_export.cjs) by scale, rotation and shift over the head above the
chin; the same transform then carries the body's own neck ('Neck_1') and, kept apart, the steel collar's parts. John on b11: the hair settles on her Blender body's neck, not the creator's stump.

usage: python3 game_skin.py GAME.glb CREATOR_HEAD_MESH.json.gz OUT.json.gz [--node 'head part 5']
"""
import argparse, gzip, json, sys
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('glb'); ap.add_argument('creator'); ap.add_argument('out'); ap.add_argument('--node', default='head part 0'); ap.add_argument('--neck', default='Neck_1')
    ap.add_argument('--collar', default='Collar,Collar edge,Collar rim,Collar choker,Breastplate neck roll')
    a = ap.parse_args()
    sc = trimesh.load(a.glb, process=False)
    T, gn = sc.graph[a.node]; g = sc.geometry[gn]
    V = np.asarray(g.vertices) @ T[:3, :3].T + T[:3, 3]; F = np.asarray(g.faces)
    o = json.load(gzip.open(a.creator))['parts'][0]; B = np.array(o['p']).reshape(-1, 3)
    # game frame y up, face +z; ours z up, face -y: the same axes as the creator's export (x, -Z, Y)
    G = np.c_[V[:, 0], -V[:, 2], V[:, 1]]
    top = G[:, 2].max()
    # scale from the head's breadth 35% below the crown (above the ears, clear of the neck), then ICP
    def breadth(X, z0, z1):
        m = (X[:, 2] > z0) & (X[:, 2] < z1); return np.percentile(X[m, 0], 99.5) - np.percentile(X[m, 0], 0.5)
    hB = B[:, 2].max() - B[:, 2].min()
    zb = B[:, 2].max() - 0.35 * hB
    sB = breadth(B, zb - 0.05, zb + 0.05)
    s = 1.0
    for _ in range(10):                                         # the depth below the crown is consistent once scaled
        zg = top - 0.35 * hB / s
        s = sB / breadth(G, zg - 0.05 / s, zg + 0.05 / s)
    X = (G - [0, 0, top]) * s + [0, 0, B[:, 2].max()]
    shift0 = B[B[:, 2] > B[:, 2].max() - 0.3, :2].mean(0) - X[X[:, 2] > B[:, 2].max() - 0.3, :2].mean(0); X[:, :2] += shift0
    tb = cKDTree(B); sel = X[:, 2] > 0.05                      # the head above the chin drives the fit
    R = np.eye(3); sc_ = 1.0; t = np.zeros(3); c0 = np.array([0, 0.06, 0.56])
    for _ in range(80):
        Y = sc_ * (X[sel] - c0) @ R.T + c0 + t
        d, j = tb.query(Y); k = d < np.percentile(d, 85)
        P = X[sel][k] - c0; Q = B[j[k]] - c0
        mp, mq = P.mean(0), Q.mean(0); U, S_, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
        sc_ = (S_ * np.diag(D)).sum() / ((P - mp) ** 2).sum(); t = mq - sc_ * mp @ R.T
    def carry(node):
        T2, gn2 = sc.graph[node]; g2 = sc.geometry[gn2]
        V2 = np.asarray(g2.vertices) @ T2[:3, :3].T + T2[:3, 3]; G2 = np.c_[V2[:, 0], -V2[:, 2], V2[:, 1]]
        X2 = (G2 - [0, 0, top]) * s + [0, 0, B[:, 2].max()]; X2[:, :2] += shift0
        return sc_ * (X2 - c0) @ R.T + c0 + t, np.asarray(g2.faces)
    Y = sc_ * (X - c0) @ R.T + c0 + t
    d, _ = tb.query(Y[Y[:, 2] > 0.05]); rep = dict(fit_median_mm=float(np.median(d) * 219), fit_p90_mm=float(np.percentile(d, 90) * 219),
                                                    z_range_hh=[float(Y[:, 2].min()), float(Y[:, 2].max())], scale=float(s * sc_))
    parts = [dict(name='game head skin', mat='skin', p=np.round(Y.ravel(), 5).tolist(), f=F.ravel().tolist())]
    Yn, Fn = carry(a.neck); parts.append(dict(name='body neck', mat='skin', p=np.round(Yn.ravel(), 5).tolist(), f=Fn.ravel().tolist()))
    rep['neck_z_hh'] = [float(Yn[:, 2].min()), float(Yn[:, 2].max())]; rep['neck_half_width_mm'] = float((Yn[:, 0].max() - Yn[:, 0].min()) / 2 * 219)
    col = []
    for nm in a.collar.split(','):
        Yc, Fc = carry(nm); col.append(dict(name=nm, mat='steel', p=np.round(Yc.ravel(), 5).tolist(), f=Fc.ravel().tolist()))
        rep.setdefault('collar_z_hh', {})[nm] = [round(float(Yc[:, 2].min()), 3), round(float(Yc[:, 2].max()), 3)]
    json.dump(dict(parts=parts, collar=col, fit=rep), gzip.open(a.out, 'wt'))
    print(json.dumps(rep))


if __name__ == '__main__':
    main()
