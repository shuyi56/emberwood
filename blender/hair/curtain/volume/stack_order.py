"""Stack-order gauge: on the head, a hair rooted nearer the part must lie over a hair rooted further out wherever the
two pass within 5 mm of each other (Lee & Ko 2001; Yuksel 2009). Counts the pairs that are inverted by more than 1 mm.

    python3 blender/hair/curtain/volume/stack_order.py GUIDES.npz HEADMESH BODY.npz --cache DIR [--parts 1]

Nearness to the part is the root's geodesic distance from the part (lift_field.part_dist, the same field the
redraw uses), so roots behind the crown are judged by their distance from the crown. Points within the first 8 mm of
a guide (its own rise) and below the ear are left out. Prints the share overall and split by where the pair lies.
"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import lift_field as LF  # noqa: E402
GD = LF.GD; SC = GD.SC; MM = GD.MM


def gauge(G, R, part, V, F, NV, dist, ear_z, parts_used=(0, 1)):
    tree = cKDTree(V)
    d0 = dist[tree.query(R)[1]]
    pts = []
    for i, g in enumerate(G):
        if part[i] not in parts_used:
            continue
        g = g[~np.isnan(g[:, 0])]
        if len(g) < 3:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
        m = (g[:, 2] > ear_z) & (s > 8 * MM)
        k = tree.query(g[m])[1]
        h = np.einsum('ij,ij->i', g[m] - V[k], NV[k])
        on = (h < 40 * MM) & (NV[k, 2] > LF.LEAVE_NZ)
        for p, hh in zip(g[m][on][::2], h[on][::2]):
            pts.append((*p, hh, d0[i], i))
    P = np.array(pts)
    T = cKDTree(P[:, :3]); pr = T.query_pairs(5 * MM, output_type='ndarray')
    a, b = pr[:, 0], pr[:, 1]
    ok = (P[a, 5] != P[b, 5]) & (np.abs(P[a, 4] - P[b, 4]) > 4 * MM)
    a, b = a[ok], b[ok]
    near = np.where(P[a, 4] < P[b, 4], a, b); far = np.where(P[a, 4] < P[b, 4], b, a)
    inv = P[near, 3] < P[far, 3] - 1 * MM
    z = P[near, 2] * 219
    res = dict(pairs=int(len(a)), inversions=int(inv.sum()), share=round(float(inv.mean()), 3))
    for lo, hi in ((0, 150), (150, 190), (190, 230), (230, 400)):
        m = (z >= lo) & (z < hi)
        res[f'share_z{lo}_{hi}'] = round(float(inv[m].mean()), 3) if m.any() else None
    pp = part[P[near, 5].astype(int)], part[P[far, 5].astype(int)]
    res['share_long_long'] = round(float(inv[(pp[0] == 1) & (pp[1] == 1)].mean()), 3)
    mb = (pp[0] == 0) | (pp[1] == 0)
    res['share_with_bang'] = round(float(inv[mb].mean()), 3) if mb.any() else None
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ('guides', 'headmesh', 'body')]; ap.add_argument('--cache', required=True)
    a = ap.parse_args()
    parts = SC.cached(a.cache, 'head', ['v1', os.path.getsize(a.headmesh), os.path.getmtime(a.headmesh)], lambda: GD.load_head(a.headmesh))
    V, F = parts[0][0], parts[0][1]; tr = GD.measure_head(parts[0])['trichion']
    B = np.load(a.body); bv = B['body_v'] / GD.M_PER_HH
    col = SC.cached(a.cache, 'collider', [SC.fn_key(GD.head_map), SC.fn_key(GD.body_map), SC.arr_key(parts[0][0], bv)],
                    lambda: GD.Collider(GD.head_map(parts), GD.body_map(bv)))
    Sp, sp_mm = LF.LY.part_row(col, tr, 1)
    crown = np.array([np.interp(LF.LY.crown_s(Sp, sp_mm), sp_mm, Sp[:, c]) for c in range(3)])
    src = LF.part_vertices(V, tr, crown)
    dist = SC.cached(a.cache, 'part_dist', [SC.fn_key(LF.mesh_geodesic), SC.fn_key(LF.part_vertices), SC.arr_key(V, src)],
                     lambda: LF.mesh_geodesic(V, F, src))
    d = np.load(a.guides)
    ear_z = float(np.r_[parts[3][0][:, 2], parts[4][0][:, 2]].mean())
    print(json.dumps(gauge(d['guides'] / GD.M_PER_HH, d['roots'] / GD.M_PER_HH, d['part'], V, F, LF.vertex_normals(V, F), dist, ear_z)))


if __name__ == '__main__':
    main()
