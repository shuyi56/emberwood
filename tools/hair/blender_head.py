"""The Blender hair head as a creator-format head export, so the hair tools that read one (scalp_field, the standard
profile, render.py) run on the model the Blender hair builds use (John 2026-12-12: "rebuild lines with the actual
blender model we are using").

    python3 tools/hair/blender_head.py HEADMESH.json.gz BODY.npz OUT.json.gz

HEADMESH: the Face Creator's Warden sculpt base as a mesh (tools/hair/updo3d/head_mesh_export.cjs; parts skin, eye,
eye, ear, ear; HH units), the head blender/hair/curtain/build.py renders. BODY: the mannequin mesh the same build uses
(body_v in metres, body_f quads; M_PER_HH 0.219).

Writes {head: {p, n}, bodies: {mannequin: {z0, dz, na, r}}, ears: [{p, n}, {p, n}]}:
  head: the skin's vertices and area-weighted vertex normals (the creator export's head.p / head.n);
  mannequin: the radius table the hair tools read (loose_hang.body_radius): rows from z0 down by dz, na angles from
    -pi (the back) round, r in thousandths of HH; each cell the furthest body surface in it, sampled on the faces;
  ears: the two ear meshes' vertices and normals, the ear collider (standard_profile.ear_depth_mesh).
"""
import gzip, json, sys
import numpy as np

M_PER_HH = 0.219
AXIS = (0.0, 0.04)
Z0, DZ, NA, ROWS = 0.075, 0.025, 96, 100      # as the creator's MANNEQUIN table (head-v14)


def vnormals(P, F):
    N = np.zeros_like(P)
    if F.shape[1] == 4:
        F = np.r_[F[:, [0, 1, 2]], F[:, [0, 2, 3]]]
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def radius_table(V, F):
    tri = np.r_[F[:, [0, 1, 2]], F[:, [0, 2, 3]]] if F.shape[1] == 4 else F
    # sample every face (barycentric grid) so thin rows still see the surface between vertices
    g = [(a, b) for a in np.linspace(0, 1, 6) for b in np.linspace(0, 1, 6) if a + b <= 1]
    S = np.concatenate([V[tri[:, 0]] * (1 - a - b) + V[tri[:, 1]] * a + V[tri[:, 2]] * b for a, b in g])
    th = np.arctan2(S[:, 0] - AXIS[0], -(S[:, 1] - AXIS[1]))
    rho = np.hypot(S[:, 0] - AXIS[0], S[:, 1] - AXIS[1])
    ia = np.floor((th + np.pi) / (2 * np.pi) * NA).astype(int) % NA
    ir = np.round((Z0 - S[:, 2]) / DZ).astype(int)
    ok = (ir >= 0) & (ir < ROWS)
    R = np.zeros((ROWS, NA))
    np.maximum.at(R, (ir[ok], ia[ok]), rho[ok])
    for i in range(ROWS):                           # empty cells: from their neighbours round the row
        row = R[i]
        if (row > 0).sum() >= 3 and (row == 0).any():
            k = np.where(row > 0)[0]
            R[i] = np.interp(np.arange(NA), np.r_[k - NA, k, k + NA], np.r_[row[k], row[k], row[k]])
    for i in range(1, ROWS):                        # rows past the mesh: the last row with a surface
        if (R[i] == 0).all():
            R[i] = R[i - 1]
    return R


def main():
    hm, body, out = sys.argv[1:4]
    d = json.load(gzip.open(hm))
    parts = [(np.array(o['p'], float).reshape(-1, 3), np.array(o['f'], int).reshape(-1, 3)) for o in d['parts']]
    skin = parts[0]
    B = np.load(body)
    bv, bf = B['body_v'] / M_PER_HH, B['body_f']
    R = radius_table(bv, bf)
    res = dict(head=dict(p=np.round(skin[0], 6).ravel().tolist(), n=np.round(vnormals(*skin), 5).ravel().tolist()),
               bodies=dict(mannequin=dict(z0=Z0, dz=DZ, na=NA, r=np.round(R.ravel() * 1000).astype(int).tolist())),
               ears=[dict(p=np.round(P, 6).ravel().tolist(), n=np.round(vnormals(P, F), 5).ravel().tolist()) for P, F in parts[3:5]],
               source=dict(headmesh=hm, body=body))
    json.dump(res, gzip.open(out, 'wt'))
    print('skin %d pts, z %.3f..%.3f; ears %s; body rows %d, radius at z -0.3: %.3f..%.3f HH'
          % (len(skin[0]), skin[0][:, 2].min(), skin[0][:, 2].max(), [len(p[0]) for p in parts[3:5]], ROWS,
             R[int(round((Z0 + 0.3) / DZ))].min(), R[int(round((Z0 + 0.3) / DZ))].max()))


if __name__ == '__main__':
    main()
