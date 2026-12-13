#!/usr/bin/env python3
"""The plane breaks beside the mouth faired (John 2026-12-12: "see if you can fix easily the plane break at the nasolabial
folds easily in anatomy if not clean them up with shaders"; "its stretching the cheeks inwards").

Diagnosis (curvature of the head from its rasterised normals, front view, tools/gauges/face/plane_breaks.py): the paint is
clean there; the lines are in the shape. The guide head carries straight, narrow bands of curvature that run from the
nose wing through the mouth corner to the jaw on each side (a ridge and a groove side by side, 2 to 4 mm wide), the
creator's own (they are in V0 before the warp). Light picks each band up as a line, and a straight line from cheek to
jaw reads as the cheek pulled in toward the mouth.

Anatomy: the nasolabial fold is a change of plane between the cheek and the lip, convex, concave or straight in its
course (Zufferey 1992, Plast Reconstr Surg, "Anatomic variations of the nasolabial fold"), not a crease; the crease below
the mouth corner (labiomandibular) is best defined just below the modiolus and fades as it runs down (Aesthetic Plastic
Surgery 2022, s00266-022-02996-3; its cadavers were 56 to 97 years old: no source found for one on a young face at rest).
So the form to keep is the broad change of plane, and what goes is the narrow band.

Method: an implicit fairing of the skin in a mask over the cheek beside the nose, the mouth corner and the corridor down
to the jaw. X' minimises |X' - X|^2 + K |L X'|^2 with the mask's weight on the second term (L: the umbrella Laplacian),
so bands narrower than about CUT mm go and the broad form stays. The lips, the nose, the chin's middle and the eyes are
outside the mask. K is EXPERIMENTAL (set by the gauge, not by a measurement).

    python3 blender/face/cheek_fair.py GUIDE_FACE.npz OUT.npz
"""
import sys
import numpy as np

# the mask, in the head's frame (x across, y up, z forward; mm), read off this head's curvature map
LIPS = ((0.0, -44.0), (23.0, 9.0), 8.0)      # an ellipse (centre, semi-axes) left alone, and the width of the fade outside it
NOSE = ((0.0, -15.0), (18.0, 12.0), 8.0)
CHIN_X, CHIN_Y, CHIN_F = 13.0, -54.0, 10.0      # the middle of the chin below CHIN_Y (the mentolabial groove and the chin's ball) left alone
TOP = (-10.0, -20.0); SIDE = (56.0, 44.0); FRONT = (55.0, 62.0); BOTTOM = (-86.0, -80.0)
K = 1000.0      # EXPERIMENTAL: the fairing's strength (umbrella units), set by the gauge (tools/gauges/face/plane_breaks.py): 100 left the bands, 5000 moved the skin 1.9 mm


def _ss(a, b, v): t = np.clip((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def mask(V):
    x = np.abs(V[:, 0]); y = V[:, 1]
    def outside(e):
        (cx, cy), (ax, ay), f = e; r = np.hypot((x - cx) / ax, (y - cy) / ay); return _ss(1.0, 1.0 + f / min(ax, ay), r)
    w = outside(LIPS) * outside(NOSE)
    w *= 1 - (1 - _ss(CHIN_X, CHIN_X + CHIN_F, x)) * (1 - _ss(CHIN_Y - CHIN_F, CHIN_Y, y))
    w *= _ss(TOP[0], TOP[1], y) * _ss(SIDE[0], SIDE[1], x) * _ss(FRONT[0], FRONT[1], V[:, 2]) * _ss(BOTTOM[0], BOTTOM[1], y)
    return w


def fair(V, F, report=None, k=K):
    from scipy.sparse import coo_matrix, identity, diags
    from scipy.sparse.linalg import splu
    V = np.asarray(V, float); n = len(V); w = mask(V)
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; e = np.r_[e, e[:, ::-1]]
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel(); L = diags(1.0 / np.maximum(deg, 1)) @ A - diags((deg > 0).astype(float))      # (a loose vertex has no row)
    act = np.where(w > 1e-4)[0]
    M = (identity(n) + k * (L.T @ diags(w) @ L)).tocsr()      # (rows outside the mask's reach are the identity)
    lu = splu(M[act][:, act].tocsc()); rest = np.setdiff1d(np.arange(n), act)
    out = V.copy(); out[act] = lu.solve(V[act] - M[act][:, rest] @ V[rest])
    out = V + w[:, None] * (out - V)      # (the faired skin laid in by the mask again: the solve ripples where its weight is small)
    d = np.linalg.norm(out - V, axis=1)
    if report is not None: report.update(vertices=int(len(act)), moved_mm=dict(median=round(float(np.median(d[act])), 3), p95=round(float(np.percentile(d[act], 95)), 3), max=round(float(d.max()), 3)))
    return out


if __name__ == '__main__':
    g = dict(np.load(sys.argv[1])); r = {}; g['V'] = fair(g['V'], g['F'], r); print(r); np.savez_compressed(sys.argv[2], **g)
