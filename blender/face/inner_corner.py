#!/usr/bin/env python3
"""The inner corner's bay rebuilt (John 2026-12-12, chose "rebuild the inner corner bay": "seamless fit with only a
tiny triangle", photo).

Sources and measurements are in seat_lining.py (v3): the lid margins rest on the globe to about 6 mm short of the
inner corner; there they bridge the tear lake, whose floor is the globe and which holds a caruncle about 3 mm broad.
Measured here: the inner corner (the lining's inner end) is 12.7 mm from the pupil; the norm scaled to this face is
14.8 mm (Packiriswamy 2012, see widen_fissure.py) and John's photo gives 14 to 15 mm. It stands about 13.5 mm forward
of the globe's centre, the depth of the cornea's tip.

Two steps, both local to the inner corner:
1. one gentle warp (guide_face.spline_fit) carries the corner 2 mm toward the nose and 3 mm back (EXPERIMENTAL depth:
   no source read for it yet). Held still: the lid edges where they rest on the globe (more than 6 mm from the
   corner), and a ring of skin 17 to 24 mm from the eye's axis (nose, brow, cheek).
2. seat_lining.seat_shell lays the lining on the globe, up to the caruncle's 3 mm.

    python3 blender/face/inner_corner.py GUIDE_FACE.npz OUT.npz
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
MOVE = (-2.0, 0.0, -3.0)      # the corner's move: toward the nose, up, forward (mm)
LAKE = 6.0                    # the margins leave the globe this far from the corner (Medscape: puncta 6.0 and 6.5 mm)
ANCHOR = (17.0, 24.0); LAM = 0.5


def move_corner(V, F, ec, col, report=None):
    import guide_face as GF, seat_lining as SLn
    V = V.copy(); rep = {}; g = col[:, 1]; lin_all = g < 0.6
    for side in (1, -1):
        c = ec * [side, 1, 1]; D = (V - c) * [side, 1, 1]; d = np.linalg.norm(D, axis=1); rho = np.hypot(D[:, 0], D[:, 1])
        reg = (d < SLn.R_GLOBE + 10) & (D[:, 2] > -2); lin = reg & lin_all; canth = D[lin, 0].min()
        corner = lin & (D[:, 0] < canth + 1.0)                       # the corner itself
        held = lin & (D[:, 0] > canth + LAKE)                        # the lids where they rest on the globe
        ring = (rho > ANCHOR[0]) & (rho < ANCHOR[1]) & (D[:, 2] > -10)
        P = np.vstack([D[corner], D[held][::3], D[ring][::7]]); n1 = int(corner.sum())
        Q = np.zeros_like(P); Q[:n1] = MOVE; w = np.r_[np.full(n1, 0.05), np.full(len(P) - n1, 1.0)]
        model = GF.spline_fit(P, Q, LAM, w)
        zone = (rho < ANCHOR[1]) & (D[:, 2] > -12); fade = 1 - np.clip((rho[zone] - ANCHOR[0]) / (ANCHOR[1] - ANCHOR[0]), 0, 1)
        disp = GF.spline_apply(model, D[zone]) * fade[:, None]; D2 = D.copy(); D2[zone] += disp
        V = np.where(zone[:, None], D2 * [side, 1, 1] + c, V)
        got = GF.spline_apply(model, D[corner]).mean(0)
        rep['side %+d' % side] = dict(corner_was=[round(float(v), 2) for v in D[corner].mean(0)], corner_moved=[round(float(v), 2) for v in got], held_points=int(held.sum()),
                                     held_drift_mm_max=round(float(np.linalg.norm(GF.spline_apply(model, D[held]), axis=1).max()), 2), moved=int((np.linalg.norm(disp, axis=1) > 0.05).sum()))
    if report is not None: report.update(rep)
    return V


def rebuild(V, F, ec, col, report=None):
    import seat_lining as SLn
    r1, r2 = {}, {}; V1 = move_corner(V, F, ec, col, r1); V2 = SLn.seat_shell(V1, F, ec, col, r2)
    if report is not None: report.update(corner=r1, seat=r2)
    return V2


def main(src, out):
    import skull_landmarks as SL, tissue_sdf as TS, guide_face as GF
    b = dict(np.load(src)); L, _ = SL.landmarks(); _, ec = TS.eyeballs(L); col = np.load(GF.PAINT)['col'].astype(float) / 255.0; rep = {}; V0 = b['V']
    b['V'] = rebuild(V0, b['F'], ec, col, rep); print(json.dumps(rep))
    F = b['F']; n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]]); n1 = np.cross(b['V'][F[:, 1]] - b['V'][F[:, 0]], b['V'][F[:, 2]] - b['V'][F[:, 0]])
    a0 = np.linalg.norm(n0, axis=1); a1 = np.linalg.norm(n1, axis=1); ok = a0 > 1e-12; cs = (n0 * n1).sum(1)[ok] / (a0[ok] * a1[ok] + 1e-18)
    print('triangles turned over 90 deg: %d, over 45 deg: %d' % ((cs < 0).sum(), (cs < 0.707).sum())); np.savez_compressed(out, **b)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
