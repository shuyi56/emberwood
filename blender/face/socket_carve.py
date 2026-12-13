#!/usr/bin/env python3
"""The nose side of the eye socket carved (John 2026-12-12: "read more about the eye and eye socket and how it's carved
and seated", chose the clay preview). A stage of guide_face.py (guide-socket) since John accepted the preview ("in a good way"). Depths are EXPERIMENTAL.

Reading and measured gaps: docs/face/eye-socket-seating.md. The ball is seated to the sources; the inner corner is
7.25 mm from the medial wall (Stephan and Davidson 2008: 4.8 mm) and stands at the cornea's depth although the tendon's
posterior limb holds it against the globe (Hibbert Medical); the skin over dacryon is 6.9 mm thick.

One smooth warp (guide_face.spline_fit) over the whole nose side of the socket, so the wall, the corner and the nose
half of both lids go back together (a corner moved alone left the wall standing and made a pit, rejection 691):
  corner  CORNER: round 2 (John: the triangle between eye and top lid): 1.5 mm toward the nose (5.8 mm from the wall; Stephan and Davidson 2008 give 4.8) and 6.5 mm back (EXPERIMENTAL: no
          measured depth found; it brings the corner to 8 mm forward of the ball's centre, behind dacryon's 8.8)
  wall    the skin in front of dacryon WALL mm back (EXPERIMENTAL: 6.9 to 3.9 mm of skin over the bone)
  held    the lids where they rest on the ball (more than HOLD_FROM mm from the corner), the temple half of the eye,
          and a ring RING mm from the eye's axis (nose bridge, brow, cheek)
then seat_lining.seat_shell lays the lining on the ball up to the caruncle's 3 mm.

    python3 blender/face/socket_carve.py GUIDE_FACE.npz OUT.npz
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
CORNER = (-1.5, 0.0, -6.5)
WALL = -4.0; WALL_R = 3.0
HOLD_FROM = 7.5
RING = (25.0, 31.0); LAM = 0.5


def carve(V, F, ec, col, report=None):
    import guide_face as GF, seat_lining as SLn, skull_landmarks as SL
    L, _ = SL.landmarks(); dac = np.array(L['d'], float) - ec; dac[0] = -abs(dac[0])       # eye frame, nose negative
    V = V.copy(); rep = {}; g = col[:, 1]; lin_all = g < 0.6
    for side in (1, -1):
        c = ec * [side, 1, 1]; D = (V - c) * [side, 1, 1]; rho = np.hypot(D[:, 0], D[:, 1]); d = np.linalg.norm(D, axis=1)
        reg = (d < SLn.R_GLOBE + 10) & (D[:, 2] > -2); lin = reg & lin_all; canth = D[lin, 0].min()
        corner = lin & (D[:, 0] < canth + 1.0)
        front = D[:, 2] > dac[2]
        wall = front & (np.hypot(D[:, 0] - dac[0], D[:, 1] - dac[1]) < WALL_R)
        held_l = lin & (D[:, 0] > canth + HOLD_FROM)
        held_t = (D[:, 0] > -2.0) & (rho > 6) & (rho < RING[0]) & (D[:, 2] > -10)
        ring = (rho > RING[0]) & (rho < RING[1]) & (D[:, 2] > -12)
        parts = [(D[corner], CORNER, 0.05), (D[wall][::2], (0, 0, WALL), 0.3), (D[held_l][::3], (0, 0, 0), 1.0), (D[held_t][::25], (0, 0, 0), 1.0), (D[ring][::12], (0, 0, 0), 1.0)]
        P = np.vstack([p for p, _, _ in parts]); Q = np.vstack([np.tile(q, (len(p), 1)) for p, q, _ in parts]).astype(float); w = np.concatenate([np.full(len(p), k) for p, _, k in parts])
        model = GF.spline_fit(P, Q, LAM, w)
        zone = (rho < RING[1]) & (D[:, 2] > -14); fade = 1 - np.clip((rho[zone] - RING[0]) / (RING[1] - RING[0]), 0, 1)
        disp = GF.spline_apply(model, D[zone]) * fade[:, None]; D2 = D.copy(); D2[zone] += disp
        V = np.where(zone[:, None], D2 * [side, 1, 1] + c, V)
        rep['side %+d' % side] = dict(controls=len(P), corner_was=[round(float(v), 2) for v in D[corner].mean(0)], corner_moved=[round(float(v), 2) for v in GF.spline_apply(model, D[corner]).mean(0)],
                                     wall_moved=[round(float(v), 2) for v in GF.spline_apply(model, D[wall]).mean(0)], wall_points=int(wall.sum()),
                                     held_drift_mm_max=round(float(np.linalg.norm(GF.spline_apply(model, D[held_l]), axis=1).max()), 2), moved=int((np.linalg.norm(disp, axis=1) > 0.05).sum()))
    r2 = {}; V = SLn.seat_shell(V, F, ec, col, r2)
    if report is not None: report.update(carve=rep, seat=r2)
    return V


def main(src, out):
    import skull_landmarks as SL, tissue_sdf as TS, guide_face as GF
    b = dict(np.load(src)); L, _ = SL.landmarks(); _, ec = TS.eyeballs(L); col = np.load(GF.PAINT)['col'].astype(float) / 255.0; rep = {}; V0 = b['V']
    b['V'] = carve(V0, b['F'], ec, col, rep); print(json.dumps(rep, indent=1))
    F = b['F']; n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]]); n1 = np.cross(b['V'][F[:, 1]] - b['V'][F[:, 0]], b['V'][F[:, 2]] - b['V'][F[:, 0]])
    a0 = np.linalg.norm(n0, axis=1); a1 = np.linalg.norm(n1, axis=1); ok = a0 > 1e-12; cs = (n0 * n1).sum(1)[ok] / (a0[ok] * a1[ok] + 1e-18)
    print('triangles turned over 90 deg: %d, over 45 deg: %d' % ((cs < 0).sum(), (cs < 0.707).sum())); np.savez_compressed(out, **b)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
