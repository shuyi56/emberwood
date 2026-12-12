#!/usr/bin/env python3
"""The lids rebuilt to drawn margin lines (John 2026-12-12: "more of the eye covered", "don't need caruncle",
"keep a tiny triangle on the inside"; the lines shown first on the Face clay renders page).

The margin lines (relative to the pupil, x toward the temple, mm):
- outer corner on the eyeball's edge, 11.8 mm out, 1.9 mm above the inner corner (van den Bosch 1999: lateral
  canthus 1.9 mm above the line through the medial canthi);
- inner corner 12.8 mm in: 1.5 mm past the eyeball's edge at 11.3 mm, which leaves the tiny pink triangle John asked
  for (EXPERIMENTAL size);
- upper lid peaks just inside the pupil at the current 5.7 mm, lower lid lowest just outside it at the current
  4.55 mm (PROVISIONAL places);
- the margins rest on the eyeball (12.1 mm plus 0.5 mm of margin). Past the ball's outline the inner corner keeps
  the depth it had at 11.6 mm, less 0.6 mm per mm (EXPERIMENTAL).

The current margin (the lid edge round the white seen from the front) is paired with the new one by position along
the lid, corner to corner. Anchors with no move sit on a ring 17 to 24 mm from the eye's axis (brow, cheek, nose).
One smoothing biharmonic spline (guide_face.spline_fit, the same gentle warp that set the head on the skull) carries
the move to the lids between them. The eyeballs do not move.

    python3 blender/face/lid_margins.py GUIDE_FACE.npz OUT.npz [--lines LINES.json]
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools', 'gauges', 'face'))
MED = (-12.8, -3.0); LAT = (11.8, -1.1); UP_PEAK = (-1.0, 5.7); LO_LOW = (1.5, -4.55)
N_UP, N_LO = 2.2, 2.0                # curve shape exponents (PROVISIONAL)
R_MARGIN, RHO_HOLD, SLOPE = 12.6, 11.6, 0.6
ANCHOR = (17.0, 24.0); LAM = 0.5


def lid(peak, n, x):
    cx, cy = np.where(x < peak[0], MED[0], LAT[0]), np.where(x < peak[0], MED[1], LAT[1])
    t = np.abs((x - peak[0]) / (cx - peak[0])); return peak[1] - (peak[1] - cy) * t ** n


def depth(x, y):
    r = np.hypot(x, y); rc = np.minimum(r, RHO_HOLD)
    return np.sqrt(np.maximum(R_MARGIN ** 2 - rc ** 2, 0)) - SLOPE * np.maximum(r - RHO_HOLD, 0)


def current_margin(T, c):
    """the lid edge round the white seen from the front: per column, the skin just above and below the visible ball"""
    from eye_seat import tri_hits
    xs = np.arange(-14, 14.01, 0.25); ys = np.arange(-9, 9.01, 0.1); up, lo = [], []
    for x in xs:
        vis = []; zz = []
        for y in ys:
            q = 12.1 ** 2 - x * x - y * y; ez = np.sqrt(q) if q > 0 else -1e9
            t = tri_hits(T, c + [x, y, 200.0], np.array([0, 0, -1.0])); sz = 200 - t.min() - c[2] if len(t) else -1e9
            vis.append(ez > sz); zz.append(sz)
        vis = np.array(vis); zz = np.array(zz)
        if not vis.any(): continue
        j = np.nonzero(vis)[0]; up.append([x, ys[j.max() + 1], zz[j.max() + 1]]); lo.append([x, ys[j.min() - 1], zz[j.min() - 1]])
    return np.array(up), np.array(lo)


def rebuild(V, F, ec, report=None):
    import guide_face as GF
    V = V.copy(); rep = {}
    for side in (1, -1):
        c = ec * [side, 1, 1]; D = (V - c) * [side, 1, 1]      # (local: x toward the temple)
        near = np.isin(F, np.nonzero(np.linalg.norm(V - c, axis=1) < 30)[0]).any(1)
        Tl = (V[F[near]] - c) * [side, 1, 1]      # triangles in the local frame
        up, lo = current_margin(Tl, np.zeros(3))
        src, dst = [], []
        for cur, peak, n in ((up, UP_PEAK, N_UP), (lo, LO_LOW, N_LO)):
            f = (cur[:, 0] - cur[:, 0].min()) / (cur[:, 0].max() - cur[:, 0].min()); x1 = MED[0] + f * (LAT[0] - MED[0])
            y1 = lid(peak, n, x1); z1 = depth(x1, y1); src.append(cur); dst.append(np.c_[x1, y1, z1])
        src = np.vstack(src); dst = np.vstack(dst)
        rho = np.hypot(D[:, 0], D[:, 1]); anc = (rho > ANCHOR[0]) & (rho < ANCHOR[1]) & (D[:, 2] > -10)
        A = D[anc][::7]
        P = np.vstack([src, A]); Q = np.vstack([dst - src, np.zeros_like(A)]); w = np.r_[np.full(len(src), 0.05), np.full(len(A), 1.0)]
        model = GF.spline_fit(P, Q, LAM, w)
        reg = (rho < ANCHOR[1]) & (D[:, 2] > -12); fade = 1 - np.clip((rho[reg] - ANCHOR[0]) / (ANCHOR[1] - ANCHOR[0]), 0, 1)
        disp = GF.spline_apply(model, D[reg]) * fade[:, None]
        D2 = D.copy(); D2[reg] += disp; V = np.where(reg[:, None], D2 * [side, 1, 1] + c, V)
        fit = np.linalg.norm(GF.spline_apply(model, src) + src - dst, axis=1)
        rep['side %+d' % side] = dict(margin_points=int(len(src)), anchors=int(len(A)), moved=int((np.linalg.norm(disp, axis=1) > 0.05).sum()),
                                     move_mm_max=round(float(np.linalg.norm(disp, axis=1).max()), 2), margin_fit_mm_max=round(float(fit.max()), 2),
                                     current_corners=[round(float(up[:, 0].min()), 2), round(float(up[:, 0].max()), 2)])
    if report is not None: report.update(rep)
    return V


def main(src, out):
    import skull_landmarks as SL, tissue_sdf as TS
    b = dict(np.load(src)); L, _ = SL.landmarks(); _, ec = TS.eyeballs(L); rep = {}; V0 = b['V']
    b['V'] = rebuild(V0, b['F'], ec, rep); print(json.dumps(rep))
    F = b['F']; n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]]); n1 = np.cross(b['V'][F[:, 1]] - b['V'][F[:, 0]], b['V'][F[:, 2]] - b['V'][F[:, 0]])
    a0 = np.linalg.norm(n0, axis=1); a1 = np.linalg.norm(n1, axis=1); ok = a0 > 1e-12; cs = (n0 * n1).sum(1)[ok] / (a0[ok] * a1[ok] + 1e-18)
    print('triangles turned over 90 deg: %d, over 45 deg: %d; area stretch p1 %.2f p99 %.2f' % ((cs < 0).sum(), (cs < 0.707).sum(), np.percentile(a1[ok] / a0[ok], 1), np.percentile(a1[ok] / a0[ok], 99)))
    np.savez_compressed(out, **b)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
