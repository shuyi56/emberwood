#!/usr/bin/env python3
"""The lid opening widened to the measured norm (John 2026-12-12: "make the eye wider and occupy more of the volume,
too much empty space"; chose "widen to the norm, 28 mm").

Measured in Blender's clay front view (the guide head on the 24.2 mm globe): the opening is 18.5 mm wide. Its inner
corner is 7.5 mm from the pupil and its outer corner 11 mm. Its height of 10.5 mm is right.
Norm: Packiriswamy et al. 2012 (PMC3482776), adult females: palpebral fissure 29.62 mm, intercanthal 32.77 mm,
biocular 91.78 mm, pupil distance 63.6 mm. Scaled to this head's 61.1 mm pupil distance: inner corner
(63.6 - 32.77) / 2 * 0.961 = 14.8 mm from the pupil, outer corner (91.78 - 63.6) / 2 * 0.961 = 13.5 mm.

The lids are moved across in front view by one monotone map per eye (PCHIP through the corners: pupil fixed, the
corners to their norm places, the skin toward the nose and the temple taken up between, anchored at 26 mm in and
24 mm out). The move fades out above and below the lids, so the brow and cheek stay put. Near the opening, each
point also keeps its height over the globe: it takes the globe's change in depth between its old and new place (a
sphere 1 mm over the 12.1 mm ball, the lids' thickness on it). The lids then wrap the ball where they arrive, and
past the ball's outline the outer corner sinks back as it does in life. The eyeballs do not move.

    python3 blender/face/widen_fissure.py GUIDE_FACE.npz OUT.npz
"""
import os, sys
import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
IPD_NORM, EN_NORM, EX_NORM = 63.6, 32.77, 91.78      # Packiriswamy 2012, females, mm
MED_NOW, LAT_NOW = 7.5, 11.0                         # measured, mm from the pupil (Blender clay front)
ANCHOR_MED, ANCHOR_LAT = 26.0, 24.0                  # where the map returns to identity, mm (EXPERIMENTAL)
LID_R = 12.1 + 1.0                                   # the surface the lids follow: globe plus lid thickness, mm
Y_FADE = (8.0, 15.0)                                 # the move fades out between these heights from the pupil, mm
Y_DEPTH = (5.0, 10.0)                                # the depth follow fades out between these, mm
Z_FRONT = (-8.0, -4.0)                               # only the front of the head: depth from the ball's centre, mm


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


RHO_MAX = 11.0                                       # past this from the pupil the lids leave the ball: the corners keep the depth they have there, mm


def zs(x, y):
    """the depth the lids follow: the globe plus lid thickness, held flat past RHO_MAX (the caruncle and the outer
    corner do not sink with the ball's curve behind its outline)"""
    r = np.sqrt(x ** 2 + y ** 2); lim = np.where(x < 0, RHO_MAX, LID_R - 0.3); k = np.minimum(1, lim / np.maximum(r, 1e-9))
    return np.sqrt(np.maximum(LID_R ** 2 - (r * k) ** 2, 0.0))


def widen(V, ec, ipd, report=None):
    k = ipd / IPD_NORM; med = (IPD_NORM - EN_NORM) / 2 * k; lat = (EX_NORM - IPD_NORM) / 2 * k
    # round 2: one scale across the whole opening (corner to corner), so the almond keeps its shape; round 1 held the
    # pupil fixed and stretched the medial half twice over, which squared the opening into a box
    b_ = (med + lat) / (MED_NOW + LAT_NOW); a_ = -med + MED_NOW * b_
    f = PchipInterpolator([-ANCHOR_MED, -MED_NOW, LAT_NOW, ANCHOR_LAT], [-ANCHOR_MED, -med, lat, ANCHOR_LAT])
    rep_scale = (round(b_, 3), round(a_, 2))
    V = V.copy(); rep = dict(inner_target_mm=round(med, 2), outer_target_mm=round(lat, 2), scale_and_shift=rep_scale)
    for side in (1, -1):
        c = ec * [side, 1, 1]; D = V - c; x = D[:, 0] * side; y = D[:, 1]; z = D[:, 2]
        m = (x > -ANCHOR_MED) & (x < ANCHOR_LAT) & (np.abs(y) < Y_FADE[1]) & (z > Z_FRONT[0])
        w = (1 - ss(*Y_FADE, np.abs(y[m]))) * ss(*Z_FRONT, z[m]); x0 = x[m]; x1 = x0 + (f(x0) - x0) * w
        wd = w * (1 - ss(*Y_DEPTH, np.abs(y[m]))); dz = (zs(x1, y[m]) - zs(x0, y[m])) * wd
        V[m, 0] = c[0] + side * x1; V[m, 2] = V[m, 2] + dz
        rep['side %+d' % side] = dict(moved=int((np.abs(x1 - x0) > 0.01).sum()), across_mm_max=round(float(np.abs(x1 - x0).max()), 2), depth_mm_min=round(float(dz.min()), 2), depth_mm_max=round(float(dz.max()), 2))
    if report is not None: report.update(rep)
    return V


def main(src, out):
    import skull_landmarks as SL, tissue_sdf as TS
    b = dict(np.load(src)); L, _ = SL.landmarks(); _, ec = TS.eyeballs(L); rep = {}
    b['V'] = widen(b['V'], ec, 2 * ec[0], rep); print(rep)
    # flipped triangles: a fold, the sign of a bad map
    F = b['F']; V0 = np.load(src)['V']
    n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]]); n1 = np.cross(b['V'][F[:, 1]] - b['V'][F[:, 0]], b['V'][F[:, 2]] - b['V'][F[:, 0]])
    a0 = np.linalg.norm(n0, axis=1); a1 = np.linalg.norm(n1, axis=1); ok = a0 > 1e-12
    cosn = (n0 * n1).sum(1)[ok] / (a0[ok] * a1[ok] + 1e-18); st = a1[ok] / a0[ok]
    print('triangles turned over 90 deg: %d; over 45 deg: %d; area stretch p1 %.2f p99 %.2f max %.2f' % ((cosn < 0).sum(), (cosn < 0.707).sum(), np.percentile(st, 1), np.percentile(st, 99), st.max()))
    np.savez_compressed(out, **b)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
