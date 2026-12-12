#!/usr/bin/env python3
"""Eye seating against Blender (John 2026-12-12: "fix the eye seating, blender is correct"). For the guide head
(guide_face.npz, skull frame) and the eyeball the creator now gets (tools/face-creator/blender_head.blender_eye):
1. lid penetration: rays from Blender's eye centre to every front eye point; an odd number of skin crossings before
   the point means the ball passes through a lid (must be 0);
2. the opening in front projection at the pupil and 4 mm either side: upper and lower lid heights from the pupil and
   how far down the opening the pupil sits.
    python3 tools/gauges/face/eye_seat.py GUIDE_FACE.npz
"""
import os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')
sys.path[:0] = [os.path.join(ROOT, 'tools', 'face-creator'), os.path.join(ROOT, 'blender', 'face')]
import blender_head as BH, skull_landmarks as SL, tissue_sdf as TS


def tri_hits(T, o, d):
    """distances along the ray o + t d to every triangle of T it crosses (Moller-Trumbore)"""
    A, e1, e2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; h = np.cross(d, e2); a = (e1 * h).sum(1); ok = np.abs(a) > 1e-12
    f = 1 / np.where(ok, a, 1); s = o - A; u = f * (s * h).sum(1); q = np.cross(s, e1); v = f * (q @ d); t = f * (e2 * q).sum(1)
    return t[ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)]


def main(npz):
    L, _ = SL.landmarks(); _, c = TS.eyeballs(L); b = np.load(npz); V, F, E = b['V'], b['F'], b['eyeV']; n = len(E) // 2
    c = c * [np.sign(E[:n, 0].mean()), 1, 1]      # (the first eye's side)
    near = np.isin(F, np.nonzero(np.linalg.norm(V - c, axis=1) < 30)[0]).any(1); T = V[F[near]]
    for nm, P in (('guide ball', E[:n]), ('Blender ball', BH.blender_eye(E[:n]))):
        C = c; D = P - C; Ln = np.linalg.norm(D, axis=1); D /= Ln[:, None]; fr = np.nonzero(D[:, 2] > 0.3)[0]
        cnt = np.array([(tri_hits(T, C, D[k]) < Ln[k]).sum() for k in fr]); dep = []
        for k, m in zip(fr, cnt):
            if m: t = tri_hits(T, C, D[k]); dep.append(Ln[k] - t[t < Ln[k]].min())
        dep = np.array(dep) if dep else np.zeros(1)
        print('%-12s front points %d: inside the lid lining %d, into the lid by p50 %.2f p95 %.2f max %.2f mm, out through the lid front %d'
              % (nm, len(fr), (cnt == 1).sum(), np.median(dep), np.percentile(dep, 95), dep.max(), (cnt >= 2).sum()))
    r = 12.1
    for dx in (-4, 0, 4):
        ys = np.arange(c[1] - 12, c[1] + 12, 0.05); x = c[0] + dx; vis = []
        for y in ys:
            q = r * r - dx * dx - (y - c[1]) ** 2; ez = c[2] + np.sqrt(q) if q > 0 else -1e9
            t = tri_hits(T, np.array([x, y, 200.0]), np.array([0, 0, -1.0])); sz = 200 - t.min() if len(t) else -1e9
            vis.append(ez > sz)
        yy = ys[np.array(vis)]
        print('x %+d mm from the pupil: upper lid %+.2f, lower lid %+.2f mm, opening %.2f mm, pupil %.0f%% down' % (dx, yy.max() - c[1], yy.min() - c[1], yy.max() - yy.min(), 100 * (yy.max() - c[1]) / (yy.max() - yy.min())))


if __name__ == '__main__':
    main(sys.argv[1])
