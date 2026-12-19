#!/usr/bin/env python3
"""Eye shapes on the solved face, set by the lids' own parameters (John 2026-12-18: "Try different eye shapes warped
properly as parameterized by eyelids").

    python3 tools/solvers/face/eye_shape.py GEO.json OUT.json [key=value ...] [--cache DIR]

GEO.json is a solved face (mould_geo_final.json, or face_carve / nose_patch's geo.json), whose info carries the eye
frame (the ball's centre c and radius r, mm) and the outline parameters the eye was built from (info.params: mrd1,
mrd2, openW, enIn, enDown, exUp, peakUp, lowLo; lid_seat.FREE lists each with its source and range). key=value sets
new values; the rest are kept. Both eyes are moved, the second mirrored.

The lids are moved, not redrawn: the old opening and the new one are both lid_seat.outline() of their parameters, so
the change is exact where the eye was built, and the move is the difference between them:
  1. both outlines are sampled at the same lid parameter (lid_seat.outline's s along each lid), so each old margin
     point has its new place, and a move vector in the eye's front frame (x toward the ear, y up); the corners move
     as points, not along rays from the pupil (a radial move tore the outer corner when it rose);
  2. each point near the eye takes the move of its nearest old margin points (inverse distance squared over KNN of
     them, so it is smooth along the lid); inside the opening and over the tarsal plates (up to 10 mm above, 5 mm below
     the margin, narrowing to 2 mm at the corners: the plates face_solve.py holds with the lids) it moves in full, so
     the plate, its margin, the lashes' line and the fold over it move as one;
  3. past the plate the move fades out over FADE mm (smootherstep), so the skin between the lid and the brow, cheek,
     nose and temple stretches smoothly and nothing past it moves;
  4. depth: a point that slides across the ball keeps its height over the ball (radius r + lidThick), so the lid
     rides up or down the globe's curve instead of leaving it; the eyeball itself is not moved.
Stage cache: the mesh read in mm (keyed on the file); the move is a few vector operations and is not cached.
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lid_seat  # noqa: E402

K = 219.0 / 8.6       # mm per page unit
PLATE_UP, PLATE_LO, PLATE_CORNER = 10.0, 5.0, 2.0      # mm past the opening held to the margin's move (face_solve.py: 10 above, 5 below)
KNN = 12            # outline points the move is averaged over (inverse distance squared)
FADE = 10.0           # mm over which the move fades out past the plate (E: wide enough that the brow and cheek are not creased)
KEYS = ('mrd1', 'mrd2', 'openW', 'enIn', 'enDown', 'exUp', 'peakUp', 'lowLo')


def smoother(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * t * (t * (t * 6 - 15) + 10)


def load(geo, cache):
    key = hashlib.sha1(open(geo, 'rb').read()).hexdigest()[:16]
    f = os.path.join(cache, 'mesh_%s.npz' % key) if cache else None
    if f and os.path.exists(f):
        d = np.load(f, allow_pickle=True); return d['V'], json.loads(str(d['info'])), True
    G = json.load(open(geo)); V = np.array(G['nt']['v'], np.float64).reshape(-1, 3) * K
    if f: os.makedirs(cache, exist_ok=True); np.savez_compressed(f, V=V, info=json.dumps(G['info']))
    return V, G['info'], False


def outline_xy(pr, n=8):
    """the opening's outline as points in the eye's front frame, densified n times along the lid (the same lid
    parameter s for every parameter set, so point i of one outline and point i of another are the same place on the lid)"""
    a, r = lid_seat.outline(pr); a = np.radians(np.asarray(a)); P = np.c_[r * np.cos(a), r * np.sin(a)]
    P = np.r_[P, P[:1]]; f = np.linspace(0, len(P) - 1, (len(P) - 1) * n + 1)[:-1]
    i = np.minimum(f.astype(int), len(P) - 2); t = (f - i)[:, None]
    up = np.r_[np.ones(65), np.zeros(len(P) - 66)][np.minimum(i, len(P) - 2)]
    return P[i] * (1 - t) + P[i + 1] * t, up


def move(V, info, new):
    """every point near an eye moves by the margin's own move at the nearest places on the old outline (inverse
    distance over the KNN nearest, so the move is smooth along the lid and round the corners), fading with its
    distance from the margin past the plate"""
    from scipy.spatial import cKDTree
    pr0 = dict(info['params']); pr1 = dict(pr0, **new)
    c0 = np.array(info['c'], float); rb = float(info['r']) + float(pr0.get('lidThick', 1.84)); side0 = int(info['side'])
    O, upper = outline_xy(pr0); N, _ = outline_xy(pr1); D = N - O; tree = cKDTree(O)
    out = V.copy(); report = {}
    for side, c in ((side0, c0), (-side0, c0 * np.array([-1, 1, 1]))):
        q = V - c; near = (np.hypot(q[:, 0], q[:, 1]) < 40) & (q[:, 2] > -10)
        idx = np.where(near)[0]; xy = np.c_[side * q[idx, 0], q[idx, 1]]; qz = q[idx, 2]
        dist, j = tree.query(xy, k=KNN); wk = 1.0 / np.maximum(dist, 0.3) ** 2; wk /= wk.sum(1, keepdims=True)
        d = (D[j] * wk[:, :, None]).sum(1); u = (upper[j] * wk).sum(1); s = dist[:, 0]
        inside = np.hypot(*xy.T) < np.hypot(*O[j[:, 0]].T)
        up = np.clip(xy[:, 1] / np.maximum(np.hypot(*xy.T), 1e-6), -1, 1)      # (sine of the angle round the pupil)
        plate = PLATE_CORNER + (np.where(u > 0.5, PLATE_UP, PLATE_LO) - PLATE_CORNER) * np.abs(up) ** 0.5
        w = np.where(inside, 1.0, 1 - smoother(plate, plate + FADE, s))
        xn = xy + d * w[:, None]
        def zs(P):
            rr = np.minimum(np.hypot(P[:, 0], P[:, 1]), 0.97 * rb); return np.sqrt(rb * rb - rr * rr)
        zn = qz + w * (zs(xn) - zs(xy))
        out[idx, 0] = c[0] + side * xn[:, 0]; out[idx, 1] = c[1] + xn[:, 1]; out[idx, 2] = c[2] + zn
        dm = np.linalg.norm(out[idx] - V[idx], axis=1)
        report['side%+d' % side] = dict(moved=int((dm > 0.01).sum()), max_mm=round(float(dm.max()), 2))
    return out, pr1, report


def main(argv):
    args = [a for a in argv if '=' not in a and not a.startswith('--')]; cache = None
    if '--cache' in argv: cache = argv[argv.index('--cache') + 1]; args = [a for a in args if a != cache]
    geo, outp = args[:2]
    new = {k: float(v) for k, v in (a.split('=', 1) for a in argv if '=' in a)}
    bad = [k for k in new if k not in KEYS]
    if bad: sys.exit('unknown keys %s (use %s)' % (bad, ', '.join(KEYS)))
    t0 = time.time(); V, info, hit = load(geo, cache); t1 = time.time()
    V2, pr1, rep = move(V, info, new); t2 = time.time()
    G = json.load(open(geo)); G['nt']['v'] = (V2 / K).ravel().round(6).tolist()
    G['info']['params'] = pr1; G['info']['eye_shape'] = dict(new=new, report=rep)
    json.dump(G, open(outp, 'w'))
    print(json.dumps(dict(report=rep, params={k: pr1[k] for k in KEYS}, timings=dict(load=round(t1 - t0, 2), load_cached=hit, move=round(t2 - t1, 2), write=round(time.time() - t2, 2)))))


if __name__ == '__main__':
    main(sys.argv[1:])
