#!/usr/bin/env python3
"""Eye depth gauge: how deep the eyeball sits in the face, against published soft-tissue numbers.

    python3 eye_depth_gauge.py HEAD.json EYES.json [--json OUT.json]

HEAD.json: {v: [x, y, z, ...], f: [...]} in scene units (x across, y up, z forward), as tools/face-creator dumps the head.
EYES.json: the eye meshes dumped the same way ({items: [{kids: [{v, f}]}]}); the first 6050 vertices of each are the globe.
Lengths are reported in mm (scene units x 219 / 8.6).

What it measures, on the x > 0 eye, from the cornea's apex:
  brow        the most forward skin 8 to 28 mm above the globe's centre, over the pupil.   Source: 10 mm in front of the cornea
  under-eye   the skin 17 mm below the centre, over the pupil (the infraorbital rim).      Source: 3 mm behind the cornea
              (Yaremchuk, Infraorbital rim, Plastic Surgery Key)
  outer rim   the skin 20 and 22 mm lateral of the centre at its height.                   Source: 15.4 mm behind (Hertel, bony rim,
              white women; normal 12 to 21; EyeWiki, Exophthalmometry)
  globe       sphere fitted to the sclera.                                                  Source: 24.2 mm across (Bekerman 2014)
'depth error' is the mean of the brow and under-eye errors: positive = the eye sits too deep. Flag: over 1 mm.
"""
import json, sys, numpy as np
from scipy.optimize import least_squares
K = 219 / 8.6
def sec(V, F, axis, val, lo, hi, other, bin=0.25):
    a = V[F][:, :, axis] - val; s = np.sign(a); m = (s.min(1) < 0) & (s.max(1) >= 0); T = V[F[m]]; A = a[m]; pts = []
    for i in range(3):
        j = (i + 1) % 3; ok = A[:, i] * A[:, j] < 0; f = A[ok, i] / (A[ok, i] - A[ok, j]); pts.append(T[ok, i] + f[:, None] * (T[ok, j] - T[ok, i]))
    P = np.vstack(pts); P = P[(P[:, other] > lo) & (P[:, other] < hi)]; b = np.round((P[:, other] - lo) / bin).astype(int); n = int((hi - lo) / bin) + 2; z = np.full(n, np.nan)
    for k, zz in zip(b, P[:, 2]):
        if not z[k] >= zz: z[k] = zz
    t = lo + bin * np.arange(n); ok = ~np.isnan(z); return t[ok], z[ok]
def gauge(head, eyes):
    W = json.load(open(head)); V = np.array(W['v'], float).reshape(-1, 3) * K; F = np.array(W['f']).reshape(-1, 3)
    E = json.load(open(eyes)); ev = [np.array(it['kids'][0]['v'], float).reshape(-1, 3) * K for it in E['items']]
    g = [e for e in ev if e[:6050, 0].mean() > 0][0][:6050]; apex = g[np.argmax(g[:, 2])]
    m = np.hypot(g[:, 0] - apex[0], g[:, 1] - apex[1]) > 7.0; fit = least_squares(lambda p: np.linalg.norm(g[m] - p[:3], axis=1) - p[3], [apex[0], apex[1], apex[2] - 12, 12]).x
    cx, cy = fit[0], fit[1]; F = F[(V[F][:, :, 2] > 30).all(1) & (np.abs(V[F][:, :, 0] - cx).max(1) < 60)]
    y, z = sec(V, F, 0, cx, cy - 30, cy + 45, 1); mb = (y > cy + 8) & (y < cy + 28); brow = z[mb].max() - apex[2]; crest = y[mb][np.argmax(z[mb])] - cy; under = apex[2] - np.interp(cy - 17, y, z)
    x, zz = sec(V, F, 1, cy, cx + 10, cx + 34, 0); rim = (apex[2] - np.interp([cx + 20, cx + 22], x, zz)).tolist()
    r = dict(globe_diameter=2 * fit[3], cornea_bulge=apex[2] - (fit[2] + fit[3]), brow_ahead=brow, brow_crest_above=crest, under_eye_behind=under, outer_rim_behind=rim)
    r['depth_error'] = 0.5 * ((brow - 10.0) + (3.0 - under)); r['flag'] = bool(abs(r['depth_error']) > 1.0); return r
if __name__ == '__main__':
    r = gauge(sys.argv[1], sys.argv[2])
    print('globe %.1f mm across (24.2) | brow %.1f mm in front of the cornea (10), crest %.1f above the centre | under-eye %.1f behind (3) | outer rim %.1f to %.1f behind (15.4, normal 12 to 21) | depth error %+.1f mm%s' % (r['globe_diameter'], r['brow_ahead'], r['brow_crest_above'], r['under_eye_behind'], r['outer_rim_behind'][0], r['outer_rim_behind'][1], r['depth_error'], '  FLAG' if r['flag'] else ''))
    if '--json' in sys.argv: json.dump(r, open(sys.argv[sys.argv.index('--json') + 1], 'w'))
