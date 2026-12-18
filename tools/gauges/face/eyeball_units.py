#!/usr/bin/env python3
"""The face measured in eyeball diameters: every reading as a multiple of the globe, against its source.

    python3 tools/gauges/face/eyeball_units.py GEO.json [OUT.json] [--mesh nt|head]

GEO.json is tools/face-creator/dump-geo.cjs's dump. The adult globe is 24.2 mm across and hardly varies (Bekerman
2014), so it is the face's fixed unit D; each landmark distance is given in mm and in D beside the source's.

Sources: HOW = Howells' craniometric means, 153 European women (blender/face/skull_landmarks.py HOWELLS; bone);
YAR = Yaremchuk, brow 10 mm ahead of the cornea and under-eye 3 mm behind; STEPHAN = the globe 1 to 2 mm nearer
the roof and the lateral wall (Stephan and Davidson 2008); PHOTO = this project's adult eye reference.
Bone readings are compared with skin only where the note says how. The corners of the eye, the outer rim and the
roof's turn are read by eye_measure.cjs, eye_depth_gauge.py and brow_rim_cuts.py: this file does not repeat them.
"""
import json
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'solvers', 'face'))
import lid_seat as LS  # noqa: E402

D_SRC = 24.2
HOW = dict(OBH=32.7, OBB=38.8, DKB=21.1, EKB=95.1, ZYB=125.4, NLH=48.6, NLB=24.6, NPH=63.7, FMB=94.8)


def front(mesh, n, o, axis_out, axis_run, lo, hi, step=0.25):
    """the skin's outermost reading along axis_out for each step along axis_run, in the plane (n, o)"""
    segs = trimesh.intersections.mesh_plane(mesh, n, o)
    run = np.arange(lo, hi, step); env = np.full(len(run), np.nan)
    for a, b in segs:
        r0, r1 = sorted((a[axis_run], b[axis_run])); m = (run >= r0) & (run <= r1)
        if m.any():
            t = (run[m] - a[axis_run]) / ((b[axis_run] - a[axis_run]) or 1); env[m] = np.fmax(env[m], a[axis_out] + t * (b[axis_out] - a[axis_out]))
    return run, env


def measure(geo, mesh='nt'):
    d = json.load(open(geo)); V = np.array(d[mesh]['v'], float).reshape(-1, 3) * LS.K; F = np.array(d[mesh]['f']).reshape(-1, 3)
    skin = trimesh.Trimesh(V, F, process=False); balls = []
    for e in d['eyes']:
        E = np.array(e['v'], float).reshape(-1, 3) * LS.K; c, r = LS.fit_ball(E); balls.append((c, r, E[:, 2].max()))
    balls.sort(key=lambda b: b[0][0]); (cl, rl, al), (cr, rr, ar) = balls; c, r, apex = cr, rr, ar; D = 2 * r
    R = {}
    R['globe across'] = (D, D_SRC, 'Bekerman 2014')
    R['eye centre to eye centre'] = (cr[0] - cl[0], HOW['DKB'] + HOW['OBB'] + 2 * 1.5, 'HOW DKB + OBB, globe 1.5 mm lateral of the orbit\'s middle (STEPHAN); bone-derived')
    # sagittal profile through the pupil
    ys, zs = front(skin, [1, 0, 0], c, 2, 1, c[1] - 40, c[1] + 40)
    up = (ys > c[1] + 8) & (ys < c[1] + 24); ib = np.nanargmax(np.where(up, zs, -1e9)); R['brow ahead of the cornea'] = (zs[ib] - apex, 10.0, 'YAR')
    R['brow apex above the eye centre'] = (ys[ib] - c[1], None, '')
    lo = np.argmin(np.abs(ys - (c[1] - 12))); R['under-eye behind the cornea (12 mm below the pupil)'] = (apex - zs[lo], 3.0, 'YAR')
    # midline profile
    ym, zm = front(skin, [1, 0, 0], [0, 0, 0], 2, 1, V[:, 1].min(), V[:, 1].max())
    nose = (ym > c[1] - 60) & (ym < c[1] + 5); ip = np.nanargmax(np.where(nose, zm, -1e9)); prn = (ym[ip], zm[ip])
    nb = (ym > prn[0] + 15) & (ym < c[1] + 25); ina = np.nanargmin(np.where(nb, zm, 1e9)); nas = (ym[ina], zm[ina])
    sb = (ym < prn[0]) & (ym > prn[0] - 22); g = np.gradient(zm, ym); isn = np.nanargmin(np.where(sb, zm, 1e9)); sn = (ym[isn], zm[isn])
    R['nasion to under the nose'] = (nas[0] - sn[0], HOW['NLH'], 'HOW NLH, bone: nasion to the aperture\'s lower edge; skin reads about the same')
    R['nasion above the eye centre'] = (nas[0] - c[1], None, '')
    R['nose tip ahead of the cornea'] = (prn[1] - apex, None, '')
    R['nasion behind the cornea'] = (apex - nas[1], None, '')
    band = (V[:, 1] > c[1] - 30) & (V[:, 1] < c[1] - 5) & (V[:, 2] > c[2] - 70); R['face width at the cheekbones'] = (2 * np.abs(V[band, 0]).max(), HOW['ZYB'], 'HOW ZYB, bone: skin is wider by the cheek\'s soft tissue')
    return R, D


def main(a):
    mesh = a[a.index('--mesh') + 1] if '--mesh' in a else 'nt'; R, D = measure(a[0], mesh)
    print('%-58s %8s %6s   %8s %6s   %6s' % ('reading (D = globe %.1f mm)' % D, 'model mm', 'in D', 'source', 'in D', 'gap mm'))
    for k, (m, s, note) in R.items():
        print('%-58s %8.1f %6.2f   %8s %6s   %6s   %s' % (k, m, m / D, '%.1f' % s if s else '', '%.2f' % (s / D_SRC) if s else '', '%+.1f' % (m - s) if s else '', note))
    if len(a) > 1 and not a[1].startswith('--'):
        json.dump({k: dict(model=float(m), source=s, note=n) for k, (m, s, n) in R.items()}, open(a[1], 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
