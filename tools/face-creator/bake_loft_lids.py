#!/usr/bin/env python3
"""EXPERIMENTAL.
Point-by-point moves of the solved head onto Loft tore the margin (744); Loft's radial move threw flaps at the inner
corner, where one ray from the eye's centre crosses several skin layers (745). Next: mesh Loft's field directly.

The lids with real margins baked into the solved head the page draws (John 2026-12-18: "the real problem is you built
right a long time ago and never rendered it", "you had the margins").

The lids were built twice before and only ever ray traced: eye_lids.Lids (each margin a 2 mm strip square to the ball,
Entokey, Anatomy of the Eyelids; the lash line on its front edge) and eye_face.Loft, which sets those lids into the
creator's own skin (the lid's edge on the ball, the skin lofted from it out into the creator's). The accepted face solve
left its lid edge standing 1.0 to 1.9 mm off the ball (eye_face's gauge, first skin over the eye, 1.5 to 1.7 mm at the
pupil), a rounded rim that the page draws as a pink band under the lashes.

Here each eye's Loft is built on the solved head itself, with the solved opening's own outline (corners, peaks, heights
over the pupil: the accepted opening is kept), and every head point near the lids takes Loft's own move of the skin,
along the ray from the eye's centre (so the mesh keeps its topology and cannot tear).

    python3 bake_loft_lids.py SOLVED_GEO.json OUT_GEO.json [--cache DIR]

Stages: Loft's own (frame, grid, opening, maps, grid: cached by eye_face on their inputs); the move is seconds.
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'solvers', 'face')]
import eye_face, eye_trace      # noqa: E402

BAKE = dict(
    keep_opening=False,  # True: Loft's outline from the solved opening's gauges. Mixing those gauges (the eyeball seen, the lids
                       # leaving the ball) set the inner corner wrong and the nasal lid came down over the white; Loft's own
                       # landmarks (the cohort it was built to, LOFT) are the lids in John's iris render
    reach=22.0,        # mm from the eye's centre that the lids may change the skin (Loft's blend runs out by 7 mm from the edge)
    join=[0.97, 0.995],  # PROVISIONAL: Loft's blend weight below which the head's triangles go, and up to which Loft's are kept
    step=2,            # marching cubes step in voxels: 0.3 mm on Loft's 0.15 mm grid, under the margin's 0.6 mm lip radius
    open=-0.3,         # PROVISIONAL: mm outside the opening's outline on Loft's chart that its lid surface starts
    clear=-0.2,        # mm off the eyeball's surface that Loft's triangles must lie (its field's inside reaches into the ball)
)


def bake(geo, out, cache, P=BAKE):
    t0 = time.time(); d = json.load(open(geo)); V = np.array(d['nt']['v'], float).reshape(-1, 3); F = np.array(d['nt']['f']).reshape(-1, 3)
    Fk = F.copy()
    E, G = eye_trace.EYE, eye_trace.geometry(eye_trace.EYE); report = {}
    for eye in (0, 1):
        face = eye_face.Face(geo, os.path.join(cache, 'eye%d' % eye), dict(eye=eye))
        op = face.gauges(E, G)['front']
        # the opening as the solved face has it (front view, eye frame, nose on +x): its corners where the eyeball stops
        # being seen, the corners' depth where the lids leave the ball, the peaks and the heights over the pupil.
        # Loft then rebuilds only the lid's edge (on the ball) and its 2 mm margin, not the accepted outline.
        g0 = face.gauges(E, G); xt, xn = op['eyeball_seen_x_mm']; yt, yn = op['temporal_end_y_mm'], op['nasal_end_y_mm']; fis = xn - xt
        ou = yt - yn; lb = -yn - ou * xn / fis
        Lp = dict(fissure=fis, nasal_share=xn / fis, line_below=lb, outer_up=ou, inner_z=g0['lids_leave_ball_nasal'][2], outer_z=g0['outer_corner_ahead_of_centre_mm'],
                  peak_x=g0['upper_peak_x_mm'], low_x=g0['lower_low_x_mm'], mrd1=op['mrd1_mm'], mrd2=op['mrd2_mm'])
        L = eye_face.Loft(geo, E, G, os.path.join(cache, 'eye%d' % eye), dict(eye=eye), Lp if P['keep_opening'] else None)
        fr = L.frame; c = np.array(fr['centre']); s = fr['mm_per_unit']; flip = np.array([1.0 if c[0] < 0 else -1.0, 1, 1])
        p = (V - c) * s * flip
        # (moving the solved head's own points onto Loft failed twice, rejections 744 and 745: the triangles cannot
        # follow a field. So the lids are new triangles cut from Loft's field itself, marching cubes, John 2026-12-18
        # "Mesh the built lids". Loft's zone is where its skin is not yet the creator's: the blend weight w < 1 on its
        # chart round the eye. The solved head's triangles there are dropped, Loft's kept, with a thin overlap at JOIN so
        # no crack opens between them; Loft's surface inside the eyeball, behind it, or off its chart is dropped.)
        from scipy.ndimage import map_coordinates
        from skimage import measure
        m = L.m; st = m['az'][1] - m['az'][0]
        def chart(q, *keys):
            r = np.linalg.norm(q, axis=1) + 1e-9; a = np.arctan2(q[:, 0], q[:, 2]); e = np.arcsin(np.clip(q[:, 1] / r, -1, 1))
            cc = np.stack([(e - m['el'][0]) / st, (a - m['az'][0]) / st]); edge = np.minimum(m['az'][-1] - np.abs(a), m['el'][-1] - np.abs(e))
            on = (edge > 0) & (q[:, 2] > -6) & (r < P['reach'])
            return [r, on] + [map_coordinates(m[k], cc, order=1, mode='nearest') for k in keys]
        # the head's triangles in Loft's zone go
        cen = p[Fk].mean(1); r_, on, w_ = chart(cen, 'w'); drop = on & (w_ < P['join'][0])
        # Loft's own surface, cut from its field on a sub-box round the zone
        ext = np.ceil(P['reach'] / L.h).astype(int); c0 = np.clip(np.round(-L.lo / L.h).astype(int) - ext, 0, None); c1 = np.minimum(np.round(-L.lo / L.h).astype(int) + ext, np.array(L.sdf.shape) - 1)
        sub = L.soft[c0[0]:c1[0], c0[1]:c1[1], c0[2]:c1[2]]      # (the field smoothed over a voxel: the raw grid cut in steps)
        mv, mf, _, _ = measure.marching_cubes(sub, 0.0, step_size=P['step'], gradient_direction='descent')      # (winding checked: front triangles face forward)
        mv = L.lo + (mv + c0) * L.h
        r2, on2, w2, er2, s2, mat2 = chart(mv[mf].mean(1), 'w', 'er', 's', 'mat')
        keep = on2 & (w2 < P['join'][1]) & (r2 > er2 + P['clear']) & ((s2 > P['open']) | (np.round(mat2) == 3))      # (in the opening only the caruncle: the floor Loft lays over the white is the tracer's, at the eye's own surface, and covers the page's eye)
        mf = mf[keep]; u = np.unique(mf); remap = -np.ones(len(mv), int); remap[u] = np.arange(len(u)); mv, mf = mv[u], remap[mf]
        Fk = Fk[~drop]; base = len(V); V = np.concatenate([V, mv / s * flip + c]); p = np.concatenate([p, mv]); Fk = np.concatenate([Fk, mf + base])
        if flip[0] < 0: Fk[-len(mf):] = Fk[-len(mf):][:, ::-1]      # (the mirror turns the triangles' winding)
        idx = np.arange(base, len(V)); moved = np.zeros(1)
        print('eye', eye, 'head triangles dropped', int(drop.sum()), 'lid triangles added', len(mf), 'points', len(mv))
        report['eye%d' % eye] = dict(opening_kept=Lp, lid_points_added=int(len(idx)),
                                     loft=L.gauges(E, G))
    d['nt']['v'] = V.ravel().round(7).tolist(); d['nt']['f'] = Fk.ravel().tolist(); d['info'] = dict(d.get('info') or {}, loft_lids=dict(BAKE=P, report={k: {kk: vv for kk, vv in v.items() if kk != 'loft'} for k, v in report.items()}))
    json.dump(d, open(out, 'w')); json.dump(report, open(os.path.splitext(out)[0] + '-report.json', 'w'), indent=1, default=float)
    print('wrote', out, '%.0f s' % (time.time() - t0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('geo'); ap.add_argument('out'); ap.add_argument('--cache', default=None)
    a = ap.parse_args(); bake(a.geo, a.out, a.cache or os.path.join(os.path.dirname(os.path.abspath(a.out)), 'loft-cache'))
