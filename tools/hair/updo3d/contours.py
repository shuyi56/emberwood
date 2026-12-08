"""Section cuts of the updo's strands: contours.py HEAD RUN_DIR BUILD_JSON OUT.png

Horizontal cuts at five heights (the hair's outer edge against the skin, by angle round the head), and two cuts through
the bun's ball along the wrap's pole. Writes OUT.png and OUT.json: per cut the hair's depth over the skin (median,
max), the largest step between neighbouring 5 degree bins (a ledge), and for the bun the outline's radius about the
ball's centre by polar angle (round: constant; a drum or a knob standing out shows as a step).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import scalp_field as SF  # noqa: E402
import updo3d as U  # noqa: E402

HEIGHTS = (0.92, 0.75, 0.55, 0.35, 0.22)
SLAB_MM = 2.5


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    head, run, build, out = sys.argv[1:5]
    cloud = SF.load_head(head)
    surf = U.nape_surface(cloud, os.environ.get('UPDO_CACHE'))
    d = np.load(os.path.join(run, 'strands.npz'))
    P = d['paths'].reshape(-1, 3).astype(float)
    B = json.load(open(build))
    G = np.array(B['places']['G']); stand = np.array(B['places']['axis']); info = B['bun']
    Cb = G + stand * info['zc'] * U.MM
    pole = U.unit(np.array(U.BUN_POLE))
    e1 = U.unit(np.array([0, 0, -1.0]) + pole * pole[2]); e2 = np.cross(pole, e1)
    fig, ax = plt.subplots(2, 5, figsize=(22, 9))
    rep = {}
    for k, z in enumerate(HEIGHTS):
        m = np.abs(P[:, 2] - z) < SLAB_MM * U.MM
        th = np.linspace(-np.pi, np.pi, 361)
        skin = np.array([SF.on_skin_at(surf, t, z) for t in th])
        a = ax[0, k]
        a.plot(skin[:, 0] * U.HH_MM, skin[:, 1] * U.HH_MM, 'k-', lw=1)
        a.plot(P[m, 0] * U.HH_MM, P[m, 1] * U.HH_MM, ',', color='#b03030')
        a.set_aspect('equal'); a.invert_yaxis(); a.set_title('z = %.2f HH (face up)' % z)
        # the hair's outer radius by angle against the skin's
        pt = np.arctan2(P[m, 0] - SF.AXIS[0], -(P[m, 1] - SF.AXIS[1]))
        pr = np.hypot(P[m, 0] - SF.AXIS[0], P[m, 1] - SF.AXIS[1])
        far = np.linalg.norm(P[m] - Cb, axis=1) > 1.25 * info['Rs'] * U.MM          # leave the bun out of the cap's cut
        bins = np.floor((pt + np.pi) / np.radians(5)).astype(int)
        depth = np.full(72, np.nan)
        sr = np.hypot(skin[:, 0] - SF.AXIS[0], skin[:, 1] - SF.AXIS[1])
        for b in range(72):
            s = (bins == b) & far
            if s.sum() > 3:
                depth[b] = (np.percentile(pr[s], 98) - np.interp(-np.pi + np.radians(5 * b + 2.5), th, sr)) * U.HH_MM
        ok = np.isfinite(depth)
        step = np.abs(np.diff(depth))
        rep['z%.2f' % z] = dict(covered_deg=int(ok.sum() * 5), depth_mm_median=round(float(np.nanmedian(depth)), 1) if ok.any() else None,
                                depth_mm_max=round(float(np.nanmax(depth)), 1) if ok.any() else None,
                                ledge_mm=round(float(np.nanmax(step)), 1) if np.isfinite(step).any() else None)
    for k, (ea, name) in enumerate(((e1, 'pole / down'), (e2, 'pole / across'))):
        nrm = np.cross(pole, ea)
        q = P - Cb
        m = (np.abs(q @ nrm) < SLAB_MM * U.MM) & (np.linalg.norm(q, axis=1) < 1.6 * info['Rs'] * U.MM)
        u, v = q[m] @ ea * U.HH_MM, q[m] @ pole * U.HH_MM
        a = ax[1, k]
        a.plot(u, v, ',', color='#b03030')
        t = np.linspace(0, 2 * np.pi, 200)
        a.plot(info['Rs'] * np.cos(t), info['Rs'] * np.sin(t), 'k:', lw=0.8)
        a.set_aspect('equal'); a.set_title('bun cut, %s (pole up)' % name)
        ang = np.degrees(np.arctan2(np.abs(u), v)); rad = np.hypot(u, v)
        prof = [round(float(np.percentile(rad[(ang >= lo) & (ang < lo + 15)], 98)), 1) if ((ang >= lo) & (ang < lo + 15)).sum() > 5 else None
                for lo in range(0, 150, 15)]
        rep['bun_' + name.split(' / ')[1]] = dict(outline_radius_mm_by_15deg_from_pole=prof, ball_mm=round(info['Rs'], 1))
    # silhouettes: side (y, z) and back (x, z)
    for k, (i0, name) in enumerate(((1, 'side (back to the right)'), (0, 'back'))):
        a = ax[1, 2 + k]
        a.plot(P[::7, i0] * U.HH_MM, P[::7, 2] * U.HH_MM, ',', color='#303030')
        a.set_aspect('equal'); a.set_title('silhouette, ' + name)
    ax[1, 4].axis('off')
    ax[1, 4].text(0, 0.95, json.dumps(rep, indent=1)[:1800], va='top', fontsize=6, family='monospace')
    fig.tight_layout(); fig.savefig(out, dpi=80)
    json.dump(rep, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
