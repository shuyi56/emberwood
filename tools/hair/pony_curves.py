"""Curves for a ponytail's tail that follow the head's implied flow lines (John 2026-12-13: "give the pony tail slight
curves that follow the implied flow lines"; "of white": the white head lines).

    python3 tools/hair/pony_curves.py LINES SETTLED OUT_DIR [--gain G] [--fade-mm F] [--hold-mm H]

The head's lines do more than close on the band: each one swings round the axis on its way in (its bearing changes by
a median 17 deg, 33 p90, over the last 30 mm: the part, the ears' flow, the brushing even). A tail that hangs straight
down leaves that swing at the band. Here each tail strand carries on the swing it arrived with, as a continuation of
its own head line, not a drawn wave: its bearing round the bundle's axis keeps turning the way it was turning, by
GAIN times what it turned in the same arc length before the band (the point reflection of the head's swing through
the band: a smooth S, the same sense through the band), faded to nothing by FADE_MM so the tail ends hanging. A rotation about the
axis keeps every strand's distance from the axis and the strands' order round it: nothing crosses that did not (the
gauge checks it); the neck and back push it out where it would enter.
"""
import json
import sys
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'hair'))
MM = 1.0 / 219.0
import hang_rods as HR  # noqa: E402


def curves(lines, settled, gain=0.5, fade_mm=200.0, hold_mm=80.0, sdf=None, smooth=0.08):
    hold = np.load(lines)['hold']
    S = np.load(settled); X, n = S['X'].copy(), S['n']; o = np.r_[0, np.cumsum(n)]
    sg = []
    bands = []
    for i in range(len(n)):
        p = X[o[i]:o[i + 1]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        sg.append(s); bands.append(np.array([np.interp(hold[i], s, p[:, c]) for c in range(3)]))
    bands = np.array(bands); c0 = bands.mean(0)
    # the axis: the mean direction of the tail just under the band
    d = []
    for i in range(len(n)):
        p = X[o[i]:o[i + 1]]; s = sg[i]
        a_ = np.array([np.interp(hold[i] + 20 * MM, s, p[:, c]) for c in range(3)]); d.append(a_ - bands[i])
    ax = np.mean(d, axis=0); ax /= np.linalg.norm(ax)
    e1 = np.cross(ax, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)

    def bearing(P):
        R = P - c0
        return np.arctan2(R @ e2, R @ e1)
    moved = 0.0; thetas = []
    u = np.arange(0, hold_mm + 1e-6, 2.5) * MM
    SW = np.zeros((len(n), len(u)))
    for i in range(len(n)):
        p = X[o[i]:o[i + 1]]; bb = bearing(bands[i][None])[0]
        ph = np.array([[np.interp(hold[i] - t, sg[i], p[:, c]) for c in range(3)] for t in u])
        SW[i] = (bb - bearing(ph) + np.pi) % (2 * np.pi) - np.pi                # the swing it arrived with, per arc length
    # Each strand's own swing differs from its neighbour's by tens of degrees (round 1: gain 0.25 and 0.5 crossed the
    # strands). The implied flow is what the lines do TOGETHER: the swing is smoothed across the strands in order of
    # their bearing at the band, over `smooth` of them (a share), so neighbours turn alike and none cross.
    if smooth > 0:
        from scipy.ndimage import gaussian_filter1d
        order = np.argsort(bearing(bands))
        SW[order] = gaussian_filter1d(SW[order], smooth * len(n), axis=0, mode='wrap')
    for i in range(len(n)):
        p = X[o[i]:o[i + 1]].copy(); s = sg[i]; sw = SW[i]
        tt = s - hold[i]
        th = np.zeros(len(p)); m = tt > 0
        th[m] = gain * np.interp(tt[m], u, sw, right=sw[-1])
        w = np.clip(1 - (tt - 0) / (fade_mm * MM), 0, 1); w = w * w * (3 - 2 * w)
        th *= w * np.clip(tt / (10 * MM), 0, 1)                                # (zero at the band: position and slope kept)
        R = p - c0; Rp = R - np.outer(R @ ax, ax); Ra = np.outer(R @ ax, ax)
        k = np.cross(ax, Rp)
        Rr = Rp * np.cos(th)[:, None] + k * np.sin(th)[:, None] + Ra
        Q = c0 + Rr
        if sdf is not None:           # (the neck and back push it out: a rotation about the axis can turn a strand into them)
            tail = tt > 0
            for _ in range(40):
                dd, gg = HR._sample(sdf, Q[tail]); gg = gg / np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-9)
                pen = np.maximum(1.5 * MM - dd, 0)
                if pen.max() < 0.02 * MM:
                    break
                Q[tail] += gg * pen[:, None]
            # keep each segment its drawn length (the push and the rotation stretch it a little)
            seg0 = np.linalg.norm(np.diff(p, axis=0), axis=1)
            for k in range(np.argmax(tail), len(Q)):
                dq = Q[k] - Q[k - 1]; Q[k] = Q[k - 1] + dq / max(np.linalg.norm(dq), 1e-12) * seg0[k - 1]
        X[o[i]:o[i + 1]] = Q
        thetas.append(np.degrees(th.max() if abs(th.max()) > abs(th.min()) else th.min()))
        moved = max(moved, np.linalg.norm(X[o[i]:o[i + 1]] - p, axis=1).max() / MM)
    return X, dict(max_move_mm=round(float(moved), 1), swing_deg_p50_p90=[round(float(v), 1) for v in np.percentile(np.abs(thetas), [50, 90])],
                   axis=ax.tolist())


if __name__ == '__main__':
    a = sys.argv[1:]
    g = float(a[a.index('--gain') + 1]) if '--gain' in a else 0.5
    f = float(a[a.index('--fade-mm') + 1]) if '--fade-mm' in a else 200.0
    h = float(a[a.index('--hold-mm') + 1]) if '--hold-mm' in a else 80.0
    import glob, pickle
    cache = a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lp/ph-cache'
    sdf = pickle.load(open(glob.glob(os.path.join(cache, 'bodysdf*'))[0], 'rb'))
    sm = float(a[a.index('--smooth') + 1]) if '--smooth' in a else 0.08
    X, rep = curves(a[0], a[1], g, f, h, sdf, sm)
    S = np.load(a[1]); os.makedirs(a[2], exist_ok=True)
    np.savez_compressed(os.path.join(a[2], 'settled.npz'), X=X, X0=S['X0'], n=S['n'])
    print(json.dumps(rep))
