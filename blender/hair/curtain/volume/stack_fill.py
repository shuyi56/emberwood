"""Second pass of the stacked layers (v09c): bring the top of the stack to the photo's outline everywhere.

    python3 blender/hair/curtain/volume/stack_fill.py IN.npz OUT.npz [--radius 10] [--smooth 15]

smooth_sketch.py v09 stacks each hair at T * s / (d0 + s), d0 measured from the part. That reaches the outline T only
where hair from the part passes. Behind the part's end the flow starts at the crown, so the back came out 11-17 mm
thick (photo 28-34) with a dip at the crown. Here every guide point on the head is given its footprint (nearest scalp
point) and its height over the scalp; the outermost height among the points within RADIUS mm of the same footprint is
the local top of the stack, and each point's height is scaled by T(z) / local top, a factor smoothed over SMOOTH mm of
scalp and never below 1. Scaling inside a neighbourhood keeps the layer order (the hair on top stays on top) and only
fills the stack where it fell short. Below the ear (z 150 -> 120 mm) the factor fades to 1, so the fall is unchanged.
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from smooth_sketch import PHOTO_Z_MM, PHOTO_T_MM  # noqa: E402

FADE_Z_MM = (120.0, 150.0)
MAX_GAIN = 3.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--radius', type=float, default=10.0); ap.add_argument('--smooth', type=float, default=15.0)
    a = ap.parse_args(); t0 = time.time()
    d = dict(np.load(a.src, allow_pickle=True)); G = d['guides'] * 1000.0; V = d['head_v'] * 1000.0
    tree = cKDTree(V)
    ok = np.isfinite(G).all(2); P = G[ok]
    dist, fi = tree.query(P); foot = V[fi]
    on = (dist < 60) & (P[:, 2] > FADE_Z_MM[0])
    T = np.interp(P[:, 2], PHOTO_Z_MM, PHOTO_T_MM)
    # local top of the stack per footprint
    fu, inv = np.unique(fi[on], return_inverse=True); Vf = V[fu]
    hmax_f = np.zeros(len(fu)); np.maximum.at(hmax_f, inv, dist[on])
    ft = cKDTree(Vf); nb = ft.query_ball_point(Vf, a.radius)
    top = np.array([hmax_f[n].max() for n in nb])
    Tf = np.interp(Vf[:, 2], PHOTO_Z_MM, PHOTO_T_MM)
    gain = np.clip(Tf / np.maximum(top, 1.0), 1.0, MAX_GAIN)
    ns = ft.query_ball_point(Vf, a.smooth)
    gain = np.array([gain[n].mean() for n in ns])
    k = np.ones(len(P)); k[on] = gain[inv]
    w = np.clip((P[:, 2] - FADE_Z_MM[0]) / (FADE_Z_MM[1] - FADE_Z_MM[0]), 0, 1); w = w * w * (3 - 2 * w)
    k = 1 + (k - 1) * w
    Pn = foot + (P - foot) * k[:, None]
    # hair that hangs below the fade keeps its shape but moves with the point above it: carry the last on-head offset
    G2 = G.copy(); G2[ok] = Pn
    for i in range(len(G2)):
        m = ok[i]; g = G2[i][m]; g0 = G[i][m]
        off = g - g0; zz = g0[:, 2]
        below = zz <= FADE_Z_MM[0]
        if below.any() and (~below).any():
            last = np.where(~below)[0]; kb = np.where(below)[0]
            # first point below the fade: the offset from the last point above it is carried down the fall
            for j in kb:
                prev = last[last < j]
                if len(prev):
                    off[j] = off[prev[-1]]
            g = g0 + off
        G2[i][m] = g
    d['guides'] = G2 / 1000.0
    np.savez_compressed(a.out, **d)
    gi = gain - 1
    print(json.dumps({'points_on_head': int(on.sum()), 'gain_median': round(float(np.median(gain)), 2),
                      'gain_p90': round(float(np.percentile(gain, 90)), 2), 'share_raised': round(float((gi > 0.05).mean()), 3),
                      'seconds': round(time.time() - t0, 1)}))


if __name__ == '__main__':
    main()
