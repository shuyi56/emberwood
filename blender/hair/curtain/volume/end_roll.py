"""v13: the round brush's roll on each layer's ends, the second bend of the S (John 2026-12-10: "Build it now").

    python3 blender/hair/curtain/volume/end_roll.py IN.npz OUT.npz [--cache DIR]

A hanging hair set on a brush is straight under its own weight and keeps the curl only near its free end: within
s = 1 / (kn w_bar C_bar) of the tip, w_bar = w / (B kn^3), C_bar = 2/3 (Miller, Lazarus, Audoly & Reis, "Shapes of a
Suspended Curly Hair", PRL 2014). For a hair (r 40 um, E 4 GPa: B 8e-9 N m^2; w 6.4e-5 N/m) set at RETAIN / R_BRUSH
(0.6 / 25.4 mm: a 2 in brush, ABP bouncy blowout; a heat set keeps 40-77 % of the former's curvature, Biophys J 2021)
that is ROLL_MM = 104 mm. Over it the curvature grows from 0 to kn at the tip (the tension falls to 0 there), a turn of
kn ROLL_MM / 2 = 70 deg; curtain.jpg's ends turn 40-90 deg.

Which way: on curtain.jpg (ref-curtain.measure.json, chin z 0, 0.56 mm/px) the upper layers' ends flick OUT (bang tip
z +54, flick +33, shoulder flick -64 mm, the widest points of the outline) and the long layers' ends curl IN to the
chest (tiers -119, -188, hem -263). So a strand whose tip ends above FLIP_Z_MM (-90, between the shoulder flick and
tier 1) is rolled out, away from the body's axis, and one below it is rolled in, the turn passing through 0 over
FLIP_BAND_MM. The bend is in the strand's own plane (its tangent and the horizontal out direction), so it is a planar
C, not a wave. Points that end up in the body are put back out to CLEAR_MM.
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'tools', 'solvers', 'hair')); sys.path.insert(0, os.path.join(ROOT, 'tools', 'hair'))
import hang_rods as HR  # noqa: E402
import stage_cache as SC  # noqa: E402
import blowout_hang as BH  # noqa: E402

R_BRUSH_MM, RETAIN = 25.4, 0.6
B_NM2, W_NPM, C_BAR = 8.0e-9, 6.4e-5, 2.0 / 3.0
KN = RETAIN / (R_BRUSH_MM * 1e-3)                                  # 1/m
ROLL_MM = 1e3 / (KN * (W_NPM / (B_NM2 * KN ** 3)) * C_BAR)         # 104 mm
FLIP_Z_MM, FLIP_BAND_MM = -90.0, 40.0
CLEAR_MM = 3.0
STEP_MM = 2.0


def roll(g, axis_y, sign):
    """g [n, 3] mm, evenly resampled; bend its last ROLL_MM by sign (+1 out, -1 in), curvature 0 -> KN at the tip."""
    seg = np.linalg.norm(np.diff(g, axis=0), axis=1); l = np.r_[0, np.cumsum(seg)]
    n = max(int(l[-1] / STEP_MM) + 1, 4); t_ = np.linspace(0, l[-1], n)
    p = np.stack([np.interp(t_, l, g[:, c]) for c in range(3)], 1); st = l[-1] / (n - 1)
    k0 = int(np.searchsorted(t_, l[-1] - ROLL_MM))
    if k0 < 2 or sign == 0.0:
        return p
    out = p.copy(); t = p[k0] - p[k0 - 1]; t /= np.linalg.norm(t)
    for i in range(k0 + 1, n):
        u = np.array([out[i - 1, 0], out[i - 1, 1] - axis_y, 0.0])
        if sign > 0:               # a flick never goes forward over the face: sideways, a little back (rolled "away
            u[1] = max(u[1], 0.3 * abs(u[0]))   # from your face", TYME / ipsy); v13 round 1 fanned the front flicks forward
        u /= np.linalg.norm(u) + 1e-12
        ax = np.cross(t, u * np.sign(sign)); na = np.linalg.norm(ax)
        if na > 1e-6:
            ax /= na; a = abs(sign) * (KN * 1e-3) * st * (t_[i] - t_[k0]) / ROLL_MM
            t = t * np.cos(a) + np.cross(ax, t) * np.sin(a) + ax * np.dot(ax, t) * (1 - np.cos(a))
        out[i] = out[i - 1] + t * st
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('--cache', default=None)
    a = ap.parse_args(); t0 = time.time()
    d = dict(np.load(a.src, allow_pickle=True)); G = d['guides'] * 1000.0
    hv = d['head_v'] / BH.M_PER_HH; bv = d['body_v'] / BH.M_PER_HH; bv = bv[bv[:, 2] < -0.12]
    sdf = SC.cached(a.cache, 'bh_sdf', [SC.arr_key(hv, bv), SC.fn_key(BH.make_sdf), BH.HANG['voxel_mm']], lambda: BH.make_sdf(hv, bv))
    axis_y = float(bv[:, 1].mean() * 219.0)
    out = np.full_like(G, np.nan); turns = []; signs = []
    for i in range(len(G)):
        g = G[i][np.isfinite(G[i]).all(1)]; m = len(g)
        u = np.clip((g[-1, 2] - FLIP_Z_MM) / FLIP_BAND_MM, -1, 1)      # +1 above the flip height (out), -1 below (in)
        sg = float(np.sign(u) * (abs(u) ** 2 * (3 - 2 * abs(u))))
        if g[-1, 2] > 120:                                             # ends still on the head (short top hair): no roll
            sg = 0.0
        p = roll(g, axis_y, sg)
        k_r = max(len(p) - int(ROLL_MM / STEP_MM) - 2, 1)
        for _ in range(12):                                            # out of the body, kept smooth
            p[k_r + 1:-1] = 0.5 * p[k_r + 1:-1] + 0.25 * (p[k_r:-2] + p[k_r + 2:])
            v, gr = HR._sample(sdf, p / 219.0); pen = np.maximum(CLEAR_MM / 219.0 - v, 0)
            gr = gr / np.maximum(np.linalg.norm(gr, axis=1, keepdims=True), 1e-9)
            pen[:max(len(p) - int(ROLL_MM / STEP_MM) - 2, 0)] = 0      # only the rolled part moves
            p = p + gr * pen[:, None] * 219.0
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; tt = np.linspace(0, l[-1], m)
        out[i, :m] = np.stack([np.interp(tt, l, p[:, c]) for c in range(3)], 1)
        e0 = p[-int(ROLL_MM / STEP_MM)] - p[-int(ROLL_MM / STEP_MM) - 1] if len(p) > ROLL_MM / STEP_MM + 2 else p[1] - p[0]
        e1 = p[-1] - p[-2]
        turns.append(np.degrees(np.arccos(np.clip(np.dot(e0, e1) / np.linalg.norm(e0) / np.linalg.norm(e1), -1, 1)))); signs.append(sg)
    d['guides'] = out / 1000.0; np.savez_compressed(a.out, **d)
    turns = np.array(turns); signs = np.array(signs)
    v, _ = HR._sample(sdf, (out[np.isfinite(out).all(2)]) / 219.0)
    v0, _ = HR._sample(sdf, (G[np.isfinite(G).all(2)]) / 219.0); print('inside before', int((v0 < 0).sum()), file=sys.stderr)
    print(json.dumps({'roll_mm': round(ROLL_MM, 1), 'out': int((signs > 0.5).sum()), 'in': int((signs < -0.5).sum()), 'between': int((np.abs(signs) <= 0.5).sum()),
                      'end_turn_deg_p25_50_75': np.round(np.percentile(turns[np.abs(signs) > 0.5], [25, 50, 75]), 1).tolist(),
                      'points_inside_body': int((v < 0).sum()), 'seconds': round(time.time() - t0, 1)}))


if __name__ == '__main__':
    main()
