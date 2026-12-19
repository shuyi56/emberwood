"""The bodice's front net and the lapel on each local pose (EXPERIMENTAL).

For each pose written by pose_local.py (rest, arms-fwd, arms-up): the posed body's trunk measured again
(repattern.measure_trunk), the corseted shell rebuilt on it (repattern.build_shell, with the landmarks carried from the
rest body by vertex: the bust apex and the shoulder point are skin points, so they move with the skin; the armpit's
height moves with the skin under it), the front's fishnet marched from centre front and the waist (fishnet.py), and the
lapel's landing rows measured with the posed arm as the sleeve (lapel_net.py). Read: how the pose changes the front's
shear, where it jams, and the length each lapel row needs.

Run: python3 tools/solvers/cloth/poses_chain.py REPATTERN_OUT POSES_DIR OUT   (stages cached per pose)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repattern as RP  # noqa: E402
import fishnet as FN  # noqa: E402
import lapel_net as LN  # noqa: E402

POSES = ('rest', 'arms-fwd', 'arms-up')


def carried_landmarks(V0, P, L0):
    """The rest landmarks moved with the skin (nearest rest vertex)."""
    out = dict(L0)
    for k in ('apex', 'shoulder'):
        i = int(np.argmin(np.linalg.norm(V0 - np.asarray(L0[k]), axis=1)))
        out[k] = P[i]
    near = np.abs(V0[:, 2] - L0['z_pit']) < 0.004
    out['z_pit'] = float(L0['z_pit'] + (P[near, 2] - V0[near, 2]).mean())
    return out


def main():
    rp_out, pdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(os.path.join(out, 'cache'), exist_ok=True)
    d = np.load(RP.MESH)
    V0, F = d['body_v'].astype(float), d['body_f'].astype(int)
    m0, _, _ = RP.cached(rp_out, 'measure', RP._key(RP._key(V0, F), RP._code(RP.measure_trunk)), lambda: RP.measure_trunk(V0, F))
    M0, _ = RP.corset(m0)
    L0 = RP.landmarks(V0, M0, float(m0['z_waist']), float(m0['cy']))
    ease, fabrics = RP.spec_ease()
    rep = {'poses': {}, 'times_s': {}}
    real_landmarks = RP.landmarks
    pins = None    # the roll's ends, tied to skin vertices at rest and carried into each pose
    for pose in POSES:
        P = np.load(os.path.join(pdir, 'posed-%s.npz' % pose))['body_v']
        kP = RP._key(P, F)
        t0 = time.time()
        m, _, h1 = RP.cached(out, 'measure-%s' % pose, RP._key(kP, RP._code(RP.measure_trunk)), lambda: RP.measure_trunk(P, F))
        Lp = carried_landmarks(V0, P, L0)
        RP.landmarks = lambda V, M, zw, cy, _L=Lp: _L
        S, _, h2 = RP.cached(out, 'shell-%s' % pose, RP._key(kP, m['R'], ease, RP.CUT, RP._code(RP.build_shell, RP.corset, carried_landmarks)),
                             lambda: RP.build_shell(P, F, m, ease, fabrics))
        RP.landmarks = real_landmarks
        net, _, h3 = RP.cached(out, 'net-%s' % pose, RP._key(S['X'], S['T'], FN.H_STEP, RP._code(FN.march, FN.seeds, FN.mirrored)),
                               lambda: _net(S))
        sh = FN.shear_field(net['P'], net['ok'], int(net['i0']))
        piece, keep, _, _, _ = RP.labels(S)
        from scipy.spatial import cKDTree
        tree = cKDTree(S['X'][S['T']].mean(1))
        ok = net['ok'] & np.isfinite(sh)
        _, f = tree.query(net['P'][ok])
        front = keep[f] & (piece[f] == 0)
        a = np.abs(sh[ok][front])
        lap = LN.analyse(S, P, F, out, arm_poses={pose: (0.0, 0.0)}, tag=pose, pins=pins)
        pins = lap['pins']
        rows = lap['_poses'][pose]
        rep['poses'][pose] = dict(
            z_waist=float(m['z_waist']), waist_girth_cm=float(np.interp(m['z_waist'], m['zs'], m['girth']) * 100),
            front_shear_p50=float(np.percentile(a, 50)), front_shear_p95=float(np.percentile(a, 95)),
            front_past_lock=float((a > FN.LOCK_DEG).mean()), front_crossings=int(len(a)),
            roll_cm=lap['roll_cm'],
            lapel_rows=[dict(d_cm=round(r['d_cm'], 2), ease_pct=round(r['ease_pct'], 1), span_cm=[round(x, 2) for x in r['roll_span_cm']])
                        for r in rows])
        rep['times_s'][pose] = (round(time.time() - t0, 1), 'cached' if (h1 and h2 and h3) else 'built')
    json.dump(rep, open(os.path.join(out, 'chain.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


def _net(S):
    Xm, Tm = FN.mirrored(S['X'], S['T'])
    surf = FN.Surface(Xm, Tm)
    warp, i0, weft = FN.seeds(S, FN.H_STEP)
    P, ok = FN.march(surf, warp, i0, weft, FN.H_STEP)
    return dict(P=P, ok=ok, i0=np.int64(i0))


if __name__ == '__main__':
    main()
