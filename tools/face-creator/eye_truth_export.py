"""The solved head's eye region as a scene bundle for the ray-traced reference (blender/face/eye_truth.py).

    python3 tools/face-creator/eye_truth_export.py GEO.json TAGS.npz OUT.npz [--side -1]

GEO is the chain's last geo.json (nose_patch); TAGS is what apply-solved-head.py writes with --dump-tags (the
conjunctiva's and the caruncle's weight per point, as the page tints them). The bundle holds, in mm in the page's
world frame (x to the figure's left, y up, z forward): the skin within 70 mm of the eye with its two weights, the
eyeball with each point's angle from the eye's own axis (for the iris), the eye's centre and axis, and the page's
lights. One stage, cached by the caller (the bundle is the cache: it is rewritten only when GEO or TAGS change).
"""
import json, sys
import numpy as np

KP = 219 / 8.6
LIGHTS = dict(key=dict(d=[-9.8, 16.2 - 4.3, 18.4], i=3.0), fill=dict(d=[10.0, 6.2 - 4.3, 21.7], i=1.0), hemi=0.785)      # (read off the running page with the Warden's rig: positions less the target at half the head's height)


def main(geo, tags, out, side=-1):
    S = json.load(open(geo)); T = np.load(tags); V = np.array(S['nt']['v'], float).reshape(-1, 3) * KP; F = np.array(S['nt']['f']).reshape(-1, 3)
    E = [(np.array(e['v'], float).reshape(-1, 3) * KP, np.array(e['f']).reshape(-1, 3)) for e in S['eyes']]; ev, ef = [e for e in E if np.sign(e[0][:, 0].mean()) == side][0]
    bk = ev[ev[:, 2] < np.median(ev[:, 2])]; x = np.linalg.lstsq(np.c_[2 * bk, np.ones(len(bk))], (bk ** 2).sum(1), rcond=None)[0]; c = x[:3]; r = float(np.sqrt(x[3] + c @ c))
    d = ev - c; rr = np.linalg.norm(d, axis=1); top = d[rr > np.percentile(rr, 99.5)]; ax = top.mean(0); ax /= np.linalg.norm(ax)      # (the cornea's apex: the eye's own axis)
    ang = np.degrees(np.arccos(np.clip(d @ ax / np.maximum(rr, 1e-9), -1, 1)))
    near = np.linalg.norm(V - c, axis=1) < 70.0; keep = near[F].all(1); idx = np.flatnonzero(near); re = -np.ones(len(V), int); re[idx] = np.arange(len(idx))
    np.savez_compressed(out, V=V[idx].astype(np.float32), F=re[F[keep]].astype(np.int32), conj=T['conj'][idx].astype(np.float32), car=T['car'][idx].astype(np.float32),
                        EV=ev.astype(np.float32), EF=ef.astype(np.int32), ang=ang.astype(np.float32), c=c, ax=ax, r=r, lights=json.dumps(LIGHTS))
    print('bundle', out, len(idx), 'skin points', int(keep.sum()), 'triangles; eyeball', len(ev), 'points; centre', c.round(2), 'axis', ax.round(3), 'r %.2f' % r)


if __name__ == '__main__':
    a = [q for q in sys.argv[1:] if not q.startswith('--')]; main(a[0], a[1], a[2], int(sys.argv[sys.argv.index('--side') + 1]) if '--side' in sys.argv else -1)
