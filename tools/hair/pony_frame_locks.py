"""Face-framing locks let out of the flow-pull ponytail (John 2026-12-18: "let out some frame locks").

The section and its cut are front_locks.py's, from the stylists' guides and John's photo of 2026-11-30 (one section a
side from the forehead's corner over the temple, |theta| 0.58 to 1.06, DEPTH_MM 8 back from the hairline, cut below the
chin, END_Z -0.02 with STAGGER_HH 0.14; two pieces, the larger in front; a long soft wave, radius 7 mm, pitch 110 mm).
The locks are let out, not added ("let the locks come from unbound hair from the roots", John 2026-11-30): their guides
are taken out of the pull, so the tie gets the rest and these roots never reach it.

    python3 tools/hair/pony_frame_locks.py split HEAD LINES OUT        # OUT/lines.npz (tied guides) + OUT/locks.npz
    ... the tail chain on OUT/lines.npz ...
    python3 tools/hair/pony_frame_locks.py hair HEAD OUT/locks.npz HAIR.npz OUT_HAIR.npz [--per 45]

`hair`: each lock guide is laid from its root down the temple skin (gravity projected onto the skin, the way an
unbound piece lies on the head) to the cheekbone, then hangs plumb, clear of the face, in its piece's shared wave; it is
copied PER times round its root (a guide stands for TOTAL / guides hairs: 90,826 / 2,014 = 45), the copies sharing the
wave (a lock), and the copies are added to the tied hair.

Flags: section, cut and wave SOURCED (front_locks.py, its sources and John's photo). EXIT_Z DRAFT: the cheekbone's
height, where the skin turns away under the lock. COPY_R_MM DRAFT: the copies' spread round their guide's root.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import front_locks as FLK  # noqa: E402
import stage_cache as SC  # noqa: E402

MM = SF.MM
EXIT_Z = 0.45            # DRAFT: the cheekbone's height (HH); below it the face recedes and the lock leaves the skin
CLEAR_MM = 2.0           # off the skin as it lies on the temple (low_pony CLEAR_MM 1 plus the lock's own thickness)
WAVE_R_MM, WAVE_PITCH_MM = 7.0, 110.0   # SOURCED: front_locks round 5 (root_solve.FREE_CURL), John's photo
COPY_R_MM = 1.5          # DRAFT
Z_MIN = 0.60             # SOURCED (front_locks: the temple's hairline runs down to z 0.60): below it is the sideburn's
                         # tongue in front of the ear, which round f10 let out by mistake (10 of 16 guides)
DEPTH_MM = 15.0          # John 2026-12-18 ("let out the hair"): deeper than front_locks.DEPTH_MM 8 (6 guides at 8 mm)
STEP_MM = 2.5


def strands(P, n):
    o = np.r_[0, np.cumsum(n)]
    return [P[o[i]:o[i + 1]] for i in range(len(n))]


def lock_roots(head, R):
    """Which guide roots are in the left-out section: |theta| in front_locks.TH and within DEPTH_MM of the hairline."""
    import tie_map as TM
    S = TM.stage_skin(head)
    bare = S['P'][~S['mask'].astype(bool)]
    d, _ = cKDTree(bare).query(R)
    th = np.abs(SF.theta(R))
    return (th >= FLK.TH[0]) & (th <= FLK.TH[1]) & (d < DEPTH_MM * MM) & (R[:, 2] > Z_MIN)


BLEND_MM = 10.0          # DRAFT: the release eases from 1 in the section to 0 this far outside it


def section_mask(P, bare):
    d, _ = cKDTree(bare).query(P)
    th = np.abs(SF.theta(P))
    return (th >= FLK.TH[0]) & (th <= FLK.TH[1]) & (d < DEPTH_MM * MM) & (P[:, 2] > Z_MIN)


def release_weight(S):
    """1 in the let-out section (and on the bare skin below it, where a lock lies), easing to 0 over BLEND_MM."""
    P = S['P']; scalp = S['mask'].astype(bool)
    inside = section_mask(P, P[~scalp])
    below = (~scalp) & (np.abs(SF.theta(P)) >= FLK.TH[0]) & (np.abs(SF.theta(P)) <= FLK.TH[1] + 0.3) & (P[:, 2] < 0.80)
    core = inside | below
    d, _ = cKDTree(P[core]).query(P)
    u = np.clip(1 - d / (BLEND_MM * MM), 0, 1)
    return u * u * (3 - 2 * u)


def cmd_field(a):
    """The locks and the side hair traced as one field (no hang): the cached pull field, released over the section."""
    import glob, pickle
    import pull_field as PFd
    import tie_map as TM
    S = TM.stage_skin(a.head)
    F = pickle.load(open(sorted(glob.glob(os.path.join(a.cache, 'pullfield-*')), key=os.path.getmtime)[-1], 'rb'))
    r = release_weight(S)
    Fr = PFd.release(F, r)
    surf = SF.Surface(SF.load_head(a.head))
    L = np.load(a.lines); Sl = strands(L['P'], L['n']); R = np.array([s[0] for s in Sl])
    rr = r[cKDTree(S['P']).query(R)[1]]
    lock = rr > 0.5
    T = pickle.load(open(sorted(glob.glob(os.path.join(a.cache, 'tie-*')), key=os.path.getmtime)[-1], 'rb'))
    import low_pony as LP
    tied = PFd.trace(Fr, surf, R[~lock], T['T0s'], T['r_b'] + 0.5 * LP.RING_MM * MM, part='centre')
    locks = PFd.trace(Fr, surf, R[lock], T['T0s'], 0.0, part='centre', stop_z=EXIT_Z, max_mm=250.0)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'field-lines.npz'), P=np.concatenate(tied + locks),
                        n=np.array([len(x) for x in tied + locks]), lock=np.r_[np.zeros(len(tied), bool), np.ones(len(locks), bool)])
    print(json.dumps(dict(tied=len(tied), locks=len(locks), blend_mm=BLEND_MM)))


def cmd_split(a):
    L = np.load(a.lines)
    S = strands(L['P'], L['n'])
    R = np.array([s[0] for s in S])
    m = lock_roots(a.head, R)
    keep = ~m
    os.makedirs(a.out, exist_ok=True)
    out = {k: L[k] for k in L.files}
    out['P'] = np.concatenate([s for s, k in zip(S, keep) if k]); out['n'] = L['n'][keep]
    for k in ('hold', 'reach', 'exit'):
        if k in L.files and len(L[k]) == len(S):
            out[k] = L[k][keep]
    np.savez_compressed(os.path.join(a.out, 'lines.npz'), **out)
    # each lock's start: the direction of its own line in the pull, which past the parted-off section is the side
    # hair's next to it (continuity with the side, John 2026-12-18)
    g0 = np.array([SF.unit((s[min(4, len(s) - 1)] - s[0])[None])[0] for s, k in zip(S, m) if k])
    np.savez_compressed(os.path.join(a.out, 'locks.npz'), R=R[m], piece=FLK.piece_of(R[m]), g0=g0)
    print(json.dumps(dict(guides=len(S), let_out=int(m.sum()), left=int((SF.theta(R[m]) > 0).sum()),
                          right=int((SF.theta(R[m]) < 0).sum()))))


TURN_MM = 40.0           # DRAFT: a lock leaves its root along the side hair next to it and turns to fall over this
                         # (smoothstep). Round f13 left in the root's own growth and turned in 15 mm: the growth at the
                         # temple points up and back, so every lock hooked at its root


def lay(surf, r, length, g0=None):
    """A lock from its root: it leaves in its growth direction g0 and turns smoothly to gravity on the skin over
    TURN_MM, down to EXIT_Z, then plumb."""
    step = STEP_MM * MM
    q = r.copy(); pts = [q.copy()]; s = 0.0
    while s < length and q[2] > EXIT_Z:
        u = SF.unit((q - SF.CENTRE)[None])[0]
        g = np.array([0, 0, -1.0]) - u * (-u[2])            # gravity on the tangent plane
        g = g / max(np.linalg.norm(g), 1e-9)
        if g0 is not None:
            t = min(s / (TURN_MM * MM), 1.0); t = t * t * (3 - 2 * t)
            h = g0 - u * (g0 @ u); h = h / max(np.linalg.norm(h), 1e-9)
            g = (1 - t) * h + t * g; g = g / max(np.linalg.norm(g), 1e-9)
        q = surf.point(SF.unit((q + g * step - SF.CENTRE)[None]))[0]
        pts.append(q.copy()); s += step
    P = np.array(pts)
    U = SF.unit(P - SF.CENTRE)
    P = P + U * CLEAR_MM * MM                                # (lying on the skin, a lock's thickness off it)
    rest = length - s
    if rest > 0:
        k = int(rest / step)
        P = np.r_[P, P[-1] + np.c_[np.zeros(k), np.zeros(k), -step * np.arange(1, k + 1)]]
    return P, len(pts) - 1


def cmd_hair(a):
    surf = SF.Surface(SF.load_head(a.head))
    K = np.load(a.locks); R, piece = K['R'], K['piece']
    H = np.load(a.hair); P, n = H['P'], H['n']
    lens = FLK.length_mm(R) * MM
    out_P, out_n = [], []
    rng_keys = SC.point_keys(R)
    for i, r in enumerate(R):
        u = SF.unit((r - SF.CENTRE)[None])[0]
        e1 = np.cross(u, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
        ph0 = piece[i] * 2.1                                  # one phase per piece: the piece's hairs share its wave
        # symmetry as a condition (John 2026-12-18): the guides are not mirror pairs (6 and 10 a side on f9), so each
        # side gets the same hair: a side's guides share per x (all guides / 2)
        side_n = int((np.sign(R[:, 0]) == np.sign(r[0])).sum())
        per = int(round(a.per * len(R) / 2 / max(side_n, 1)))
        for c in range(per):
            key = np.int64(rng_keys[i]) * 131 + c
            h = float(SC.unit_hash([key], 7)[0]); h2 = float(SC.unit_hash([key], 8)[0])
            rc = r + COPY_R_MM * MM * np.sqrt(h) * (np.cos(2 * np.pi * h2) * e1 + np.sin(2 * np.pi * h2) * e2)
            rc = surf.point(SF.unit((rc - SF.CENTRE)[None]))[0]
            Lc = lens[i] * (0.92 + 0.08 * h)
            X, kx = lay(surf, rc, Lc, K['g0'][i] if 'g0' in K.files else None)
            # the wave grows in below the skin's exit: a helix round the plumb line, radius easing in over 20 mm
            below = np.maximum(X[kx, 2] - X[:, 2], 0) / MM
            amp = WAVE_R_MM * MM * np.clip(below / 20.0, 0, 1)
            ang = 2 * np.pi * below / WAVE_PITCH_MM + ph0
            out = np.array([1.0 if r[0] > 0 else -1.0, 0, 0])   # away from the face (Glam, herhairdo)
            X = X + amp[:, None] * (np.cos(ang)[:, None] * out + np.sin(ang)[:, None] * np.array([0, 1.0, 0]))
            X[:, 0] += np.sign(r[0]) * amp * 1.0                 # (the wave's axis offset outward by its radius: clear of the cheek)
            out_P.append(X); out_n.append(len(X))
    np.savez_compressed(a.out, P=np.r_[P, np.concatenate(out_P)], n=np.r_[n, np.array(out_n)])
    print(json.dumps(dict(lock_guides=len(R), lock_hairs=len(out_n), hairs=int(len(n) + len(out_n)),
                          tip_z=[round(float(np.percentile([x[-1, 2] for x in out_P], q)), 3) for q in (10, 50, 90)])))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    s1 = sub.add_parser('split'); s1.add_argument('head'); s1.add_argument('lines'); s1.add_argument('out')
    s3 = sub.add_parser('field'); s3.add_argument('head'); s3.add_argument('lines'); s3.add_argument('cache'); s3.add_argument('out')
    s2 = sub.add_parser('hair'); s2.add_argument('head'); s2.add_argument('locks'); s2.add_argument('hair'); s2.add_argument('out')
    s2.add_argument('--per', type=int, default=45)
    a = ap.parse_args()
    {'split': cmd_split, 'hair': cmd_hair, 'field': cmd_field}[a.cmd](a)


if __name__ == '__main__':
    main()
