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
EXIT_BEND_MM = 15.0      # EXPERIMENTAL: the exit's rounding reach either side (a lock's bending length, by eye)
EXIT_SMOOTH_ITERS = 40


def strands(P, n):
    o = np.r_[0, np.cumsum(n)]
    return [P[o[i]:o[i + 1]] for i in range(len(n))]


# the let-out sections, by |theta| (0 at the front, pi at the back), lowest root height and depth from the hairline
SECTIONS = {
    'temple': dict(th=None, z_min=None, depth_mm=None),          # front_locks.TH, Z_MIN, DEPTH_MM (rejected, rq 742)
    # John 2026-12-18 "get rid of the front ones ... keep the wisps at the back": the hairline just behind the ear.
    # MEASURED on the creator's head (stage_skin, hair within 30 mm of the bare skin): the ear's own hairline arc is
    # |theta| 1.35-1.65; behind it the mastoid hairline runs at z 0.37-0.44 over |theta| 1.65-2.10. Depth 15 mm is
    # DEPTH_MM (John's "let out the hair"); at 8 mm no guide root falls in the section (the nearest is 8.5 mm in).
    # John 2026-12-18 "make them longer and gather": cut to END_Z -0.30 HH (66 mm below the chin, about the collarbone;
    # EXPERIMENTAL, no measured value given) and each side's wisps drawn into one lock, GATHER at the tip.
    # John 2026-12-18 "this is perfect" on f14 (gathered, 0.85; helix wave). wave_plane 'x' (a planar wave, no
    # front-back swing) is available but off.
    # mirror_from +1: the character's left (+x, the right of the front view, circled by John) is drawn, the right is its
    # reflection
    # patch: John 2026-12-18 "gather from the same part": each wisp is taken from one spot, a disc of PATCH_MM round
    # the strip's centre (MEASURED: the mean of the strip's scalp samples, on the skin, mirror-true to 0.1 mm),
    # radius 6 mm (EXPERIMENTAL: a 1/2-inch piece, the small piece a stylist pulls out for a tendril)
    # John 2026-12-18 "add one wisp like this in front of the ear": a second patch, the same size, on the hairline just
    # in front of the ear's top (MEASURED: the mean of the scalp samples within 15 mm of the hairline at |theta|
    # 1.20-1.35, z 0.50-0.66: the hairline there runs z 0.60-0.66, the ear's top is z 0.60; mirror-true to 0.2 mm)
    # "should come from inside" (John 2026-12-18): the front patch moved 0.05 HH up the skin from the hairline
    # (MEASURED 16.8 mm inside it), so the wisp starts under the side hair, runs down the skin under it (AHEAD_CLEAR_MM)
    # and slips out at the hairline
    'back': dict(th=(1.70, 2.10), z_min=0.36, depth_mm=15.0, end_z=-0.30, gather=0.85, mirror_from=1,
                 patch=[(0.2874, 0.1290, 0.4185), (0.3399, -0.0623, 0.6847)], patch_mm=6.0,
                 ahead=[False, True]),
}
SECTION = 'temple'


def section_params(name=None):
    p = SECTIONS[name or SECTION]
    return (p['th'] or FLK.TH), (p['z_min'] if p['z_min'] is not None else Z_MIN), (p['depth_mm'] or DEPTH_MM)


AHEAD_CLEAR_MM = 0.5     # under the tied hair (low_pony lays it 1 mm off the skin), so the wisp shows only below the hairline
AHEAD_BACK_MM = 6.0      # John ("slightly"); the root is ~15 mm ahead of the ear canal's line (y 0.04 vs -0.06 HH),
                         # so 6 mm keeps the wisp clear of the ear's front


def patch_of(P, sp, pad_mm=0.0):
    """Which patch each point is in (-1: none). Both sides: |x| against the patch centres (given on +x)."""
    C = np.atleast_2d(np.array(sp['patch'], float))
    Pm = P.copy(); Pm[:, 0] = np.abs(P[:, 0])
    D = np.linalg.norm(Pm[:, None] - C[None], axis=2)
    k = np.argmin(D, axis=1)
    return np.where(D[np.arange(len(P)), k] < (sp['patch_mm'] + pad_mm) * MM, k, -1)


def in_section(P, bare, name=None, pad_mm=0.0):
    sp = SECTIONS[name or SECTION]
    if sp.get('patch') is not None:
        return patch_of(P, sp, pad_mm) >= 0
    th_r, z_min, depth = section_params(name)
    d, _ = cKDTree(bare).query(P)
    th = np.abs(SF.theta(P))
    return (th >= th_r[0]) & (th <= th_r[1]) & (d < (depth + pad_mm) * MM) & (P[:, 2] > z_min)


def lock_roots(head, R):
    """Which roots are in the let-out section (SECTION)."""
    import tie_map as TM
    S = TM.stage_skin(head)
    return in_section(R, S['P'][~S['mask'].astype(bool)])


BLEND_MM = 10.0          # DRAFT: the release eases from 1 in the section to 0 this far outside it


def section_mask(P, bare):
    return in_section(P, bare)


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
    if SECTIONS[SECTION].get('patch') is not None:
        # a patch is smaller than the guides' spacing: the locks take their start and length from the guides within
        # 10 mm of it; only the guides inside it leave the tie
        import tie_map as TM
        S_ = TM.stage_skin(a.head)
        m = in_section(R, S_['P'][~S_['mask'].astype(bool)], pad_mm=10.0)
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


def smooth_exit(surf, P, kx, clear_mm=CLEAR_MM):
    """Round the corner where the hair leaves the skin for plumb (f17, John "fix the kink here": an 18 deg corner at
    the exit). Laplacian smoothing over EXIT_BEND_MM either side of the exit, each pass pushed back off the skin
    by CLEAR_MM, so the hair rounds the turn like a lock with a bending stiffness instead of folding."""
    w = max(2, int(EXIT_BEND_MM / STEP_MM))
    lo, hi = max(1, kx - w), min(len(P) - 1, kx + w)
    P = P.copy()
    for _ in range(EXIT_SMOOTH_ITERS):
        P[lo:hi] = 0.5 * P[lo:hi] + 0.25 * (P[lo - 1:hi - 1] + P[lo + 1:hi + 1])
        u = SF.unit(P[lo:hi] - SF.CENTRE)
        rmin = np.linalg.norm(surf.point(u) - SF.CENTRE, axis=1) + clear_mm * MM
        rr = np.linalg.norm(P[lo:hi] - SF.CENTRE, axis=1)
        P[lo:hi] = np.where((rr < rmin)[:, None], SF.CENTRE + u * rmin[:, None], P[lo:hi])
    return P


def lay(surf, r, length, g0=None, clear_mm=None):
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
    P = P + U * (CLEAR_MM if clear_mm is None else clear_mm) * MM   # (lying on the skin, a lock's thickness off it)
    rest = length - s
    if rest > 0:
        k = int(rest / step)
        P = np.r_[P, P[-1] + np.c_[np.zeros(k), np.zeros(k), -step * np.arange(1, k + 1)]]
    if 0 < len(pts) - 1 < len(P) - 2:
        P = smooth_exit(surf, P, len(pts) - 1, CLEAR_MM if clear_mm is None else clear_mm)
    return P, len(pts) - 1


SPREAD_MM = 70.0         # EXPERIMENTAL (by eye, f13, no source yet): the wave's phase drifts by a full turn over this much hairline, so a lock reads as
                         # a few offset waves across its width (like the creator's strands), not one rope
PHASE_JIT = 0.5          # EXPERIMENTAL (by eye, no source yet): radians, each hair's own phase scatter (Blender's child "noise" does the same job)
AMP_RANGE = (0.6, 1.15)  # EXPERIMENTAL (by eye, no source yet): each hair's wave radius as a share of WAVE_R_MM
TAPER = 0.30             # EXPERIMENTAL (by eye, no source yet): point-cut ends: up to 30% shorter, most hairs near full length (a lock tapers, not a
                         # blunt line)


def section_roots(head, R, nhair_groom):
    """Roots over the whole parted-off section at the groom's own density (round f13 packed copies 1.5 mm round
    18 guides a side, which made each lock a rope: John 2026-12-18 "too clumped")."""
    import tie_map as TM
    S = TM.stage_skin(head)
    m = S['mask'].astype(bool)
    w = S['area'] * S['density']
    sec = lock_roots(head, S['P']) & m
    n = int(round(nhair_groom * w[sec].sum() / w[m].sum()))
    P = S['P'][sec]; p = w[sec] / w[sec].sum()
    keys = SC.point_keys(P)
    h = SC.unit_hash(np.arange(n), 11)
    idx = np.searchsorted(np.cumsum(p), h * 0.999999)
    sp = float(np.median(cKDTree(P).query(P, 2)[0][:, 1]))           # the samples' spacing: jitter within a cell
    j1 = SC.unit_hash(np.arange(n), 12) - 0.5; j2 = SC.unit_hash(np.arange(n), 13) - 0.5
    return P[idx], np.c_[j1, j2] * sp, keys[idx]


END_POINTS = 0            # split ends off: rejected by John 2026-12-18 ("looks worse", rq log); 3 split the end into points
END_SPLIT = (0.6, 1.0, 0.6)   # EXPERIMENTAL: the split runs from 60% of the length to the tip; the pull eases to 60%
END_SPREAD_MM = 5.0       # EXPERIMENTAL: the points' distance from the lock's line at the tip


END_FAN = (0.5, 0.0)      # fan off: rejected by John 2026-12-18 ("this is worse", rq log); 0.9 rad fanned the tips


BACK_SIDE_TWIST = 1.6    # EXPERIMENTAL (John's "more side twist", value by eye): the back wisp's side-to-side swing
                         # (out from the neck) at 1.6x its front-back swing, an elliptical helix


def gather(laid, G, group=None):
    """Each side's hairs drawn toward the side's mean line, by fraction of length: 0 at the root, G at the tip, rising
    as t^0.7 (Blender's child clump with a shape bias to the tip). The mean line is the hairs' average at the same
    fraction of length, so the lock narrows to a point where the longest hairs end."""
    out = list(laid)
    group = np.zeros(len(laid), int) if group is None else np.asarray(group)
    for sgn, g in {(s_, g_) for s_ in (-1, 1) for g_ in set(group.tolist())}:
        ids = [i for i, L in enumerate(laid) if np.sign(L[2][0]) == sgn and group[i] == g]
        if not ids:
            continue
        T = np.linspace(0, 1, 64)
        def res(X):
            a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; a /= max(a[-1], 1e-12)
            return np.c_[[np.interp(T, a, X[:, j]) for j in range(3)]].T, a
        C = np.mean([res(laid[i][0])[0] for i in ids], axis=0)
        for i in ids:
            X, kx, r, k, ha, hp = laid[i]
            _, a = res(X)
            w = G * a ** 0.7
            Ci = np.c_[[np.interp(a, T, C[:, j]) for j in range(3)]].T
            # split ends (John 2026-12-18 "so they don't converge into one line"): past END_SPLIT[0] of the length
            # each hair goes to one of END_POINTS small points, set apart round the lock's line by up to END_SPREAD_MM
            # at the tip, and the pull to the line eases to END_SPLIT[2] of G (EXPERIMENTAL, by eye)
            t2 = np.clip((a - END_SPLIT[0]) / (END_SPLIT[1] - END_SPLIT[0]), 0, 1); t2 = t2 * t2 * (3 - 2 * t2)
            if END_POINTS:
                w = w * (1 - (1 - END_SPLIT[2]) * t2)
            if not END_POINTS:
                out[i] = (X + w[:, None] * (Ci - X), kx, r, k, ha, hp)
                continue
            kp = int(SC.unit_hash([i], 21)[0] * END_POINTS) % END_POINTS
            th = 2 * np.pi * kp / END_POINTS + 0.7 * g
            off = END_SPREAD_MM * MM * (np.cos(th) * np.array([0, 1.0, 0]) + np.sin(th) * np.array([sgn * 1.0, 0, 0]))
            out[i] = (X + w[:, None] * (Ci - X) + t2[:, None] * off[None], kx, r, k, ha, hp)
    return out


def cmd_hair(a):
    surf = SF.Surface(SF.load_head(a.head))
    K = np.load(a.locks); R, piece = K['R'], K['piece']
    H = np.load(a.hair); P, n = H['P'], H['n']
    sp = SECTIONS[SECTION]
    if sp.get('end_z') is not None:
        u = SC.unit_hash(SC.point_keys(R), 5) ** 0.5
        lens = (R[:, 2] - (sp['end_z'] + FLK.STAGGER_HH * u)) * FLK.TAKE
    else:
        lens = FLK.length_mm(R) * MM
    G = sp.get('gather', 0.0)
    g0s = K['g0'] if 'g0' in K.files else None
    roots, jit, _ = section_roots(a.head, R, len(n))
    if sp.get('patch') is not None:
        # "one wisp like this" (John): every patch's wisp gets the same hair as the thinnest one (the inner front patch
        # sits where the scalp is denser, and came out twice the back wisp's hair on f17)
        pk = patch_of(roots, sp) * 2 + (roots[:, 0] > 0)
        groups = [np.flatnonzero(pk == g) for g in np.unique(pk[pk >= 0])]
        nmin = min(len(g) for g in groups)
        sel = np.sort(np.concatenate([g[:nmin] for g in groups]))
        roots, jit = roots[sel], jit[sel]
    tree = cKDTree(R)
    import tie_map as TM
    S_ = TM.stage_skin(a.head); mask_s = S_['mask'].astype(bool)
    scalp_tree = cKDTree(S_['P']); bare_tree = cKDTree(S_['P'][~mask_s])
    out_P, out_n, laid = [], [], []
    for c, (r, jj) in enumerate(zip(roots, jit)):
        u = SF.unit((r - SF.CENTRE)[None])[0]
        e1 = np.cross(u, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
        r = surf.point(SF.unit((r + jj[0] * e1 + jj[1] * e2 - SF.CENTRE)[None]))[0]
        # the hair takes its start, length and piece from the guides round it (inverse distance, 3 nearest)
        d, k = tree.query(r, 3); wk = 1.0 / np.maximum(d, 1e-6) ** 2; wk /= wk.sum()
        g0 = None
        if g0s is not None:
            g0 = (wk[:, None] * g0s[k]).sum(0); g0 /= max(np.linalg.norm(g0), 1e-9)
        hs = SC.unit_hash([c], 7)[0]; ha = SC.unit_hash([c], 8)[0]; hp = SC.unit_hash([c], 9)[0]
        Lc = float((wk * lens[k]).sum()) * (1.0 - TAPER * hs ** 2)
        ahead = False
        if sp.get('ahead') is not None:
            pk = patch_of(r[None], sp, 10.0)[0]
            ahead = pk >= 0 and sp['ahead'][pk]
        if ahead:
            # in front of the ear (f16: started along the side flow, which runs back to the tie, the wisp went into
            # the ear): it leaves straight down and never moves back past its root (the ear's front edge is behind it)
            g0 = None
        X, kx = lay(surf, r, Lc, g0, AHEAD_CLEAR_MM if ahead else None)
        if ahead:
            # under the tied hair it lies AHEAD_CLEAR_MM off the skin; past the hairline it lifts to CLEAR_MM over
            # 3 mm, or the skin mesh covers it (f17: the wisp vanished between the hairline and the ear's middle)
            db, _ = bare_tree.query(X[:kx + 1])
            onb = scalp_tree.query(X[:kx + 1])[1]
            sd = np.where(mask_s[onb], -db, db) / MM            # signed: + past the hairline on bare skin
            lift = np.clip((sd + 1.0) / 3.0, 0, 1)
            Ux = SF.unit(X[:kx + 1] - SF.CENTRE)
            X[:kx + 1] += Ux * ((CLEAR_MM - AHEAD_CLEAR_MM) * MM * lift)[:, None]
            X[kx + 1:] += Ux[-1] * (CLEAR_MM - AHEAD_CLEAR_MM) * MM * lift[-1]
            X[:, 1] = np.minimum(X[:, 1], r[1])
            # John 2026-12-18 "push the front wisp back slightly": the fall eases back AHEAD_BACK_MM over the first
            # 20 mm of drop, the root stays on the hairline
            drop = np.maximum(r[2] - X[:, 2], 0) / MM
            t = np.clip(drop / 20.0, 0, 1); t = t * t * (3 - 2 * t)
            X[:, 1] += AHEAD_BACK_MM * MM * t
        laid.append((X, kx, r, k, ha, hp))
    if G > 0:
        grp = patch_of(np.array([L[2] for L in laid]), sp, 10.0) if sp.get('patch') is not None else None
        laid = gather(laid, G, grp)
    for X, kx, r, k, ha, hp in laid:
        # the wave grows in below the skin's exit; its phase drifts along the hairline (SPREAD_MM) and per hair. A
        # gathered lock waves as one: the side's phase, the drift and scatter kept only where the hairs are apart
        q = r - SF.CENTRE; along = np.arctan2(q[1], q[2]) * np.linalg.norm(q[1:]) / MM   # arc along the temple (mm)
        loose = 1.0 - G
        ph0 = piece[k[0]] * 2.1 + loose * (2 * np.pi * along / SPREAD_MM + PHASE_JIT * (2 * hp - 1))
        ysgn = 1.0
        if sp.get('patch') is not None and sp.get('ahead') is not None:
            # John 2026-12-18 "let the two locks reflect": a side's wisps share the back wisp's phase, and the front
            # one swings front-back the other way, so in profile they curve away from each other, ( )
            c0 = np.array(sp['patch'][0], float) * np.array([np.sign(r[0]), 1, 1])
            pb = piece[tree.query(c0)[1]]
            pk = patch_of(r[None], sp, 10.0)[0]
            ph0 = pb * 2.1 + loose * PHASE_JIT * (2 * hp - 1)
            if pk >= 0 and sp['ahead'][pk]:
                ysgn = -1.0
        below = np.maximum(X[kx, 2] - X[:, 2], 0) / MM
        amp = WAVE_R_MM * MM * (AMP_RANGE[0] + (AMP_RANGE[1] - AMP_RANGE[0]) * ha) * np.clip(below / 20.0, 0, 1)
        # John 2026-12-18 ("change the wave subtly so the ends don't converge to one point"): each hair's own phase
        # offset grows over the last END_FAN[0] of the drop to +-END_FAN[1] rad, so the tips spread a few mm along the
        # wave instead of meeting (EXPERIMENTAL, by eye)
        fr = below / max(below.max(), 1e-9)
        tf = np.clip((fr - (1 - END_FAN[0])) / END_FAN[0], 0, 1); tf = tf * tf * (3 - 2 * tf)
        ang = 2 * np.pi * below / WAVE_PITCH_MM + ph0 + END_FAN[1] * (2 * hp - 1) * tf
        out = np.array([1.0 if r[0] > 0 else -1.0, 0, 0])   # away from the face (Glam, herhairdo)
        fb = 0.0 if sp.get('wave_plane') == 'x' else 1.0       # front-back swing of the helix (off: a planar wave)
        xs = 1.0
        if sp.get('patch') is not None:
            pk_ = patch_of(r[None], sp, 10.0)[0]
            if pk_ >= 0 and not (sp.get('ahead') and sp['ahead'][pk_]):
                xs = BACK_SIDE_TWIST          # John 2026-12-18 "give the back lock more side twist"
        X = X + amp[:, None] * (xs * np.cos(ang)[:, None] * out + fb * ysgn * np.sin(ang)[:, None] * np.array([0, 1.0, 0]))
        X[:, 0] += np.sign(r[0]) * WAVE_R_MM * MM * np.clip(below / 20.0, 0, 1)   # (axis clear of the cheek)
        out_P.append(X); out_n.append(len(X))
    if sp.get('mirror_from'):
        # John 2026-12-18 ("do the other side to mirror"): the source side's hairs reflected in x onto the other side;
        # each copy moved rigidly so its root sits on that side's skin (the head is mirror-true to 0.7 deg)
        src = sp['mirror_from']
        keep = [X for X in out_P if np.sign(X[0, 0]) == src]
        M = []
        for X in keep:
            Y = X * np.array([-1.0, 1.0, 1.0])
            r0 = surf.point(SF.unit((Y[0] - SF.CENTRE)[None]))[0]
            M.append(Y + (r0 - Y[0]))
        out_P = keep + M; out_n = [len(X) for X in out_P]
    np.savez_compressed(a.out, P=np.r_[P, np.concatenate(out_P)], n=np.r_[n, np.array(out_n)])
    print(json.dumps(dict(lock_guides=len(R), lock_hairs=len(out_n), hairs=int(len(n) + len(out_n)),
                          tip_z=[round(float(np.percentile([x[-1, 2] for x in out_P], q)), 3) for q in (10, 50, 90)])))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    s1 = sub.add_parser('split'); s1.add_argument('head'); s1.add_argument('lines'); s1.add_argument('out')
    s3 = sub.add_parser('field'); s3.add_argument('head'); s3.add_argument('lines'); s3.add_argument('cache'); s3.add_argument('out')
    s2 = sub.add_parser('hair'); s2.add_argument('head'); s2.add_argument('locks'); s2.add_argument('hair'); s2.add_argument('out')
    s2.add_argument('--per', type=int, default=45)
    for p in (s1, s2, s3):
        p.add_argument('--section', default='temple', choices=sorted(SECTIONS))
    a = ap.parse_args()
    global SECTION
    SECTION = a.section
    {'split': cmd_split, 'hair': cmd_hair, 'field': cmd_field}[a.cmd](a)


if __name__ == '__main__':
    main()
