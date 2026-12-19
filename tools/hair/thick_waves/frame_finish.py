"""Finish the two frame locks of a settled thick-waves groom by hand, the way a stylist does after the set: no solve.

    python3 tools/hair/thick_waves/frame_finish.py SETTLE.npz GROOM.npz OUT.npz [--ribbon R] [--curl DEG] [--point MM]

John 2026-12-19 (round 23 draft, the circled frame lock): "Left picture side is telling you the form it wants how do
you finish it" ... "You don't need a full settle play around with the hair". The finish, from the face-frame wave
guides (Hair Gang, "How to do a salon quality face frame wave at home"; Who What Wear, "loose waves" steps): the front
section is wound away from the face, finger-broken into one ribbon (not brushed apart), its last turn left as one
smooth bend, and the ends point-cut so they taper instead of fanning.

Every operator here acts below the jaw (JAW_Z), so the roots and the first 25 mm are untouched (the hair rule,
CLAUDE.md), and each lock keeps its own arc length except where the point cut shortens it.

1. Ribbon: each frame lock is drawn toward its side's centreline, node by node counted from where it passes the jaw,
   and its offset from the centreline is scaled into a section half-width of RIBBON_HALF_MM (a 1 in section,
   blonde.SECTION_MM 25: the width the barrel set winds). The blend ramps in over RAMP_MM below the jaw.
2. Closed end: the last CURL_MM of the ribbon's centreline turns in toward the body by CURL_DEG, growing as
   (s / CURL_MM)^1.5, the way a barrel-set end leaves the iron still turning; the locks follow the centreline's turn.
3. Point cut: the locks farthest from the ribbon's middle are shortened by up to POINT_MM, so the tips taper to a
   soft point (the cut is a resample over the shorter arc, the node count is kept).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import scalp_field as SF  # noqa: E402

MM = SF.MM if hasattr(SF, 'MM') else 1 / 219.0
JAW_Z = SF.EAR_CANAL[0] - 95.0 * MM    # the jaw line: the rest wall's lower end in barrel_set (REST_DROP_MM)
RIBBON_HALF_MM = 12.5                  # a 1 in section (blonde.SECTION_MM)
RAMP_MM = 40.0                         # DRAFT: the ribbon gathers over 40 mm below the jaw (finger-breaking)
RIBBON = 0.85                          # DRAFT: share of the offset pulled in (1 = every lock on the centreline)
CURL_MM = 52.0                         # half the wave's length (blonde.LAMBDA_MM 103): the last half-wave
CURL_DEG = 110.0                       # DRAFT: how far the end turns in (a smooth bend, not a full ringlet)
OWN_CURL = False                       # --own-curl: each end follows its own bend (set in main)
DECLUMP_SCALE = 1.8                    # DRAFT: a negative --ribbon spreads the offsets by this much (brushed out)
POINT_MM = 35.0                        # DRAFT: the point cut's depth at the ribbon's edges


def arclen(P):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def resample(P, L):
    """P resampled over its first L of arc into the same number of nodes."""
    s = arclen(P)
    t = np.linspace(0.0, min(L, s[-1]), len(P))
    return np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)


def rot(axis, a):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def finish(X, sel, ribbon=RIBBON, curl_deg=CURL_DEG, point_mm=POINT_MM):
    X = X.copy()
    F = X[sel]
    n, m, _ = F.shape
    seg = np.median(np.linalg.norm(np.diff(F, axis=1), axis=2))
    j0 = np.array([int(np.argmax(f[:, 2] < JAW_Z)) for f in F])
    # 1. ribbon: centreline by node count from the jaw
    T = m - j0.min()
    C = np.full((T, 3), np.nan)
    for t in range(T):
        pts = [F[i, j0[i] + t] for i in range(n) if j0[i] + t < m]
        if len(pts) >= max(3, n // 4):
            C[t] = np.mean(pts, 0)
    good = ~np.isnan(C[:, 0])
    Tg = int(np.argmin(good)) if not good.all() else T
    C = C[:Tg]
    off = np.full((n, 3), 0.0)
    spread = np.percentile([np.linalg.norm(F[i, j0[i]] - C[0]) for i in range(n)], 90)
    scale = min(1.0, RIBBON_HALF_MM * MM / max(spread, 1e-9))
    if ribbon < 0:                     # declump: spread the locks away from the centreline instead
        ribbon, scale = -ribbon, DECLUMP_SCALE
    G = F.copy()
    for i in range(n):
        for t in range(min(Tg, m - j0[i])):
            j = j0[i] + t
            w = ribbon * min(1.0, t * seg / (RAMP_MM * MM))
            tgt = C[t] + (F[i, j] - C[t]) * scale
            G[i, j] = (1 - w) * F[i, j] + w * tgt
        # keep the arc length: rebuild from the root with the original segment lengths
        d = np.diff(G[i], axis=0)
        L0 = np.linalg.norm(np.diff(F[i], axis=0), axis=1)
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12) * L0[:, None]
        G[i] = G[i, 0] + np.concatenate([[np.zeros(3)], np.cumsum(d, 0)])
        off[i] = G[i, j0[i]] - C[0]
    # 2. closed end: turn the last CURL_MM in toward the body (in the plane of the hang and the body's centre)
    side = np.sign(np.median(F[:, 0, 0]))
    inward = np.array([-side, 0.0, 0.0])
    for i in range(n):
        s = arclen(G[i])
        s0 = s[-1] - CURL_MM * MM
        if s0 <= s[j0[i]]:
            continue
        d = np.diff(G[i], axis=0)
        down = d[-1] / np.linalg.norm(d[-1])
        axis = np.cross(down, inward)
        if OWN_CURL:
            # the end keeps turning the way the strand already bends there (the end is wound first and tightest on
            # the iron, so it carries on its own curve, not a shared turn): the binormal of its last wave
            k0 = int(np.searchsorted(s, s0)) - 1
            lo = max(k0 - int(CURL_MM * MM / np.mean(np.linalg.norm(d, axis=1))), 1)
            b = np.cross(d[lo:k0 - 1], d[lo + 1:k0]).sum(0) if k0 - 1 > lo else np.zeros(3)
            if np.linalg.norm(b) > 1e-12:
                axis = b
        sm = 0.5 * (s[1:] + s[:-1])
        a = np.radians(curl_deg) * np.clip((sm - s0) / (CURL_MM * MM), 0, 1) ** 1.5
        for k in np.where(a > 0)[0]:
            d[k] = rot(axis, a[k]) @ d[k]
        G[i] = G[i, 0] + np.concatenate([[np.zeros(3)], np.cumsum(d, 0)])
    # 3. point cut: shorten the edge locks, the middle stays longest
    r = np.linalg.norm(off, axis=1)
    rn = r / max(r.max(), 1e-9)
    for i in range(n):
        L = arclen(G[i])[-1] - point_mm * MM * rn[i] ** 1.5
        G[i] = resample(G[i], L)
    X[sel] = G
    return X, dict(locks=int(n), spread_mm=round(float(spread / MM), 1), scale=round(float(scale), 3),
                   cut_mm_max=round(float(point_mm * rn.max() ** 1.5), 1))


# Soft ringlets (John 2026-12-19 "The answer is soft ringlets" ... "Them softly"). A spiral curl is a section twisted
# base to ends and wrapped round a 1 in iron, all in the same direction, outward to curl away from the face, then shaken
# out with the fingers to loosen it (Sam Villa, "6 different ways to curl your hair": spiral curls). So each frame lock
# side is split into 1 in sections (blonde.SECTION_MM), each section's locks follow one helix round the section's own
# hanging axis, and the finger shake loosens it with a per-lock spread of radius and phase.
RING_SECTION_MM = 25.0      # a 1 in section
RING_R_MM = 12.7            # the 1 in iron's radius (the curl's inner radius as wound)
RING_PITCH_MM = 103.0       # DRAFT: one turn per wave length of the back (blonde.LAMBDA_MM), so the frame keeps the rhythm
RING_RAMP_MM = 40.0         # the spiral opens over 40 mm below the jaw (the twist starts at the base, the iron below it)
RING_SHAKE = (0.25, 0.5)    # DRAFT: finger shake, the radius spread (share) and phase spread (rad) per lock
RING_KEEP = 0.35            # DRAFT: share of each lock's offset in the section kept (the section's own width)


def smooth_axis(C, win):
    k = max(1, int(win))
    pad = np.concatenate([np.repeat(C[:1], k, 0), C, np.repeat(C[-1:], k, 0)])
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    return np.stack([np.convolve(pad[:, d], ker, 'valid') for d in range(3)], 1)


def ringlets(X, sel, seed=3, r_mm=RING_R_MM, pitch_mm=RING_PITCH_MM):
    rng = np.random.default_rng(seed)
    X = X.copy()
    F = X[sel]
    n, m, _ = F.shape
    seg = np.median(np.linalg.norm(np.diff(F, axis=1), axis=2))
    j0 = np.array([int(np.argmax(f[:, 2] < JAW_Z)) for f in F])
    Pj = np.array([F[i, j0[i]] for i in range(n)])
    side = np.sign(np.median(F[:, 0, 0]))
    # 1 in sections: split along the jaw-line spread (its main axis) into equal bands
    c = Pj.mean(0); u, sv, vt = np.linalg.svd(Pj - c, full_matrices=False)
    q = (Pj - c) @ vt[0]
    k = max(1, int(round((q.max() - q.min()) / (RING_SECTION_MM * MM))))
    edges = np.quantile(q, np.linspace(0, 1, k + 1))
    lab = np.clip(np.searchsorted(edges, q, side='right') - 1, 0, k - 1)
    out_dir = np.array([side, 0.0, 0.0]); fwd = np.array([0.0, -1.0, 0.0])
    G = F.copy()
    rep = dict(sections=int(k))
    for c_ in range(k):
        ids = np.where(lab == c_)[0]
        T = m - j0[ids].min()
        A = np.full((T, 3), np.nan)
        for t in range(T):
            pts = [F[i, j0[i] + t] for i in ids if j0[i] + t < m]
            if pts:
                A[t] = np.mean(pts, 0)
        A = A[~np.isnan(A[:, 0])]
        A = smooth_axis(A, pitch_mm * MM / seg)                    # the hanging axis: the S taken out over one pitch
        ext = A[-1] + np.outer(np.arange(1, 3 * m), [0, 0, -seg])  # the spiral shortens the hang: room below
        A = np.concatenate([A, ext])
        sa = arclen(A)
        ph0 = rng.uniform(0, 2 * np.pi)
        for i in ids:
            o = F[i, j0[i]] - A[0]
            R = r_mm * MM * (1 + RING_SHAKE[0] * rng.uniform(-1, 1))
            ph = ph0 + RING_SHAKE[1] * rng.uniform(-1, 1)
            w = np.clip(sa / (RING_RAMP_MM * MM), 0, 1)
            w = w * w * (3 - 2 * w)
            phi = ph + side * 2 * np.pi * sa / (pitch_mm * MM)         # wound outward, mirrored per side
            hel = R * (np.cos(phi)[:, None] * out_dir + np.sin(phi)[:, None] * fwd)
            path = A + ((1 - w) + w * RING_KEEP)[:, None] * o + w[:, None] * hel
            L = arclen(F[i, j0[i]:])[-1]
            tail = resample(path, L)
            # keep the node count below the jaw: resample the path onto the lock's own nodes
            G[i, j0[i]:] = resample(np.concatenate([tail]), L)[np.linspace(0, len(tail) - 1, m - j0[i]).astype(int)]
    X[sel] = G
    rep['tip_rise_mm'] = round(float(np.median(G[:, -1, 2] - F[:, -1, 2]) / MM), 1)
    return X, rep


# End hold (John 2026-12-19, the declumped frame lock: "small break at the end there"). The declump spreads every offset
# by DECLUMP_SCALE, also where the settled ends had already fanned (p90 20 -> 30 mm), so below about 200 mm under the jaw
# a few strands left the lock (max 63 mm off its centre at -220 against p90 35). The ends of a set section stay
# together: they are wound first and set tightest (Sam Villa, spiral and barrel curls). So below END_HOLD_FROM_MM each
# strand's offset from its lock's centre is softly capped at the lock's own p90 spread in the body above; strands inside
# the cap do not move.
END_HOLD_PCT = 90          # DRAFT: the cap, the body's spread percentile (95 with SOFT 0 made a straight edge: b3)
END_HOLD_FROM_MM = 180.0    # DRAFT: under the jaw, where the measured spread starts to grow (b_declump, -190 -> -220)
END_HOLD_SOFT = 0.3         # DRAFT: share of the excess over the cap that is kept (0 flattened the wave at the cap: b3)


def end_hold(X, sel):
    X = X.copy()
    F = X[sel]
    n, m, _ = F.shape
    j0 = np.array([int(np.argmax(f[:, 2] < JAW_Z)) for f in F])
    T = m - j0.min()
    C = np.full((T, 3), np.nan)
    for t in range(T):
        pts = [F[i, j0[i] + t] for i in range(n) if j0[i] + t < m]
        if len(pts) >= 3:
            C[t] = np.mean(pts, 0)
    zc = JAW_Z - END_HOLD_FROM_MM * MM
    body = [np.linalg.norm((F[i, j0[i] + t] - C[t])[:2]) for i in range(n) for t in range(T)
            if j0[i] + t < m and JAW_Z - 40 * MM > F[i, j0[i] + t, 2] > zc]
    cap = np.percentile(body, END_HOLD_PCT)
    G = F.copy(); moved = 0
    for i in range(n):
        hit = False
        for t in range(m - j0[i]):
            j = j0[i] + t
            if F[i, j, 2] > zc or np.isnan(C[t, 0]):
                continue
            o = F[i, j] - C[t]; r = np.linalg.norm(o[:2])
            ramp = min(1.0, (zc - F[i, j, 2]) / (40 * MM))
            if r > cap:
                rr = cap + END_HOLD_SOFT * (r - cap)
                o[:2] *= 1 - ramp * (1 - rr / r); hit = True
            G[i, j] = C[t] + o
        if hit:
            moved += 1
            d = np.diff(G[i], axis=0)
            L0 = np.linalg.norm(np.diff(F[i], axis=0), axis=1)
            d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12) * L0[:, None]
            G[i] = G[i, 0] + np.concatenate([[np.zeros(3)], np.cumsum(d, 0)])
        else:
            G[i] = F[i]
    X[sel] = G
    return X, dict(cap_mm=round(float(cap / MM), 1), strands_moved=int(moved), of=int(n))


def ribbon_width(X, sel, z):
    """p10-p90 spread (mm) of the locks across the ribbon at height z."""
    out = []
    for f in X[sel]:
        k = np.where(f[:, 2] < z)[0]
        if len(k):
            out.append(f[k[0], :2])
    out = np.array(out)
    if len(out) < 3:
        return None
    c = np.median(out, 0)
    return round(float(np.percentile(np.linalg.norm(out - c, axis=1), 90) / MM), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('settle'); ap.add_argument('groom'); ap.add_argument('out')
    ap.add_argument('--ribbon', type=float, default=RIBBON)
    ap.add_argument('--curl', type=float, default=CURL_DEG)
    ap.add_argument('--point', type=float, default=POINT_MM)
    ap.add_argument('--ringlets', action='store_true')
    ap.add_argument('--own-curl', action='store_true')
    ap.add_argument('--end-hold', action='store_true')
    ap.add_argument('--ring-r', type=float, default=RING_R_MM)
    ap.add_argument('--pitch', type=float, default=RING_PITCH_MM)
    a = ap.parse_args()
    global OWN_CURL
    OWN_CURL = a.own_curl
    d = dict(np.load(a.settle))
    lock = np.load(a.groom)['lock']
    X = d['X']
    rep = {}
    for k in (1, 2):
        sel = lock == k
        before = [ribbon_width(X, sel, JAW_Z - h * MM) for h in (100, 300, 500)]
        if a.ringlets:
            X, r = ringlets(X, sel, r_mm=a.ring_r, pitch_mm=a.pitch)
        else:
            X, r = finish(X, sel, a.ribbon, a.curl, a.point)
        if a.end_hold:
            X, r['end_hold'] = end_hold(X, sel)
        r['ribbon_p90_mm_at_100_300_500_below_jaw'] = [before, [ribbon_width(X, sel, JAW_Z - h * MM) for h in (100, 300, 500)]]
        rep[k] = r
    d['X'] = X
    np.savez(a.out, **d)
    print(rep)


if __name__ == '__main__':
    main()
