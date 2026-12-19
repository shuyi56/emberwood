"""Fishnet drape of a woven over the corseted torso, seeded by the body's own threads (EXPERIMENTAL).

The body fixes the two seed threads, so there is nothing to search:
- the warp seed is centre front: it lies in the body's mirror plane, so it is a geodesic and the cloth on it does not
  shear (symmetry);
- the weft seed is the corseted waist: the narrowest girth of a near surface of revolution is a geodesic (Clairaut),
  and it crosses centre front square (symmetry again).
Woven cloth drapes as a Chebyshev net (Chebyshev 1878): every thread keeps its length, so each new crossing sits one
thread step H from its two known neighbours. This is the kinematic "fishnet" drape of composite forming (Mack and
Taylor 1956; Van West 1990). The net equation is hyperbolic, its characteristics are the threads, so one march from
the two seeds gives the whole net: no grain sweep and no solve.

Read off: the shear angle at every crossing, where it passes the locking angle (LOCK_DEG, GUESSED: no measured wool
value found), and which repattern piece each crossing falls on. Past the lock the cloth cannot follow the body without
a cut: those regions are where darts and seams must go (Gauss-Bonnet: the curvature a net cell covers equals its
angle change).

First result (2026-12-19, /mnt/project-files/habit-repattern/fishnet/): the march takes 0.8 s. Within 6 cm of the
waist the net holds inside a 40 deg lock only to 12 cm from centre front; past that, round the side, the waist's saddle
(the corset's hourglass) jams it above and below the waist. That is where the repattern (and the period cut) puts the
front / side-body seam. The front itself stays mostly inside the lock (p95 35 deg); the side body and back cannot be
reached from these seeds without cuts (59 % and 48 % past the lock): they need seeds of their own along their seams.

Run: python3 tools/solvers/cloth/fishnet.py REPATTERN_OUT OUT
Uses the repattern's cached shell; the march is its own cached stage (keyed on the shell, H and the code).
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repattern as RP  # noqa: E402

H_STEP = 0.006            # thread step in metres (one net cell): about the shell's grid spacing
LOCK_DEG = 40.0           # GUESSED, as codesign_net.py
UP_M, DOWN_M = 0.30, 0.12  # how far the warp seed runs above and below the waist


class Surface:
    def __init__(self, X, T):
        self.X, self.T = X, T
        self.c = X[T].mean(1)
        self.tree = cKDTree(self.c)
        n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
        self.n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        u, cnt = np.unique(E, axis=0, return_counts=True)
        self.border = np.zeros(len(X), bool); self.border[u[cnt == 1].ravel()] = True

    def project(self, p, k=8):
        _, idx = self.tree.query(p, k=k)
        best, bd, bf = None, 1e9, -1
        for f in np.atleast_1d(idx):
            q = _closest_on_tri(p, *self.X[self.T[f]])
            d = np.linalg.norm(q - p)
            if d < bd:
                best, bd, bf = q, d, f
        return best, bf

    def off_edge(self, f, q):
        """True when the projection sits on the shell's outline (the cloth has run off the body or into a hole)."""
        tri = self.T[f]
        if not self.border[tri].any():
            return False
        return np.min(np.linalg.norm(self.X[tri[self.border[tri]]] - q, axis=1)) < 0.35 * H_STEP


def _closest_on_tri(p, a, b, c):
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a
    bp = p - b; d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + ab * (d1 / (d1 - d3))
    cp = p - c; d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + ac * (d2 / (d2 - d6))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    den = 1.0 / (va + vb + vc)
    return a + ab * (vb * den) + ac * (vc * den)


def plane_curve(X, T, axis, value, keep):
    """The shell cut by the plane X[:, axis] = value: segment midpoints chained into a polyline."""
    pts = []
    for tri in T:
        P = X[tri]; s = P[:, axis] - value
        seg = []
        for k in range(3):
            a, b = k, (k + 1) % 3
            if (s[a] < 0) != (s[b] < 0):
                t = s[a] / (s[a] - s[b]); seg.append(P[a] + t * (P[b] - P[a]))
        if len(seg) == 2:
            pts += seg
    pts = np.array(pts)
    return pts[keep(pts)]


def resample(order_key, pts, start, h, length):
    """Points ordered by order_key, as a polyline from start, resampled every h of arc length up to length."""
    o = np.argsort(order_key(pts))
    P = pts[o]
    _, u = np.unique(np.round(P / 1e-4).astype(np.int64), axis=0, return_index=True)
    P = P[np.sort(u)]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    s0 = np.interp(0, [0, 1], [0, 0])
    i0 = int(np.argmin(np.linalg.norm(P - start, axis=1)))
    s = s - s[i0]
    ts = np.arange(0, min(length, s[-1]) + 1e-9, h)
    return np.stack([np.interp(ts, s, P[:, k]) for k in range(3)], 1) if len(ts) else np.zeros((0, 3))


def mirrored(X, T):
    """Both halves of the shell, welded on the mirror plane, so centre front and back are inside the surface."""
    n = len(X)
    X2 = np.vstack([X, X * np.array([-1, 1, 1])])
    T2 = np.vstack([T, T[:, ::-1] + n])
    key = np.round(X2 / 1e-5).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    T2 = first[inv.ravel()][T2]
    used = np.unique(T2)
    remap = -np.ones(len(X2), np.int64); remap[used] = np.arange(len(used))
    return X2[used], remap[T2]


def seeds(S, h):
    X, T = S['X'], S['T']
    cy, zw = float(S['cy']), float(S['z_waist'])
    # centre front: the shell's own column on the mirror plane (x = 0), front side
    cf = X[(np.abs(X[:, 0]) < 0.003) & (X[:, 1] < cy)].copy()
    cf[:, 0] = 0.0
    o = cf[np.argmin(np.abs(cf[:, 2] - zw))]
    up = resample(lambda p: p[:, 2], cf, o, h, UP_M)
    dn = resample(lambda p: -p[:, 2], cf, o, h, DOWN_M)
    warp = np.concatenate([dn[::-1], up[1:]])          # bottom to top
    i0 = len(dn) - 1                                   # the waist's row
    # the waist: the shell cut by z = z_waist, from centre front round her right side to centre back
    wl = plane_curve(X, T, 2, zw, lambda p: np.ones(len(p), bool))
    ang = lambda p: np.arctan2(-p[:, 0], -(p[:, 1] - cy)) % (2 * math.pi)
    weft = resample(ang, wl, o, h, 1.0)
    return warp, i0, weft


def march(surf, warp, i0, weft, h):
    nI, nJ = len(warp), len(weft)
    P = np.full((nI, nJ, 3), np.nan)
    P[:, 0] = warp; P[i0, :] = weft
    ok = np.zeros((nI, nJ), bool); ok[:, 0] = True; ok[i0, :] = True
    for di, rows in ((1, range(i0 + 1, nI)), (-1, range(i0 - 1, -1, -1))):
        for i in rows:
            for j in range(1, nJ):
                a, b, c = (i - di, j), (i, j - 1), (i - di, j - 1)
                if not (ok[a] and ok[b] and ok[c]):
                    continue
                A, B = P[a], P[b]
                q = A + B - P[c]
                f = -1
                for _ in range(6):
                    q, f = surf.project(q)
                    n = surf.n[f]
                    # Newton on |q - A| = h and |q - B| = h within the tangent plane
                    ra, rb = q - A, q - B
                    F = np.array([ra @ ra - h * h, rb @ rb - h * h])
                    t1 = np.cross(n, ra); t1 /= max(np.linalg.norm(t1), 1e-12)
                    t2 = np.cross(n, t1)
                    Jm = 2 * np.array([[ra @ t1, ra @ t2], [rb @ t1, rb @ t2]])
                    if abs(np.linalg.det(Jm)) < 1e-12:
                        break
                    dx = np.linalg.solve(Jm, -F)
                    q = q + dx[0] * t1 + dx[1] * t2
                    if np.abs(F).max() < 1e-10:
                        break
                q, f = surf.project(q)
                if surf.off_edge(f, q) or abs(np.linalg.norm(q - A) - h) > 0.2 * h or abs(np.linalg.norm(q - B) - h) > 0.2 * h:
                    continue
                P[i, j] = q; ok[i, j] = True
    return P, ok


def shear_field(P, ok, i0):
    """Shear at each crossing: 90 deg minus the angle between its warp and weft (toward the seeds)."""
    nI, nJ, _ = P.shape
    sh = np.full((nI, nJ), np.nan)
    for i in range(nI):
        di = -1 if i > i0 else 1
        for j in range(1, nJ):
            ii = i + di
            if not (0 <= ii < nI) or not (ok[i, j] and ok[ii, j] and ok[i, j - 1]):
                continue
            u, v = P[ii, j] - P[i, j], P[i, j - 1] - P[i, j]
            c = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
            sh[i, j] = 90 - math.degrees(math.acos(np.clip(c, -1, 1)))
    return sh


def main():
    rp_out, out = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.join(out, 'cache'), exist_ok=True)
    d = np.load(RP.MESH)
    V, F = d['body_v'].astype(float), d['body_f'].astype(int)
    kmesh = RP._key(V, F)
    m, _, _ = RP.cached(rp_out, 'measure', RP._key(kmesh, RP._code(RP.measure_trunk)), lambda: RP.measure_trunk(V, F))
    ease, fabrics = RP.spec_ease()
    S, _, _ = RP.cached(rp_out, 'shell', RP._key(kmesh, m['R'], ease, RP.CUT, RP._code(RP.build_shell, RP.landmarks, RP.corset)),
                        lambda: RP.build_shell(V, F, m, ease, fabrics))
    times = {}

    def run():
        Xm, Tm = mirrored(S['X'], S['T'])
        surf = Surface(Xm, Tm)
        warp, i0, weft = seeds(S, H_STEP)
        P, ok = march(surf, warp, i0, weft, H_STEP)
        return dict(P=P, ok=ok, i0=np.int64(i0), warp=warp, weft=weft)

    R, t, hit = RP.cached(out, 'fishnet', RP._key(S['X'], S['T'], H_STEP, UP_M, DOWN_M,
                                                  RP._code(march, seeds, plane_curve, resample, Surface, _closest_on_tri, mirrored)), run)
    times['march'] = (round(t, 2), 'cached' if hit else 'built')
    P, ok, i0 = R['P'], R['ok'], int(R['i0'])
    sh = shear_field(P, ok, i0)
    # which piece each crossing falls on
    piece, keep, side, darts, _ = RP.labels(S)
    tree = cKDTree(S['X'][S['T']].mean(1))
    pc = np.full(ok.shape, -1)
    ii, jj = np.nonzero(ok)
    _, f = tree.query(P[ii, jj])
    pc[ii, jj] = np.where(keep[f], piece[f], -1)
    rep = {'H_m': H_STEP, 'LOCK_DEG': LOCK_DEG, 'grid': list(ok.shape), 'reached_share': float(ok.mean()),
           'warp_seed_cm': float((len(R['warp']) - 1) * H_STEP * 100), 'weft_seed_cm': float((len(R['weft']) - 1) * H_STEP * 100),
           'pieces': {}}
    for p, name in enumerate(RP.PIECES):
        s = np.abs(sh[(pc == p) & np.isfinite(sh)])
        if len(s):
            rep['pieces'][name] = dict(crossings=int(len(s)), shear_p50=float(np.percentile(s, 50)),
                                       shear_p95=float(np.percentile(s, 95)), shear_max=float(s.max()),
                                       past_lock_share=float((s > LOCK_DEG).mean()),
                                       past_lock_by_angle={str(a): float((s > a).mean()) for a in (30, 35, 40, 45, 50)})
    # how far from centre front the net holds inside the lock along the waist band (z within 6 cm of the waist)
    band = slice(max(i0 - 10, 0), min(i0 + 11, sh.shape[0]))
    for a in (30, 40, 50):
        col = np.nanmax(np.abs(sh[band]), axis=0)
        j = int(np.argmax(col > a)) if (col > a).any() else sh.shape[1]
        rep.setdefault('waist_band_holds_to_cm', {})[str(a)] = round(j * H_STEP * 100, 1)
    # where it passes the lock: the body positions (cm), clustered
    bad = np.argwhere(np.abs(np.nan_to_num(sh)) > LOCK_DEG)
    rep['past_lock_at_cm'] = _clusters(P, bad, S)
    rep['times_s'] = times
    t0 = time.time()
    draw(P, ok, sh, pc, R, S, out)
    rep['times_s']['draw'] = round(time.time() - t0, 2)
    json.dump(rep, open(os.path.join(out, 'fishnet.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


def _clusters(P, bad, S, r=0.03):
    pts = [P[i, j] for i, j in bad]
    out = []
    for q in pts:
        for c in out:
            if np.linalg.norm(c['p'] - q) < r:
                c['n'] += 1; break
        else:
            out.append(dict(p=q, n=1))
    zw = float(S['z_waist'])
    return [dict(x=float(c['p'][0] * 100), y=float(c['p'][1] * 100), z_above_waist=float((c['p'][2] - zw) * 100), crossings=c['n'])
            for c in sorted(out, key=lambda c: -c['n'])[:8]]


def draw(P, ok, sh, pc, R, S, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 7))
    X = S['X']
    cy = float(S['cy'])
    for a, (ix, iy, title) in zip(ax[:2], ((0, 2, 'front view'), (1, 2, 'side view'))):
        a.scatter(X[:, ix] * 100, X[:, iy] * 100, s=0.3, c='0.85')
        ii, jj = np.nonzero(ok & np.isfinite(sh))
        im = a.scatter(P[ii, jj, ix] * 100, P[ii, jj, iy] * 100, s=5, c=np.clip(sh[ii, jj], -45, 45), cmap='RdBu_r',
                       vmin=-45, vmax=45)
        bad = np.abs(np.nan_to_num(sh)) > LOCK_DEG
        a.scatter(P[bad, ix] * 100, P[bad, iy] * 100, s=14, facecolors='none', edgecolors='k', lw=0.6)
        a.plot(R['warp'][:, ix] * 100, R['warp'][:, iy] * 100, 'g-', lw=2)
        a.plot(R['weft'][:, ix] * 100, R['weft'][:, iy] * 100, 'm-', lw=2)
        a.set_aspect('equal'); a.set_title('%s: shear (colour), past the lock (rings); seeds: CF green, waist magenta' % title,
                                           fontsize=9)
    plt.colorbar(im, ax=ax[1], shrink=0.7, label='shear angle (deg)')
    a = ax[2]
    a.imshow(np.clip(sh, -45, 45), origin='lower', cmap='RdBu_r', vmin=-45, vmax=45, aspect='auto')
    a.contour(pc, levels=[0.5, 1.5], colors='k', linewidths=0.8)
    a.axhline(int(R['i0']), color='m'); a.axvline(0, color='g')
    a.set_xlabel('weft crossings from centre front (x %.0f mm)' % (H_STEP * 1000))
    a.set_ylabel('warp crossings (waist = magenta line)')
    a.set_title('the net in its own threads; black lines: repattern seams', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fishnet.png'), dpi=90)
    plt.close(fig)


if __name__ == '__main__':
    main()
