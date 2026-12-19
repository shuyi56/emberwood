"""Fishnet drape with tailored (shrunk and stretched) wool: how much pressing each spot of the face needs
(EXPERIMENTAL).

John (2026-12-19): "Tailor the mat first." Before the layers are marched, shape the material. Wet wool passes its
glass transition below room temperature and takes a set when steamed and pressed (cohesive set, then permanent set in
wet wool above 65 C; Smithsonian MCI, "More on moisture"). A tailor uses this to shrink fullness away and stretch
edges, so the threads' rest length is no longer one H everywhere. In a net whose threads may change length, Gaussian
curvature can be taken by gradients of thread length instead of by shear (a generalised Chebyshev net,
|P_u| = a(u, v), |P_v| = b(u, v)): this is the cloth version of a prescribed non-Euclidean metric (Klein, Efrati and
Sharon 2007).

The march is fishnet.py's, from the same body seeds (centre front, the waist). At each crossing the threads may take
a rest length within H (1 +- SHAPE), and the crossing is placed to make the net as square as it can: minimise
shear^2 + W_LEN (stretch^2) inside the bounds. SHAPE is swept: 0 (plain cloth), 1, 2, 3, 5 %. The bound is INFERRED
from wool's measured hygral and set movements (2-6 % and 4.5 % for a temporary set, same source); no measured
tailor's shrinking limit was found. W_LEN is GUESSED (thread length is cheap to change while pressing, so small).

Read off, per SHAPE: the shear that remains (p50, p95, past the 40 deg lock), how far the waist band holds, and the
pressing map (each thread's rest-length change: negative = shrink, positive = stretch).

Run: python3 tools/solvers/cloth/fishnet_shaped.py REPATTERN_OUT OUT
Cached per SHAPE (keyed on the shell, H, SHAPE, W_LEN and the code).
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repattern as RP  # noqa: E402
import fishnet as FN  # noqa: E402

SHAPES = (0.0, 0.01, 0.02, 0.03, 0.05)
W_LEN = 0.1          # GUESSED: weight of thread-length change (per unit strain^2) against shear (per rad^2)


def place(surf, A, B, C, h, s):
    """The crossing next to A (one warp step on) and B (one weft step on), opposite C."""
    q = A + B - C
    q, f = surf.project(q)
    if s == 0:
        return _exact(surf, q, A, B, h)
    best = None
    for _ in range(8):
        n = surf.n[f]
        t1 = (q - A); t1 -= n * (t1 @ n); t1 /= max(np.linalg.norm(t1), 1e-12)
        t2 = np.cross(n, t1)

        def cost(x):
            p = q + x[0] * t1 + x[1] * t2
            u, v = A - p, B - p
            la, lb = np.linalg.norm(u), np.linalg.norm(v)
            c = u @ v / (la * lb)
            ea, eb = la / h - 1, lb / h - 1
            pen = sum(max(abs(e) - s, 0) ** 2 for e in (ea, eb)) * 1e4
            return math.asin(np.clip(c, -1, 1)) ** 2 + W_LEN * (ea * ea + eb * eb) / max(s, 1e-6) ** 2 * s * s + pen
        # a few Gauss-Newton-free steps: coordinate search in the tangent plane
        x = np.zeros(2); step = 0.3 * h; c0 = cost(x)
        for _ in range(30):
            moved = False
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                y = x + step * np.array(d)
                cy = cost(y)
                if cy < c0:
                    x, c0, moved = y, cy, True
            if not moved:
                step *= 0.5
                if step < 1e-5 * h:
                    break
        q2, f = surf.project(q + x[0] * t1 + x[1] * t2)
        if np.linalg.norm(q2 - q) < 1e-7:
            q = q2; break
        q = q2
    return q, f


def _exact(surf, q, A, B, h):
    f = -1
    for _ in range(6):
        q, f = surf.project(q)
        n = surf.n[f]
        ra, rb = q - A, q - B
        F = np.array([ra @ ra - h * h, rb @ rb - h * h])
        t1 = np.cross(n, ra); t1 /= max(np.linalg.norm(t1), 1e-12)
        t2 = np.cross(n, t1)
        Jm = 2 * np.array([[ra @ t1, ra @ t2], [rb @ t1, rb @ t2]])
        if abs(np.linalg.det(Jm)) < 1e-12:
            break
        dx = np.linalg.solve(Jm, -F)
        q = q + dx[0] * t1 + dx[1] * t2
    return surf.project(q)


def march(surf, warp, i0, weft, h, s):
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
                q, f = place(surf, P[a], P[b], P[c], h, s)
                la, lb = np.linalg.norm(q - P[a]) / h - 1, np.linalg.norm(q - P[b]) / h - 1
                if surf.off_edge(f, q) or abs(la) > s + 0.2 or abs(lb) > s + 0.2:
                    continue
                P[i, j] = q; ok[i, j] = True
    return P, ok


def thread_strain(P, ok, i0, h):
    nI, nJ, _ = P.shape
    ew = np.full((nI, nJ), np.nan); ef = np.full((nI, nJ), np.nan)
    for i in range(nI):
        ii = i - 1 if i > i0 else i + 1
        for j in range(1, nJ):
            if ok[i, j] and 0 <= ii < nI and ok[ii, j]:
                ew[i, j] = np.linalg.norm(P[i, j] - P[ii, j]) / h - 1
            if ok[i, j] and ok[i, j - 1]:
                ef[i, j] = np.linalg.norm(P[i, j] - P[i, j - 1]) / h - 1
    return ew, ef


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
    Xm, Tm = FN.mirrored(S['X'], S['T'])
    surf = FN.Surface(Xm, Tm)
    warp, i0, weft = FN.seeds(S, FN.H_STEP)
    piece, keep, _, _, _ = RP.labels(S)
    from scipy.spatial import cKDTree
    tree = cKDTree(S['X'][S['T']].mean(1))
    rep = {'W_LEN': W_LEN, 'LOCK_DEG': FN.LOCK_DEG, 'runs': {}}
    runs = {}
    for s in SHAPES:
        R, t, hit = RP.cached(out, 'shaped-%g' % s, RP._key(Xm, Tm, FN.H_STEP, s, W_LEN, FN.UP_M, FN.DOWN_M,
                                                            RP._code(march, place, _exact, FN.seeds, FN.Surface)),
                              lambda: dict(zip(('P', 'ok'), march(surf, warp, i0, weft, FN.H_STEP, s))))
        P, ok = R['P'], R['ok']
        sh = FN.shear_field(P, ok, i0)
        ew, ef = thread_strain(P, ok, i0, FN.H_STEP)
        pc = np.full(ok.shape, -1)
        ii, jj = np.nonzero(ok)
        _, f = tree.query(P[ii, jj])
        pc[ii, jj] = np.where(keep[f], piece[f], -1)
        row = {'time_s': round(t, 2), 'cached': hit, 'reached': float(ok.mean()), 'pieces': {}}
        for p, name in enumerate(RP.PIECES):
            sel = (pc == p) & np.isfinite(sh)
            a = np.abs(sh[sel])
            e = np.concatenate([ew[sel & np.isfinite(ew)], ef[sel & np.isfinite(ef)]])
            if len(a):
                row['pieces'][name] = dict(n=int(len(a)), shear_p50=float(np.percentile(a, 50)),
                                           shear_p95=float(np.percentile(a, 95)), past_lock=float((a > FN.LOCK_DEG).mean()),
                                           shrink_p5_pct=float(np.percentile(e, 5) * 100) if len(e) else None,
                                           stretch_p95_pct=float(np.percentile(e, 95) * 100) if len(e) else None)
        band = slice(max(i0 - 10, 0), min(i0 + 11, sh.shape[0]))
        col = np.nanmax(np.abs(sh[band]), axis=0)
        j = int(np.argmax(col > FN.LOCK_DEG)) if (col > FN.LOCK_DEG).any() else sh.shape[1]
        row['waist_band_holds_to_cm'] = round(j * FN.H_STEP * 100, 1)
        rep['runs']['%g%%' % (s * 100)] = row
        runs[s] = (P, ok, sh, ew, ef, pc)
    draw(runs, i0, out)
    json.dump(rep, open(os.path.join(out, 'shaped.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


def draw(runs, i0, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ks = [s for s in SHAPES if s in (0.0, 0.03, 0.05)]
    fig, ax = plt.subplots(2, len(ks), figsize=(5.5 * len(ks), 10))
    for c, s in enumerate(ks):
        P, ok, sh, ew, ef, pc = runs[s]
        a = ax[0, c]
        im = a.imshow(np.clip(sh, -45, 45), origin='lower', cmap='RdBu_r', vmin=-45, vmax=45, aspect='auto')
        a.contour(np.abs(np.nan_to_num(sh)) > FN.LOCK_DEG, levels=[0.5], colors='k', linewidths=1)
        a.contour(pc, levels=[0.5, 1.5], colors='g', linewidths=0.6)
        a.axhline(i0, color='m')
        a.set_title('shaping %g %%: shear (deg); black: past the lock; green: repattern seams' % (s * 100), fontsize=9)
        plt.colorbar(im, ax=a, shrink=0.7)
        a = ax[1, c]
        e = np.nanmean(np.stack([ew, ef]), axis=0) * 100
        lim = max(1.0, s * 100)
        im = a.imshow(e, origin='lower', cmap='PuOr', vmin=-lim, vmax=lim, aspect='auto')
        a.axhline(i0, color='m')
        a.set_title('pressing map: mean thread rest-length change (%%)\n(purple = shrink, orange = stretch)', fontsize=9)
        a.set_xlabel('weft crossings from centre front (x 6 mm)'); a.set_ylabel('warp crossings')
        plt.colorbar(im, ax=a, shrink=0.7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'shaped.png'), dpi=90)
    plt.close(fig)


if __name__ == '__main__':
    main()
