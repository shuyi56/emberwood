"""Fishnet drape for every bodice piece and every bodice layer (EXPERIMENTAL).

Builds on fishnet.py. Each piece is seeded from its own body lines, so nothing is searched:
- front: the warp on centre front (the mirror plane), the weft on the waist;
- side body: the warp on the meridian through the middle of its waist (a radial plane through the trunk's axis: on a
  near surface of revolution the meridians are geodesics), the weft on the waist;
- back: the warp on centre back (the mirror plane), the weft on the waist.
From the crossing of the two seeds the net is marched into all four quadrants.

Each bodice layer gets its own net on its own surface: the shell offset outward by the layer's mid-depth (lining,
interlining, face, from the inside out), seeded on the same lines (the layers are held together at centre front by
the closure, at the waist by the waist stay, and along the seams). Each layer is read against its own locking angle.
Then the layers are compared crossing by crossing: the tangential distance between the same crossing in two layers is
how far they slide on each other, which says where they can be bonded (basted, pad-stitched) and where they must be
left loose.

Materials (MFA CAMEO fibre sheet): moisture regain wool 15-18 %, silk 11 %, linen 12 %, cotton 7-8 %. So a silk lining
swells closer to the wool than a cotton one would; the cotton interlining moves least (INFERRED from regain).

First result (2026-12-19, /mnt/project-files/habit-repattern/fishnet/pieces.json): all nine marches take 14 s cold.
Back: shear p95 14 deg, nothing past any lock. Front: p95 35 deg. Side body from its meridian: p95 48 deg. The one zone
that jams is under the arm, 5 to 8 cm above the waist, across the front / side-body seam. The interlining (30 deg lock,
guessed) jams there first: 9 % of the front and 21 % of the side body, against 2 % and 9 % for the wool and under 1 %
and 7 % for the silk. Layers slide on each other by p95 2.6 mm (lining against face) and 1.8 mm (interlining against
face), zero at the seeds and growing toward the piece edges.

Layer constants (thickness, lock): GUESSED or INFERRED, listed in LAYERS with their flags. Run:
python3 tools/solvers/cloth/fishnet_pieces.py REPATTERN_OUT OUT   (each march cached by piece and layer)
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
import fishnet as FN  # noqa: E402

H = FN.H_STEP
# from the inside out. t: thickness (m); lock: shear locking angle (deg).
LAYERS = {
    'lining (silk twill)': dict(t=0.2e-3, lock=45.0, flags='t INFERRED (thin lining silk); lock GUESSED (a twill shears further than a plain weave)'),
    'interlining (stiff cotton)': dict(t=0.4e-3, lock=30.0, flags='t GUESSED; lock GUESSED (a stiff, close plain weave jams early)'),
    'face (wool)': dict(t=1.0e-3, lock=40.0, flags='t from codesign_spectral (1 to 1.5 mm follows 95-98 %); lock GUESSED'),
}
PIECE_SEEDS = {'front': 0.0, 'side body': 2.12, 'back': math.pi}   # the warp seed's azimuth at the waist (rad)
UP_M, DOWN_M, AROUND_M = 0.30, 0.14, 0.20


def offset(X, T, d):
    N = RP.vertex_normals(X, T)
    c = X.mean(0)
    s = np.sign(((X - c) * N).sum(1).mean())          # outward
    return X + s * d * N


def theta(p, cy):
    return np.arctan2(-p[..., 0], -(p[..., 1] - cy)) % (2 * math.pi)


def radial_curve(X, T, th0, cy):
    """The surface cut by the half-plane through the trunk's axis at azimuth th0 (nudged off the mirror plane, where
    the welded vertices sit exactly on the cut)."""
    th0 = th0 + 1e-4
    d = np.array([-math.sin(th0), -math.cos(th0)])
    n = np.array([d[1], -d[0]])
    sd = (X[:, 0] * n[0] + (X[:, 1] - cy) * n[1])
    pts = []
    for tri in T:
        s = sd[tri]
        for k in range(3):
            a, b = tri[k], tri[(k + 1) % 3]
            if (s[k] < 0) != (s[(k + 1) % 3] < 0):
                t = s[k] / (s[k] - s[(k + 1) % 3])
                pts.append(X[a] + t * (X[b] - X[a]))
    pts = np.array(pts)
    keep = pts[:, 0] * d[0] + (pts[:, 1] - cy) * d[1] > 0
    return pts[keep]


def poly_resample(P, start, h, length):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    i0 = int(np.argmin(np.linalg.norm(P - start, axis=1)))
    s = s - s[i0]
    ts = np.arange(0, min(length, s[-1]) + 1e-9, h)
    return np.stack([np.interp(ts, s, P[:, k]) for k in range(3)], 1)


def clean(P, key):
    P = P[np.argsort(key(P))]
    _, u = np.unique(np.round(P / 2e-4).astype(np.int64), axis=0, return_index=True)
    return P[np.sort(u)]


def seeds(X, T, th0, cy, zw):
    mer = clean(radial_curve(X, T, th0, cy), lambda p: p[:, 2])
    o = mer[np.argmin(np.abs(mer[:, 2] - zw))]
    up = poly_resample(mer, o, H, UP_M)
    dn = poly_resample(mer[::-1], o, H, DOWN_M)
    wl = FN.plane_curve(X, T, 2, zw, lambda p: np.ones(len(p), bool))
    rel = lambda p: (theta(p, cy) - th0 + math.pi) % (2 * math.pi) - math.pi
    wl = clean(wl, rel)
    fw = poly_resample(wl, o, H, AROUND_M)              # toward larger azimuth (round toward the back)
    bw = poly_resample(wl[::-1], o, H, AROUND_M)        # toward smaller azimuth
    return dict(up=up, dn=dn, fw=fw, bw=bw)


def march_quadrant(surf, warp, weft, h):
    """warp[0] = weft[0] = the seeds' crossing; rows along warp, columns along weft."""
    nI, nJ = len(warp), len(weft)
    P = np.full((nI, nJ, 3), np.nan); ok = np.zeros((nI, nJ), bool)
    P[:, 0] = warp; P[0, :] = weft; ok[:, 0] = True; ok[0, :] = True
    for i in range(1, nI):
        for j in range(1, nJ):
            if not (ok[i - 1, j] and ok[i, j - 1] and ok[i - 1, j - 1]):
                continue
            A, B = P[i - 1, j], P[i, j - 1]
            q, f = FN.Surface.project(surf, A + B - P[i - 1, j - 1])
            for _ in range(6):
                n = surf.n[f]
                ra, rb = q - A, q - B
                F = np.array([ra @ ra - h * h, rb @ rb - h * h])
                t1 = np.cross(n, ra); t1 /= max(np.linalg.norm(t1), 1e-12); t2 = np.cross(n, t1)
                Jm = 2 * np.array([[ra @ t1, ra @ t2], [rb @ t1, rb @ t2]])
                if abs(np.linalg.det(Jm)) < 1e-12:
                    break
                dx = np.linalg.solve(Jm, -F)
                q, f = surf.project(q + dx[0] * t1 + dx[1] * t2)
                if np.abs(F).max() < 1e-10:
                    break
            if surf.off_edge(f, q) or abs(np.linalg.norm(q - A) - h) > 0.2 * h or abs(np.linalg.norm(q - B) - h) > 0.2 * h:
                continue
            P[i, j] = q; ok[i, j] = True
    sh = np.full((nI, nJ), np.nan)
    for i in range(1, nI):
        for j in range(1, nJ):
            if ok[i, j] and ok[i - 1, j] and ok[i, j - 1]:
                u, v = P[i - 1, j] - P[i, j], P[i, j - 1] - P[i, j]
                sh[i, j] = 90 - math.degrees(math.acos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)))
    return P, ok, sh


def net(surf, sd):
    Q = {}
    for a, w in (('up', sd['up']), ('dn', sd['dn'])):
        for b, f in (('fw', sd['fw']), ('bw', sd['bw'])):
            Q[a + b] = march_quadrant(surf, w, f, H)
    return Q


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
    cy, zw = float(S['cy']), float(S['z_waist'])
    Xh = S['X'].copy()
    Xh[np.abs(Xh[:, 0]) < 1e-3, 0] = 0.0          # the half shell's own middle column, put on the mirror plane before welding
    Xm, Tm = FN.mirrored(Xh, S['T'])
    piece, keep, _, _, _ = RP.labels(S)
    ptree = cKDTree(S['X'][S['T']].mean(1))
    code = RP._code(march_quadrant, net, seeds, radial_curve, poly_resample, clean, offset, FN.Surface, FN._closest_on_tri)
    rep = {'H_m': H, 'layers': {k: dict(v) for k, v in LAYERS.items()}, 'pieces': {}, 'times_s': {}}
    nets = {}
    depth = 0.0
    for lname, L in LAYERS.items():
        mid = depth + L['t'] / 2
        depth += L['t']
        Xo = offset(Xm, Tm, mid)
        surf = FN.Surface(Xo, Tm)
        for pname, th0 in PIECE_SEEDS.items():
            t0 = time.time()

            def run():
                sd = seeds(Xo, Tm, th0, cy, zw)
                Q = net(surf, sd)
                out_ = {}
                for k, (P, ok, sh) in Q.items():
                    out_[k + '_P'] = P; out_[k + '_ok'] = ok; out_[k + '_sh'] = sh
                return out_
            R, t, hit = RP.cached(out, 'net-%s-%s' % (pname.replace(' ', '_'), lname.split()[0]),
                                  RP._key(Xo, Tm, th0, H, UP_M, DOWN_M, AROUND_M, code), run)
            rep['times_s']['%s / %s' % (pname, lname)] = (round(t, 2), 'cached' if hit else 'built')
            nets[(lname, pname)] = R
            # crossings that fall on this piece (the repattern's labels, mirrored to her right half)
            Ps, shs = [], []
            for q in ('upfw', 'upbw', 'dnfw', 'dnbw'):
                ok = R[q + '_ok'] & np.isfinite(R[q + '_sh'])
                Ps.append(R[q + '_P'][ok]); shs.append(R[q + '_sh'][ok])
            Ps, shs = np.concatenate(Ps), np.abs(np.concatenate(shs))
            Pr = np.column_stack([-np.abs(Ps[:, 0]), Ps[:, 1], Ps[:, 2]])
            _, f = ptree.query(Pr)
            on = keep[f] & (piece[f] == RP.PIECES.index(pname))
            s = shs[on]
            row = dict(crossings=int(on.sum()), reached_of_piece=None)
            if len(s):
                row.update(shear_p50=float(np.percentile(s, 50)), shear_p95=float(np.percentile(s, 95)),
                           shear_max=float(s.max()), past_lock=float((s > L['lock']).mean()))
            rep['pieces'].setdefault(pname, {})[lname] = row
    # how far the layers slide on each other: the same crossing in two layers, minus their offset
    names = list(LAYERS)
    slip = {}
    for pname in PIECE_SEEDS:
        for a, b in ((names[0], names[2]), (names[1], names[2]), (names[0], names[1])):
            ds = []
            for q in ('upfw', 'upbw', 'dnfw', 'dnbw'):
                Ra, Rb = nets[(a, pname)], nets[(b, pname)]
                Pa, Pb = Ra[q + '_P'], Rb[q + '_P']
                n0 = min(Pa.shape[0], Pb.shape[0]); n1 = min(Pa.shape[1], Pb.shape[1])
                ok = Ra[q + '_ok'][:n0, :n1] & Rb[q + '_ok'][:n0, :n1]
                dv = (Pb[:n0, :n1] - Pa[:n0, :n1])[ok]
                gap = abs(LAYERS[b]['t'] / 2 + (LAYERS[names[1]]['t'] if (a, b) == (names[0], names[2]) else 0) + LAYERS[a]['t'] / 2)
                ds.append(np.sqrt(np.maximum((dv ** 2).sum(1) - gap ** 2, 0)))
            ds = np.concatenate(ds) * 1000
            slip['%s: %s vs %s' % (pname, a.split()[0], b.split()[0])] = dict(
                p50_mm=float(np.percentile(ds, 50)), p95_mm=float(np.percentile(ds, 95)), max_mm=float(ds.max()))
    rep['slip'] = slip
    t0 = time.time()
    draw(nets, rep, S, out, lambda P, pn: _on_piece(P, pn, piece, keep, ptree))
    rep['times_s']['draw'] = round(time.time() - t0, 2)
    json.dump(rep, open(os.path.join(out, 'pieces.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


def _on_piece(P, pname, piece, keep, ptree):
    _, f = ptree.query(np.column_stack([-np.abs(P[:, 0]), P[:, 1], P[:, 2]]))
    return keep[f] & (piece[f] == RP.PIECES.index(pname))


def draw(nets, rep, S, out, on_piece):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(LAYERS)
    fig, ax = plt.subplots(len(names), 2, figsize=(14, 6 * len(names)))
    X = S['X']
    for r, lname in enumerate(names):
        lock = LAYERS[lname]['lock']
        for c, (ix, title) in enumerate(((0, 'front view (x)'), (1, 'side view (y)'))):
            a = ax[r, c]
            a.scatter(X[:, ix] * 100, X[:, 2] * 100, s=0.2, c='0.88')
            for pname in PIECE_SEEDS:
                R = nets[(lname, pname)]
                for q in ('upfw', 'upbw', 'dnfw', 'dnbw'):
                    ok = R[q + '_ok'] & np.isfinite(R[q + '_sh'])
                    P = R[q + '_P'][ok]
                    sel = (P[:, 0] <= 0.002) & on_piece(P, pname)
                    sh = R[q + '_sh'][ok][sel]
                    a.scatter(P[sel, ix] * 100, P[sel, 2] * 100, s=3, c=np.clip(sh, -45, 45), cmap='RdBu_r', vmin=-45, vmax=45)
                    bad = np.abs(sh) > lock
                    a.scatter(P[sel][bad, ix] * 100, P[sel][bad, 2] * 100, s=9, facecolors='none', edgecolors='k', lw=0.4)
            a.set_aspect('equal')
            a.set_title('%s, lock %.0f deg: %s (rings: past the lock), each piece from its own seeds' % (lname, lock, title), fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'pieces-layers.png'), dpi=80)
    plt.close(fig)


if __name__ == '__main__':
    main()
