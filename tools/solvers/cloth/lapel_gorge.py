"""The gorge test: is the roll one line from the break through the gorge into the collar, or two rolls that meet there?

The eyelid's lesson (blink thread, relayed 2026-12-19): the blink fold broke just short of the inner corner because
the fold's depth fell to nothing before the corner, and the last stretch rolled on its own. Tailoring reads the same
way: the lapel's roll and the collar's roll are drafted as one line through the gorge; if they break there, each rolls
on its own and the gorge puckers. This script builds the two rolls on one connected landing (lapel_net's skin surface,
carried round the back of the neck) and measures how the turned cloth lands along each, piece by piece of the roll:

  continuous  the lapel's roll carried past the neck point to C, 1 in (2.54 cm) out (fabrics-store notched collar
              draft: "C is 1 inch out from the front neck-shoulder point"), then round the neck with the stand at
              2.5 cm (LAPEL_RECIPE.md, notch collar: 2.5 cm at the back), smoothed as one curve.
  broken      today's recipe: the lapel's roll stops at the neck point T; the collar's roll leaves the neckline there
              with no stand and rises to 2.5 cm over 6 cm (LAPEL_RECIPE.md: "dies away over about 6 cm toward each
              lapel's crease").

For each, the local landing ease e(s, d) is the length of the landing row at distance d per unit of roll, in 1 cm
bins of the roll. A roll that breaks shows a step or a spike in e(s) at the gorge; one line shows a smooth e(s).
The roll's turn (pi times the cloth's thickness under the fold) is reported along s too: where the stand dies, the
turn has no room.

Stages are cheap (seconds) and cached in OUT/cache keyed on their inputs (RP.cached).
python3 lapel_gorge.py RP_OUT OUT
"""
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lapel_net as LN                                     # noqa: E402

RP, FN = LN.RP, LN.FN
C_OUT = 0.0254          # MEASURED (draft): the roll passes 1 in beyond the front neck-shoulder point
STAND_BACK = 0.025      # MEASURED (LAPEL_RECIPE notch collar, 2.5 cm at the back)
DIE_LEN = 0.06          # the recipe's stand dies away over 6 cm toward the crease (the broken case)
D_ROWS = (0.007, 0.016, 0.026)   # rows near the roll: the ones that must run unbroken through the gorge
BIN = 0.02            # 2 cm bins: about five landing edges each


def neckline(Xm, Tm, T, cy):
    """Her right half of the bodice's neckline, from the neck point T back to centre back (ordered)."""
    sf = FN.Surface(Xm, Tm)
    top = float(Xm[:, 2].max())
    b = np.where(sf.border & (Xm[:, 2] > top - 0.06) & (np.abs(Xm[:, 0]) < 0.12) & (Xm[:, 0] <= 0.0005))[0]
    P = Xm[b]
    ang = np.arctan2(P[:, 0], P[:, 1] - cy)          # 0 at centre back, -90 deg at her right side
    aT = math.atan2(T[0], T[1] - cy)
    keep = (ang >= aT) & (ang <= 0.0)
    P, ang = P[keep], ang[keep]
    P = P[np.argsort(ang)]
    cb = P[-1].copy(); cb[0] = 0.0
    return np.vstack([T[None], P, cb[None]])


def climb(surf, p, h, steps=6):
    """Up the neck from p by h along the landing (stepping along the surface's tangent toward +z)."""
    x, f = surf.project(p)
    for _ in range(steps):
        n = surf.n[f]; up = np.array([0, 0, 1.0]) - n[2] * n
        up /= max(np.linalg.norm(up), 1e-12)
        x, f = surf.project(x + up * h / steps)
    return x


def resample(C, step=0.004):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    q = np.linspace(0, s[-1], max(int(s[-1] / step), 2))
    return np.stack([np.interp(q, s, C[:, k]) for k in range(3)], 1)


def smooth_project(surf, C, k=7, iters=3):
    """A moving average along the curve, projected back onto the landing (keeps the ends)."""
    for _ in range(iters):
        D = C.copy()
        for i in range(1, len(C) - 1):
            lo, hi = max(0, i - k), min(len(C), i + k + 1)
            D[i] = C[lo:hi].mean(0)
        C = np.array([surf.project(p)[0] for p in D]); C[0], C[-1] = D[0], D[-1]
    return C


def rolls(surf, Rl, neck):
    """The continuous and the broken roll lines, each from B to centre back, and the arc length of T on each."""
    s_neck = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(neck, axis=0), axis=1))])
    # broken: lapel roll to T, then the neckline lifted by a stand that grows 0 -> 2.5 cm over 6 cm
    lift = STAND_BACK * np.clip(s_neck / DIE_LEN, 0, 1)
    collar_b = np.array([climb(surf, p, h) if h > 0 else surf.project(p)[0] for p, h in zip(neck, lift)])
    collar_b = smooth_project(surf, resample(collar_b))          # smoothed on its own: the corner at T is kept
    broken = resample(np.vstack([Rl, collar_b[1:]]))
    # continuous: the lapel's roll carried on past T to C (1 in out, along its own direction on the surface), then
    # round the neck at the full stand; one smoothed curve
    tg = Rl[-1] - Rl[-4]; tg /= np.linalg.norm(tg)
    C, f = surf.project(Rl[-1])
    for _ in range(6):
        n = surf.n[f]; t2 = tg - (tg @ n) * n; t2 /= np.linalg.norm(t2)
        C, f = surf.project(C + t2 * C_OUT / 6); tg = t2
    collar_c = np.array([climb(surf, p, STAND_BACK) for p in neck])
    j = int(np.searchsorted(s_neck, 0.03))                 # join the collar's line 3 cm round from T
    cont = resample(np.vstack([Rl, C[None], collar_c[j:]]))
    cont = smooth_project(surf, cont)
    def sT(R):
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))])
        return float(s[int(np.argmin(np.linalg.norm(R - Rl[-1], axis=1)))]), s
    return dict(continuous=(cont,) + sT(cont), broken=(broken,) + sT(broken))


def profile(Pl, Fl, R, side_ref, s_T):
    P, Fs, phi, s_ext, side, sq, Rq, sr, src, t = LN.geodesic_field(Pl, Fl, R, side_ref, 0.08)
    edges = np.arange(0, sr[-1] + BIN, BIN)
    out = {}
    for dd in D_ROWS:
        acc = np.zeros(len(edges) - 1)
        for f in np.where(side[Fs].all(1))[0]:
            tri = Fs[f]; ph = phi[tri] - dd
            if (ph > 0).all() or (ph < 0).all():
                continue
            pts, ss = [], []
            for k in range(3):
                i, j = tri[k], tri[(k + 1) % 3]
                if (ph[k] > 0) != (ph[(k + 1) % 3] > 0):
                    w = ph[k] / (ph[k] - ph[(k + 1) % 3])
                    pts.append(P[i] + w * (P[j] - P[i])); ss.append(s_ext[i] + w * (s_ext[j] - s_ext[i]))
            if len(pts) != 2:
                continue
            # split the segment across the bins its feet span (s varies linearly along it)
            L = np.linalg.norm(pts[1] - pts[0]); s0, s1 = ss
            if abs(s1 - s0) < 1e-9:
                acc[int(np.clip(np.searchsorted(edges, s0) - 1, 0, len(acc) - 1))] += L
                continue
            lo, hi = min(s0, s1), max(s0, s1)
            for bi in range(len(acc)):
                ov = min(hi, edges[bi + 1]) - max(lo, edges[bi])
                if ov > 0:
                    acc[bi] += L * ov / (hi - lo)
        Lbin = np.diff(np.interp(edges, sr, sr))
        out['%.1f' % (dd * 100)] = (acc / np.maximum(Lbin, 1e-9) - 1).tolist()
    # the roll's own bend: turning angle per bin (a kink at the gorge shows here)
    tg = np.gradient(Rq, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]
    turn = np.degrees(np.arccos(np.clip((tg[1:] * tg[:-1]).sum(1), -1, 1)))
    tb = np.array([turn[(sq[1:] >= a) & (sq[1:] < b)].sum() for a, b in zip(edges[:-1], edges[1:])])
    return dict(s_cm=((edges[:-1] + BIN / 2) * 100).tolist(), s_T_cm=s_T * 100, ease=out, roll_turn_deg_per_cm=tb.tolist(),
                phi_err_mm=float(np.abs(phi[src]).max() * 1000))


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
    rep = LN.analyse(S, V, F, out, arm_poses={}, tag='gorge')
    Rl, T = rep['_R'], rep['_R'][-1]
    cy = float(S['cy'])
    Xh = S['X'].copy(); Xh[np.abs(Xh[:, 0]) < 1e-3, 0] = 0.0
    Xm, Tm = FN.mirrored(Xh, S['T'])
    land, _, _ = RP.cached(os.path.join(out, 'cache'), 'land', RP._key(kmesh, Xm, Tm, LN.T_FACE, LN.T_INTER, LN.NECK_OFF,
                                                                         RP._code(LN.landing_surface)),
                           lambda: dict(zip(('P', 'F'), LN.landing_surface(V, F, Xm, Tm, cy, back_neck=True)[:2])))
    Pl, Fl = land['P'], land['F']
    surf = FN.Surface(Pl, Fl)
    neck = neckline(Xm, Tm, T, cy)
    ref = np.array(S['shoulder'], float); ref[2] -= 0.08
    res = {}
    for name, (R, s_T, _) in rolls(surf, Rl, neck).items():
        res[name] = profile(Pl, Fl, R, ref, s_T)
        res[name]['_R'] = R
    turn_mm = math.pi * (LN.T_FACE + LN.T_INTER) * 1000
    rep2 = dict(units='ease as a fraction per 1 cm of roll; s from the break B', turn_of_cloth_mm=turn_mm,
                C_out_cm=C_OUT * 100, stand_back_cm=STAND_BACK * 100, broken_stand_dies_over_cm=DIE_LEN * 100,
                flags='C_OUT and STAND_BACK MEASURED (draft, recipe); the 3 cm join and the smoothing INFERRED; '
                      'EXPERIMENTAL until the rows check out',
                **{k: {kk: vv for kk, vv in v.items() if not kk.startswith('_')} for k, v in res.items()})
    json.dump(rep2, open(os.path.join(out, 'gorge.json'), 'w'), indent=1)
    draw(S, Rl, res, out)
    print(json.dumps({k: dict(s_T_cm=v['s_T_cm'], phi_err_mm=v['phi_err_mm']) for k, v in res.items()}, indent=1))


def draw(S, Rl, res, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    X = S['X']
    for a, (u, v, lab) in zip(ax[:1], [(0, 2, 'front')]):
        a.scatter(X[:, u] * 100, X[:, v] * 100, s=0.3, c='0.85')
    a = ax[0]
    cols = {'continuous': '#1b7f3b', 'broken': '#c0392b'}
    for name, r in res.items():
        R = r['_R']
        a.plot(R[:, 0] * 100, R[:, 2] * 100, c=cols[name], lw=2, label=name)
        a1 = ax[1]
        a1.plot(R[:, 0] * 100, R[:, 1] * 100, c=cols[name], lw=2, label=name)
    a.set_aspect('equal'); a.set_title('roll line, front view (x, z cm)'); a.legend()
    ax[1].scatter(X[X[:, 2] > X[:, 2].max() - 0.05, 0] * 100, X[X[:, 2] > X[:, 2].max() - 0.05, 1] * 100, s=0.3, c='0.85')
    ax[1].set_aspect('equal'); ax[1].set_title('roll line, from above (x, y cm)'); ax[1].legend()
    a = ax[2]
    ls = {'0.7': ':', '1.6': '--', '2.6': '-'}
    for name, r in res.items():
        for dk, e in r['ease'].items():
            a.plot(r['s_cm'], np.array(e) * 100, c=cols[name], ls=ls.get(dk, '-'), label='%s, row %s cm' % (name, dk))
        a.axvline(r['s_T_cm'], c=cols[name], lw=0.8)
    a.axhline(0, c='k', lw=0.5)
    a.set_ylim(-40, 60); a.set_xlabel('along the roll from the break (cm); vertical line: the neck point / gorge')
    a.set_ylabel('landing row longer than the roll, per cm (%)'); a.set_title('local landing ease along the roll')
    a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'gorge.png'), dpi=90)


if __name__ == '__main__':
    main()
