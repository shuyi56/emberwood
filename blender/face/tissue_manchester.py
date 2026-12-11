"""Step 2 of the face's one source, done the way forensic facial reconstruction does it (the Manchester method:
Prag and Neave 1997, Wilkinson 2004; summarised in Wilkinson 2010, J Anat 216: 235-250, PMC2815945, and in
"Facial reconstruction: anatomical art or artistic anatomy?", LJMU research online 5342):

  1 the muscles and other structures are modelled on the skull from their attachments (temporalis, masseter,
    orbicularis oris with the lips, the buccal fat, the eyes with their closed lids)
  2 the nose, the eyes and the mouth are placed from the skull by the published rules (below)
  3 the skin and the fat under it are laid over all of it as ONE smooth layer, out to the tissue-depth pegs
    (De Greef et al. 2006, women 18 to 29, BMI 20 to 25); where a peg disagrees with the anatomy the anatomy wins

The skin here is the blurred outside of everything in 1 and 2, then pushed in or out by a smooth field (Gaussian
radial basis functions through the pegs' misses) until it meets the pegs. It bridges between pegs; it is never a
coat laid on the bone (that was the first approach, tissue_sdf.py, which read as a waxed skull).

    python3 blender/face/tissue_manchester.py SKULL_DIR OUT_DIR [--h 1.0]
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skull_landmarks as SL
import skull_sdf as SS
import tissue_sdf as TS

BLUR = 3.0           # EXPERIMENTAL: the skin's bridging, sigma in mm
PEG_REACH = 14.0     # EXPERIMENTAL: how far a peg's correction spreads (Gaussian sigma, mm)
ROUNDS = 3           # peg-fitting rounds
ALAR = 31.4          # the nose's width across the alae, women: Farkas 1994 (North American white women, al-al 31.4 mm).
                     # Gerasimov's rule (the bony opening is 3/5 of the soft nose) gives 41 mm here: FLAGGED, Farkas used
INCISOR_SHOW = 2.5   # PROVISIONAL: the upper incisors' edge below the lips' parting at rest, mm (2 to 3 mm in young women)


def nose_parts(L):
    """the nose from the skull (Manchester method): the tip where the line along the last part of the nasal bones
    meets the line along the nasal spine; the soft nose wider than the bony opening (ALAR)"""
    n, rh, na, ss = (np.array(L[k], float) for k in ('n', 'rh', 'na', 'ss'))
    e1 = rh - (n + 0.6 * (rh - n)); e1 /= np.linalg.norm(e1)
    e2 = np.array([0.0, 0.25, 1.0]); e2 /= np.linalg.norm(e2)      # the spine points forward and a little up (PROVISIONAL direction)
    A = np.c_[e1[1:], -e2[1:]]; t, s = np.linalg.solve(A, (na - rh)[1:]); tip = rh + t * e1      # (in the midline plane)
    sn = np.array([0.0, na[1] + 3.0, na[2] + 13.0])      # subnasale: in front of the spine's base (PROVISIONAL 13 mm)
    al = np.array([ALAR / 2 - 5.0, sn[1] + 5.0, sn[2] - 9.0])
    return dict(tip=tip, sn=sn, al=al, n=n, rh=rh)


def mouth_parts(L, J):
    rows = SS.tooth_row(L, J); up = [r for r in rows if r[0] == 'upper']; lo = [r for r in rows if r[0] == 'lower']
    c1, t1, (a1, b1, h1) = up[0][1:]; n1 = np.array([-t1[2], 0.0, t1[0]])
    inc_front = c1 + n1 * b1 if (c1 + n1 * b1)[2] > c1[2] else c1 - n1 * b1
    edge = c1[1] - h1; st = np.array([0.0, edge + INCISOR_SHOW, inc_front[2]])
    canine = up[2][1]; mw = 2 * canine[0] / 0.75      # Stephan and Henneberg: the canines' distance is 75% of the mouth's width
    cl = lo[0][1]; tl, (al_, bl, hl) = lo[0][2], lo[0][3]; nl = np.array([-tl[2], 0.0, tl[0]]); lfront = cl + nl * bl if (cl + nl * bl)[2] > cl[2] else cl - nl * bl
    return dict(stomion=st, width=mw, upper_front=inc_front, lower_front=lfront)


def structures(L, J, G, d):
    """the field of everything under the skin: bone, eyes with lids, muscles, lips, buccal fat, nose"""
    t0 = time.time()
    _, Fc, _ = SS.cranium(L, G.h, G=G); _, Fm, _, _ = SS.mandible(L, G.h, G=G); _, Ft, _ = SS.teeth(L, min(G.h, 0.5), G=G)
    F = np.minimum(np.minimum(Fc, Fm), Ft); del Fc, Fm, Ft
    _, ec = TS.eyeballs(L)
    eye = lambda P: np.linalg.norm(np.c_[np.abs(P[:, 0]), P[:, 1:]] - ec, axis=1) - (12.1 + TS.LID)
    # muscles as balls: the temporalis filling its fossa, the masseter from the arch to the angle
    Pt, tt, Pm, tm = TS.muscles(L, J, d['Vm'])
    C = np.array(SL.VAULT_C); u = (Pt - C) / np.linalg.norm(Pt - C, axis=1)[:, None]
    ct = Pt - u * (tt / 2)[:, None]; cm = Pm - np.c_[tm / 2, np.zeros(len(tm)), np.zeros(len(tm))]
    B = np.full(tuple(G.n), 1e3, np.float32)
    for sx in (1, -1):
        G.splat(B, ct * [sx, 1, 1], tt / 2 + 0.3, 4.0); G.splat(B, cm * [sx, 1, 1], tm / 2, 4.0)
    M = mouth_parts(L, J); st = M['stomion']; mw = M['width']
    up_lip = SS.ellipsoid((0.0, st[1] + 6.0, M['upper_front'][2] + 4.5), (mw / 2 * 0.95, 6.5, 7.5))
    lo_lip = SS.ellipsoid((0.0, st[1] - 6.5, M['lower_front'][2] + 5.0), (mw / 2 * 0.85, 6.5, 8.0))
    buccal = SS.mirror(SS.ellipsoid((40.0, st[1] + 4.0, 50.0), (9.0, 12.0, 12.0)))      # the buccal fat over the buccinator, lateral to the molars (EXPERIMENTAL size)
    N = nose_parts(L); tip, sn, al = N['tip'], N['sn'], N['al']
    def capsule(a, b, ra, rb):
        a = np.array(a, float); b = np.array(b, float)
        def f(P):
            ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1); r = ra + (rb - ra) * t; return np.linalg.norm(P - (a + np.outer(t, ab)), axis=1) - r
        return f
    bridge = capsule(N['n'] + [0, -2.0, 4.0], tip - [0, 2.0, 6.5], 5.5, 7.0)
    tipb = SS.ellipsoid(tip - [0, 1.5, 6.0], (8.0, 6.5, 6.0))
    colum = capsule(tip - [0, 4.0, 6.0], sn + [0, 1.0, -1.0], 3.5, 4.0)
    ala = SS.mirror(SS.ellipsoid(al, (6.0, 5.5, 8.0)))
    def soft(P):
        nose = SS.smin(SS.smin(SS.smin(bridge(P), tipb(P), 4.0), colum(P), 3.0), ala(P), 4.0)
        lips = SS.smin(up_lip(P), lo_lip(P), 2.0)
        return np.minimum.reduce([eye(P), nose, lips, buccal(P)])
    S_ = G.field(soft)
    F = SS.smin(SS.smin(F, B, 3.0), S_, 3.0)
    return F, dict(nose=N, mouth=M, seconds=round(time.time() - t0, 1))


def rbf_field(G, P, r, sigma):
    """a smooth field through the values r at the points P (Gaussian radial basis, mirrored), decaying away from them"""
    P = np.r_[P, P * [-1, 1, 1]]; r = np.r_[r, r]
    K = np.exp(-((P[:, None] - P[None]) ** 2).sum(-1) / (2 * sigma ** 2)); w = np.linalg.solve(K + 1e-3 * np.eye(len(P)), r)
    P2 = (P ** 2).sum(1)
    return G.field(lambda Q: np.exp(-np.maximum((Q ** 2).sum(1)[:, None] + P2[None] - 2 * Q @ P.T, 0) / (2 * sigma ** 2)) @ w)


def build(skull_dir, h=1.0):
    t0 = time.time(); d = np.load(os.path.join(skull_dir, 'skull_sdf.npz')); L, _ = SL.landmarks(); J = SS.mandible_landmarks(L)
    G = SS.Grid((-100, -130, -125), (100, 150, 140), h)
    F, info = structures(L, J, G, d)
    F = np.clip(F, -8.0, 8.0); F = SS.smooth3(F, int(round(2 * (BLUR / h) ** 2)))
    # the pegs: the bone point and its outward normal (the probe's line), and the depth
    B = np.r_[d['V'], d['Vm'], d['Vt']]; BN = np.r_[SS.normals(d['V'], d['Q']), SS.normals(d['Vm'], d['Qm']), SS.normals(d['Vt'], d['Qt'])]
    pegs = []
    for name, mu, sd, how, a, b in TS.anchors(L, J):
        k = TS.locate(B, BN, how, a, b)
        if k is None: k = TS.locate(B, BN, how, a, b, tol=3.0)
        if k is not None: pegs.append((name, mu, sd, B[k], BN[k]))
    V, Q = SS.surface_nets(F, G.lo, G.h); V, Q = TS.outer_shell(V, Q); V = V.astype(float)
    def depths(V):
        """where each peg's line (bone point along its normal) first meets the skin mesh"""
        out = []
        for name, mu, sd, q, n in pegs:
            box = np.all(np.abs(V - q) < 60, axis=1); W = V[box]; ts = np.arange(0, 55, 0.25); P = q + ts[:, None] * n
            d2 = (P ** 2).sum(1)[:, None] + (W ** 2).sum(1)[None] - 2 * P @ W.T; dmin = np.sqrt(np.maximum(d2.min(1), 0))
            hit = np.nonzero(dmin < 0.7 * G.h)[0]; out.append(float(ts[hit[0]]) if len(hit) else 55.0)
        return np.array(out)
    def rbf_at(X, P, r, sigma):
        P = np.r_[P, P * [-1, 1, 1]]; r = np.r_[r, r]
        K = np.exp(-((P[:, None] - P[None]) ** 2).sum(-1) / (2 * sigma ** 2)); w = np.linalg.solve(K + 1e-3 * np.eye(len(P)), r)
        d2 = (X ** 2).sum(1)[:, None] + (P ** 2).sum(1)[None] - 2 * X @ P.T; return np.exp(-np.maximum(d2, 0) / (2 * sigma ** 2)) @ w
    hist = []
    for rnd in range(ROUNDS + 1):
        dep = depths(V); res = np.array([p[1] for p in pegs]) - dep
        hist.append(dict(round=rnd, rms=round(float(np.sqrt((res ** 2).mean())), 2), worst=round(float(np.abs(res).max()), 2), within_sd=int(sum(abs(r) <= p[2] for r, p in zip(res, pegs)))))
        if rnd == ROUNDS: break
        tips = np.array([p[3] + p[4] * x for p, x in zip(pegs, dep)])      # (where each line meets the skin now)
        Nv = SS.normals(V, Q); V = V + Nv * rbf_at(V, tips, res, PEG_REACH)[:, None]      # (the skin moved along its own normal by a smooth field through the misses)
    rows = [(p[0], p[1], p[2], round(float(x), 1), 'OK' if abs(x - p[1]) <= p[2] else ('TOO THIN' if x < p[1] else 'TOO THICK')) for p, x in zip(pegs, dep)]
    return dict(V=V, Q=Q, rows=rows, hist=hist, info=info, seconds=round(time.time() - t0, 1), d=d)


def main(skull_dir, out, h=1.0):
    os.makedirs(out, exist_ok=True); res = build(skull_dir, h)
    np.savez_compressed(os.path.join(out, 'skin.npz'), Vs=res['V'], Qs=res['Q'])
    for r in res['rows']: print('%-22s De Greef %5.1f +- %3.1f   built %5.1f   %s' % r)
    print('rounds', res['hist']); print('seconds', res['seconds'])
    N = res['info']['nose']; M = res['info']['mouth']
    rep = dict(rows=res['rows'], rounds=res['hist'], seconds=res['seconds'], nose_tip=N['tip'].round(1).tolist(), mouth_width=round(float(M['width']), 1), stomion=M['stomion'].round(1).tolist())
    json.dump(rep, open(os.path.join(out, 'tissue_report.json'), 'w'), indent=1)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    parts = [(res['V'], res['Q'], 0.85)]
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.4))
    for ax, (name, az, el) in zip(axs, (('front', 0, 0), ('three quarter', 35, 0), ('profile', 90, 0))):
        ax.imshow(SS.clay(parts, az, el, size=420, width=260, at=(0, 15, 10)), cmap='gray', vmin=0, vmax=1); ax.set_title('TEST (local preview): Manchester tissue, ' + name); ax.axis('off')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'preview.png'), dpi=60); plt.close(fig)
    return res


if __name__ == '__main__':
    h = float(sys.argv[sys.argv.index('--h') + 1]) if '--h' in sys.argv else 1.0
    main(sys.argv[1], sys.argv[2], h)
