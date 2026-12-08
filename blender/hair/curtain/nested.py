"""g16: bang guides as nested parallel copies of the outer guide (John chose this after the g15 crossing diagnosis:
"yes, do that", on rounding the flick so every guide flicks).

    python3 blender/hair/curtain/nested.py HEADMESH BODY.npz REF.measure.json TRACED.json OUT_DIR --cache DIR

Front view: the outer guide is the traced photo bell (snap_lines.py). Its turn into the flick is softened until its
tightest radius is at least the family's width plus a margin (MIN_R_MM), because a parallel copy at distance d
crosses its curve wherever the radius is under d. Each guide i is the copy STEP_MM * i further inside, kept on its own
side of the part, its tip cut back SHORTEN_MM per layer. No two can cross. 3D: each guide is rooted on
the part (fill_lines.part_roots, the outer one at the back) and laid by john_lines.build_line (g11's stand-off and
lift, the root eased in by a cubic), each layer LAYER_MM lower off the skin than the one outside it.
"""
import json, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import guides as GD
import john_lines as JLb
import fill_lines as FL
SC = GD.SC
sys.modules['__main__'].Collider = GD.Collider
MM = GD.MM
N, STEP_MM, SHORTEN_MM, LAYER_MM, EASE_MM, SKIP_MM = 7, 4.0, 8.0, 1.5, 18.0, 2.0
MIN_R_MM = STEP_MM * (N - 1) + 6.0


def radius(P):
    d1 = np.gradient(P, axis=0); d2 = np.gradient(d1, axis=0)
    k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / (np.linalg.norm(d1, axis=1) ** 3 + 1e-12)
    return 1 / (k + 1e-12)


def soften(P, min_r):
    """Smooth the curve (ends held) until its tightest radius is at least min_r; returns it and the sigma used."""
    for sig in range(0, 60, 2):
        Q = P if sig == 0 else np.c_[gaussian_filter1d(P[:, 0], sig, mode='nearest'), gaussian_filter1d(P[:, 1], sig, mode='nearest')]
        Q = FL.arc(Q, len(P))
        if radius(Q)[5:-5].min() >= min_r:
            return Q, sig
    return Q, sig


def family(O, sd):
    """Parallel copies, all on one side of the outer guide: toward the face down its fall, and so below it round the
    flick's turn and under its sweep (a normal of one sign along the whole curve; g16's first runs flipped it per
    point toward the face's centre, and the copies folded through the flick: 15 crossings). That side is the convex
    side of the flick's turn, where a parallel copy never folds. A copy that would still meet one outside it ends
    there (Jobard & Lefer d_sep)."""
    from scipy.spatial import cKDTree
    t = np.gradient(O, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[t[:, 1], -t[:, 0]]
    mid = len(O) // 2
    if nrm[mid, 0] * (0 - O[mid, 0]) < 0: nrm = -nrm          # at the fall, toward the face
    nrm = np.c_[gaussian_filter1d(nrm[:, 0], 4, mode='nearest'), gaussian_filter1d(nrm[:, 1], 4, mode='nearest')]
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    F = []
    for i in range(N):
        P = O + nrm * STEP_MM * MM * i
        keep = sd * P[:, 0] > 1.5 * MM; P = P[np.argmax(keep):]
        P = FL.arc(P, 600)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        P = P[s <= s[-1] - SHORTEN_MM * MM * i]
        if F:
            d, _ = cKDTree(np.concatenate(F)).query(P)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            bad = np.where((d < 0.6 * STEP_MM * MM) & (s > 30 * MM))[0]
            if len(bad): P = P[:bad[0]]
        F.append(P)
    return F


STRIP_MM, DENSITY, SEED = (1.5, 10.0), 2.0, 20261208


def child_roots(V, F, R, SD):
    rng = np.random.default_rng(SEED)
    R = np.array(R); SD = np.array(SD)
    A = V[F[:, 0]]; B = V[F[:, 1]]; C = V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1) * 219 ** 2          # mm^2
    cen = (A + B + C) / 3
    out, side = [], []
    for sd in (-1, 1):
        Rs = R[SD == sd]; y0, y1 = Rs[:, 1].min(), Rs[:, 1].max()
        sel = (sd * cen[:, 0] > STRIP_MM[0] * MM) & (sd * cen[:, 0] < STRIP_MM[1] * MM) & (cen[:, 1] > y0 - 2 * MM) & (cen[:, 1] < y1 + 2 * MM) & (cen[:, 2] > 0.8)
        idx = np.where(sel)[0]; n = int(area[idx].sum() * DENSITY)
        f = rng.choice(idx, n, p=area[idx] / area[idx].sum())
        u, v = rng.random(n), rng.random(n); flip = u + v > 1; u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        out.append(A[f] + (B[f] - A[f]) * u[:, None] + (C[f] - A[f]) * v[:, None]); side += [sd] * n
    return np.concatenate(out), np.array(side)


def crossings(F):
    n = 0
    for i in range(len(F)):
        for j in range(i + 1, len(F)):
            P, Q = F[i], F[j]
            for a in range(1, len(P) - 1, 2):
                p, r = P[a], P[min(a + 2, len(P) - 1)] - P[a]; q = Q[:-1]; s = Q[1:] - Q[:-1]
                den = r[0] * s[:, 1] - r[1] * s[:, 0]; ok = np.abs(den) > 1e-14
                t = np.where(ok, ((q[:, 0] - p[0]) * s[:, 1] - (q[:, 1] - p[1]) * s[:, 0]) / np.where(ok, den, 1), -1)
                u = np.where(ok, ((q[:, 0] - p[0]) * r[1] - (q[:, 1] - p[1]) * r[0]) / np.where(ok, den, 1), -1)
                n += int((ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)).sum())
    return n


def main():
    import argparse
    ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ('headmesh', 'body', 'ref', 'traced', 'out')]; ap.add_argument('--cache', required=True)
    a = ap.parse_args()
    sheet = json.load(open(a.ref)); TL = json.load(open(a.traced))
    parts = SC.cached(a.cache, 'head', ['v1', os.path.getsize(a.headmesh), os.path.getmtime(a.headmesh)], lambda: GD.load_head(a.headmesh))
    head = GD.measure_head(parts[0]); tr = head['trichion']
    B = np.load(a.body); bv = B['body_v'] / GD.M_PER_HH
    col = SC.cached(a.cache, 'collider', [SC.fn_key(GD.head_map), SC.fn_key(GD.body_map), SC.arr_key(parts[0][0], bv)], lambda: GD.Collider(GD.head_map(parts), GD.body_map(bv)))
    roots, nrm = SC.cached(a.cache, 'scalp', [SC.fn_key(GD.scalp), SC.fn_key(GD.hairline_z), tr, SC.arr_key(parts[0][0])], lambda: GD.scalp(parts, col, tr))
    L = sheet['landmarks']; u = sheet['unit']; H = abs(L[u['b']][1] - L[u['a']][1])
    yap, ych, x0 = L['bang_apex'][1], L['chin'][1], L['chin'][0]; k = tr / ((ych - yap) / H)
    to_hh = lambda P: np.c_[(P[:, 0] - x0) / H * k, tr - (P[:, 1] - yap) / H * k]
    to_px = lambda Q: np.c_[x0 + Q[:, 0] * H / k, yap + (tr - Q[:, 1]) * H / k]
    G, R, SD, fronts, info = [], [], [], {}, {}
    for name, sd in (('left', -1), ('right', 1)):
        O = FL.arc(to_hh(np.array(TL[name], float)), 400)
        O, sig = soften(O, MIN_R_MM * MM)
        F = family(O, sd)
        info[name] = dict(soften_sigma_pts=sig, min_radius_mm=round(float(radius(O)[5:-5].min() * 219), 1), front_crossings_2d=crossings(F))
        PR = FL.part_roots(col, roots, nrm, tr, sd, N)
        fronts[name] = []
        for i, P in enumerate(F):
            r0 = PR[i][0]
            P = FL.arc(P, max(int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / (3 * MM)), 10))
            C, _ = JLb.build_line(col, roots, nrm, tr, P, sd, gscale=1.0, lift=FL.LIFT[sd], root=PR[i],
                                  skip_x=abs(r0[0]) + SKIP_MM * MM, ease_mm=EASE_MM, layer_mm=(N - 1 - i) * LAYER_MM)
            G.append(C); R.append(r0); SD.append(sd); fronts[name].append(to_px(P).tolist())
    # the hair's own roots, for Blender's interpolation: the scalp in a strip each side of the part, from the back
    # guide's root to the front one's, at 2 hairs per mm^2 (scalp density about 200 per cm^2), sampled on the head mesh
    # with a seeded generator (updo d16: an unseeded sampler moved every rebuild)
    CR, CS = child_roots(parts[0][0], parts[0][1], R, SD)
    m = max(len(c) for c in G); A = np.full((len(G), m, 3), np.nan)
    for i, c in enumerate(G): A[i, :len(c)] = c
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), guides=A * GD.M_PER_HH, part=np.zeros(len(G), int), side=np.array(SD), roots=np.array(R) * GD.M_PER_HH,
                        head_v=parts[0][0] * GD.M_PER_HH, head_f=parts[0][1], ear_v=np.concatenate([parts[3][0], parts[4][0]]) * GD.M_PER_HH,
                        ear_f=np.concatenate([parts[3][1], parts[4][1] + len(parts[3][0])]), eye_v=np.concatenate([parts[1][0], parts[2][0]]) * GD.M_PER_HH,
                        eye_f=np.concatenate([parts[1][1], parts[2][1] + len(parts[1][0])]), body_v=bv * GD.M_PER_HH, body_f=B['body_f'],
                        child_roots=CR * GD.M_PER_HH, child_side=CS)
    json.dump(fronts, open(os.path.join(a.out, 'fronts.json'), 'w')); json.dump(info, open(os.path.join(a.out, 'nested.json'), 'w'), indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
