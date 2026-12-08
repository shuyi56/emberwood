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
N, STEP_MM, SHORTEN_MM, LAYER_MM, EASE_MM, SKIP_MM = 7, 4.0, 0.0, 1.5, 18.0, 2.0
# h19: SHORTEN_MM 8 -> 0. The guides now run full length and the haircut (cut.py) sets every hair's length, so a guide
# must reach past the longest cut near it (h19 first run: with the 8 mm-a-layer shortening only 31% reached the cut).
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


# h20 (John chose "flick at each hair's end"): the guides carry only the fall. The bell is cut where it starts to turn
# into the flick (the first point past its straightest stretch whose direction has turned TURN_DEG further out) and
# carried on straight for EXTEND_MM, so every guide reaches past the longest cut near it. The haircut (cut.py) sets
# each hair's length and build.py curls the end of every hair as the photo's flick turns (cut, then round-brush: Behind
# the Chair "round-brush the final shape").
FALL_ONLY, TURN_DEG, EXTEND_MM = True, 4.0, 150.0


def fall_only(O):
    t = np.gradient(O, axis=0); ang = np.degrees(np.arctan2(np.abs(t[:, 0]), -t[:, 1]))
    lo = int(np.argmin(ang[: int(0.8 * len(O))]))
    k = lo + int(np.argmax(ang[lo:] > ang[lo] + TURN_DEG))
    d = O[k] - O[k - 5]; d /= np.linalg.norm(d)
    ext = O[k] + d[None] * np.linspace(0, EXTEND_MM * MM, 60)[1:, None]
    return FL.arc(np.r_[O[:k + 1], ext], 400), dict(index=k, z_mm=round(float(O[k, 1] * 219), 1), angle_deg=round(float(ang[k]), 1))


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
# h17, John: "This side is correct" (the picture's right, her left, sd +1) and "mirror on the left". Its outer guide is
# the master: the other side is its front path mirrored, laid on the head by the same code with the same lift.
MASTER = ('right', 1)
# h17: the bang is cut from a triangle section, not a strip by the part. Salon sectioning (Curl Centric, "How to cut
# curtain bangs"): the apex where the head turns forward to the forehead, deeper for a fuller bang (ours: SECTION_MM,
# 51 mm, salon 1.5 to 2.5 in); the base corners at the outer corners of the eyes and never wider than the brows. This
# head's eyeballs reach x = 43 mm, but the photo's own bell (the master guide) crosses the hairline at x = 38.6 mm, and
# a root outside it would show past the photo's outline, so the corner is the bell's x there less BASE_IN_MM (the
# creator/photo wins over the cited measurement, CLAUDE.md hair rule 4).
# h17 (John agreed to lower the fin): the 25 mm lift (john_lines GAP_MM, the radius of a 2 in round brush) is the bang's
# OUTER surface, where the brush rolled it. g16 stacked the layers above it (up to +9 mm, 34 mm off the hairline: the fin
# in the side view); now the outer (apex) layer lies on the brush surface and the layers under it go inward, 1.5 mm each.
BASE_IN_MM, COL_MM = 2.0, 6.0          # guide columns every 6 mm across the triangle (about the part row's spacing)


def tri_weights(x_mm, s_mm, W):
    """Barycentric weights in (x from the centre, s back from the hairline) of the triangle: apex A on the part at
    SECTION_MM, part-front P on the part at FRONT_MM, corner K at x W on the front row. Returns (wA, wK, wP)."""
    p0, s0, s1 = FL.PART_HALF_MM, FL.FRONT_MM, FL.SECTION_MM
    wA = (s_mm - s0) / (s1 - s0); wK = (x_mm - p0) / (W - p0)
    return wA, wK, 1 - wA - wK


def row_point(col, nrm_pts, nrm, tr, x_mm, s_mm):
    """The scalp point at x (signed, mm) s_mm back from the hairline along the scalp, as fill_lines.part_roots."""
    from scipy.spatial import cKDTree
    th = np.radians(np.linspace(-10, 110, 600))
    D = np.stack([np.zeros_like(th), -np.cos(th), np.sin(th)], 1); S = col.surface(D)
    for _ in range(3):
        D = S - GD.HC; D[:, 0] = x_mm * MM; S = col.surface(D)
    S[:, 0] = x_mm * MM
    sa = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]
    s0 = np.interp(tr, S[:, 2], sa)
    R = np.array([np.interp(s0 + s_mm * MM, sa, S[:, c]) for c in range(3)])
    _, j = cKDTree(nrm_pts).query(R)
    return R, nrm[j]


def blend(F, c):
    """Front path at fractional copy index c: the two copies either side, blended at equal fractions of their length."""
    a = int(np.floor(c)); b = min(a + 1, len(F) - 1); t = c - a
    A = FL.arc(F[a], 400); B = FL.arc(F[b], 400)
    return (1 - t) * A + t * B


def child_roots(V, F, Wd, row):
    """The hair's own roots: the head mesh inside each side's triangle section (out to the hairline in front of its
    base row), seeded, at DENSITY. row: the part row's scalp curve (y, z) with its arc length from the hairline."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(SEED)
    A = V[F[:, 0]]; B = V[F[:, 1]]; C = V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1) * 219 ** 2          # mm^2
    cen = (A + B + C) / 3
    YZ, sa = row; _, j = cKDTree(YZ).query(cen[:, 1:]); s_mm = sa[j]
    out, side = [], []
    for sd in (-1, 1):
        x = sd * cen[:, 0] / MM
        wA, wK, wP = tri_weights(x, np.maximum(s_mm, FL.FRONT_MM), Wd[sd])
        sel = (x > FL.PART_HALF_MM) & (wP >= 0) & (s_mm >= 0) & (s_mm <= FL.SECTION_MM) & (cen[:, 1] < 0)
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
    OM = FL.arc(to_hh(np.array(TL[MASTER[0]], float)), 400)
    OM, sig = soften(OM, MIN_R_MM * MM)
    turn = None
    if FALL_ONLY:
        OM, turn = fall_only(OM)
    Wd = {}
    for name, sd in (('left', -1), ('right', 1)):
        O = OM * np.array([sd * MASTER[1], 1.0])                     # the master, mirrored onto this side
        F = family(O, sd)
        top = O[:, 1] >= tr - 0.02; xt = np.interp(tr, O[top, 1][::-1], np.abs(O[top, 0])[::-1])
        W = xt * 219 - BASE_IN_MM; Wd[sd] = W
        PR = FL.part_roots(col, roots, nrm, tr, sd, N)
        ss = np.linspace(FL.SECTION_MM, FL.FRONT_MM, N)
        fronts[name] = []; ng = 0
        for i in range(N):
            wA = (ss[i] - FL.FRONT_MM) / (FL.SECTION_MM - FL.FRONT_MM)
            xmax = FL.PART_HALF_MM + (W - FL.PART_HALF_MM) * (1 - wA)
            for xm in np.r_[FL.PART_HALF_MM, np.arange(FL.PART_HALF_MM + COL_MM, xmax + 0.5, COL_MM)]:
                _, wK, wP = tri_weights(xm, ss[i], W)
                c = (N - 1) * float(np.clip(wP, 0, 1))
                root = PR[i] if xm == FL.PART_HALF_MM else row_point(col, roots, nrm, tr, sd * xm, ss[i])
                P = blend(F, c)
                P = FL.arc(P, max(int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / (3 * MM)), 10))
                C, _ = JLb.build_line(col, roots, nrm, tr, P, sd, gscale=1.0, lift=FL.LIFT[MASTER[1]], root=root,
                                      skip_x=xm * MM + SKIP_MM * MM, ease_mm=EASE_MM, layer_mm=(N - 1) * LAYER_MM * (wA - 1))
                G.append(C); R.append(root[0]); SD.append(sd); fronts[name].append(to_px(P).tolist()); ng += 1
        info[name] = dict(master=MASTER[0], fall_cut=turn, soften_sigma_pts=sig, min_radius_mm=round(float(radius(OM)[5:-5].min() * 219), 1),
                          copy_crossings_2d=crossings(F), base_corner_mm=round(W, 1), guides=ng)
    # the part row's scalp curve, for each mesh point's distance back from the hairline
    th = np.radians(np.linspace(-10, 110, 600)); D = np.stack([np.zeros_like(th), -np.cos(th), np.sin(th)], 1); S = col.surface(D)
    sa = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]; sa = (sa - np.interp(tr, S[:, 2], sa)) / MM
    CR, CS = child_roots(parts[0][0], parts[0][1], Wd, (S[:, 1:], sa))
    info['child_roots'] = {str(k): int((CS == k).sum()) for k in (-1, 1)}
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
