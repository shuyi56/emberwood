"""Curtain bangs on one lifted dome (John chose this after the g11 diagnosis: the bell built guide by guide lost its
shoulder on the inner guides and rose as a ramp from the side).

    python3 blender/hair/curtain/dome_bangs.py HEADMESH BODY.npz REF.measure.json TRACED.json BANG_SHAPE.json OUT_DIR --cache DIR

The dome is one height field over the bang section: the height off the skin at a point depends only on where the point
is, so every guide lying on it shares the same bell.
  * Side (height): its distance d from the part, along the scalp. Over the first R it is a quarter circle,
    h = R sqrt(1 - (1 - d/R)^2): the hair leaves the scalp straight up (on-base, 90 deg) and wraps over a round brush of
    radius R, level at its crest d = R. Past the crest it comes down the face to the stand-offs the outer lock used
    (FALL_Z/FALL_MM: upper forehead 26, brow 19, eye 12, cheekbone 8 mm), joined by a smooth minimum (k 3 mm), so the fall has no corner.
    BRUSH_R 32 mm: a 2.5 in round brush (sizes run 1.5 to 3 in; John asked for more lift than the 2 in, 25 mm).
  * Front (shape): every guide copies the photo's traced bell (snap_lines.py) moved down the part to its own root, so
    the inner guides keep the same shoulder (g11: 16.5 mm out 10 mm below the top in the photo, 6.4 on the innermost).
    Past the shoulder (from SPREAD_U of the way along) each guide eases toward its place between the bell edge and the
    bang's inner opening (bang_shape.json), so the section fills down to the tips without crossing.
Roots stay on the part (fill_lines.part_roots: one row 1.5 mm each side, 51 mm to 4 mm behind the hairline).
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import guides as GD
import john_lines as JLb
import fill_lines as FL
SC = GD.SC
sys.modules['__main__'].Collider = GD.Collider
MM = GD.MM
BRUSH_R = 32.0
FALL_Z = [0.30, 0.40, 0.53, 0.63, 0.76, 0.85]
FALL_MM = [12.0, 8.0, 12.0, 19.0, 26.0, 60.0]      # one_curve.py BELL_MM below the hairline: forehead 25, brow 19, eye 12, cheekbone 7
SMIN_K, MIN_MM = 3.0, 7.0
N, T_MAX, SPREAD_U = 7, 0.85, (0.35, 0.80)


def dome_h(d_mm, z):
    """The dome's height off the skin (mm) at scalp distance d_mm from the part and height z (HH)."""
    u = np.clip(d_mm / BRUSH_R, 0, 1)
    a = BRUSH_R * np.sqrt(np.clip(1 - (1 - u) ** 2, 0, 1))
    b = np.interp(z, FALL_Z, FALL_MM)
    h = -SMIN_K * np.log(np.exp(-a / SMIN_K) + np.exp(-b / SMIN_K))
    return np.maximum(h, np.minimum(MIN_MM, a))


class Normals:
    """The skin's normal at a point: area-weighted vertex normals of the head mesh, nearest vertex."""
    def __init__(self, v, f):
        from scipy.spatial import cKDTree
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        vn = np.zeros_like(v)
        for c in range(3): np.add.at(vn, f[:, c], fn)
        self.vn = vn / (np.linalg.norm(vn, axis=1)[:, None] + 1e-12); self.T = cKDTree(v)
    def __call__(self, p):
        _, j = self.T.query(p, k=60)                  # smoothed over ~1 cm: the brow and the eye sockets turn fast
        n = self.vn[j].mean(axis=-2)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


def dome_point(col, NR, x, z, gap):
    """The point `gap` off the skin along the skin's own normal whose front view is (x, z). (front_point's offset leans
    forward, not along the normal: on the top of the head 29 mm of it stood only 16 mm off the skin, g12 first run.)"""
    zz, xx = z, x
    for _ in range(12):
        S = GD.front_point(col, xx, zz, 0.0)
        p = S + NR(S) * gap
        zz += 0.6 * (z - p[2]); xx += 0.6 * (x - p[0])      # damped, so it settles where the normal turns
    return p, S


def part_line(col, roots, nrm, tr):
    """The part as a dense polyline on the midline, from the hairline back past the section."""
    import fill_lines as FL_
    keep = FL_.SECTION_MM, FL_.FRONT_MM, FL_.PART_HALF_MM
    FL_.SECTION_MM, FL_.FRONT_MM, FL_.PART_HALF_MM = 120.0, 0.0, 0.0
    L = np.array([p for p, _ in FL_.part_roots(col, roots, nrm, tr, 1, 200)])
    FL_.SECTION_MM, FL_.FRONT_MM, FL_.PART_HALF_MM = keep
    return L


def lay(col, NR, PL, r0, n0, P2):
    """A guide on the dome. The dome is the skin lifted along its (smoothed) normal by dome_h, where d is the point's
    distance from the part line and z its height: one surface for every guide. The guide's place on the skin is found
    so that, lifted, it lands on the photo's bell in x (the front view's width); its height in the front view is the
    dome's own, so the rise over the root shows."""
    from scipy.spatial import cKDTree
    T = cKDTree(PL)
    def lift(S):
        d = T.query(S)[0] * 219
        return S + NR(S) * dome_h(d, S[2]) * MM
    pts = [r0]
    for x, z in P2:
        xx = x
        for _ in range(10):
            S = GD.front_point(col, xx, z, 0.0)
            Q = lift(S); xx += 0.6 * (x - Q[0])
        pts.append(Q)
    C = GD.resample(GD.catmull(pts, 6), 2 * MM)
    sC = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    cl = np.minimum(sC / (8 * MM), 1) * 6 * MM
    for _ in range(12):
        C[1:] = col.push(C[1:], cl[1:] + 1.0 * MM * (cl[1:] > 0))
        C[3:-1] = 0.5 * C[3:-1] + 0.25 * (C[2:-2] + C[4:])
    return C


def main():
    import argparse
    ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ('headmesh', 'body', 'ref', 'traced', 'shape', 'out')]; ap.add_argument('--cache', required=True)
    a = ap.parse_args()
    sheet = json.load(open(a.ref)); TL = json.load(open(a.traced)); BS = json.load(open(a.shape))
    parts = SC.cached(a.cache, 'head', ['v1', os.path.getsize(a.headmesh), os.path.getmtime(a.headmesh)], lambda: GD.load_head(a.headmesh))
    head = GD.measure_head(parts[0]); tr = head['trichion']
    B = np.load(a.body); bv = B['body_v'] / GD.M_PER_HH
    col = SC.cached(a.cache, 'collider', [SC.fn_key(GD.head_map), SC.fn_key(GD.body_map), SC.arr_key(parts[0][0], bv)], lambda: GD.Collider(GD.head_map(parts), GD.body_map(bv)))
    roots, nrm = SC.cached(a.cache, 'scalp', [SC.fn_key(GD.scalp), SC.fn_key(GD.hairline_z), tr, SC.arr_key(parts[0][0])], lambda: GD.scalp(parts, col, tr))
    L = sheet['landmarks']; u = sheet['unit']; H = abs(L[u['b']][1] - L[u['a']][1])
    yap, ych, x0 = L['bang_apex'][1], L['chin'][1], L['chin'][0]; k = tr / ((ych - yap) / H)
    to_hh = lambda P: np.c_[(P[:, 0] - x0) / H * k, tr - (P[:, 1] - yap) / H * k]
    NR = Normals(parts[0][0], parts[0][1]); PL = part_line(col, roots, nrm, tr)
    G, R, SD, fronts = [], [], [], {}
    for name, sd in (('left', -1), ('right', 1)):
        O = to_hh(np.array(TL[name], float))
        I = np.array(BS[str(sd)]['inner'], float)
        I = np.r_[[[L['bang_apex'][0] + sd * 2, yap], [L['bang_apex'][0] + sd * 8, yap + 30]], I]
        I = to_hh(np.c_[GD.ndi_gauss(I[:, 0], 3), GD.ndi_gauss(I[:, 1], 3)])
        O = O[np.argmax(np.abs(O[:, 0]) > 1.5 * MM):]                 # from the part's own side
        n = 160; Oa, Ia = FL.arc(O, n), FL.arc(I, n)
        uu = np.linspace(0, 1, n)[:, None]
        w = np.clip((uu - SPREAD_U[0]) / (SPREAD_U[1] - SPREAD_U[0]), 0, 1); w = w * w * (3 - 2 * w)
        PR = FL.part_roots(col, roots, nrm, tr, sd, N)
        r_out = PR[0][0]
        fronts[name] = []
        for i, t in enumerate(np.linspace(0, T_MAX, N)):
            r0, n0 = PR[i]
            shift = np.array([r0[0] - r_out[0], r0[2] - r_out[2]])        # down the part, in the front view
            P = (1 - w) * (Oa + shift) + w * ((1 - t) * Oa + t * Ia)
            P = P[P[:, 1] < r0[2]] if (P[:, 1] < r0[2]).any() else P       # below its own root
            P = FL.arc(P, max(int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / (3 * MM)), 10))
            C = lay(col, NR, PL, r0, n0, P)
            G.append(C); R.append(r0); SD.append(sd); fronts[name].append(P.tolist())
    from scipy.spatial import cKDTree
    gaps = [float(cKDTree(G[i + 1]).query(G[i][5:])[0].min() * 219) for i in range(len(G) - 1) if SD[i] == SD[i + 1]]
    m = max(len(c) for c in G); A = np.full((len(G), m, 3), np.nan)
    for i, c in enumerate(G): A[i, :len(c)] = c
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), guides=A * GD.M_PER_HH, part=np.zeros(len(G), int), side=np.array(SD), roots=np.array(R) * GD.M_PER_HH,
                        head_v=parts[0][0] * GD.M_PER_HH, head_f=parts[0][1], ear_v=np.concatenate([parts[3][0], parts[4][0]]) * GD.M_PER_HH,
                        ear_f=np.concatenate([parts[3][1], parts[4][1] + len(parts[3][0])]), eye_v=np.concatenate([parts[1][0], parts[2][0]]) * GD.M_PER_HH,
                        eye_f=np.concatenate([parts[1][1], parts[2][1] + len(parts[1][0])]), body_v=bv * GD.M_PER_HH, body_f=B['body_f'])
    # the photo px of the fronts, for diag_fall
    to_px = lambda Q: np.c_[x0 + Q[:, 0] * H / k, yap + (tr - Q[:, 1]) * H / k]
    json.dump({kk: [to_px(np.array(p)).tolist() for p in v] for kk, v in fronts.items()}, open(os.path.join(a.out, 'fronts.json'), 'w'))
    info = dict(neighbour_min_gap_mm=[round(g, 1) for g in gaps], brush_r_mm=BRUSH_R)
    json.dump(info, open(os.path.join(a.out, 'dome.json'), 'w'), indent=1); print(json.dumps(info))


if __name__ == '__main__':
    main()
