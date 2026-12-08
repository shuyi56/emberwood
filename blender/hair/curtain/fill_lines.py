"""More bang guides following the traced outer edge (John on g09: "add more guide curves now following this curve").

    python3 blender/hair/curtain/fill_lines.py HEADMESH BODY.npz REF.measure.json TRACED.json BANG_SHAPE.json OUT_DIR --cache DIR

Each side holds N guides between two front-view curves from the photo: the traced outer edge (snap_lines.py, t = 0)
and the bang's inner opening (bang_shape.json inner, from the part at the hairline down the face's side, t = 1). Guide
t follows the outer curve's shape, blended toward the inner edge point for point along normalised arc length, so the
guides run parallel and never cross in the front view. Their tops step forward down the part (the outer one roots at the
back of the section, the inner ones nearer the hairline), as the hair of a curtain section is combed forward from the
part. Each sits lower off the skin than the one outside it (stand-off times 1 - 0.4 t, at least 7 mm), so the outer
guide lies over the rest (the curtain's top layer). T_MAX 0.85 keeps the innermost guide just outside the opening.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import guides as GD
import john_lines as JLb
SC = GD.SC
sys.modules['__main__'].Collider = GD.Collider
N, T_MAX = 7, 0.85
# John on g09 (3/4 view, circled): more lift on the left lock too. Her right side (sd -1) stood lower over the part
# than her left; 1.35x over the hairline and the scalp (27 -> 36 mm at the hairline: the radius of a 3 in round brush,
# the largest common size, hair dried up and over it for maximum volume). EXPERIMENTAL until John judges it.
LIFT = {-1: 1.35, 1: 1.0}
# John on g10: "the two sides don't meet at a point, there is a parting line". The roots sit ON the part, a line from the
# hairline back over the top, one row each side of it: PART_HALF_MM 1.5 (the photo's part is a light streak about 5 px,
# 3 mm, wide), the outer guide SECTION_MM back (the bang section's depth, salon practice 1.5 to 2.5 in: 51 mm, the
# figure the section apex already used), the innermost FRONT_MM behind the hairline, the rest evenly between.
PART_HALF_MM, SECTION_MM, FRONT_MM = 1.5, 51.0, 4.0


def part_roots(col, nrm_pts, nrm, tr, sd, n):
    """n roots on the part's side row, by arc length along the scalp from the hairline: SECTION_MM to FRONT_MM."""
    from scipy.spatial import cKDTree
    th = np.radians(np.linspace(-10, 110, 600))           # from the forehead up over the top
    D = np.stack([np.zeros_like(th), -np.cos(th), np.sin(th)], 1)
    S = col.surface(D)
    for _ in range(3):                                    # the row at x = sd * PART_HALF_MM
        D = S - GD.HC; D[:, 0] = sd * PART_HALF_MM * GD.MM; S = col.surface(D)
    S[:, 0] = sd * PART_HALF_MM * GD.MM
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]
    s0 = np.interp(tr, S[:, 2], s)                        # the hairline on this row (z rises with th over the forehead)
    want = s0 + np.linspace(SECTION_MM, FRONT_MM, n) * GD.MM
    R = np.c_[[np.interp(want, s, S[:, c]) for c in range(3)]].T
    _, j = cKDTree(nrm_pts).query(R)
    return [(R[i], nrm[j[i]]) for i in range(n)]


def arc(P, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    q = np.linspace(0, s[-1], n)
    return np.c_[np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])]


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
    G, R, SD, info, fronts = [], [], [], {}, {}
    for name, sd in (('left', -1), ('right', 1)):
        O = np.array(TL[name], float)
        I = np.array(BS[str(sd)]['inner'], float)
        I = np.r_[[[L['bang_apex'][0] + sd * 2, yap], [L['bang_apex'][0] + sd * 8, yap + 30]], I]   # from the part at the hairline
        I = np.c_[GD.ndi_gauss(I[:, 0], 3), GD.ndi_gauss(I[:, 1], 3)]
        n = 120; Oa, Ia = arc(O, n), arc(I, n)
        fronts[name] = []
        PR = part_roots(col, roots, nrm, tr, sd, N)
        for i, t in enumerate(np.linspace(0, T_MAX, N)):
            P = (1 - t) * Oa + t * Ia
            P = arc(P, max(int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / 6), 10))
            C, r0 = JLb.build_line(col, roots, nrm, tr, to_hh(P), sd, gscale=1 - 0.4 * t, lift=LIFT[sd], root=PR[i])
            G.append(C); R.append(r0); SD.append(sd); fronts[name].append(P.tolist())
            info['%s_%d' % (name, i)] = dict(t=round(float(t), 3), root=r0.round(3).tolist(), length_mm=round(float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum() * 219), 1))
    # crossing check in 3D: closest approach between neighbouring guides of a side
    from scipy.spatial import cKDTree
    gaps = []
    for i in range(len(G) - 1):
        if SD[i] == SD[i + 1]:
            d, _ = cKDTree(G[i + 1]).query(G[i][5:]); gaps.append(float(d.min() * 219))
    info['neighbour_min_gap_mm'] = [round(g, 1) for g in gaps]
    m = max(len(c) for c in G); A = np.full((len(G), m, 3), np.nan)
    for i, c in enumerate(G): A[i, :len(c)] = c
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), guides=A * GD.M_PER_HH, part=np.zeros(len(G), int), side=np.array(SD), roots=np.array(R) * GD.M_PER_HH,
                        head_v=parts[0][0] * GD.M_PER_HH, head_f=parts[0][1], ear_v=np.concatenate([parts[3][0], parts[4][0]]) * GD.M_PER_HH,
                        ear_f=np.concatenate([parts[3][1], parts[4][1] + len(parts[3][0])]), eye_v=np.concatenate([parts[1][0], parts[2][0]]) * GD.M_PER_HH,
                        eye_f=np.concatenate([parts[1][1], parts[2][1] + len(parts[1][0])]), body_v=bv * GD.M_PER_HH, body_f=B['body_f'])
    json.dump(info, open(os.path.join(a.out, 'fill.json'), 'w'), indent=1)
    json.dump(fronts, open(os.path.join(a.out, 'fronts.json'), 'w'))
    print(json.dumps(info))


if __name__ == '__main__':
    main()
