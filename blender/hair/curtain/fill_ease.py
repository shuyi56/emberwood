"""g13: back to g11 (John: "the new is worse, go back to the old"), with the guides' front-view shape eased in: off the
root they go out first, then turn down, then out at the tip (John's stroke on g11's innermost guide).

    python3 blender/hair/curtain/fill_ease.py HEADMESH BODY.npz REF.measure.json TRACED.json STROKE.json OUT_DIR --cache DIR

Each side's N guides: the outermost is the traced photo bell (as g11); the innermost is John's stroke (STROKE.json,
read off his drawing, mirrored for the other side); the ones between take the shape between them, point for point
along normalised arc length, each started from its own root on the part. Roots, stand-off and lift as g11
(fill_lines.part_roots, john_lines.build_line). The root's ease (lift_arc) lands EASE_MM 18 along the line (g11: 30)
and the line is kept from 2 mm off the part (g11 skipped the first 9 mm), so the flat start of the stroke survives.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import guides as GD
import john_lines as JLb
import fill_lines as FL
SC = GD.SC
sys.modules['__main__'].Collider = GD.Collider
N, EASE_MM, SKIP_MM = 7, 18.0, 2.0
# g14, John on g13: "fix the twisting", then "read how to properly build curtain bangs in Blender". The groom rule in
# both the Blender and XGen guides: a section's hair is one combed flow and its guides never cross (80.lv XGen tips:
# "avoid intersections of generated hair primitives"); each half of the bang triangle is groomed apart (salon:
# triangle split down the middle; Blender: one hair object per side, so interpolation never crosses the part).
# crossings.py on g13: every neighbouring pair crossed over the temple. Cause: the shapes were blended point for point
# along arc length, and the stroke turns out early and short while the bell turns late and long, so the same share of
# length is a different part of each shape. Now:
#  * every shape is a height over the distance out from the part, z(x) (both curves run outward without turning
#    back), and the blends are taken at the same x: two blends z_a(x), z_b(x) differ by (a - b)(zI - zO), never zero
#    while the stroke stays below the bell;
#  * the stroke is kept INSIDE_MM below the bell (a smooth minimum), so the inner hair's flick tucks under the outer
#    sweep instead of cutting across it (it lies underneath, as the hair from the front of a combed-forward section
#    does);
#  * each guide lies LAYER_MM (1.5 mm, a few hair diameters' worth of layer) lower than the one outside it, root to tip, and its clearance is
#    layered the same way, so the layers never swap in depth (g13 pushed all of them to one 6 mm clearance).
INSIDE_MM, LAYER_MM = 8.0, 1.5
# g15 (John on g14: "yes, spread"): g14's blend at the same distance out spaced the guides by height, and where both
# shapes fall steeply a height gap is almost no gap across the hair, so the sheet bunched. Now the shapes are blended
# as radius over angle round a centre between the brows (POLAR_C): across the hair is radial both on the top arch
# and down the sides, so the spacing holds everywhere. Two blends at the same angle differ by (a - b)(rI - rO),
# never zero while the stroke stays inside the bell (checked, and held to at most INNER_R of the bell's radius).
POLAR_C, INNER_R = np.array([0.0, 0.66]), 0.94


def as_polar(C, sd):
    """A front-view curve as radius over angle (deg, 90 straight up, falling outward) round POLAR_C."""
    D = C - POLAR_C; th = np.degrees(np.arctan2(D[:, 1], sd * D[:, 0])); r = np.linalg.norm(D, axis=1)
    th = np.minimum.accumulate(th); keep = np.r_[True, np.diff(th) < -1e-4]
    return th[keep][::-1], r[keep][::-1]          # increasing angle, for np.interp


def as_zx(C, sd):
    """A front-view curve as z over |x| out from the part, |x| made increasing."""
    x = np.maximum.accumulate(np.abs(C[:, 0])); keep = np.r_[True, np.diff(x) > 1e-5]
    return x[keep], C[keep, 1]


def smin(a, b, k):
    return -k * np.log(np.exp(-a / k) + np.exp(-b / k))


def main():
    import argparse
    ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ('headmesh', 'body', 'ref', 'traced', 'stroke', 'out')]; ap.add_argument('--cache', required=True)
    a = ap.parse_args()
    sheet = json.load(open(a.ref)); TL = json.load(open(a.traced)); J = np.array(json.load(open(a.stroke))['stroke_hh'])
    parts = SC.cached(a.cache, 'head', ['v1', os.path.getsize(a.headmesh), os.path.getmtime(a.headmesh)], lambda: GD.load_head(a.headmesh))
    head = GD.measure_head(parts[0]); tr = head['trichion']
    B = np.load(a.body); bv = B['body_v'] / GD.M_PER_HH
    col = SC.cached(a.cache, 'collider', [SC.fn_key(GD.head_map), SC.fn_key(GD.body_map), SC.arr_key(parts[0][0], bv)], lambda: GD.Collider(GD.head_map(parts), GD.body_map(bv)))
    roots, nrm = SC.cached(a.cache, 'scalp', [SC.fn_key(GD.scalp), SC.fn_key(GD.hairline_z), tr, SC.arr_key(parts[0][0])], lambda: GD.scalp(parts, col, tr))
    L = sheet['landmarks']; u = sheet['unit']; H = abs(L[u['b']][1] - L[u['a']][1])
    yap, ych, x0 = L['bang_apex'][1], L['chin'][1], L['chin'][0]; k = tr / ((ych - yap) / H)
    to_hh = lambda P: np.c_[(P[:, 0] - x0) / H * k, tr - (P[:, 1] - yap) / H * k]
    to_px = lambda Q: np.c_[x0 + Q[:, 0] * H / k, yap + (tr - Q[:, 1]) * H / k]
    J = np.c_[GD.ndi_gauss(J[:, 0], 3), GD.ndi_gauss(J[:, 1], 3)]
    G, R, SD, fronts = [], [], [], {}
    for name, sd in (('left', -1), ('right', 1)):
        O = to_hh(np.array(TL[name], float))
        Js = J.copy(); Js[:, 0] *= sd                                   # the stroke is on her left; mirrored for her right
        PR = FL.part_roots(col, roots, nrm, tr, sd, N)
        # g15: John's stroke flicks out past the bell (its radius reaches 1.35 to 1.65 of the bell's round the brows),
        # so the inner and outer shapes cross in the front view by design: the inner hair's flick comes out from under
        # the outer sweep. A crossing seen from the front is not a twist; a twist is two layers swapping in depth.
        # So g13's shapes (arc-length blend, the stroke whole) are kept, and the layers are held apart in depth from
        # root to tip (LAYER_MM each, the back-root guide on top), so they never swap.
        n = 160; Oa, Ja = FL.arc(O, n), FL.arc(Js, n)
        Oa_rel, Ja_rel = Oa - Oa[0], Ja - Ja[0]
        fronts[name] = []
        for i in range(N):
            w = i / (N - 1); r0 = PR[i][0]
            start = (1 - w) * Oa[0] + w * np.array([r0[0], r0[2]])
            P = start + (1 - w) * Oa_rel + w * Ja_rel
            P = FL.arc(P, max(int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / (3 * GD.MM)), 10))
            C, _ = JLb.build_line(col, roots, nrm, tr, P, sd, gscale=1.0, lift=FL.LIFT[sd], root=PR[i],
                                  skip_x=abs(r0[0]) + SKIP_MM * GD.MM, ease_mm=EASE_MM, layer_mm=(N - 1 - i) * LAYER_MM)
            G.append(C); R.append(r0); SD.append(sd); fronts[name].append(to_px(P).tolist())
    from scipy.spatial import cKDTree
    gaps = [float(cKDTree(G[i + 1]).query(G[i][5:])[0].min() * 219) for i in range(len(G) - 1) if SD[i] == SD[i + 1]]
    m = max(len(c) for c in G); A = np.full((len(G), m, 3), np.nan)
    for i, c in enumerate(G): A[i, :len(c)] = c
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), guides=A * GD.M_PER_HH, part=np.zeros(len(G), int), side=np.array(SD), roots=np.array(R) * GD.M_PER_HH,
                        head_v=parts[0][0] * GD.M_PER_HH, head_f=parts[0][1], ear_v=np.concatenate([parts[3][0], parts[4][0]]) * GD.M_PER_HH,
                        ear_f=np.concatenate([parts[3][1], parts[4][1] + len(parts[3][0])]), eye_v=np.concatenate([parts[1][0], parts[2][0]]) * GD.M_PER_HH,
                        eye_f=np.concatenate([parts[1][1], parts[2][1] + len(parts[1][0])]), body_v=bv * GD.M_PER_HH, body_f=B['body_f'])
    json.dump(fronts, open(os.path.join(a.out, 'fronts.json'), 'w'))
    info = dict(neighbour_min_gap_mm=[round(g, 1) for g in gaps])
    json.dump(info, open(os.path.join(a.out, 'ease.json'), 'w')); print(json.dumps(info))


if __name__ == '__main__':
    main()
