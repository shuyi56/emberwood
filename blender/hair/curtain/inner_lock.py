"""The innermost bang lock, from the scalp (John on g05: "draw the innermost lock you started at the center of the
forehead").

    python3 blender/hair/curtain/inner_lock.py HEADMESH BODY.npz REF.measure.json BANG_SHAPE.json OUTER.npz OUT_DIR --cache DIR

Root on the part 10 mm behind the hairline (the bang section's front), lifted on-base, coming down at the centre of the
forehead (the bell's top at the part), then along the photo's inner edge on that side (bang_shape.json inner: the bell,
from the hair mask) to the bang tip, and out in the flick. Under the outermost lock, so it stands lower off the skin:
crest 18 mm over the hairline, 14 over the upper forehead, 9 at the brow, 6 over the cheek, 10 at the lip. EXPERIMENTAL.
OUTER.npz (one_curve.py's g05) is drawn with it as part 1 for context.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import guides as GD
SC = GD.SC
sys.modules['__main__'].Collider = GD.Collider
BEHIND_MM = 10.0
G_MM = [0.0, 12.0, 18.0, 14.0, 9.0, 6.0, 7.0, 12.0]          # by arc fraction FR
FR = [0.0, 0.05, 0.12, 0.25, 0.45, 0.65, 0.85, 1.0]


def main():
    import argparse
    ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ('headmesh', 'body', 'ref', 'shape', 'outer', 'out')]; ap.add_argument('--cache', required=True)
    a = ap.parse_args()
    sheet = json.load(open(a.ref)); S = json.load(open(a.shape))
    parts = SC.cached(a.cache, 'head', ['v1', os.path.getsize(a.headmesh), os.path.getmtime(a.headmesh)], lambda: GD.load_head(a.headmesh))
    head = GD.measure_head(parts[0]); tr = head['trichion']
    B = np.load(a.body); bv = B['body_v'] / GD.M_PER_HH
    col = SC.cached(a.cache, 'collider', [SC.fn_key(GD.head_map), SC.fn_key(GD.body_map), SC.arr_key(parts[0][0], bv)], lambda: GD.Collider(GD.head_map(parts), GD.body_map(bv)))
    roots, nrm = SC.cached(a.cache, 'scalp', [SC.fn_key(GD.scalp), SC.fn_key(GD.hairline_z), tr, SC.arr_key(parts[0][0])], lambda: GD.scalp(parts, col, tr))
    MM = GD.MM; sd = -1
    L = sheet['landmarks']; u = sheet['unit']; H = abs(L[u['b']][1] - L[u['a']][1])
    yap, ych, x0 = L['bang_apex'][1], L['chin'][1], L['chin'][0]; k = tr / ((ych - yap) / H)
    to_hh = lambda P: np.c_[(P[:, 0] - x0) / H * k, tr - (P[:, 1] - yap) / H * k]
    # root: on the part, BEHIND_MM behind the hairline
    mid = roots[(np.abs(roots[:, 0]) < 0.012) & (roots[:, 1] < 0)]
    front_y = np.interp(tr, *zip(*sorted((p[2], p[1]) for p in mid)))
    want_y = front_y + BEHIND_MM * MM * 0.9
    side_ok = (np.sign(roots[:, 0]) == sd) & (np.abs(roots[:, 0]) > 0.004) & (np.abs(roots[:, 0]) < 0.02) & (roots[:, 1] < 0) & (roots[:, 2] > tr)
    j = np.where(side_ok)[0][np.argmin(np.abs(roots[side_ok, 1] - want_y))]
    r0, n0 = roots[j], nrm[j]
    # the front run: the photo's inner edge (bell), from the part's front down to the tip, then the lip out
    I = np.array(S[str(sd)]['inner'])
    I = np.r_[[[L['bang_apex'][0] + sd * 2, yap]], I]
    t_end = I[-1] - I[-10]; t_end /= np.linalg.norm(t_end)
    so = np.r_[0, np.cumsum(np.linalg.norm(np.diff(I, axis=0), axis=1))]
    Ik = np.array([[np.interp(f * so[-1], so, I[:, 0]), np.interp(f * so[-1], so, I[:, 1])] for f in (0.0, 0.25, 0.5, 0.75, 0.92)])
    # the S (John: yes, an S like the outer lock): past the bell edge's end the lock turns the other way, out and up
    # away from the face over its last 34 px (17 mm), the same turn as the outer lock's lip
    lip = np.array([sd * 1.0, -0.45]); lip /= np.linalg.norm(lip)
    tip = I[-1]
    Ik = np.r_[Ik, [tip + t_end * 6, tip + t_end * 8 + lip * 16, tip + t_end * 6 + lip * 34]]
    # the bell's shoulder: off the part the lock heads out first, then turns down the edge (the first turn of the S)
    Ik = np.r_[Ik[:1], [Ik[0] + np.array([sd * 16.0, 6.0]), Ik[0] + np.array([sd * 26.0, 20.0])], Ik[1:]]
    P2 = to_hh(Ik)
    s2 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P2, axis=0), axis=1))]; q = s2 / s2[-1]
    g = np.interp(q * 0.88 + 0.12, FR, G_MM) * MM                      # the front run starts at the hairline crest
    face = [GD.front_point(col, x, z, gg) for (x, z), gg in zip(P2, g)]
    # lifted root: straight up (on-base), then forward over the hairline into the crest
    fwd = np.array([0, -1.0, 0]); fwd -= n0 * (fwd @ n0); fwd /= np.linalg.norm(fwd)
    cps = [r0, r0 + n0 * 7 * MM, r0 + n0 * 15 * MM + fwd * 8 * MM] + face
    C = GD.catmull(cps, 16)
    Cs = np.c_[GD.ndi_gauss(C[:, 0], 7), GD.ndi_gauss(C[:, 1], 7), GD.ndi_gauss(C[:, 2], 7)]
    w = np.clip(np.arange(len(C)) / 12.0, 0, 1)[:, None]; C = (1 - w) * C + w * Cs
    C = GD.resample(C, 2 * MM)
    # held off the skin after the smoothing (it cut the brow ridge to 2 mm): at least 6 mm past the root's rise
    sC = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    cl = np.minimum(sC / (15 * MM), 1) * 6 * MM
    for _ in range(30):                     # push and relax in small turns, so the push leaves no dent
        C[1:] = col.push(C[1:], cl[1:] + 1.5 * MM * (cl[1:] > 0))
        for _ in range(4):
            C[3:-1] = 0.5 * C[3:-1] + 0.25 * (C[2:-2] + C[4:])
    Pf = C[:, [0, 2]]; dP = np.diff(Pf, axis=0); turn = dP[:-1, 0] * dP[1:, 1] - dP[:-1, 1] * dP[1:, 0]
    sg = np.sign(GD.ndi_gauss(turn, 6))[8:]; infl = int((np.diff(sg[sg != 0]) != 0).sum())
    from scipy.spatial import cKDTree
    d, _ = cKDTree(parts[0][0]).query(C)
    Og = np.load(a.outer)['guides'][0] / GD.M_PER_HH
    Og = Og[~np.isnan(Og[:, 0])]
    n = max(len(C), len(Og)); A = np.full((2, n, 3), np.nan); A[0, :len(C)] = C; A[1, :len(Og)] = Og
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), guides=A * GD.M_PER_HH, part=np.array([0, 1]), side=np.array([sd, sd]), roots=np.array([r0, Og[0]]) * GD.M_PER_HH,
                        head_v=parts[0][0] * GD.M_PER_HH, head_f=parts[0][1], ear_v=np.concatenate([parts[3][0], parts[4][0]]) * GD.M_PER_HH,
                        ear_f=np.concatenate([parts[3][1], parts[4][1] + len(parts[3][0])]), eye_v=np.concatenate([parts[1][0], parts[2][0]]) * GD.M_PER_HH,
                        eye_f=np.concatenate([parts[1][1], parts[2][1] + len(parts[1][0])]), body_v=bv * GD.M_PER_HH, body_f=B['body_f'])
    zs = {'hairline': tr, 'forehead': 0.76, 'brow': 0.63, 'eye': 0.53, 'cheekbone': 0.40}
    below = C[:, 2] < tr + 0.01
    info = dict(inflections_front=infl, root=r0.round(3).tolist(), root_behind_hairline_mm=float((r0[1] - front_y) * 219), length_mm=float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum() * 219),
                standoff_mm={nm: float(np.interp(z, C[below][::-1, 2], (d[below] * 219)[::-1])) for nm, z in zs.items()},
                x_at={nm: float(np.interp(z, C[below][::-1, 2], C[below][::-1, 0])) for nm, z in zs.items()},
                crest_above_root_mm=float((C[:, 2].max() - r0[2]) * 219))
    json.dump(info, open(os.path.join(a.out, 'inner_lock.json'), 'w'), indent=1); print(json.dumps(info))


main()
