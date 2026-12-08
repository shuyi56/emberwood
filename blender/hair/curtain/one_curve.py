"""One guide curve, from the scalp, for John's check (g04: "lift it higher first", "one layer at a time, just the
outermost curves", "start from the scalp and show me one curve").

    python3 blender/hair/curtain/one_curve.py HEADMESH BODY.npz REF.measure.json BANG_SHAPE.json OUT_DIR --cache DIR

The curve: the outermost (top) hair of her right bang. Its root is on the part at the back of the bang section
(BANG_APEX_MM behind the hairline). In front view it runs along the photo's own edge on that side (bang_shape.json
inner edge, read at the brow, eye, cheekbone and mouth). Its height off the skin is the bell: on-base at the root
(90 deg), up to LIFT_MM, held over the hairline and the upper forehead (the belly), in toward the face by the
cheekbone, and out again at the tip (the lip).
LIFT_MM 25: the radius of a 2 in (50 mm) round brush, the hair dried up and forward over it. EXPERIMENTAL until
John has judged it; g03's 13 mm crest fell straight to 3 mm, a tent (diag_bell.py: 17 mm at z 0.92, then 15, 13, 11.5,
8 mm down the forehead, no belly).
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import guides as GD
SC = GD.SC
sys.modules["__main__"].Collider = GD.Collider      # the collider stage was pickled from guides.py run as a script
LIFT_MM = 25.0
# stand-off (mm) at: over the hairline, the belly (upper forehead), brow, eye, cheekbone, mouth, tip
BELL_MM = [27.0, 25.0, 19.0, 12.0, 7.0, 9.0, 16.0]


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('headmesh'); ap.add_argument('body'); ap.add_argument('ref'); ap.add_argument('shape'); ap.add_argument('out'); ap.add_argument('--cache', required=True)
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
    I = np.array(S[str(sd)]['inner']); I = np.c_[(I[:, 0] - x0) / H * k, tr - (I[:, 1] - yap) / H * k]
    o = np.argsort(I[:, 1]); xat = lambda z: float(np.interp(z, I[o, 1], I[o, 0]))
    mid = roots[(np.abs(roots[:, 0]) < 0.01) & (roots[:, 1] < 0)]
    front_y = np.interp(tr, *zip(*sorted((p[2], p[1]) for p in mid)))
    apex_y = front_y + GD.BANG_APEX_MM * MM * 0.85
    j = np.argmin(np.linalg.norm(roots[:, :2] - np.array([sd * 0.015, apex_y]), axis=1) + 10 * (roots[:, 2] < 0.9))
    r0, n0 = roots[j], nrm[j]
    fwd = np.array([0, -1.0, 0]); fwd -= n0 * (fwd @ n0); fwd /= np.linalg.norm(fwd)
    zt = I[:, 1].min()
    # over the top: along the scalp from the root to the hairline, the height rising round to LIFT_MM (a quarter turn
    # over the brush), not a straight run from a peak
    hl = GD.front_point(col, sd * 0.02, tr + 0.02, 0.0)
    top = []
    for t, hmm in ((0.25, 17.0), (0.5, 24.0), (0.75, 27.0)):
        D = (1 - t) * (r0 - GD.HC) + t * (hl - GD.HC)
        Sf = col.surface(D); top.append(Sf + D / np.linalg.norm(D) * hmm * MM)
    face = [GD.front_point(col, sd * 0.02, tr + 0.02, BELL_MM[0] * MM), GD.front_point(col, sd * 0.03, 0.76, BELL_MM[1] * MM),
            GD.front_point(col, xat(0.63), 0.63, BELL_MM[2] * MM), GD.front_point(col, xat(0.53), 0.53, BELL_MM[3] * MM),
            GD.front_point(col, xat(0.40), 0.40, BELL_MM[4] * MM), GD.front_point(col, xat(zt + 0.02), zt + 0.02, BELL_MM[5] * MM),
            GD.front_point(col, xat(zt) + sd * 0.07, zt - 0.03, BELL_MM[6] * MM)]
    face[3][1] = min(face[3][1], face[2][1] + 0.025)      # over the eye the hair spans from brow to cheekbone, not into the socket
    cps = [r0, r0 + n0 * 7 * MM] + top + face
    C = GD.resample(GD.catmull(cps, 16), 2 * MM)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), guides=C[None] * GD.M_PER_HH, part=np.array([0]), side=np.array([sd]), roots=r0[None] * GD.M_PER_HH,
                        head_v=parts[0][0] * GD.M_PER_HH, head_f=parts[0][1], ear_v=np.concatenate([parts[3][0], parts[4][0]]) * GD.M_PER_HH,
                        ear_f=np.concatenate([parts[3][1], parts[4][1] + len(parts[3][0])]), eye_v=np.concatenate([parts[1][0], parts[2][0]]) * GD.M_PER_HH,
                        eye_f=np.concatenate([parts[1][1], parts[2][1] + len(parts[1][0])]), body_v=bv * GD.M_PER_HH, body_f=B['body_f'])
    from scipy.spatial import cKDTree
    d, _ = cKDTree(parts[0][0]).query(C)
    info = dict(root=r0.round(3).tolist(), length_mm=float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum() * 219),
                standoff_mm={nm: float(np.interp(z, C[::-1, 2][:len(C) - 20], (d * 219)[::-1][:len(C) - 20])) for nm, z in (('hairline', tr), ('forehead', 0.76), ('brow', 0.63), ('eye', 0.53), ('cheekbone', 0.40))},
                max_standoff_mm=float(d.max() * 219), crest_above_root_mm=float((C[:, 2].max() - r0[2]) * 219))
    json.dump(info, open(os.path.join(a.out, 'one_curve.json'), 'w'), indent=1); print(json.dumps(info))


main()
