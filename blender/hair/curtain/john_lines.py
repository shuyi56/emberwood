"""The bang outline John drew on the photo (g07 review: two black lines on g03's photo panel, "build these lines").

    python3 blender/hair/curtain/john_lines.py HEADMESH BODY.npz REF.measure.json LINES.json OUT_DIR --cache DIR

LINES.json (extract_drawn_lines.py) holds his two strokes in curtain.jpg pixels, each from the apex (the top of the
part, where they meet) outward. Each stroke becomes one guide: root on the scalp under the apex, rising on-base, then
the stroke itself projected onto a shell around the head so that its front view lands exactly on his line. The height
off the skin is the bell profile used for the outer lock (one_curve.py BELL_MM: 25 mm lift, the radius of a 2 in round
brush; in at the cheekbone; out at the tip). Only light smoothing (hand jitter, sigma 3 px), so his shape is kept.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import guides as GD
SC = GD.SC
sys.modules['__main__'].Collider = GD.Collider
# stand-off off the skin (mm) by height z (HH): over the scalp (the hair's own shell), the lift over the hairline,
# upper forehead, brow, eye, cheekbone, the tip's level
EASE_MM, EXIT_DEG = 30.0, 60.0
GAP_Z = [0.30, 0.40, 0.53, 0.63, 0.76, 0.85, 1.00, 1.10]
GAP_MM = [12.0, 8.0, 12.0, 19.0, 25.0, 27.0, 22.0, 22.0]
MIN_GAP_MM = 3.0     # h17: a layer laid under the brush surface (negative layer_mm) stays this far off the skin


# h34 (John: "other side needs more lift", then "both bangs, keep the mirror"). front_point sets the stand-off along
# the view ray (y), so on the sloped forehead and under the brow the skin was nearer than GAP_MM meant: the outer
# layer stood 16.7 mm off at z 170 mm where the profile asks 25.3 (the 2 in round brush radius), 9 mm at the brow
# where it asks 19.5 (h33 section cuts). With HEAD_TREE set (the skin's vertices, nested.py) the ray offset is solved
# so the true nearest distance to the skin is the profile's gap.
HEAD_TREE = None


def hair_point(col, x, z, gap):
    """A point `gap` off the head whose front view is exactly (x, z): front_point offsets outward from the hit, which
    raises z on the top of the head, so the hit height is solved for. With HEAD_TREE, `gap` is the true distance to
    the skin, not the offset along the ray."""
    g = gap
    for _ in range(6 if HEAD_TREE is not None else 1):
        zz = z
        for _ in range(6):
            p = GD.front_point(col, x, zz, g)
            zz += z - p[2]
        p[0], p[2] = x, z
        if HEAD_TREE is None:
            break
        d = HEAD_TREE.query(p)[0]
        if abs(d - gap) < 0.2 * GD.MM:
            break
        g = g * gap / max(d, 0.5 * GD.MM)
    return p


def build_line(col, roots, nrm, tr, P2, sd, gscale=1.0, lift=1.0, root_y=None, root=None, skip_x=0.04, ease_mm=None, layer_mm=0.0):
    """lift: multiplies the stand-off over the hairline and the scalp (blended in from z 0.70 to 0.85).
    root_y: when given, the root is the scalp point beside the part nearest this y (its place along the part)."""
    MM = GD.MM
    up = lambda z: 1 + (lift - 1) * float(np.clip((z - 0.70) / 0.15, 0, 1))
    gap = lambda z: max(max(np.interp(z, GAP_Z, GAP_MM) * gscale * up(z), 7.0) + layer_mm, MIN_GAP_MM) * MM     # layer_mm: this guide's height over (or, negative, under) the brush surface
    z_ap = P2[0, 1]
    # root: on the scalp beside the part (x 4 to 20 mm), the one whose on-base shell point sits under the apex
    ok = (np.sign(roots[:, 0]) == sd) & (np.abs(roots[:, 0]) > 0.003) & (np.abs(roots[:, 0]) < 0.012) & (roots[:, 1] < 0) & (roots[:, 2] > tr)
    tip = roots + nrm * max(np.interp(z_ap, GAP_Z, GAP_MM) * gscale, 7.0) * MM     # the root's place does not move with the lift
    j = np.where(ok)[0][np.argmin(np.abs(tip[ok, 2] - z_ap))]
    if root_y is not None:
        j = np.where(ok)[0][np.argmin(np.abs(roots[ok, 1] - root_y))]
    r0, n0 = roots[j], nrm[j]
    if root is not None:
        r0, n0 = root
    # the stroke's top is the arch where the two locks meet over the part: each lock takes it from 9 mm out from the
    # part, past its own on-base rise, so the rise does not double back toward the part
    i0 = int(np.argmax(np.abs(P2[:, 0]) > skip_x))
    face = [hair_point(col, x, z, gap(z)) for x, z in P2[i0:]]
    face = bridge_depth(np.array(face), P2[i0:])
    # John on g10: "more smooth ease in from the root, it falls too straight". The root is eased into the line by one
    # cubic (guides.lift_arc, handles 0.45 and 0.40 of the span, G1 at both ends): out of the scalp at EXIT_DEG
    # (60 deg, the crown's lifted exit: Pivot Point, a base lifted short of on-base) leaning toward where it goes, over,
    # and onto the line EASE_MM along it, in the line's own direction there.
    F = GD.resample(GD.catmull(face, 6), 2 * MM)
    sF = np.r_[0, np.cumsum(np.linalg.norm(np.diff(F, axis=0), axis=1))]
    k = int(np.searchsorted(sF, (ease_mm or EASE_MM) * MM))
    tl = F[k + 1] - F[k - 1]; tl /= np.linalg.norm(tl)
    e = GD.tilt(n0, F[k] - r0, EXIT_DEG)
    C = np.r_[GD.lift_arc(r0, e, F[k], tl, 24), F[k + 1:]]
    C = GD.resample(C, 2 * MM)
    sC = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    cl = np.minimum(sC / (15 * MM), 1) * max(6 + layer_mm, MIN_GAP_MM) * MM
    for _ in range(20):                          # clear of skin and body, relaxed in small turns
        C[1:] = col.push(C[1:], cl[1:] + 1.5 * MM * (cl[1:] > 0))
        for _ in range(2):
            C[3:-1] = 0.5 * C[3:-1] + 0.25 * (C[2:-2] + C[4:])
    return C, r0


BRIDGE_R_MM = 30.4   # h33: nested.json min_radius_mm, the tightest bend the softened bang line already keeps


def bridge_depth(face, P2, R_mm=BRIDGE_R_MM):
    """h33 (John: "fix the creasing on this bang"). hair_point sets each point's depth from the face under it, so the
    line copied the face's relief: off the brow it sank 14 mm back into the eye socket over 14 mm of fall and the
    cheekbone stopped it, a knee of about 10 mm radius at z 117 mm (section cuts, h32) that reads as a step down the
    bang's inner edge in the 3/4 views (the front view cannot show it: only the depth moved). A lock is a stiff rod:
    on a rigid surface it touches only where it can follow the surface and lifts off over a hollow tighter than its own
    bend (elastica contact, Audoly and Pomeau, Elasticity and Geometry, ch. 3), so it lies on the brow and the
    cheekbone and spans the socket. The depth y (the front view's axis, so John's line in x and z is kept exactly) is
    taken as a function of the front-view arc length u and brought forward, never back, until it bends away from the
    viewer nowhere tighter than R_mm: the outer envelope of the stand-off, as a taut lock lies."""
    MM = GD.MM
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P2, axis=0), axis=1))]
    y = face[:, 1].copy(); k = 1.0 / (R_mm * MM)
    h1 = np.maximum(u[1:-1] - u[:-2], 1e-9); h2 = np.maximum(u[2:] - u[1:-1], 1e-9)
    for _ in range(5000):
        chord = (y[:-2] * h2 + y[2:] * h1) / (h1 + h2)
        lim = chord + 0.5 * h1 * h2 * k            # the most a bend of radius R lets a point sit behind the chord
        yn = np.minimum(y[1:-1], lim)
        if np.max(y[1:-1] - yn) < 1e-4 * MM:
            break
        y[1:-1] = yn
    face = face.copy(); face[:, 1] = y
    return face


def main():
    import argparse
    ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ('headmesh', 'body', 'ref', 'lines', 'out')]; ap.add_argument('--cache', required=True)
    a = ap.parse_args()
    sheet = json.load(open(a.ref)); JL = json.load(open(a.lines))
    parts = SC.cached(a.cache, 'head', ['v1', os.path.getsize(a.headmesh), os.path.getmtime(a.headmesh)], lambda: GD.load_head(a.headmesh))
    head = GD.measure_head(parts[0]); tr = head['trichion']
    B = np.load(a.body); bv = B['body_v'] / GD.M_PER_HH
    col = SC.cached(a.cache, 'collider', [SC.fn_key(GD.head_map), SC.fn_key(GD.body_map), SC.arr_key(parts[0][0], bv)], lambda: GD.Collider(GD.head_map(parts), GD.body_map(bv)))
    roots, nrm = SC.cached(a.cache, 'scalp', [SC.fn_key(GD.scalp), SC.fn_key(GD.hairline_z), tr, SC.arr_key(parts[0][0])], lambda: GD.scalp(parts, col, tr))
    L = sheet['landmarks']; u = sheet['unit']; H = abs(L[u['b']][1] - L[u['a']][1])
    yap, ych, x0 = L['bang_apex'][1], L['chin'][1], L['chin'][0]; k = tr / ((ych - yap) / H)
    to_hh = lambda P: np.c_[(P[:, 0] - x0) / H * k, tr - (P[:, 1] - yap) / H * k]
    to_px = lambda Q: np.c_[x0 + Q[:, 0] * H / k, yap + (tr - Q[:, 1]) * H / k]
    G, R, info = [], [], {}
    for name, sd in (('left', -1), ('right', 1)):
        P = np.array(JL[name], float)
        P = np.c_[GD.ndi_gauss(P[:, 0], 3), GD.ndi_gauss(P[:, 1], 3)]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        q = np.linspace(0, s[-1], int(s[-1] / 6) + 1)                     # every 6 px (3 mm)
        P = np.c_[np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])]
        C, r0 = build_line(col, roots, nrm, tr, to_hh(P), sd)
        G.append(C); R.append(r0)
        # front view back in photo pixels against his stroke
        from scipy.spatial import cKDTree
        dev, _ = cKDTree(P).query(to_px(C[:, [0, 2]])[4:])
        d, _ = cKDTree(parts[0][0]).query(C)
        zs = {'hairline': tr, 'forehead': 0.76, 'brow': 0.63, 'eye': 0.53, 'cheekbone': 0.40}
        below = C[:, 2] < tr + 0.01
        info[name] = dict(side=sd, root=r0.round(3).tolist(), length_mm=float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum() * 219),
                          front_dev_px_mean=float(dev.mean()), front_dev_px_max=float(dev.max()),
                          standoff_mm={nm: float(np.interp(z, C[below][::-1, 2], (d[below] * 219)[::-1])) for nm, z in zs.items()})
    n = max(len(c) for c in G); A = np.full((2, n, 3), np.nan)
    for i, c in enumerate(G): A[i, :len(c)] = c
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), guides=A * GD.M_PER_HH, part=np.array([0, 0]), side=np.array([-1, 1]), roots=np.array(R) * GD.M_PER_HH,
                        head_v=parts[0][0] * GD.M_PER_HH, head_f=parts[0][1], ear_v=np.concatenate([parts[3][0], parts[4][0]]) * GD.M_PER_HH,
                        ear_f=np.concatenate([parts[3][1], parts[4][1] + len(parts[3][0])]), eye_v=np.concatenate([parts[1][0], parts[2][0]]) * GD.M_PER_HH,
                        eye_f=np.concatenate([parts[1][1], parts[2][1] + len(parts[1][0])]), body_v=bv * GD.M_PER_HH, body_f=B['body_f'])
    json.dump(info, open(os.path.join(a.out, 'john_lines.json'), 'w'), indent=1); print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
